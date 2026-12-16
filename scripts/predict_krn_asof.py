"""Next-quarter weights from v5 + Kronos (3 Kronos inputs), predicted on a finished month.

Same steps as predict_next_quarter.py, minus the data update (data on disk is used as is):
 1. Preprocess with data.inputs.timesfm_path=data/cleaned_free/kronos.csv into data/live_krn.
 2. Train attention + BiLSTM x seeds 123,7,99 (5% cap) into models_live_krn/<val_end>/ (skipped if present).
 3. Predict with the 6 models on --as-of (default: last finished month end), full target.
 Also re-scores the plain v5 models (models_live/<val_end>, data/live) on the same month for comparison.

Writes predictions/krn_target_<as_of>.csv and predictions/v5_target_<as_of>.csv (full targets).

    PY scripts/predict_krn_asof.py [--as-of 2026-11-30]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import predict_next_quarter as pnq  # noqa: E402
from src.live import predict as live  # noqa: E402

LIVE_KRN = Path("data/live_krn")
MODELS_KRN = Path("models_live_krn")
KRN = "data.inputs.timesfm_path=data/cleaned_free/kronos.csv"


def predict(model_dir: Path, as_of: pd.Timestamp) -> tuple[pd.Series, pd.Timestamp]:
    import torch

    dm = pnq.build_datamodule(model_dir)
    frame = dm.combined_frame
    frame = frame.loc[pd.to_datetime(frame["quarter_end_date"]) <= as_of]
    sample = live.latest_sample(frame, dm.feature_names, dm.max_sequence_length)
    models = pnq.load_models(model_dir, dm)
    per = {}
    with torch.no_grad():
        for name, family, model in models:
            out = model(sample["features"], history_attention_mask=sample["history_attention_mask"],
                        ticker_attention_mask=sample["ticker_attention_mask"])
            per[f"{family}_{name}"] = out["weights"][0].numpy()
    w = pd.DataFrame(per, index=sample["tickers"]).mean(axis=1)
    w = live.tidy_weights(w / w.sum(), cap=0.05, floor=1e-4).sort_values(ascending=False)
    print(f"{model_dir}: {len(models)} models, as_of {sample['as_of']:%Y-%m-%d}, {dm.feature_dim} inputs, "
          f"{len(sample['tickers'])} stocks", flush=True)
    return w, sample["as_of"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None)
    a = ap.parse_args()
    log = ROOT / "logs_live_krn.log"
    last = pnq.last_price_date()
    as_of = pd.Timestamp(a.as_of) if a.as_of else (last - pd.offsets.MonthEnd(1)).normalize()
    if last.is_month_end:
        as_of = last.normalize()
    split = live.split_dates(last)
    print(f"prices to {last:%Y-%m-%d}, as_of {as_of:%Y-%m-%d}, split {split}", flush=True)

    if not (ROOT / LIVE_KRN / "test.csv").exists():
        pnq.step("Preprocessing with Kronos inputs")
        pnq.run([pnq.PY, "-m", "src.main", *pnq.PRE, KRN, f"paths.preprocessed_data_dir={LIVE_KRN}",
                 f"data.split_train_end={split['train_end']}", f"data.split_val_end={split['val_end']}"], log)
    model_dir = MODELS_KRN / split["val_end"]
    if not any((ROOT / model_dir).glob("*/artifacts/best_checkpoint.pt")):
        pnq.step("Training v5 + Kronos (6 models)")
        pnq.run([pnq.PY, "-m", "src.main", "-m", *pnq.TRAIN, f"seed={pnq.SEEDS}", *pnq.data_paths(LIVE_KRN),
                 f"hydra.sweep.dir={model_dir}"], log)

    pnq.step("Predicting")
    out_dir = ROOT / "predictions"
    res = {}
    for tag, md in [("krn", model_dir), ("v5", pnq.MODELS / split["val_end"])]:
        w, got = predict(md, as_of)
        res[tag] = w
        w.rename("weight").rename_axis("ticker").to_csv(out_dir / f"{tag}_target_{got:%Y-%m-%d}.csv")
    summary = {t: {"holdings_over_0.5pct": int((w >= 0.005).sum()), "holdings_any": int(len(w)),
                   "effective_holdings": round(1 / float((w ** 2).sum()), 1)} for t, w in res.items()}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
