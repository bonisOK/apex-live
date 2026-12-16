"""Predict next quarter's portfolio with the v5 model, in one command.

    .venv/bin/python scripts/predict_next_quarter.py

What it does (each step skips work that is already up to date):
 1. Update data: S&P 500 members, FRED macro, prices (Yahoo), SEC fundamentals, Finnhub news,
    FinBERT scores for new headlines only, then rebuild inputs incl. Fear & Greed.
 2. Preprocess into data/live with a fixed split: train / 8 validation quarters / newest quarter.
 3. Train the v5 models (attention + BiLSTM, 3 seeds each, 5% cap) into models_live/<val_end>/,
    only when a new quarter has finished since the last training (or with --retrain).
 4. Predict: average the 6 models' weights for the newest month, then move halfway from the
    last weights file (drifted with prices) to that target, and write
    predictions/weights_<today>.csv.

Options: --skip-update (use data as is), --retrain, --full-rebalance (no halfway step),
--holdings my_weights.csv (columns ticker,weight: your real current portfolio),
--skip-news (no Finnhub/FinBERT step).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.live import predict as live  # noqa: E402

PY = sys.executable
FREE = ROOT / "data" / "raw" / "free"
CLEANED = ROOT / "data" / "cleaned_free"
LIVE_DATA = Path("data/live")
MODELS = Path("models_live")
PRED_DIR = ROOT / "predictions"
ENV = ROOT / ".env"
SEEDS = "123,7,99"
PRE = [
    "experiment=qai_preprocess_quarterly",
    "paths.cleaned_data_dir=data/cleaned_free",
    "paths.raw_data_dir=data/raw/free",
    "data.inputs.story_path=data/cleaned_free/story.csv.gz",
    "data.fundamental_publish_lag_days=0",
    "data.economics_publish_lag_days=0",
]
TRAIN = [
    "experiment=qai_portfolio_train_quarterly",
    "portfolio_model=attention,bilstm",
    "model.max_weight=0.05",
    "loss.concentration_penalty=0.01",
    "loss.risk_penalty=0.01",
]


def step(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def run(cmd: list[str], log: Path) -> None:
    with log.open("a") as fh:
        fh.write("\n+ " + " ".join(cmd) + "\n")
        fh.flush()
        result = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {' '.join(cmd[:4])} ... (details in {log})")


def data_paths(folder: Path) -> list[str]:
    return [f"data.train_path={folder}/train.csv", f"data.val_path={folder}/val.csv",
            f"data.test_path={folder}/test.csv", "data.price_history_path=data/raw/free/us-shareprices-daily.csv"]


def update_data(skip_news: bool) -> None:
    from src.data.free_sources import build_cleaned, sec_edgar, tiingo
    from src.live import update

    step("1/4 Updating data")
    members = update.update_membership(FREE)
    print(f"S&P 500 members: {len(members)}")
    print("FRED macro:", update.update_macro(FREE, ENV))
    print("Prices:", update.update_prices(members + ["SPY"], FREE))
    print("SEC fundamentals:", update.update_fundamentals(members, FREE, ENV))
    if not skip_news:
        print("Finnhub news:", update.update_finnhub(members, FREE, ENV))
        from src.live.news_scoring import score_incremental
        print("FinBERT:", score_incremental(FREE))
    tiingo.combine(FREE / "prices", FREE / "prices_daily.csv")
    sec_edgar.combine(FREE / "fundamentals", FREE)
    print("Cleaned inputs:", build_cleaned.build(FREE, CLEANED, start="2009-01-01"))
    run([PY, "scripts/build_fear_greed.py", "--prices", "data/raw/free/prices_daily.csv",
         "--fred-dir", "data/raw/free/fred", "--out", "data/cleaned_free/sentiment.csv", "--no-download"],
        ROOT / "logs_live.log")


def last_price_date() -> pd.Timestamp:
    spy = pd.read_csv(FREE / "prices" / "SPY.csv", usecols=["Date"])
    return pd.to_datetime(spy["Date"]).max()


def load_models(model_dir: Path, datamodule):
    import torch
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    models = []
    for run_dir in sorted(p for p in (ROOT / model_dir).iterdir() if (p / "artifacts" / "best_checkpoint.pt").is_file()):
        cfg = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
        model_cfg = dict(cfg["model"])
        if model_cfg.get("input_dim") in (None, "auto"):
            model_cfg["input_dim"] = datamodule.feature_dim
        if model_cfg.get("sequence_length") in (None, "auto"):
            model_cfg["sequence_length"] = datamodule.max_sequence_length
        model = instantiate(OmegaConf.create({"model": model_cfg}).model)
        state = torch.load(run_dir / "artifacts" / "best_checkpoint.pt", map_location="cpu")
        model.load_state_dict(state["model_state_dict"])
        model.eval()
        family = "attention" if "attention" in model_cfg["_target_"].lower() else "bilstm"
        models.append((run_dir.name, family, model))
    if not models:
        raise SystemExit(f"No trained models in {model_dir}")
    return models


def build_datamodule(model_dir: Path):
    import yaml
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    first = next(p for p in sorted((ROOT / model_dir).iterdir()) if (p / "config_resolved.yaml").is_file())
    data_cfg = dict(yaml.safe_load((first / "config_resolved.yaml").read_text())["data"])
    for key in ["train_path", "val_path", "test_path", "price_history_path"]:
        if data_cfg.get(key):
            data_cfg[key] = str((ROOT / data_cfg[key]).resolve()) if not Path(data_cfg[key]).is_absolute() else data_cfg[key]
    dm = instantiate(OmegaConf.create(data_cfg))
    dm.setup()
    return dm


def adj_close(tickers: list[str], date: pd.Timestamp) -> pd.Series:
    out = {}
    for t in tickers:
        f = FREE / "prices" / f"{t}.csv"
        if not f.is_file():
            continue
        p = pd.read_csv(f, usecols=["Date", "Adj. Close"])
        p = p[pd.to_datetime(p["Date"]) <= date]
        if len(p):
            out[t] = float(p["Adj. Close"].iloc[-1])
    return pd.Series(out, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-update", action="store_true")
    ap.add_argument("--skip-news", action="store_true")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--full-rebalance", action="store_true")
    ap.add_argument("--holdings", type=Path, default=None)
    a = ap.parse_args()
    log = ROOT / "logs_live.log"
    today = pd.Timestamp.today().strftime("%Y-%m-%d")

    if not a.skip_update:
        update_data(a.skip_news)
    last = last_price_date()
    split = live.split_dates(last)
    step(f"2/4 Preprocessing (prices to {last:%Y-%m-%d}; train to {split['train_end']}, validation to {split['val_end']})")
    run([PY, "-m", "src.main", *PRE, f"paths.preprocessed_data_dir={LIVE_DATA}",
         f"data.split_train_end={split['train_end']}", f"data.split_val_end={split['val_end']}"], log)

    model_dir = MODELS / split["val_end"]
    trained = (ROOT / model_dir).is_dir() and any((ROOT / model_dir).glob("*/artifacts/best_checkpoint.pt"))
    step("3/4 Training v5 models" if (a.retrain or not trained) else f"3/4 Using trained models in {model_dir}")
    if a.retrain or not trained:
        run([PY, "-m", "src.main", "-m", *TRAIN, f"seed={SEEDS}", *data_paths(LIVE_DATA),
             f"hydra.sweep.dir={model_dir}"], log)

    step("4/4 Predicting")
    import torch

    dm = build_datamodule(model_dir)
    sample = live.latest_sample(dm.combined_frame, dm.feature_names, dm.max_sequence_length)
    models = load_models(model_dir, dm)
    per_model = {}
    with torch.no_grad():
        for name, family, model in models:
            out = model(sample["features"], history_attention_mask=sample["history_attention_mask"],
                        ticker_attention_mask=sample["ticker_attention_mask"])
            per_model[f"{family}_{name}"] = out["weights"][0].numpy()
    weights = pd.DataFrame(per_model, index=sample["tickers"])
    target = weights.mean(axis=1)
    target = target / target.sum()

    previous, source = None, "none (first run: full target)"
    if a.holdings:
        h = pd.read_csv(a.holdings)
        previous, source = h.set_index("ticker")["weight"].astype(float), f"your holdings file {a.holdings}"
    elif not a.full_rebalance:
        prev = live.load_previous(PRED_DIR, today)
        if prev is not None:
            prev_w, prev_date = prev
            tick = list(prev_w.index)
            previous = live.drift_weights(prev_w, adj_close(tick, pd.Timestamp(prev_date)), adj_close(tick, last))
            source = f"last prediction from {prev_date}, drifted with prices"
    final = target if a.full_rebalance else live.blend(target, previous, keep=0.5)

    PRED_DIR.mkdir(exist_ok=True)
    out = pd.DataFrame({"ticker": final.index, "weight": final.values,
                        "target_weight": target.reindex(final.index).values,
                        "previous_weight": (previous.reindex(final.index).fillna(0.0).values if previous is not None else 0.0),
                        "attention_avg": weights.filter(like="attention").mean(axis=1).reindex(final.index).values,
                        "bilstm_avg": weights.filter(like="bilstm").mean(axis=1).reindex(final.index).values})
    out["price_date"] = last.strftime("%Y-%m-%d")
    out["features_month"] = sample["as_of"].strftime("%Y-%m")
    out["models"] = len(models)
    out = out.sort_values("weight", ascending=False)
    tidy = live.tidy_weights(out.set_index("ticker")["weight"], cap=0.05, floor=1e-4)
    out = out[out["ticker"].isin(tidy.index)].copy()
    out["weight"] = out["ticker"].map(tidy).values
    out = out.sort_values("weight", ascending=False)
    path = PRED_DIR / f"weights_{today}.csv"
    out.round(6).to_csv(path, index=False)

    eff = 1.0 / float((out["weight"] ** 2).sum())
    turnover = 0.5 * float((final - (previous.reindex(final.index).fillna(0.0) if previous is not None else 0.0)).abs().sum())
    summary = {"file": str(path.relative_to(ROOT)), "price_date": last.strftime("%Y-%m-%d"),
               "features_month": sample["as_of"].strftime("%Y-%m"), "universe": len(sample["tickers"]),
               "models": len(models), "holdings_over_0.5pct": int((out["weight"] >= 0.005).sum()),
               "effective_holdings": round(eff, 1), "max_weight": round(float(out["weight"].max()), 4),
               "turnover_vs_previous": round(turnover, 3), "previous": source, "model_dir": str(model_dir)}
    (PRED_DIR / "latest_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nTop 25 holdings:")
    print(out.head(25)[["ticker", "weight", "target_weight", "previous_weight"]].to_string(index=False,
          formatters={c: "{:.2%}".format for c in ["weight", "target_weight", "previous_weight"]}))


if __name__ == "__main__":
    main()
