"""APEX live: quarterly stock weights from v5 + Kronos, retrained on the newest data, with a paper-trading log.

Steps (the GitHub workflows call them in this order; on a laptop, `all` runs them in one go):

    python scripts/apex_live.py prepare            # update data, refresh Kronos, preprocess, say if training is due
    python scripts/apex_live.py train --part K/N   # train part K of N of the 20 models (10 seeds x 2 families)
    python scripts/apex_live.py predict            # 20-model average -> target weights, paper trade, site data
    python scripts/apex_live.py track              # refresh prices, update the paper-trading record
    python scripts/apex_live.py all                # prepare + train (if due) + predict

How "always train on the latest info" works
-------------------------------------------
Every run rebuilds all inputs from the newest data. A training example is (inputs at a month end ->
return over the next 3 months), so a quarter can only be learned from once its 3 months are over.
When a new quarter's outcome becomes known (first days of Jan / Apr / Jul / Oct) a fresh set of 20
models is trained from scratch on all history up to then, with the recipe that was tested in the
2016-2026 walk-forward: the 8 newest labelled quarters choose the best training epoch, everything
earlier is trained on. Models live in models_live_krn/<val_end>/. Runs inside the same quarter reuse
them and only re-predict with fresh inputs.

Paper trading
-------------
predictions/paper/trades.csv: every paper rebalance (date, ticker, weight, price, value_after).
The first trade buys the full target. After that the paper portfolio trades once per calendar quarter
and moves halfway from its drifted holdings to the new target (the "partial rebalance 50%" rule from the
walk-forward), paying 10 bps one-way on turnover. predictions/paper/nav.csv: daily value of the paper
portfolio and of SPY, both starting at 1.0.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import predict_next_quarter as pnq  # noqa: E402
from src.live import predict as live  # noqa: E402

PY = sys.executable
FREE = ROOT / "data/raw/free"
CLEANED = ROOT / "data/cleaned_free"
LIVE_KRN = Path("data/live_krn")
MODELS_KRN = Path("models_live_krn")
KRN = "data.inputs.timesfm_path=data/cleaned_free/kronos.csv"
SEEDS = [123, 7, 99, 1, 2, 3, 4, 5, 6, 8]
FAMILIES = ["attention", "bilstm"]
CAP, COST, KEEP = 0.05, 0.001, 0.5
PRED = ROOT / "predictions"
PAPER = PRED / "paper"
SITE_DATA = ROOT / "site/data"
LOG = ROOT / "logs_apex_live.log"
ENV = ROOT / ".env"
STATUS = ROOT / "data/live_status.json"


def step(t: str) -> None:
    print(f"\n=== {t} ===", flush=True)


def run(cmd: list[str], env: dict | None = None) -> None:
    with LOG.open("a") as fh:
        fh.write("\n+ " + " ".join(cmd) + "\n")
        fh.flush()
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if r.returncode != 0:
        subprocess.run(["tail", "-60", str(LOG)])
        raise SystemExit(f"Step failed: {' '.join(cmd[:5])} ... (details in {LOG})")


def clean_sidecars() -> None:
    """macOS writes '._*' files on exFAT drives; folder globs would read them as data."""
    for d in ["data", "models_live_krn", "predictions"]:
        if (ROOT / d).exists():
            subprocess.run(["find", str(ROOT / d), "-name", "._*", "-size", "-10k", "-delete"], stderr=subprocess.DEVNULL)


def last_price_date() -> pd.Timestamp:
    return pd.to_datetime(pd.read_csv(FREE / "prices" / "SPY.csv", usecols=["Date"])["Date"]).max()


def n_models(model_dir: Path) -> int:
    d = ROOT / model_dir
    return len(list(d.rglob("artifacts/best_checkpoint.pt"))) if d.exists() else 0


# ------------------------------------------------------------------ data ---
def update_data(news: bool = True) -> None:
    from src.data.free_sources import build_cleaned, sec_edgar, tiingo
    from src.live import update
    import live_news

    step("Updating data")
    members = update.update_membership(FREE)
    print(f"S&P 500 members: {len(members)}", flush=True)
    print("FRED macro:", update.update_macro(FREE, ENV), flush=True)
    print("Prices:", update.update_prices(members + ["SPY"], FREE), flush=True)
    print("SEC fundamentals:", update.update_fundamentals(members, FREE, ENV), flush=True)
    if news:
        print("News:", live_news.update(members, FREE, ENV), flush=True)
    clean_sidecars()
    tiingo.combine(FREE / "prices", FREE / "prices_daily.csv")
    sec_edgar.combine(FREE / "fundamentals", FREE)
    print("Cleaned inputs:", build_cleaned.build(FREE, CLEANED, start="2009-01-01"), flush=True)
    run([PY, "scripts/build_fear_greed.py", "--prices", "data/raw/free/prices_daily.csv",
         "--fred-dir", "data/raw/free/fred", "--out", "data/cleaned_free/sentiment.csv", "--no-download"])


def refresh_kronos() -> None:
    step("Kronos forecasts for new month ends")
    env = dict(os.environ)
    if Path("/Volumes/apex_env/hf_home").is_dir():
        env.setdefault("HF_HOME", "/Volumes/apex_env/hf_home")
    import torch
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    run([PY, "scripts/build_kronos_features.py", "build", "--model", "mini", "--device", dev], env=env)


def cmd_prepare(a) -> dict:
    clean_sidecars()
    if not a.skip_update:
        update_data(news=not a.skip_news)
        refresh_kronos()
    last = last_price_date()
    split = live.split_dates(last)
    step(f"Preprocessing (prices to {last:%Y-%m-%d}; learn to {split['train_end']}, choose epochs to {split['val_end']})")
    run([PY, "-m", "src.main", *pnq.PRE, KRN, f"paths.preprocessed_data_dir={LIVE_KRN}",
         f"data.split_train_end={split['train_end']}", f"data.split_val_end={split['val_end']}"])
    clean_sidecars()
    md = MODELS_KRN / split["val_end"]
    need = bool(a.retrain or n_models(md) < len(SEEDS) * len(FAMILIES))
    status = {"last_price_date": f"{last:%Y-%m-%d}", **split, "model_dir": str(md), "need_training": need}
    STATUS.write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=2))
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a") as fh:
            fh.write(f"need_training={'true' if need else 'false'}\n")
    return status


def cmd_train(a) -> None:
    status = json.loads(STATUS.read_text())
    md = Path(status["model_dir"])
    k, n = (int(x) for x in a.part.split("/"))
    for i, s in enumerate(SEEDS):
        if i % n != k - 1:
            continue
        out = md / f"seed_{s}"
        if n_models(out) == len(FAMILIES) and not a.force:
            print(f"seed {s}: trained already", flush=True)
            continue
        step(f"Training seed {s} (attention + BiLSTM) into {out}")
        run([PY, "-m", "src.main", "-m", *pnq.TRAIN, f"seed={s}", *pnq.data_paths(LIVE_KRN), f"hydra.sweep.dir={out}"])
    clean_sidecars()


# --------------------------------------------------------------- predict ---
def load_all_models(md: Path):
    parts = sorted({p.parents[2] for p in (ROOT / md).rglob("artifacts/best_checkpoint.pt")})
    if not parts:
        raise SystemExit(f"No trained models in {md}")
    dm = pnq.build_datamodule(parts[0].relative_to(ROOT))
    models = []
    for part in parts:
        models += [(f"{part.name}/{n}", f, m) for n, f, m in pnq.load_models(part.relative_to(ROOT), dm)]
    return dm, models


def predict_target(md: Path, as_of: pd.Timestamp):
    import torch

    dm, models = load_all_models(md)
    frame = dm.combined_frame
    frame = frame.loc[pd.to_datetime(frame["quarter_end_date"]) <= as_of]
    sample = live.latest_sample(frame, dm.feature_names, dm.max_sequence_length)
    per = {}
    with torch.no_grad():
        for name, family, model in models:
            out = model(sample["features"], history_attention_mask=sample["history_attention_mask"],
                        ticker_attention_mask=sample["ticker_attention_mask"])
            per[f"{family}|{name}"] = out["weights"][0].numpy()
    w = pd.DataFrame(per, index=sample["tickers"])
    target = w.mean(axis=1)
    target = live.tidy_weights(target / target.sum(), cap=CAP, floor=1e-4).sort_values(ascending=False)
    agree = (w.rank(ascending=False) <= 50).mean(axis=1)  # share of models with the stock in their own top 50
    return target, sample["as_of"], models, agree, dm, sample


def price_panel(tickers: list[str], start: pd.Timestamp) -> pd.DataFrame:
    cols = {}
    for t in tickers:
        f = FREE / "prices" / f"{t}.csv"
        if not f.is_file():
            continue
        p = pd.read_csv(f, usecols=["Date", "Adj. Close"])
        p["Date"] = pd.to_datetime(p["Date"])
        p = p[p["Date"] >= start - pd.Timedelta(days=10)]
        cols[t] = p.set_index("Date")["Adj. Close"]
    return pd.DataFrame(cols).sort_index().ffill()


def load_trades() -> pd.DataFrame:
    f = PAPER / "trades.csv"
    return pd.read_csv(f, parse_dates=["date"]) if f.is_file() else pd.DataFrame(
        columns=["date", "ticker", "weight", "price", "value_after"])


def paper_value(trades: pd.DataFrame, upto: pd.Timestamp | None = None):
    """Daily value of the paper portfolio and SPY (both from 1.0) and the current drifted weights."""
    dates = sorted(pd.to_datetime(trades["date"].unique()))
    px = price_panel(sorted(trades["ticker"].unique()) + ["SPY"], dates[0])
    if upto is not None:
        px = px[px.index <= upto]
    px = px[px.index >= dates[0]]
    navs, weights = [], None
    for k, d in enumerate(dates):
        seg = trades[trades["date"] == d].set_index("ticker")
        block = px[(px.index >= d) & (px.index < dates[k + 1])] if k + 1 < len(dates) else px[px.index >= d]
        rel = block.reindex(columns=seg.index).div(seg["price"], axis=1).fillna(1.0)
        navs.append(float(seg["value_after"].iloc[0]) * (rel * seg["weight"]).sum(axis=1))
        last_rel = rel.iloc[-1] if len(rel) else pd.Series(1.0, index=seg.index)
        drift = seg["weight"] * last_rel
        weights = drift / drift.sum()
    nav = pd.concat(navs).rename("apex").to_frame()
    nav = nav[~nav.index.duplicated(keep="last")]
    nav["spy"] = px["SPY"].reindex(nav.index) / float(px["SPY"].iloc[0])
    return nav, weights


def paper_status(trades: pd.DataFrame) -> dict:
    nav, w = paper_value(trades)
    PAPER.mkdir(parents=True, exist_ok=True)
    nav.round(6).to_csv(PAPER / "nav.csv", index_label="date")
    start, end = nav.index.min(), nav.index.max()
    dd = lambda s: float((s / s.cummax() - 1).min())  # noqa: E731
    q = nav.resample("QE").last()
    prev = pd.DataFrame({"apex": [1.0], "spy": [1.0]}, index=[start - pd.Timedelta(days=1)])
    by_q = pd.concat([prev, q]).pct_change().iloc[1:]
    s = {"started": f"{start:%Y-%m-%d}", "last_price_date": f"{end:%Y-%m-%d}",
         "rebalances": [f"{d:%Y-%m-%d}" for d in sorted(pd.to_datetime(trades["date"].unique()))],
         "apex_return": float(nav["apex"].iloc[-1] - 1), "spy_return": float(nav["spy"].iloc[-1] - 1),
         "apex_max_drawdown": dd(nav["apex"]), "spy_max_drawdown": dd(nav["spy"]),
         "holdings": int((w > 1e-4).sum()),
         "by_quarter": [{"quarter": f"{d.year} Q{d.quarter}", "apex": float(r.apex), "spy": float(r.spy)}
                        for d, r in by_q.iterrows()],
         "holdings_now": [{"ticker": t, "weight": float(v)} for t, v in w.sort_values(ascending=False).items() if v > 1e-4]}
    (PAPER / "status.json").write_text(json.dumps(s, indent=2))
    return s


def paper_trade(target: pd.Series, price_date: pd.Timestamp, force: bool) -> str:
    PAPER.mkdir(parents=True, exist_ok=True)
    trades = load_trades()
    if len(trades):
        last = pd.Timestamp(trades["date"].max())
        if last >= price_date:
            return f"no trade: the last paper trade ({last:%Y-%m-%d}) is not older than the prices ({price_date:%Y-%m-%d})"
        if last.to_period("Q") == price_date.to_period("Q") and not force:
            return f"no trade: already traded this quarter ({last:%Y-%m-%d})"
        nav, drifted = paper_value(trades, upto=price_date)
        new = live.tidy_weights(live.blend(target, drifted, keep=KEEP), cap=CAP, floor=1e-4)
        both = pd.concat([new.rename("n"), drifted.rename("o")], axis=1).fillna(0.0)
        turnover = 0.5 * float((both["n"] - both["o"]).abs().sum())
        value_after = float(nav["apex"].iloc[-1]) * (1 - COST * turnover)
        note = f"rebalanced halfway to the new target on {price_date:%Y-%m-%d}, turnover {turnover:.0%}"
    else:
        new, value_after = target, 1.0 - COST
        note = f"first paper trade on {price_date:%Y-%m-%d}: bought the full target"
    px = price_panel(list(new.index), price_date)
    px = px[px.index <= price_date].iloc[-1]
    new = new[px.reindex(new.index).notna()]
    new = new / new.sum()
    rows = pd.DataFrame({"date": price_date, "ticker": new.index, "weight": new.values.round(6),
                         "price": px.reindex(new.index).values.round(4), "value_after": round(value_after, 6)})
    pd.concat([trades, rows], ignore_index=True).to_csv(PAPER / "trades.csv", index=False, date_format="%Y-%m-%d")
    return note


def explain(models, dm, sample, top: list[str], steps: int = 16) -> dict:
    """Why each top pick: Integrated-Gradients push of each input group on its score, vs the average stock."""
    try:
        from explain_prediction import GROUP_NAMES, group_of, integrated_gradients  # type: ignore
    except Exception as exc:  # explanations are a nice-to-have
        print("explain skipped:", exc)
        return {}
    step(f"Explaining the top {len(top)} picks ({len(models)} models)")
    x = sample["features"][0]
    names = list(dm.feature_names)
    total = np.zeros((x.shape[0], len(names)))
    for _, family, model in models:
        attr, _, _ = integrated_gradients(family, model, x, steps, 48)
        total += attr.sum(axis=1)
    total /= len(models)
    rel = total - total.mean(axis=0, keepdims=True)
    groups = np.array([group_of(n) for n in names])
    out = {}
    for t in top:
        i = sample["tickers"].index(t)
        feats = pd.Series(rel[i], index=names).sort_values()
        out[t] = {"groups": {GROUP_NAMES[g]: round(float(rel[i, groups == g].sum()), 3) for g in GROUP_NAMES if (groups == g).any()},
                  "up": [[n, round(float(v), 3)] for n, v in feats[::-1].head(3).items()],
                  "down": [[n, round(float(v), 3)] for n, v in feats.head(2).items()]}
    return out


def cmd_predict(a) -> None:
    status = json.loads(STATUS.read_text())
    md = Path(status["model_dir"])
    last = pd.Timestamp(status["last_price_date"])
    as_of = pd.Timestamp(a.as_of) if a.as_of else (last if last.is_month_end else last - pd.offsets.MonthEnd(1)).normalize()
    step(f"Predicting with {n_models(md)} models on inputs as of {as_of:%Y-%m-%d}")
    target, got, models, agree, dm, sample = predict_target(md, as_of)
    stamp = pd.Timestamp.today().strftime("%Y-%m-%d")
    PRED.mkdir(exist_ok=True)
    out = target.rename("weight").rename_axis("ticker").reset_index()
    out["models_agreeing_top50"] = out["ticker"].map(agree).round(2)
    out.round(6).to_csv(PRED / f"target_{stamp}.csv", index=False)
    out.round(6).to_csv(PRED / "target_latest.csv", index=False)
    note = "no trade (--no-trade)" if a.no_trade else paper_trade(target, last, a.force_trade)
    reasons = {} if a.no_explain else explain(models, dm, sample, list(target.index[:20]))
    meta = {"made_on": stamp, "features_as_of": f"{got:%Y-%m-%d}", "price_date": f"{last:%Y-%m-%d}",
            "trained_on_outcomes_to": status["last_labelled"], "models": len(models),
            "universe": len(sample["tickers"]), "holdings_over_0_5pct": int((target >= 0.005).sum()),
            "effective_holdings": round(1 / float((target ** 2).sum()), 1), "paper": note}
    write_site_data(meta, out, reasons)
    print(json.dumps(meta, indent=2))
    print(out.head(20).to_string(index=False))


def write_site_data(meta: dict | None = None, target: pd.DataFrame | None = None, reasons: dict | None = None) -> None:
    SITE_DATA.mkdir(parents=True, exist_ok=True)
    if meta is not None:
        (SITE_DATA / "prediction.json").write_text(json.dumps(
            {**meta, "weights": target.head(150).to_dict(orient="records"), "reasons": reasons or {}}, indent=1))
    trades = load_trades()
    if len(trades):
        s = paper_status(trades)
        nav = pd.read_csv(PAPER / "nav.csv")
        s["nav"] = {"date": nav["date"].tolist(), "apex": nav["apex"].round(4).tolist(), "spy": nav["spy"].round(4).tolist()}
        (SITE_DATA / "paper.json").write_text(json.dumps(s))


def cmd_track(a) -> None:
    clean_sidecars()
    trades = load_trades()
    if not len(trades):
        raise SystemExit("No paper trades yet: run `predict` first.")
    if not a.skip_update:
        from src.live import update
        print("Prices:", update.update_prices(sorted(trades["ticker"].unique()) + ["SPY"], FREE, max_age_hours=0), flush=True)
    write_site_data()
    print(json.dumps({k: v for k, v in paper_status(trades).items() if k != "holdings_now"}, indent=2))


def cmd_all(a) -> None:
    status = cmd_prepare(a)
    if status["need_training"]:
        cmd_train(argparse.Namespace(part="1/1", force=a.retrain))
    cmd_predict(a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["prepare", "all"]:
        p = sub.add_parser(name)
        p.add_argument("--skip-update", action="store_true")
        p.add_argument("--skip-news", action="store_true")
        p.add_argument("--retrain", action="store_true")
        if name == "all":
            for f in ["--no-trade", "--force-trade", "--no-explain"]:
                p.add_argument(f, action="store_true")
            p.add_argument("--as-of", default=None)
    t = sub.add_parser("train")
    t.add_argument("--part", default="1/1")
    t.add_argument("--force", action="store_true")
    p = sub.add_parser("predict")
    for f in ["--no-trade", "--force-trade", "--no-explain"]:
        p.add_argument(f, action="store_true")
    p.add_argument("--as-of", default=None)
    k = sub.add_parser("track")
    k.add_argument("--skip-update", action="store_true")
    a = ap.parse_args()
    {"prepare": cmd_prepare, "train": cmd_train, "predict": cmd_predict, "track": cmd_track, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    main()
