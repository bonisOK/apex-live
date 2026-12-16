"""TimesFM zero-shot forecast inputs for APEX (one row per ticker and month end).

Google's TimesFM 2.5 (200M, open weights, Apache-2.0) reads each stock's last
``--context`` daily adjusted closes up to the month end and forecasts the next 63
trading days (about one quarter). No training or fine-tuning: zero-shot only.

Columns written (all point-in-time: a row dated ``d`` only sees prices up to ``d``):
- ``tfm_ret_1m``     forecast median return over the next 21 trading days
- ``tfm_ret_3m``     forecast median return over the next 63 trading days
- ``tfm_vol_3m``     forecast spread of the 3-month return, (q90 - q10) / 2.563 ~ one std
- ``tfm_sharpe_3m``  tfm_ret_3m / tfm_vol_3m
- ``tfm_skew_3m``    quantile skew of the 3-month forecast, in [-1, 1]

Look-ahead caveat: the model's pretraining corpus is not fully published and may contain
financial series up to 2025, so in-sample years could be flattered. ``diagnose`` reports the
forecast's rank correlation with realised returns year by year so this can be checked.

  python scripts/build_timesfm_features.py build [--out data/cleaned_free/timesfm.csv]
  python scripts/build_timesfm_features.py diagnose
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.feature_engineering import load_price_panel  # noqa: E402

PRICE_PATH = ROOT / "data/raw/free/us-shareprices-daily.csv"
UNIVERSE_PATH = ROOT / "data/cleaned_free/fundamental.csv"
OUT_PATH = ROOT / "data/cleaned_free/timesfm.csv"
PARTS_DIR = ROOT / "data/cleaned_free/timesfm_parts"
COLUMNS = ["tfm_ret_1m", "tfm_ret_3m", "tfm_vol_3m", "tfm_sharpe_3m", "tfm_skew_3m"]
H1, H3 = 21, 63
Z90 = 2.5631  # q90 - q10 of a standard normal


def wide_prices() -> pd.DataFrame:
    p = load_price_panel(PRICE_PATH)
    universe = set(pd.read_csv(UNIVERSE_PATH, usecols=["ticker"]).ticker.astype(str))
    p = p[p.ticker.astype(str).isin(universe)]
    w = p.pivot_table(index="date", columns="ticker", values="price", aggfunc="last").sort_index()
    w.index = pd.to_datetime(w.index)
    return w.astype("float64")


def as_of_dates(index: pd.DatetimeIndex, start: str) -> list[pd.Timestamp]:
    last = index.max()
    ends = [d for d in pd.date_range(start, last, freq="ME") if d < last]
    return ends + [last]  # the last (maybe unfinished) month is dated at the last price date


def load_model(context: int, batch: int, device: str):
    import torch
    import timesfm

    torch.set_float32_matmul_precision("high")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch", torch_compile=False)
    if device == "mps" and torch.backends.mps.is_available():
        model.model.device = torch.device("mps")
        model.model.to(model.model.device)
    print("TimesFM device:", model.model.device, flush=True)
    model.compile(timesfm.ForecastConfig(
        max_context=context, max_horizon=128, normalize_inputs=True,
        use_continuous_quantile_head=True, force_flip_invariance=True,
        infer_is_positive=True, fix_quantile_crossing=True, per_core_batch_size=batch))
    return model


def series_for(w: pd.DataFrame, d: pd.Timestamp, context: int, min_len: int, stale_days: int):
    i = w.index.searchsorted(d, side="right") - 1
    if i < 0:
        return [], []
    block = w.iloc[max(0, i - context + 1): i + 1]
    out_t, out_x = [], []
    for t in block.columns:
        x = block[t].to_numpy()
        valid = np.flatnonzero(np.isfinite(x) & (x > 0))
        if len(valid) < min_len:
            continue
        if (d - block.index[valid[-1]]).days > stale_days:
            continue
        x = x[valid[0]: valid[-1] + 1]
        out_t.append(t)
        out_x.append(x.astype(np.float32))
    return out_t, out_x


def features(points: np.ndarray, quants: np.ndarray, last: np.ndarray) -> dict[str, np.ndarray]:
    q10, q50, q90 = quants[:, H3 - 1, 1], quants[:, H3 - 1, 5], quants[:, H3 - 1, 9]
    ret3 = points[:, H3 - 1] / last - 1.0
    vol3 = np.maximum((q90 - q10) / last / Z90, 1e-4)
    spread = np.maximum(q90 - q10, 1e-12)
    return {
        "tfm_ret_1m": points[:, H1 - 1] / last - 1.0,
        "tfm_ret_3m": ret3,
        "tfm_vol_3m": vol3,
        "tfm_sharpe_3m": ret3 / vol3,
        "tfm_skew_3m": ((q90 - q50) - (q50 - q10)) / spread,
    }


def cmd_build(a) -> None:
    w = wide_prices()
    dates = as_of_dates(w.index, a.start)
    print(f"prices {w.shape}, {len(dates)} as-of dates {dates[0].date()} -> {dates[-1].date()}", flush=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    model = None
    by_year: dict[int, list[pd.Timestamp]] = {}
    for d in dates:
        by_year.setdefault(d.year, []).append(d)
    for year, ds in by_year.items():
        part = PARTS_DIR / f"{year}.csv"
        if part.exists() and year < dates[-1].year and not a.redo:
            print(f"{year}: done already", flush=True)
            continue
        tick, dd, xs = [], [], []
        for d in ds:
            t, x = series_for(w, d, a.context, a.min_len, a.stale_days)
            tick += t
            dd += [d] * len(t)
            xs += x
        if not xs:
            continue
        if model is None:
            model = load_model(a.context, a.batch, a.device)
        t0 = time.time()
        pts, qs = [], []
        for s in range(0, len(xs), a.chunk):
            p, q = model.forecast(horizon=H3, inputs=[x.copy() for x in xs[s: s + a.chunk]])
            pts.append(p)
            qs.append(q)
        pts, qs = np.concatenate(pts), np.concatenate(qs)
        last = np.array([x[-1] for x in xs], dtype=np.float64)
        f = pd.DataFrame({"ticker": tick, "date": dd, **features(pts.astype(np.float64), qs.astype(np.float64), last)})
        f.to_csv(part, index=False, float_format="%.6g")
        print(f"{year}: {len(f)} series in {time.time() - t0:.0f}s", flush=True)
    allf = pd.concat([pd.read_csv(p) for p in sorted(PARTS_DIR.glob("*.csv")) if not p.name.startswith("._")], ignore_index=True)
    allf = allf.sort_values(["date", "ticker"]).drop_duplicates(["ticker", "date"], keep="last")
    allf.to_csv(a.out, index=False, float_format="%.6g")
    print(f"written {a.out}: {len(allf)} rows, {allf.ticker.nunique()} tickers", flush=True)


def cmd_diagnose(a) -> None:
    """Rank correlation (IC) of each TimesFM column with what actually happened next quarter,
    at quarter ends only (non-overlapping), against simple price baselines."""
    w = wide_prices()
    f = pd.read_csv(a.out, parse_dates=["date"])
    f = f[f.date.dt.is_quarter_end]
    rows = []
    for d, g in f.groupby("date"):
        i = w.index.searchsorted(d, side="right") - 1
        if i + H3 >= len(w) or i < 252:
            continue
        now, fut = w.iloc[i], w.iloc[i + H3]
        daily = np.log(w.iloc[i + 1: i + H3 + 1]).diff().iloc[1:]
        past = np.log(w.iloc[i - 63: i + 1]).diff().iloc[1:]
        r = (fut / now - 1).rename("real_ret")
        v = daily.std().rename("real_vol")
        base = pd.DataFrame({
            "mom_12_1": w.iloc[i - 21] / w.iloc[i - 252] - 1,
            "rev_1m": -(now / w.iloc[i - 21] - 1),
            "past_vol_3m": past.std(),
        })
        g = g.set_index("ticker").join([r, v, base], how="inner").dropna(subset=["real_ret"])
        if len(g) < 30:
            continue
        rows.append({
            "date": d, "n": len(g),
            "ic_tfm_ret_3m": g.tfm_ret_3m.corr(g.real_ret, method="spearman"),
            "ic_tfm_sharpe_3m": g.tfm_sharpe_3m.corr(g.real_ret, method="spearman"),
            "ic_tfm_ret_1m": g.tfm_ret_1m.corr(g.real_ret, method="spearman"),
            "ic_mom_12_1": g.mom_12_1.corr(g.real_ret, method="spearman"),
            "ic_rev_1m": g.rev_1m.corr(g.real_ret, method="spearman"),
            "volic_tfm": g.tfm_vol_3m.corr(g.real_vol, method="spearman"),
            "volic_past": g.past_vol_3m.corr(g.real_vol, method="spearman"),
            "volic_tfm_given_past": _partial(g.tfm_vol_3m, g.real_vol, g.past_vol_3m),
            "corr_tfm_ret_vs_mom": g.tfm_ret_3m.corr(g.mom_12_1, method="spearman"),
            "corr_tfm_ret_vs_rev": g.tfm_ret_3m.corr(g.rev_1m, method="spearman"),
        })
    t = pd.DataFrame(rows)
    t["period"] = np.where(t.date < "2016-01-01", "2009-15 (train only)",
                           np.where(t.date < "2025-10-01", "2016-25Q3", "after release (2025Q4+)"))
    cols = [c for c in t.columns if c.startswith(("ic_", "volic", "corr_"))]
    lines = ["TimesFM 2.5 zero-shot: rank correlation with the next quarter (quarter ends only)", ""]
    summ = t.groupby("period")[cols].mean().T
    summ["ALL"] = t[cols].mean()
    tstat = t[cols].mean() / (t[cols].std(ddof=1) / np.sqrt(len(t)))
    summ["t(ALL)"] = tstat
    lines.append(summ.round(3).to_string())
    lines += ["", "By year (mean IC of tfm_ret_3m / volic_tfm / volic_past):"]
    t["year"] = t.date.dt.year
    lines.append(t.groupby("year")[["ic_tfm_ret_3m", "ic_mom_12_1", "volic_tfm", "volic_past"]].mean().round(3).to_string())
    text = "\n".join(lines)
    print(text)
    out = ROOT / "outputs/timesfm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnose.txt").write_text(text + "\n")
    t.to_csv(out / "diagnose_by_quarter.csv", index=False)


def _partial(x: pd.Series, y: pd.Series, z: pd.Series) -> float:
    rx, ry, rz = x.rank(), y.rank(), z.rank()
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    return float(np.corrcoef(ex, ey)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "diagnose", "bench"])
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--start", default="2009-01-01")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--min-len", type=int, default=126)
    p.add_argument("--stale-days", type=int, default=10)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    if a.cmd == "bench":
        w = wide_prices()
        d = as_of_dates(w.index, "2020-01-01")[0]
        _, xs = series_for(w, d, a.context, a.min_len, a.stale_days)
        xs = (xs * 3)[:a.chunk]
        m = load_model(a.context, a.batch, a.device)
        t0 = time.time()
        p_, q_ = m.forecast(horizon=H3, inputs=[x.copy() for x in xs])
        dt = time.time() - t0
        print(f"bench {a.device} batch {a.batch}: {len(xs)} series in {dt:.1f}s = {len(xs) / dt:.1f}/s; "
              f"shapes {p_.shape} {q_.shape}; sample ret3m {features(p_[:3].astype(float), q_[:3].astype(float), np.array([x[-1] for x in xs[:3]]))}")
        return
    cmd_build(a) if a.cmd == "build" else cmd_diagnose(a)


if __name__ == "__main__":
    main()
