"""Kronos zero-shot forecast inputs for APEX (one row per ticker and month end).

Kronos (Shi et al. 2025, arXiv 2508.02739, MIT licence, code github.com/shiyu-coder/Kronos)
is a foundation model pretrained on candlestick (K-line) data from 45+ exchanges. Our price
file only has daily adjusted closes, so we build WEEKLY candles from them: close = last close
of the week, high/low = highest/lowest daily close, open = previous week's close, volume 0.
For each month end, the model reads the last ``--lookback`` completed weeks and samples the
next 13 weeks (~one quarter); the samples are averaged.

Columns (named ``tfm_krn_*`` so preprocessing's ``timesfm_path`` option picks them up
unchanged; ``scripts/combine_fm_features.py`` merges them with the TimesFM file):
- ``tfm_krn_ret_1m``    forecast return over the next 4 weeks
- ``tfm_krn_ret_3m``    forecast return over the next 13 weeks
- ``tfm_krn_range_3m``  forecast average weekly (high - low) / last close: a volatility proxy

Point-in-time: a row dated ``d`` only uses weeks that ended on or before ``d``.
Look-ahead caveat: Kronos' pretraining data likely runs to about 2024, so the test years
before that may be flattered; ``diagnose`` reports results before and after 2025.

Setup (once): git clone --depth 1 https://github.com/shiyu-coder/Kronos tools/Kronos
  python scripts/build_kronos_features.py bench [--model mini|small] [--device cpu|mps]
  python scripts/build_kronos_features.py build [--model mini] [--device mps]
  python scripts/build_kronos_features.py diagnose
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
sys.path.insert(0, str(ROOT / "scripts"))
from build_timesfm_features import as_of_dates, wide_prices, _partial  # noqa: E402

OUT_PATH = ROOT / "data/cleaned_free/kronos.csv"
PARTS_DIR = ROOT / "data/cleaned_free/kronos_parts"
H1, H3 = 4, 13
MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
}


def weekly_candles(w: pd.DataFrame) -> dict[str, pd.DataFrame]:
    g = w.resample("W-FRI")
    close = g.last()
    high = g.max()
    low = g.min()
    opn = close.shift(1).fillna(g.first())
    return {"open": opn, "high": high, "low": low, "close": close}


def stamps(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.stack([idx.minute, idx.hour, idx.weekday, idx.day, idx.month], axis=1).astype(np.float32)


def load(model_key: str, device: str):
    import torch

    sys.path.insert(0, str(ROOT / "tools/Kronos"))
    from model import Kronos, KronosTokenizer  # type: ignore

    name, tok_name, ctx = MODELS[model_key]
    tok = KronosTokenizer.from_pretrained(tok_name)
    mdl = Kronos.from_pretrained(name)
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    tok, mdl = tok.to(device).eval(), mdl.to(device).eval()
    print(f"Kronos-{model_key} on {device}", flush=True)
    return tok, mdl, ctx, device


def collect(c: dict[str, pd.DataFrame], d: pd.Timestamp, lookback: int):
    """Arrays (n, lookback, 6) of normalised candles for tickers with a full, fresh history."""
    weeks = c["close"].index
    j = weeks.searchsorted(d, side="right") - 1  # last week ending on or before d
    if j + 1 < lookback:
        return [], None, None, None, None
    sl = slice(j - lookback + 1, j + 1)
    cl = c["close"].iloc[sl]
    ok = cl.notna().all() & (cl > 0).all() & ((d - weeks[j]).days <= 7)
    tick = list(cl.columns[ok])
    if not tick:
        return [], None, None, None, None
    x = np.stack([c[k].iloc[sl][tick].to_numpy().T for k in ("open", "high", "low", "close")], axis=-1)
    x = np.concatenate([x, np.zeros(x.shape[:2] + (2,))], axis=-1).astype(np.float32)  # volume, amount = 0
    mean, std = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True)
    xn = np.clip((x - mean) / (std + 1e-5), -5, 5)
    fut = pd.date_range(weeks[j] + pd.Timedelta(days=7), periods=H3, freq="W-FRI")
    return tick, xn, mean, std, (stamps(weeks[sl]), stamps(fut))


def forecast(tok, mdl, ctx, device, xn, st, samples: int, batch: int) -> np.ndarray:
    import torch

    sys.path.insert(0, str(ROOT / "tools/Kronos"))
    from model.kronos import auto_regressive_inference  # type: ignore

    xs, ys = st
    out = []
    for s in range(0, len(xn), batch):
        xb = torch.from_numpy(xn[s: s + batch]).to(device)
        n = xb.shape[0]
        xst = torch.from_numpy(np.repeat(xs[None], n, 0)).to(device)
        yst = torch.from_numpy(np.repeat(ys[None], n, 0)).to(device)
        p = auto_regressive_inference(tok, mdl, xb, xst, yst, ctx, H3, 5, 1.0, 0, 0.9, samples, False)
        out.append(p[:, -H3:, :])
    return np.concatenate(out)


def features(pred: np.ndarray, mean: np.ndarray, std: np.ndarray, last: np.ndarray) -> dict[str, np.ndarray]:
    p = pred * (std + 1e-5) + mean  # (n, H3, 6) open high low close volume amount
    hi, lo, cl = p[:, :, 1], p[:, :, 2], p[:, :, 3]
    return {
        "tfm_krn_ret_1m": cl[:, H1 - 1] / last - 1.0,
        "tfm_krn_ret_3m": cl[:, H3 - 1] / last - 1.0,
        "tfm_krn_range_3m": np.clip(hi - lo, 0, None).mean(axis=1) / last,
    }


def cmd_build(a) -> None:
    """Incremental: only month ends not yet in kronos_parts/ are forecast (plus the newest price date,
    which is recomputed each run). Rows dated on a non-month-end that is no longer the newest date
    (a past partial month) are dropped and replaced by the real month end."""
    w = wide_prices()
    c = weekly_candles(w)
    dates = as_of_dates(w.index, a.start)
    newest = dates[-1]
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    have: dict[int, pd.DataFrame] = {}
    for p in sorted(PARTS_DIR.glob("*.csv")):
        if p.name.startswith("._"):
            continue
        f = pd.read_csv(p)
        d = pd.to_datetime(f["date"])
        have[int(p.stem)] = f[d.dt.is_month_end & (d < newest)]
    done = {pd.Timestamp(x) for f in have.values() for x in f["date"].unique()}
    todo = [d for d in dates if a.redo or d not in done or d == newest]
    print(f"weekly candles {c['close'].shape}, {len(dates)} as-of dates, {len(todo)} to forecast", flush=True)
    tok = None
    t0 = time.time()
    for d in todo:
        tick, xn, mean, std, st = collect(c, d, a.lookback)
        if not tick:
            continue
        if tok is None:
            tok, mdl, ctx, dev = load(a.model, a.device)
        pred = forecast(tok, mdl, ctx, dev, xn, st, a.samples, a.batch)
        last = c["close"].iloc[c["close"].index.searchsorted(d, side="right") - 1][tick].to_numpy()
        row = pd.DataFrame({"ticker": tick, "date": d.strftime("%Y-%m-%d"), **features(pred, mean, std, last)})
        have[d.year] = pd.concat([have.get(d.year, pd.DataFrame()), row], ignore_index=True)
        print(f"  {d:%Y-%m-%d}: {len(tick)} series ({time.time() - t0:.0f}s)", flush=True)
    for year, f in have.items():
        f.sort_values(["date", "ticker"]).to_csv(PARTS_DIR / f"{year}.csv", index=False, float_format="%.6g")
    allf = pd.concat(have.values(), ignore_index=True)
    allf = allf.sort_values(["date", "ticker"]).drop_duplicates(["ticker", "date"], keep="last")
    allf.to_csv(a.out, index=False, float_format="%.6g")
    print(f"written {a.out}: {len(allf)} rows, {allf.ticker.nunique()} tickers", flush=True)


def cmd_diagnose(a) -> None:
    w = wide_prices()
    f = pd.read_csv(a.out, parse_dates=["date"])
    f = f[f.date.dt.is_quarter_end]
    rows = []
    for d, g in f.groupby("date"):
        i = w.index.searchsorted(d, side="right") - 1
        if i + 63 >= len(w) or i < 252:
            continue
        now, fut = w.iloc[i], w.iloc[i + 63]
        daily = np.log(w.iloc[i + 1: i + 64]).diff().iloc[1:]
        past = np.log(w.iloc[i - 63: i + 1]).diff().iloc[1:]
        g = g.set_index("ticker").join([(fut / now - 1).rename("real_ret"), daily.std().rename("real_vol"),
                                        (w.iloc[i - 21] / w.iloc[i - 252] - 1).rename("mom_12_1"),
                                        past.std().rename("past_vol")], how="inner").dropna(subset=["real_ret"])
        if len(g) < 30:
            continue
        rows.append({"date": d,
                     "ic_krn_ret_3m": g.tfm_krn_ret_3m.corr(g.real_ret, method="spearman"),
                     "ic_krn_ret_1m": g.tfm_krn_ret_1m.corr(g.real_ret, method="spearman"),
                     "ic_mom_12_1": g.mom_12_1.corr(g.real_ret, method="spearman"),
                     "volic_krn_range": g.tfm_krn_range_3m.corr(g.real_vol, method="spearman"),
                     "volic_past": g.past_vol.corr(g.real_vol, method="spearman"),
                     "volic_krn_given_past": _partial(g.tfm_krn_range_3m, g.real_vol, g.past_vol),
                     "corr_krn_ret_vs_mom": g.tfm_krn_ret_3m.corr(g.mom_12_1, method="spearman")})
    t = pd.DataFrame(rows)
    t["period"] = np.where(t.date < "2016-01-01", "2009-15 (train only)",
                           np.where(t.date < "2025-01-01", "2016-24 (maybe seen in pretraining)", "2025+ (after cutoff)"))
    cols = [c for c in t.columns if c.startswith(("ic_", "volic", "corr_"))]
    summ = t.groupby("period")[cols].mean().T
    summ["ALL"] = t[cols].mean()
    summ["t(ALL)"] = t[cols].mean() / (t[cols].std(ddof=1) / np.sqrt(len(t)))
    t["year"] = t.date.dt.year
    text = "\n".join(["Kronos zero-shot: rank correlation with the next quarter (quarter ends only)", "",
                      summ.round(3).to_string(), "", "By year:",
                      t.groupby("year")[["ic_krn_ret_3m", "ic_mom_12_1", "volic_krn_range", "volic_past"]].mean().round(3).to_string()])
    print(text)
    out = ROOT / "outputs/timesfm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnose_kronos.txt").write_text(text + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "diagnose", "bench"])
    p.add_argument("--out", type=Path, default=OUT_PATH)
    p.add_argument("--start", default="2009-01-01")
    p.add_argument("--model", default="mini", choices=list(MODELS))
    p.add_argument("--lookback", type=int, default=128, help="weeks of history")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="mps", choices=["cpu", "mps"])
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    if a.cmd == "bench":
        w = wide_prices()
        c = weekly_candles(w)
        d = pd.Timestamp("2020-06-30")
        tick, xn, mean, std, st = collect(c, d, a.lookback)
        xn, mean, std = xn[:256], mean[:256], std[:256]
        tok, mdl, ctx, dev = load(a.model, a.device)
        t0 = time.time()
        pred = forecast(tok, mdl, ctx, dev, xn, st, a.samples, a.batch)
        dt = time.time() - t0
        last = c["close"].loc[:d].iloc[-1][tick[:256]].to_numpy()
        f = features(pred, mean, std, last)
        print(f"bench Kronos-{a.model} {dev}: {len(xn)} series in {dt:.1f}s = {len(xn) / dt:.1f}/s; "
              f"~{100000 / (len(xn) / dt) / 3600:.1f} h for 100k series; sample {[(k, np.round(v[:3], 4)) for k, v in f.items()]}")
        return
    cmd_build(a) if a.cmd == "build" else cmd_diagnose(a)


if __name__ == "__main__":
    main()
