"""Turn trained v5 models + the latest preprocessed month into next-quarter portfolio weights."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def split_dates(last_price_date: str | pd.Timestamp, horizon_months: int = 3, val_quarters: int = 8) -> dict[str, str]:
    """Production split, same shape as the walk-forward folds.

    last_labelled = latest quarter end whose 3-month target is already in the price data.
    The newest finished quarter is kept as a 1-quarter test split (the trainer needs one),
    the 8 quarters before it are validation (checkpoint choice), everything earlier is training.
    """
    last = pd.Timestamp(last_price_date)
    q = (last - pd.offsets.MonthEnd(horizon_months)).to_period("Q").end_time.normalize()
    while q + pd.offsets.MonthEnd(horizon_months) > last:
        q = (q - pd.offsets.QuarterEnd(1)).normalize()
    val_end = (q - pd.offsets.QuarterEnd(1)).normalize()
    train_end = (val_end - pd.offsets.QuarterEnd(val_quarters)).normalize()
    return {"train_end": train_end.strftime("%Y-%m-%d"), "val_end": val_end.strftime("%Y-%m-%d"),
            "last_labelled": q.strftime("%Y-%m-%d")}


def latest_sample(combined: pd.DataFrame, feature_names: list[str], sequence_length: int,
                  min_tickers: int = 100) -> dict[str, Any]:
    """Model input for the newest month that has enough stocks with a full history window."""
    import torch

    frame = combined.sort_values(["ticker", "quarter_end_date"])
    ready = frame.loc[frame["window_ready"].fillna(False).astype(bool)]
    counts = ready.groupby("quarter_end_date")["ticker"].nunique()
    eligible = counts[counts >= min_tickers]
    if eligible.empty:
        raise ValueError("No month with enough stocks to predict on.")
    as_of = eligible.index.max()
    tickers, blocks = [], []
    for ticker, rows in frame.groupby("ticker", sort=True):
        rows = rows.loc[rows["quarter_end_date"] <= as_of]
        if rows.empty or rows["quarter_end_date"].iloc[-1] != as_of:
            continue
        if not bool(rows["window_ready"].fillna(False).iloc[-1]) or len(rows) < sequence_length:
            continue
        blocks.append(rows[feature_names].to_numpy(dtype="float32")[-sequence_length:])
        tickers.append(str(ticker))
    features = torch.tensor(np.stack(blocks))[None]  # [1, N, S, F]
    n = len(tickers)
    return {
        "as_of": pd.Timestamp(as_of),
        "tickers": tickers,
        "features": features,
        "history_attention_mask": torch.ones(1, n, sequence_length, dtype=torch.bool),
        "ticker_attention_mask": torch.ones(1, n, dtype=torch.bool),
    }


def drift_weights(previous: pd.Series, price_then: pd.Series, price_now: pd.Series) -> pd.Series:
    """Weights of an old portfolio after prices moved (no trading)."""
    growth = (price_now.reindex(previous.index) / price_then.reindex(previous.index)).fillna(1.0)
    value = previous * growth
    return value / value.sum() if value.sum() > 0 else previous


def blend(target: pd.Series, previous: pd.Series | None, keep: float = 0.5) -> pd.Series:
    """Partial rebalance: move only (1 - keep) of the way from current holdings to the target.

    Names that left the universe are sold in full (their share goes to the target).
    """
    if previous is None or previous.empty or keep <= 0:
        return target / target.sum()
    prev = previous.reindex(target.index).fillna(0.0)
    mixed = (1 - keep) * target + keep * prev
    return mixed / mixed.sum()


def load_previous(pred_dir: Path, before: str) -> tuple[pd.Series, str] | None:
    files = sorted(p for p in Path(pred_dir).glob("weights_*.csv") if p.stem.split("_", 1)[1] < before)
    if not files:
        return None
    last = pd.read_csv(files[-1])
    return last.set_index("ticker")["weight"], str(last["price_date"].iloc[0])


def tidy_weights(weights: pd.Series, cap: float = 0.05, floor: float = 1e-4, max_iters: int = 100) -> pd.Series:
    """Drop dust below `floor`, renormalise, then re-apply the per-stock cap.

    Excess above the cap is handed to the uncapped names in proportion to their weight,
    so the result sums to 1 and no name ends above `cap` (unless the cap is infeasible).
    """
    w = weights.where(weights >= floor, 0.0).astype(float)
    w = w / w.sum()
    n = int((w > 0).sum())
    if cap is None or n == 0 or cap * n < 1.0:
        return w[w > 0]
    for _ in range(max_iters):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = (w > 0) & (w < cap - 1e-12)
        w[free] += excess * w[free] / w[free].sum()
    return w[w > 0]
