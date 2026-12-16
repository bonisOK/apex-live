"""Total-portfolio return accounting for the portfolio evaluators.

Everything here is plain numpy/pandas (no torch), so saved evaluation CSVs can be
re-scored on a machine without PyTorch.

Conventions
-----------
* A *rebalance* happens on each sample date (``quarter_end_date``). The model's
  weights are bought at that date's close and **held until the next rebalance
  date** of the same strategy. With daily data this means a Thursday allocation
  is held through Friday and the weekend until Monday's close, so no market days
  are skipped. With quarterly data it is quarter-end to quarter-end.
* The return of one holding period is ``sum_i w_i * (P_i,end / P_i,start - 1)``
  (weights are fractions of money, not share counts).
* The equal-weight benchmark puts ``1/N`` of the money in each available ticker
  and is rebalanced on the same dates.
* The market benchmark (SPY by default) is bought and held over the same periods.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365.25
SAMPLE_KEY_COLUMNS = ["evaluation_scope", "source_split", "sample_key"]


# --------------------------------------------------------------------------- #
# Holding-period returns
# --------------------------------------------------------------------------- #
def apply_hold_until_next_rebalance(
    weights_df: pd.DataFrame,
    strategy_columns: Iterable[str] = ("run_id",),
) -> pd.DataFrame:
    """Re-price every allocation at the next rebalance date of its strategy.

    Expects one row per (strategy, sample date, ticker) with ``current_price`` and
    ``future_price`` (the model's training target price). Adds/overwrites:

    * ``target_future_price`` / ``target_future_date``: the original target.
    * ``future_price`` / ``holding_end_date``: price and date at the next rebalance,
      falling back to the target when the ticker is missing on the next date or
      when this is the last date of the strategy.
    * ``holding_price_source``: ``next_rebalance`` or ``target``.
    * ``ticker_return``: ``future_price / current_price - 1``.
    """
    if weights_df.empty:
        return weights_df.copy()

    df = weights_df.copy()
    strategy_columns = [column for column in strategy_columns if column in df.columns]
    df["quarter_end_date"] = pd.to_datetime(df["quarter_end_date"])
    df["future_quarter_end_date"] = pd.to_datetime(df["future_quarter_end_date"])
    if "target_future_price" not in df.columns:
        df["target_future_price"] = df["future_price"].astype(float)
        df["target_future_date"] = df["future_quarter_end_date"]

    date_keys = strategy_columns + ["quarter_end_date"]
    dates_df = (
        df[date_keys].drop_duplicates().sort_values(date_keys).reset_index(drop=True)
    )
    if strategy_columns:
        dates_df["next_rebalance_date"] = dates_df.groupby(strategy_columns, sort=False)[
            "quarter_end_date"
        ].shift(-1)
    else:
        dates_df["next_rebalance_date"] = dates_df["quarter_end_date"].shift(-1)
    df = df.drop(columns=["next_rebalance_date"], errors="ignore").merge(
        dates_df, on=date_keys, how="left"
    )

    next_prices = df[strategy_columns + ["quarter_end_date", "ticker", "current_price"]].rename(
        columns={"quarter_end_date": "next_rebalance_date", "current_price": "_next_price"}
    )
    next_prices = next_prices.drop_duplicates(
        subset=strategy_columns + ["next_rebalance_date", "ticker"]
    )
    df = df.merge(
        next_prices,
        on=strategy_columns + ["next_rebalance_date", "ticker"],
        how="left",
    )

    has_next = df["_next_price"].notna() & (df["_next_price"] > 0)
    df["future_price"] = np.where(has_next, df["_next_price"], df["target_future_price"]).astype(float)
    df["holding_end_date"] = pd.to_datetime(
        np.where(has_next, df["next_rebalance_date"], df["target_future_date"])
    )
    df["holding_price_source"] = np.where(has_next, "next_rebalance", "target")
    df["ticker_return"] = df["future_price"] / df["current_price"].clip(lower=1e-8) - 1.0
    return df.drop(columns=["_next_price", "next_rebalance_date"])


def summarize_holding_periods(
    weights_df: pd.DataFrame,
    group_columns: Iterable[str],
) -> pd.DataFrame:
    """One row per rebalance: portfolio and equal-weight growth for the holding period.

    ``group_columns`` identify one rebalance (for example run_id + sample keys).
    Weights are renormalised to sum to 1 within each rebalance.
    """
    group_columns = list(group_columns)
    if weights_df.empty:
        return pd.DataFrame(
            columns=group_columns
            + [
                "holding_end_date",
                "portfolio_growth",
                "benchmark_growth",
                "growth_alpha",
                "max_weight",
                "effective_holdings",
                "ticker_count",
            ]
        )
    df = weights_df[group_columns + ["ticker", "weight", "ticker_return", "holding_end_date"]].copy()
    weight_sum = df.groupby(group_columns, sort=False)["weight"].transform("sum").clip(lower=1e-12)
    df["_w"] = df["weight"].astype(float) / weight_sum
    df["_wr"] = df["_w"] * df["ticker_return"].astype(float)
    df["_w2"] = df["_w"] ** 2
    grouped = df.groupby(group_columns, sort=False)
    out = grouped.agg(
        holding_end_date=("holding_end_date", "max"),
        _wr=("_wr", "sum"),
        _ew=("ticker_return", "mean"),
        max_weight=("_w", "max"),
        _w2=("_w2", "sum"),
        ticker_count=("ticker", "size"),
    ).reset_index()
    out["portfolio_growth"] = 1.0 + out.pop("_wr")
    out["benchmark_growth"] = 1.0 + out.pop("_ew")
    out["growth_alpha"] = out["portfolio_growth"] - out["benchmark_growth"]
    out["effective_holdings"] = 1.0 / out.pop("_w2").clip(lower=1e-8)
    out["ticker_count"] = out["ticker_count"].astype(int)
    return out


def portfolio_turnover(
    weights_df: pd.DataFrame,
    strategy_columns: Iterable[str] = ("run_id",),
) -> pd.DataFrame:
    """One-way turnover at each rebalance, after letting last period's weights drift.

    turnover_t = 0.5 * sum_i |w_i,t - w_i,t-1 * (1 + r_i,t-1) / (1 + R_t-1)|.
    The first rebalance of a strategy has NaN turnover (it is the initial buy).
    """
    strategy_columns = [column for column in strategy_columns if column in weights_df.columns]
    columns = strategy_columns + ["quarter_end_date", "turnover"]
    if weights_df.empty:
        return pd.DataFrame(columns=columns)
    df = weights_df[strategy_columns + ["quarter_end_date", "ticker", "weight", "ticker_return"]].copy()
    df["quarter_end_date"] = pd.to_datetime(df["quarter_end_date"])
    keys = strategy_columns + ["quarter_end_date"]
    df["weight"] = df["weight"] / df.groupby(keys)["weight"].transform("sum").clip(lower=1e-12)
    df["_grown"] = df["weight"] * (1.0 + df["ticker_return"])
    df["_drifted"] = df["_grown"] / df.groupby(keys)["_grown"].transform("sum").clip(lower=1e-12)

    rows: list[dict[str, Any]] = []
    group_iter = df.groupby(strategy_columns, sort=False) if strategy_columns else [((), df)]
    for strategy_key, group in group_iter:
        strategy_key = strategy_key if isinstance(strategy_key, tuple) else (strategy_key,)
        previous: pd.Series | None = None
        for date, date_group in group.sort_values("quarter_end_date").groupby("quarter_end_date"):
            current = date_group.set_index("ticker")["weight"]
            if previous is None:
                turnover = float("nan")
            else:
                aligned = pd.concat([current, previous], axis=1).fillna(0.0)
                turnover = 0.5 * float((aligned.iloc[:, 0] - aligned.iloc[:, 1]).abs().sum())
            previous = date_group.set_index("ticker")["_drifted"]
            rows.append({**dict(zip(strategy_columns, strategy_key)), "quarter_end_date": date, "turnover": turnover})
    return pd.DataFrame(rows, columns=columns)


# --------------------------------------------------------------------------- #
# Market benchmark (SPY)
# --------------------------------------------------------------------------- #
def load_market_benchmark_prices(
    path: str | Path | None,
    *,
    symbol: str = "SPY",
    price_field: str = "Adj. Close",
) -> pd.Series | None:
    """Load a daily price series for the market benchmark, or None if unavailable.

    Accepts the project's price-file layout (``Ticker``, ``Date``, ``Adj. Close``),
    optionally ``;``-separated like SimFin, or a plain ``Date`` + price CSV.
    """
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(path, sep=sep)
    if "Ticker" in frame.columns:
        frame = frame.loc[frame["Ticker"].astype(str).str.upper() == symbol.upper()]
    candidates = [price_field, "Adj. Close", "adjClose", "Adj Close", "Close", "close", "price"]
    column = next((name for name in candidates if name in frame.columns), None)
    if column is None or "Date" not in frame.columns or frame.empty:
        return None
    series = (
        frame.assign(Date=pd.to_datetime(frame["Date"]).dt.normalize())
        .dropna(subset=[column])
        .drop_duplicates("Date", keep="last")
        .set_index("Date")[column]
        .astype(float)
        .sort_index()
    )
    return series if not series.empty else None


def market_growth_for_periods(
    prices: pd.Series | None,
    start_dates: Iterable[Any],
    end_dates: Iterable[Any],
) -> np.ndarray:
    """Buy-and-hold growth of ``prices`` between each start and end date.

    Uses the last available close on or before each date. NaN where the series
    does not cover the period.
    """
    start = pd.to_datetime(pd.Series(list(start_dates))).dt.normalize()
    end = pd.to_datetime(pd.Series(list(end_dates))).dt.normalize()
    if prices is None or prices.empty:
        return np.full(len(start), np.nan)
    index = prices.index.to_numpy()
    values = prices.to_numpy(dtype=float)
    first, last = index[0], index[-1]

    def last_close(dates: pd.Series) -> np.ndarray:
        positions = np.searchsorted(index, dates.to_numpy(), side="right") - 1
        out = values[np.clip(positions, 0, len(values) - 1)].astype(float)
        out[positions < 0] = np.nan
        return out

    growth = last_close(end) / last_close(start)
    outside = (start.to_numpy() < first) | (end.to_numpy() > last) | start.isna().to_numpy() | end.isna().to_numpy()
    growth[outside] = np.nan
    return growth


# --------------------------------------------------------------------------- #
# Performance statistics
# --------------------------------------------------------------------------- #
def performance_stats(
    growth: Iterable[float],
    start_dates: Iterable[Any],
    end_dates: Iterable[Any],
    *,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Compounded performance of a sequence of holding periods.

    Returns total_return, annualized_return (CAGR), annualized_volatility,
    sharpe_ratio (annual, vs ``risk_free_rate``), max_drawdown (negative number,
    measured at rebalance dates), period_count, years.
    """
    growth_arr = np.asarray(list(growth), dtype=float)
    start = pd.to_datetime(pd.Series(list(start_dates)))
    end = pd.to_datetime(pd.Series(list(end_dates)))
    empty = {
        "total_return": float("nan"),
        "annualized_return": float("nan"),
        "annualized_volatility": float("nan"),
        "sharpe_ratio": float("nan"),
        "max_drawdown": float("nan"),
        "period_count": 0,
        "years": float("nan"),
    }
    if growth_arr.size == 0 or np.isnan(growth_arr).any():
        return empty

    nav = np.cumprod(growth_arr)
    total_growth = float(nav[-1])
    days = float((end.max() - start.min()).days)
    years = days / DAYS_PER_YEAR if days > 0 else float("nan")
    periods_per_year = growth_arr.size / years if years and years > 0 else float("nan")

    period_returns = growth_arr - 1.0
    annualized_return = (
        total_growth ** (1.0 / years) - 1.0 if years and years > 0 and total_growth > 0 else float("nan")
    )
    if growth_arr.size > 1:
        volatility = float(np.std(period_returns, ddof=1) * np.sqrt(periods_per_year))
        rf_per_period = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
        mean_excess = float(np.mean(period_returns) - rf_per_period)
        sharpe = (
            mean_excess * periods_per_year / volatility if volatility > 0 else float("nan")
        )
    else:
        volatility = float("nan")
        sharpe = float("nan")

    running_peak = np.maximum.accumulate(np.concatenate([[1.0], nav]))
    drawdowns = np.concatenate([[1.0], nav]) / running_peak - 1.0
    return {
        "total_return": total_growth - 1.0,
        "annualized_return": float(annualized_return),
        "annualized_volatility": volatility,
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(drawdowns.min()),
        "period_count": int(growth_arr.size),
        "years": float(years),
    }


def strategy_performance_row(
    periods_df: pd.DataFrame,
    *,
    risk_free_rate: float = 0.0,
    turnover: pd.Series | None = None,
) -> dict[str, Any]:
    """Flat dict of model / equal-weight / market stats for one strategy.

    ``periods_df`` has one row per rebalance with quarter_end_date,
    holding_end_date, portfolio_growth, benchmark_growth and optionally
    market_benchmark_growth.
    """
    periods_df = periods_df.sort_values("quarter_end_date")
    starts = periods_df["quarter_end_date"]
    ends = periods_df["holding_end_date"]
    row: dict[str, Any] = {
        "start_date": pd.Timestamp(starts.min()).strftime("%Y-%m-%d") if len(starts) else None,
        "end_date": pd.Timestamp(ends.max()).strftime("%Y-%m-%d") if len(ends) else None,
    }
    for prefix, column in [
        ("", "portfolio_growth"),
        ("equal_weight_", "benchmark_growth"),
        ("market_", "market_benchmark_growth"),
    ]:
        if column not in periods_df.columns:
            stats = performance_stats([], [], [])
            stats["total_return"] = float("nan")
        else:
            stats = performance_stats(
                periods_df[column], starts, ends, risk_free_rate=risk_free_rate
            )
        for key, value in stats.items():
            if prefix and key in {"period_count", "years"}:
                continue
            row[f"{prefix}{key}"] = value
    row["excess_return_vs_equal_weight"] = row["total_return"] - row["equal_weight_total_return"]
    row["excess_return_vs_market"] = row["total_return"] - row["market_total_return"]
    if turnover is not None:
        turnover = pd.Series(turnover, dtype=float).dropna()
        row["avg_turnover"] = float(turnover.mean()) if not turnover.empty else float("nan")
    return row
