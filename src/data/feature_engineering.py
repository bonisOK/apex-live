"""Feature clean-up for the quarterly model ("v2" feature set).

Background and per-input reasoning: MODEL_INPUTS_REVIEW.md at the project root.

Every function here is pure (DataFrame in, DataFrame out) and only looks backwards in
time, so it can run before the train/val/test split without leaking future data.
Train-fitted steps (winsorising, imputation, z-scoring) stay in the preprocessor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

KEY_COLUMNS = {"ticker", "date", "time_range", "quarter_end_date"}
TRADING_DAYS_PER_YEAR = 252

# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------

# Dropped: replaced by a smoother version, or redundant with another input.
FUNDAMENTAL_DROP = ["pe_ratio", "ev_ebitda", "ohlson_oscore"]


def _safe_inverse(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    inverse = 1.0 / values.where(values != 0)
    return inverse.replace([np.inf, -np.inf], np.nan)


def engineer_fundamentals(frame: pd.DataFrame) -> pd.DataFrame:
    """P/E and EV/EBITDA become yields, and negative-equity D/E is flagged.

    * ``earnings_yield = 1 / pe_ratio``: smooth through zero earnings, where P/E explodes.
    * ``ebitda_ev = 1 / ev_ebitda``: same idea.
    * ``debt_to_equity`` is negative when book equity is negative (heavy buybacks). There a
      high value no longer means "more leverage", so the value is blanked (later imputed) and
      ``negative_equity`` = 1 marks it.
    * ``ohlson_oscore`` is dropped; ``altman_zscore`` carries the same bankruptcy-risk idea.
    """
    out = frame.copy()
    if "pe_ratio" in out.columns:
        out["earnings_yield"] = _safe_inverse(out["pe_ratio"])
    if "ev_ebitda" in out.columns:
        out["ebitda_ev"] = _safe_inverse(out["ev_ebitda"])
    if "debt_to_equity" in out.columns:
        de = pd.to_numeric(out["debt_to_equity"], errors="coerce")
        out["negative_equity"] = (de < 0).astype(float)
        out["debt_to_equity"] = de.where(de >= 0)
    return out.drop(columns=[c for c in FUNDAMENTAL_DROP if c in out.columns])


# ---------------------------------------------------------------------------
# Macro / economics
# ---------------------------------------------------------------------------

# Year-over-year % change replaces these trending levels.
ECONOMICS_YOY = [
    "econ_real_gdp",
    "econ_retail_sales",
    "econ_total_nonfarm_payroll",
    "econ_industrial_production_total_index",
    "econ_housing_starts_total_units",
    "econ_retail_money_funds",
]
# Log change over a year (claims spike by 30x in 2020, so % change is unstable).
ECONOMICS_LOG_YOY = ["econ_initial_claims"]
# Kept as levels, plus their 1-year change in percentage points.
ECONOMICS_LEVEL_AND_CHANGE = ["econ_federal_funds_rate", "econ_unemployment_rate"]
# Kept as levels only.
ECONOMICS_LEVEL = [
    "econ_inflation_rate",
    "econ_consumer_sentiment",
    "econ_smoothed_us_recession_probabilities",
    "econ_mortgage_30y_fixed_average",
]


def engineer_economics(frame: pd.DataFrame, *, periods_per_year: int = 4) -> pd.DataFrame:
    """Collapse 23 macro series into about 14 stationary ones.

    ``frame`` holds one row per period (quarter), sorted or not. Changes use only earlier
    rows. Everything not listed above is dropped: duplicates (GDP x4, CPI x3, mortgage x2,
    CD rate, credit-card rate) and noisy series (durable goods, vehicle sales).
    """
    if frame.empty:
        return frame.copy()
    out = frame.sort_values("quarter_end_date").reset_index(drop=True).copy()
    keep: list[str] = []
    for column in ECONOMICS_YOY:
        if column in out.columns:
            values = pd.to_numeric(out[column], errors="coerce")
            name = f"{column}_yoy"
            out[name] = values.pct_change(periods_per_year, fill_method=None)
            keep.append(name)
    for column in ECONOMICS_LOG_YOY:
        if column in out.columns:
            values = pd.to_numeric(out[column], errors="coerce")
            name = f"{column}_log_yoy"
            out[name] = np.log(values.where(values > 0)).diff(periods_per_year)
            keep.append(name)
    for column in ECONOMICS_LEVEL_AND_CHANGE:
        if column in out.columns:
            values = pd.to_numeric(out[column], errors="coerce")
            out[column] = values
            out[f"{column}_change_1y"] = values.diff(periods_per_year)
            keep.extend([column, f"{column}_change_1y"])
    for column in ECONOMICS_LEVEL:
        if column in out.columns:
            keep.append(column)
    passthrough = [c for c in out.columns if c in KEY_COLUMNS]
    out = out[passthrough + keep]
    return out.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Technicals
# ---------------------------------------------------------------------------


def engineer_technical(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn price-level indicators into scale-free ratios.

    The FMP moving averages are prices (AAPL SMA-5 = 121), so z-scored across stocks they
    mostly encode "expensive share". SMA-5 stands in for the current price.
    """
    out = frame.copy()

    def col(name: str) -> pd.Series:
        return pd.to_numeric(out.get(name), errors="coerce") if name in out.columns else None

    sma5, sma20, sma50 = col("tech_sma_5_1day"), col("tech_sma_20_1day"), col("tech_sma_50_1day")
    ema10, ema50 = col("tech_ema_10_1day"), col("tech_ema_50_1day")
    std20 = col("tech_standarddeviation_20_1day")
    new: dict[str, pd.Series] = {}
    if sma5 is not None and sma20 is not None:
        new["tech_price_vs_sma20"] = sma5 / sma20 - 1.0
    if sma5 is not None and sma50 is not None:
        new["tech_price_vs_sma50"] = sma5 / sma50 - 1.0
    if sma20 is not None and sma50 is not None:
        new["tech_sma20_vs_sma50"] = sma20 / sma50 - 1.0
    if ema10 is not None and ema50 is not None:
        new["tech_ema10_vs_ema50"] = ema10 / ema50 - 1.0
    if std20 is not None and sma20 is not None:
        new["tech_price_std20_pct"] = std20 / sma20
    keep = [c for c in ("tech_rsi_14_1day", "tech_adx_14_1day") if c in out.columns]
    passthrough = [c for c in out.columns if c in KEY_COLUMNS]
    result = pd.concat([out[passthrough + keep], pd.DataFrame(new, index=out.index)], axis=1)
    return result.replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------------------
# Price-based features (need a daily price file)
# ---------------------------------------------------------------------------

PRICE_FEATURE_COLUMNS = [
    "px_ret_1m",
    "px_ret_3m",
    "px_ret_6m",
    "px_mom_12_1",
    "px_dist_52w_high",
    "px_vol_3m",
    "px_beta_1y",
]


def load_price_panel(path: str | Path, *, price_field: str = "Adj. Close") -> pd.DataFrame:
    """Read a daily price file into columns ``ticker``, ``date``, ``price``.

    Accepts the SimFin layout (``;``-separated, ``Ticker;Date;Adj. Close``) and comma CSVs
    with ``Ticker``/``ticker``, ``Date``/``date`` and ``Adj. Close``/``adj_close``/``close``.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        header = handle.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    frame = pd.read_csv(path, sep=sep)
    lower = {c.lower().replace(".", "").replace(" ", "_"): c for c in frame.columns}
    ticker_col = lower.get("ticker")
    date_col = lower.get("date")
    candidates = [price_field, lower.get("adj_close"), lower.get("adjclose"), lower.get("close")]
    price_col = next((c for c in candidates if c and c in frame.columns), None)
    if ticker_col is None or date_col is None or price_col is None:
        raise ValueError(f"Price file {path} needs ticker, date and price columns")
    panel = pd.DataFrame(
        {
            "ticker": frame[ticker_col].astype(str),
            "date": pd.to_datetime(frame[date_col], errors="coerce"),
            "price": pd.to_numeric(frame[price_col], errors="coerce"),
        }
    ).dropna()
    panel = panel.loc[panel["price"] > 0]
    return panel.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")


def compute_price_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily per-ticker momentum, 52-week-high distance, volatility and beta.

    Each value on date t uses prices up to and including t. Windows are in trading days.
    Beta is measured against the equal-weight average of all tickers in the file.
    """
    if panel.empty:
        return pd.DataFrame(columns=["ticker", "date", *PRICE_FEATURE_COLUMNS])
    prices = panel.pivot(index="date", columns="ticker", values="price").sort_index()
    returns = prices.pct_change(fill_method=None)
    market = returns.mean(axis=1, skipna=True)

    def lagged_return(window: int, skip: int = 0) -> pd.DataFrame:
        return prices.shift(skip) / prices.shift(window) - 1.0

    features = {
        "px_ret_1m": lagged_return(21),
        "px_ret_3m": lagged_return(63),
        "px_ret_6m": lagged_return(126),
        "px_mom_12_1": lagged_return(252, skip=21),
        "px_dist_52w_high": prices / prices.rolling(252, min_periods=126).max() - 1.0,
        "px_vol_3m": returns.rolling(63, min_periods=42).std() * np.sqrt(TRADING_DAYS_PER_YEAR),
    }
    market_var = market.rolling(252, min_periods=126).var()
    covariance = returns.rolling(252, min_periods=126).cov(market)
    features["px_beta_1y"] = covariance.div(market_var, axis=0)

    stacked = [
        frame.stack(future_stack=True).rename(name) for name, frame in features.items()
    ]
    result = pd.concat(stacked, axis=1).reset_index()
    result.columns = ["date", "ticker", *features.keys()]
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=list(features.keys()), how="all")
    return result.sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# As-of merges (no look-ahead)
# ---------------------------------------------------------------------------


def merge_asof_by_date(
    frame: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    columns: Iterable[str],
    by_ticker: bool,
    date_column: str = "quarter_end_date",
    tolerance_days: int | None = 10,
) -> pd.DataFrame:
    """Attach the latest ``daily`` value on or before each row's date.

    ``tolerance_days`` stops a stale value (for example a delisted stock) being carried
    forward for months: beyond it the value is left missing.
    """
    columns = [c for c in columns if c in daily.columns]
    if frame.empty or daily.empty or not columns:
        return frame.copy()
    left = frame.copy()
    left["_row_order"] = np.arange(len(left))
    left[date_column] = pd.to_datetime(left[date_column])
    left = left.sort_values(date_column)
    right_cols = ["date", *columns] + (["ticker"] if by_ticker else [])
    right = daily[right_cols].copy()
    right["date"] = pd.to_datetime(right["date"])
    right = right.sort_values("date")
    if by_ticker:
        left["ticker"] = left["ticker"].astype(str)
        right["ticker"] = right["ticker"].astype(str)
    merged = pd.merge_asof(
        left.drop(columns=[c for c in columns if c in left.columns]),
        right,
        left_on=date_column,
        right_on="date",
        by="ticker" if by_ticker else None,
        direction="backward",
        tolerance=pd.Timedelta(days=tolerance_days) if tolerance_days else None,
        suffixes=("", "_asof"),
    )
    if "date_asof" in merged.columns:
        merged = merged.drop(columns=["date_asof"])
    elif "date" in merged.columns and "date" not in frame.columns:
        merged = merged.drop(columns=["date"])
    merged = merged.sort_values("_row_order").drop(columns=["_row_order"])
    return merged.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Winsorising (train-fitted)
# ---------------------------------------------------------------------------


def fit_winsor_bounds(
    frame: pd.DataFrame, feature_columns: Iterable[str], *, quantile: float
) -> dict[str, list[float]]:
    """1st/99th-style bounds per feature, fitted on the train split only."""
    if quantile <= 0:
        return {}
    train = frame.loc[frame["split"] == "train"] if "split" in frame.columns else frame
    if train.empty:
        train = frame
    bounds: dict[str, list[float]] = {}
    for column in feature_columns:
        values = pd.to_numeric(train[column], errors="coerce").dropna()
        if values.empty:
            continue
        low, high = values.quantile(quantile), values.quantile(1.0 - quantile)
        bounds[column] = [float(low), float(high)]
    return bounds


def apply_winsor_bounds(frame: pd.DataFrame, bounds: dict[str, list[float]]) -> pd.DataFrame:
    out = frame.copy()
    for column, (low, high) in bounds.items():
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").clip(low, high)
    return out


# ---------------------------------------------------------------------------
# News (quarterly aggregate)
# ---------------------------------------------------------------------------

NEWS_FEATURE_COLUMNS = ["news_count_qtr", "news_sentiment_qtr", "news_bull_share", "has_news"]


def aggregate_news(story: pd.DataFrame) -> pd.DataFrame:
    """One row per (ticker, time_range) with four dense news features.

    ``story`` is one row per headline with ``ticker``, ``time_range``, ``quarter_end_date``,
    ``ticker_sentiment_score`` and ``ticker_sentiment_label``; dates should already be the
    day the headline became usable (publication + 1). Quarters without headlines are not
    returned here; the caller fills them with zeros and ``has_news = 0`` so "no coverage"
    is never mistaken for "neutral news".
    """
    columns = ["ticker", "time_range", "quarter_end_date", *NEWS_FEATURE_COLUMNS]
    if story.empty:
        return pd.DataFrame(columns=columns)
    frame = story.copy()
    frame["_score"] = pd.to_numeric(frame.get("ticker_sentiment_score"), errors="coerce")
    labels = frame.get("ticker_sentiment_label", pd.Series("", index=frame.index)).fillna("")
    frame["_bull"] = labels.astype(str).str.contains("bullish", case=False).astype(float)
    grouped = (
        frame.groupby(["ticker", "time_range"], as_index=False)
        .agg(
            quarter_end_date=("quarter_end_date", "max"),
            _count=("ticker", "size"),
            news_sentiment_qtr=("_score", "mean"),
            news_bull_share=("_bull", "mean"),
        )
    )
    grouped["news_count_qtr"] = np.log1p(grouped.pop("_count").astype(float))
    grouped["news_sentiment_qtr"] = grouped["news_sentiment_qtr"].fillna(0.0)
    grouped["has_news"] = 1.0
    return grouped[columns].sort_values(["ticker", "quarter_end_date"]).reset_index(drop=True)


def fill_missing_news(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with no matching news quarter get zeros and ``has_news = 0``."""
    out = frame.copy()
    for column in NEWS_FEATURE_COLUMNS:
        if column not in out.columns:
            out[column] = 0.0
        out[column] = pd.to_numeric(out[column], errors="coerce").fillna(0.0)
    return out
