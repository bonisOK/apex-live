"""A CNN-style Fear & Greed score rebuilt from free data.

CNN's index averages 7 indicators. This rebuild has 6 of them; put/call is left out
because Cboe's free history stops in Oct 2019.

| CNN indicator           | Here (column)          | Source                                       |
|-------------------------|------------------------|----------------------------------------------|
| Market momentum         | fg_momentum            | market index vs its 125-day average          |
| Stock price strength    | fg_strength            | net share of stocks at 52-week highs vs lows |
| Stock price breadth     | fg_breadth             | share of stocks above their 200-day average  |
| Junk bond demand        | fg_junk_bond           | FRED BAMLH0A0HYM2 (or BAA10Y), inverted      |
| Market volatility       | fg_volatility          | FRED VIXCLS vs its 50-day average, inverted  |
| Safe-haven demand       | fg_safe_haven          | 20-day stock minus 10y Treasury return       |

"Market" is the equal-weight average of the stocks in the price file (CNN uses the
S&P 500 and NYSE-wide counts, so breadth and strength are proxies).

Each raw indicator is turned into a 0-100 percentile against its own trailing history
(default about 2 years), using only past data. ``fg_score`` is the mean of whichever
components are available that day; ``fg_components`` says how many.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
COMPONENT_COLUMNS = [
    "fg_momentum",
    "fg_strength",
    "fg_breadth",
    "fg_junk_bond",
    "fg_volatility",
    "fg_safe_haven",
]
OUTPUT_COLUMNS = ["fg_score", *COMPONENT_COLUMNS, "fg_score_avg_63d", "fg_score_change_63d"]
TREASURY_10Y_DURATION = 8.0


# ---------------------------------------------------------------------------
# FRED loading
# ---------------------------------------------------------------------------


def _parse_fred_csv(text: str, series_id: str) -> pd.Series:
    frame = pd.read_csv(io.StringIO(text))
    date_col = next(c for c in frame.columns if c.lower() in {"date", "observation_date"})
    value_col = "value" if "value" in frame.columns else series_id
    if value_col not in frame.columns:
        value_col = [c for c in frame.columns if c != date_col][0]
    series = pd.Series(
        pd.to_numeric(frame[value_col], errors="coerce").to_numpy(),
        index=pd.to_datetime(frame[date_col], errors="coerce"),
        name=series_id,
    )
    return series[series.index.notna()].dropna().sort_index()


def load_fred_series(
    series_id: str,
    *,
    cache_dir: str | Path | None = None,
    download: bool = True,
    timeout: float = 60.0,
) -> pd.Series:
    """Read ``<cache_dir>/<series_id>.csv`` (columns date,value), else download it.

    Downloads use FRED's public CSV endpoint, which needs no API key, and are saved to the
    cache in the same date,value layout as the free-data download script.
    """
    cache_path = Path(cache_dir) / f"{series_id}.csv" if cache_dir else None
    if cache_path is not None and cache_path.exists():
        return _parse_fred_csv(cache_path.read_text(), series_id)
    if not download:
        return pd.Series(dtype=float, name=series_id)
    with urllib.request.urlopen(FRED_CSV_URL.format(series_id=series_id), timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    series = _parse_fred_csv(text, series_id)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        series.rename("value").rename_axis("date").reset_index().to_csv(cache_path, index=False)
    return series


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def rolling_percentile(series: pd.Series, *, window: int, min_periods: int) -> pd.Series:
    """Percentile (0-100) of each value within its own trailing window, today included."""

    def last_rank(values: np.ndarray) -> float:
        current = values[-1]
        valid = values[~np.isnan(values)]
        if np.isnan(current) or valid.size == 0:
            return np.nan
        below = np.sum(valid < current)
        equal = np.sum(valid == current)
        return 100.0 * (below + 0.5 * equal) / valid.size

    return series.rolling(window, min_periods=min_periods).apply(last_rank, raw=True)


def _align(series: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series | None:
    if series is None or series.empty:
        return None
    combined = series.reindex(series.index.union(index)).sort_index().ffill()
    return combined.reindex(index)


def compute_raw_indicators(
    *,
    prices: pd.DataFrame | None = None,
    vix: pd.Series | None = None,
    credit_spread: pd.Series | None = None,
    treasury_10y_yield: pd.Series | None = None,
) -> pd.DataFrame:
    """Raw daily indicators, signed so that a higher value always means more greed.

    ``prices`` is a long frame with ``ticker``, ``date``, ``price``. Missing inputs just
    leave their components out.
    """
    if prices is not None and not prices.empty:
        wide = prices.pivot(index="date", columns="ticker", values="price").sort_index()
        index = pd.DatetimeIndex(wide.index)
    else:
        wide = None
        candidates = [s for s in (vix, credit_spread) if s is not None and not s.empty]
        if not candidates:
            return pd.DataFrame(columns=COMPONENT_COLUMNS)
        index = pd.DatetimeIndex(sorted(set().union(*[s.index for s in candidates])))
        index = index[index.dayofweek < 5]

    raw = pd.DataFrame(index=index)
    market_return_20d = None
    if wide is not None:
        returns = wide.pct_change(fill_method=None)
        market = (1.0 + returns.mean(axis=1, skipna=True).fillna(0.0)).cumprod()
        raw["fg_momentum"] = market / market.rolling(125, min_periods=100).mean() - 1.0

        valid = wide.notna()
        high = wide >= wide.rolling(252, min_periods=200).max()
        low = wide <= wide.rolling(252, min_periods=200).min()
        counted = wide.rolling(252, min_periods=200).max().notna() & valid
        n = counted.sum(axis=1).replace(0, np.nan)
        net_highs = ((high & counted).sum(axis=1) - (low & counted).sum(axis=1)) / n
        raw["fg_strength"] = net_highs.rolling(10, min_periods=5).mean()

        sma200 = wide.rolling(200, min_periods=150).mean()
        has_sma = sma200.notna() & valid
        above = ((wide > sma200) & has_sma).sum(axis=1) / has_sma.sum(axis=1).replace(0, np.nan)
        raw["fg_breadth"] = above
        market_return_20d = market / market.shift(20) - 1.0

    spread = _align(credit_spread, index)
    if spread is not None:
        raw["fg_junk_bond"] = -spread

    vix_aligned = _align(vix, index)
    if vix_aligned is not None:
        raw["fg_volatility"] = -(vix_aligned / vix_aligned.rolling(50, min_periods=40).mean() - 1.0)

    yields = _align(treasury_10y_yield, index)
    if yields is not None and market_return_20d is not None:
        y = yields / 100.0
        bond_daily = y.shift(1) / 252.0 - TREASURY_10Y_DURATION * y.diff()
        bond_index = (1.0 + bond_daily.fillna(0.0)).cumprod()
        bond_return_20d = bond_index / bond_index.shift(20) - 1.0
        raw["fg_safe_haven"] = market_return_20d - bond_return_20d

    return raw.reindex(columns=[c for c in COMPONENT_COLUMNS if c in raw.columns])


def compute_fear_greed(
    raw: pd.DataFrame,
    *,
    window: int = 504,
    min_periods: int = 252,
) -> pd.DataFrame:
    """Score each raw indicator 0-100 and average them into ``fg_score``."""
    scored = pd.DataFrame(index=raw.index)
    for column in COMPONENT_COLUMNS:
        if column in raw.columns:
            scored[column] = rolling_percentile(raw[column], window=window, min_periods=min_periods)
        else:
            scored[column] = np.nan
    components = scored[COMPONENT_COLUMNS]
    scored["fg_components"] = components.notna().sum(axis=1)
    scored["fg_score"] = components.mean(axis=1, skipna=True)
    scored["fg_score_avg_63d"] = scored["fg_score"].rolling(63, min_periods=40).mean()
    scored["fg_score_change_63d"] = scored["fg_score"] - scored["fg_score"].shift(63)
    scored = scored.loc[scored["fg_components"] > 0]
    out = scored.rename_axis("date").reset_index()
    return out[["date", *OUTPUT_COLUMNS, "fg_components"]]


def build_fear_greed(
    *,
    prices: pd.DataFrame | None,
    fred: Mapping[str, pd.Series],
    window: int = 504,
    min_periods: int = 252,
) -> pd.DataFrame:
    """Full pipeline. ``fred`` maps series ids (VIXCLS, BAMLH0A0HYM2 or BAA10Y, DGS10)."""
    # Prefer whichever credit spread has the longer history. FRED has at times served only
    # a few recent years of the ICE high-yield series; Moody's Baa spread goes back to 1986.
    options = [fred.get(k) for k in ("BAMLH0A0HYM2", "BAA10Y")]
    options = [s for s in options if s is not None and not s.empty]
    credit = min(options, key=lambda s: s.index.min()) if options else None
    raw = compute_raw_indicators(
        prices=prices,
        vix=fred.get("VIXCLS"),
        credit_spread=credit,
        treasury_10y_yield=fred.get("DGS10"),
    )
    return compute_fear_greed(raw, window=window, min_periods=min_periods)
