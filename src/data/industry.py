"""Industry trend inputs: industry momentum and industry business trends.

Two groups of per-(ticker, month-end) features, all point-in-time (a row dated ``d`` only
uses prices up to ``d`` and SEC filings whose ``available_date`` is on or before ``d``):

Industry momentum (from our own daily price panel, equal-weighted peers):
- ``ind_ret_1m``      peers' average return over the last month
- ``ind_ret_12_2``    peers' average return from 12 months ago to 1 month ago
- ``ind_rel_mkt_12m`` peers' average 12-month return minus the whole universe's
- ``stk_rel_ind_12m`` the stock's own 12-month return minus its peers'
- ``ind_breadth``     share of peers trading above their 200-day average

Industry business trends (from SEC EDGAR quarterly fundamentals, peer medians):
- ``ind_rev_growth_yoy``    median trailing-12-month revenue growth
- ``ind_rev_growth_accel``  change in ``ind_rev_growth_yoy`` versus 3 months earlier
- ``ind_capex_growth_yoy``  median trailing-12-month capex growth
- ``ind_margin_chg_yoy``    median change in trailing-12-month operating margin
- ``firm_rev_growth_vs_ind`` the company's own revenue growth minus the peer median

Peers are the other companies in the same Fama-French 49 industry (from the SEC SIC code),
never the company itself (leave-one-out). When fewer than ``min_peers`` peers have a value,
the coarser Fama-French 12 industry is used instead; if that is still too small the value is
left missing (the preprocessor imputes it with the train median).

Why our own prices instead of Ken French's industry return file: his file lags by a month
or two, which would make the live "predict next quarter" run stale. Our price panel is
current up to the last download.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

INDUSTRY_MOMENTUM_COLUMNS = [
    "ind_ret_1m",
    "ind_ret_12_2",
    "ind_rel_mkt_12m",
    "stk_rel_ind_12m",
    "ind_breadth",
]
INDUSTRY_FUNDAMENTAL_COLUMNS = [
    "ind_rev_growth_yoy",
    "ind_rev_growth_accel",
    "ind_capex_growth_yoy",
    "ind_margin_chg_yoy",
    "firm_rev_growth_vs_ind",
]
INDUSTRY_FEATURE_COLUMNS = INDUSTRY_MOMENTUM_COLUMNS + INDUSTRY_FUNDAMENTAL_COLUMNS

# Fama-French 12 industries (Ken French data library, Siccodes12). Anything else is 12 "Other".
FF12_RANGES: dict[int, list[tuple[int, int]]] = {
    1: [(100, 999), (2000, 2399), (2700, 2749), (2770, 2799), (3100, 3199), (3940, 3989)],  # NoDur
    2: [(2500, 2519), (2590, 2599), (3630, 3659), (3710, 3711), (3714, 3714), (3716, 3716),
        (3750, 3751), (3792, 3792), (3900, 3939), (3990, 3999)],  # Durbl
    3: [(2520, 2589), (2600, 2699), (2750, 2769), (3000, 3099), (3200, 3569), (3580, 3629),
        (3700, 3709), (3712, 3713), (3715, 3715), (3717, 3749), (3752, 3791), (3793, 3799),
        (3830, 3839), (3860, 3899)],  # Manuf
    4: [(1200, 1399), (2900, 2999)],  # Enrgy
    5: [(2800, 2829), (2840, 2899)],  # Chems
    6: [(3570, 3579), (3660, 3692), (3694, 3699), (3810, 3829), (7370, 7379)],  # BusEq
    7: [(4800, 4899)],  # Telcm
    8: [(4900, 4949)],  # Utils
    9: [(5000, 5999), (7200, 7299), (7600, 7699)],  # Shops
    10: [(2830, 2839), (3693, 3693), (3840, 3859), (8000, 8099)],  # Hlth
    11: [(6000, 6999)],  # Money
}
FF12_OTHER = 12

_EPOCH = pd.Timestamp("1970-01-01")
_HEADER_RE = re.compile(r"^\s*(\d{1,2})\s+([A-Za-z][\w&-]*)\s*(.*)$")
_RANGE_RE = re.compile(r"^\s*(\d{4})\s*-\s*(\d{4})")


# --------------------------------------------------------------------------- SIC -> industry
def parse_siccodes(text: str) -> pd.DataFrame:
    """Parse Ken French's ``SiccodesNN.txt`` into columns industry, code, name, sic_start, sic_end.

    Industries with no ranges (the catch-all "Other") get one row with missing bounds.
    """
    rows: list[dict] = []
    current: dict | None = None
    seen_range = False
    for line in text.splitlines():
        if not line.strip():
            continue
        range_match = _RANGE_RE.match(line)
        if range_match and current is not None:
            rows.append({**current, "sic_start": int(range_match.group(1)), "sic_end": int(range_match.group(2))})
            seen_range = True
            continue
        header_match = _HEADER_RE.match(line)
        if header_match:
            if current is not None and not seen_range:
                rows.append({**current, "sic_start": np.nan, "sic_end": np.nan})
            current = {
                "industry": int(header_match.group(1)),
                "code": header_match.group(2),
                "name": header_match.group(3).strip(),
            }
            seen_range = False
    if current is not None and not seen_range:
        rows.append({**current, "sic_start": np.nan, "sic_end": np.nan})
    frame = pd.DataFrame(rows, columns=["industry", "code", "name", "sic_start", "sic_end"])
    if frame.empty:
        raise ValueError("No industries found in Siccodes text")
    return frame


def ff12_ranges_frame() -> pd.DataFrame:
    rows = [
        {"industry": ind, "sic_start": lo, "sic_end": hi}
        for ind, ranges in FF12_RANGES.items()
        for lo, hi in ranges
    ]
    rows.append({"industry": FF12_OTHER, "sic_start": np.nan, "sic_end": np.nan})
    return pd.DataFrame(rows)


def map_sic(sic: pd.Series, ranges: pd.DataFrame) -> pd.Series:
    """Map SIC codes to industry ids. Unmatched codes go to the catch-all industry
    (the one without ranges, or the highest id). Missing SIC stays missing."""
    sic_num = pd.to_numeric(sic, errors="coerce")
    bounded = ranges.dropna(subset=["sic_start", "sic_end"])
    other_rows = ranges.loc[ranges["sic_start"].isna(), "industry"]
    other = int(other_rows.iloc[0]) if not other_rows.empty else int(ranges["industry"].max())
    out = pd.Series(np.nan, index=sic.index, dtype="float64")
    values = sic_num.to_numpy()
    for row in bounded.itertuples(index=False):
        hit = (values >= row.sic_start) & (values <= row.sic_end) & out.isna().to_numpy()
        out[hit] = row.industry
    out[out.isna() & sic_num.notna()] = other
    return out


def assign_industries(sic_table: pd.DataFrame, ff49_ranges: pd.DataFrame | None) -> pd.DataFrame:
    """ticker, sic -> ticker, ff12, ff49 (ff49 missing if no definitions were given)."""
    table = sic_table.loc[:, ["ticker", "sic"]].copy()
    table["ticker"] = table["ticker"].astype(str)
    table = table.drop_duplicates("ticker", keep="last")
    table["ff12"] = map_sic(table["sic"], ff12_ranges_frame())
    table["ff49"] = map_sic(table["sic"], ff49_ranges) if ff49_ranges is not None else np.nan
    return table.reset_index(drop=True)


# --------------------------------------------------------------------------- peer statistics
def _peer_stat(
    frame: pd.DataFrame,
    value: str,
    *,
    how: str,
    min_peers: int,
    levels: Iterable[str] = ("ff49", "ff12"),
) -> pd.Series:
    """Leave-one-out peer mean/median of ``value`` per (date, industry), finest level first."""
    result = pd.Series(np.nan, index=frame.index, dtype="float64")
    for level in levels:
        if level not in frame.columns or frame[level].isna().all():
            continue
        todo = result.isna() & frame[level].notna()
        if not todo.any():
            continue
        stat = _loo_stat(frame, value, level, how=how, min_peers=min_peers)
        result[todo] = stat[todo]
    return result


def _loo_stat(frame: pd.DataFrame, value: str, level: str, *, how: str, min_peers: int) -> pd.Series:
    out = pd.Series(np.nan, index=frame.index, dtype="float64")
    valid = frame[level].notna()
    if how == "mean":
        x = frame[value]
        has = x.notna() & valid
        keys = [frame["date"], frame[level]]
        total = x.where(has, 0.0).groupby(keys).transform("sum")
        count = has.astype(float).groupby(keys).transform("sum")
        own = x.where(has, 0.0)
        peers = count - has.astype(float)
        loo = (total - own) / peers.replace(0, np.nan)
        out[valid] = loo.where(peers >= min_peers)[valid]
        return out
    if how != "median":
        raise ValueError("how must be 'mean' or 'median'")
    sub = frame.loc[valid, ["date", level, value]]
    for _, group in sub.groupby(["date", level], sort=False):
        vals = group[value].to_numpy(dtype=float)
        ok = ~np.isnan(vals)
        n_ok = int(ok.sum())
        if n_ok < min_peers:
            continue
        clean = vals[ok]
        for idx, v, is_ok in zip(group.index, vals, ok):
            peers = np.delete(clean, np.where(clean == v)[0][:1]) if is_ok else clean
            if len(peers) >= min_peers:
                out[idx] = float(np.median(peers))
    return out


# --------------------------------------------------------------------------- momentum
def _month_end_prices(panel: pd.DataFrame, month_ends: pd.DatetimeIndex, tolerance_days: int) -> pd.DataFrame:
    """Last price on or before each month end, per ticker (stale beyond tolerance -> NaN)."""
    grid = pd.DataFrame({"date": month_ends}).sort_values("date")
    out = []
    for ticker, rows in panel.groupby("ticker", sort=False):
        rows = rows.sort_values("date")
        merged = pd.merge_asof(
            grid,
            rows[["date", "price", "above_ma200"]],
            on="date",
            direction="backward",
            tolerance=pd.Timedelta(days=tolerance_days),
        )
        merged["ticker"] = ticker
        out.append(merged)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["date", "price", "above_ma200", "ticker"])


def compute_stock_month_returns(panel: pd.DataFrame, *, tolerance_days: int = 10) -> pd.DataFrame:
    """Month-end table: ticker, date, ret_1m, ret_12_2, ret_12m, above_ma200."""
    panel = panel.sort_values(["ticker", "date"]).copy()
    ma200 = panel.groupby("ticker")["price"].transform(lambda s: s.rolling(200, min_periods=150).mean())
    panel["above_ma200"] = np.where(ma200.notna(), (panel["price"] > ma200).astype(float), np.nan)
    start, end = panel["date"].min(), panel["date"].max()
    month_ends = pd.date_range(start, end, freq="ME")
    if len(month_ends) == 0:
        return pd.DataFrame(columns=["ticker", "date", "ret_1m", "ret_12_2", "ret_12m", "above_ma200"])
    monthly = _month_end_prices(panel, month_ends, tolerance_days).sort_values(["ticker", "date"])
    grouped = monthly.groupby("ticker")["price"]
    lag1 = grouped.shift(1)
    lag12 = grouped.shift(12)
    monthly["ret_1m"] = monthly["price"] / lag1 - 1.0
    monthly["ret_12_2"] = lag1 / lag12 - 1.0
    monthly["ret_12m"] = monthly["price"] / lag12 - 1.0
    for col in ("ret_1m", "ret_12_2", "ret_12m"):
        monthly[col] = monthly[col].clip(-0.95, 5.0)
    return monthly.loc[:, ["ticker", "date", "ret_1m", "ret_12_2", "ret_12m", "above_ma200"]].reset_index(drop=True)


def compute_industry_momentum(
    monthly: pd.DataFrame, industries: pd.DataFrame, *, min_peers: int = 5
) -> pd.DataFrame:
    frame = monthly.merge(industries[["ticker", "ff12", "ff49"]], on="ticker", how="inner")
    frame = frame.reset_index(drop=True)
    ind_12m = _peer_stat(frame, "ret_12m", how="mean", min_peers=min_peers)
    universe_12m = frame.groupby("date")["ret_12m"].transform("mean")
    out = frame.loc[:, ["ticker", "date"]].copy()
    out["ind_ret_1m"] = _peer_stat(frame, "ret_1m", how="mean", min_peers=min_peers)
    out["ind_ret_12_2"] = _peer_stat(frame, "ret_12_2", how="mean", min_peers=min_peers)
    out["ind_rel_mkt_12m"] = ind_12m - universe_12m
    out["stk_rel_ind_12m"] = frame["ret_12m"] - ind_12m
    out["ind_breadth"] = _peer_stat(frame, "above_ma200", how="mean", min_peers=min_peers)
    return out


# --------------------------------------------------------------------------- fundamentals
FIRM_METRICS = ("rev_growth", "capex_growth", "margin_chg")
_CONCEPTS = ("revenue", "capex", "operating_income")


def _facts_to_long(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Accept the SEC long facts table (ticker, concept, period_end, value, filed) or the wide
    quarterly table (ticker, period_end, available_date, revenue, ...). Returns long
    ticker, concept, period_end, value, filed. With the long table each number keeps its own
    filing date; the wide table only has one date per row (the latest of all its numbers)."""
    if "concept" in fundamentals.columns:
        long = fundamentals.loc[fundamentals["concept"].isin(_CONCEPTS), ["ticker", "concept", "period_end", "value", "filed"]].copy()
    else:
        cols = [c for c in _CONCEPTS if c in fundamentals.columns]
        long = fundamentals.melt(
            id_vars=["ticker", "period_end", "available_date"], value_vars=cols, var_name="concept", value_name="value"
        ).rename(columns={"available_date": "filed"})
    long["ticker"] = long["ticker"].astype(str)
    long["period_end"] = pd.to_datetime(long["period_end"])
    long["filed"] = pd.to_datetime(long["filed"])
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.dropna(subset=["period_end", "filed", "value"])
    return long.sort_values(["ticker", "concept", "period_end", "filed"]).drop_duplicates(
        ["ticker", "concept", "period_end"], keep="first"
    )


def compute_firm_ttm_metrics(fundamentals: pd.DataFrame) -> pd.DataFrame:
    """Per company and fiscal quarter: TTM revenue growth, TTM capex growth and the change in
    TTM operating margin, each with the date it became public.

    Input: SEC fundamentals (long facts or wide quarterly table; discrete quarters).
    Output: ticker, period_end, metric, value, available_date, where available_date is the
    latest filing date among the (up to) 8 quarters of every number the metric uses.
    """
    long = _facts_to_long(fundamentals)
    values = long.pivot_table(index=["ticker", "period_end"], columns="concept", values="value", aggfunc="first")
    filed = long.assign(days=(long["filed"] - _EPOCH).dt.days.astype("float64")).pivot_table(
        index=["ticker", "period_end"], columns="concept", values="days", aggfunc="first"
    )
    for c in _CONCEPTS:
        if c not in values.columns:
            values[c] = np.nan
            filed[c] = np.nan
    values["capex"] = values["capex"].abs()
    results = []
    for ticker in values.index.get_level_values(0).unique():
        v = values.loc[ticker].sort_index()
        f = filed.loc[ticker].reindex(v.index)
        ends = pd.Series(v.index, index=v.index)
        contiguous = (ends - ends.shift(3)).dt.days.between(240, 300)
        yoy_ok = (ends - ends.shift(4)).dt.days.between(350, 380)
        ttm, ttm_filed = {}, {}
        for c in _CONCEPTS:
            ttm[c] = v[c].rolling(4, min_periods=4).sum().where(contiguous)
            last4 = f[c].rolling(4, min_periods=4).max()
            ttm_filed[c] = pd.Series(np.fmax(last4.to_numpy(), last4.shift(4).to_numpy()), index=v.index)
        rev_prev = ttm["revenue"].shift(4)
        capex_prev = ttm["capex"].shift(4)
        margin = ttm["operating_income"] / ttm["revenue"].where(ttm["revenue"] > 0)
        metrics = {
            "rev_growth": ((ttm["revenue"] / rev_prev.where(rev_prev > 0) - 1.0).where(yoy_ok).clip(-0.9, 5.0),
                           ttm_filed["revenue"]),
            "capex_growth": ((ttm["capex"] / capex_prev.where(capex_prev > 0) - 1.0).where(yoy_ok).clip(-0.95, 10.0),
                             ttm_filed["capex"]),
            "margin_chg": ((margin - margin.shift(4)).where(yoy_ok).clip(-1.0, 1.0),
                           pd.Series(np.fmax(ttm_filed["revenue"].to_numpy(), ttm_filed["operating_income"].to_numpy()),
                                     index=v.index)),
        }
        for name, (val, avail) in metrics.items():
            part = pd.DataFrame({"ticker": ticker, "period_end": v.index, "metric": name,
                                 "value": val.to_numpy(), "avail_days": avail.to_numpy()})
            results.append(part.dropna(subset=["value", "avail_days"]))
    if not results:
        return pd.DataFrame(columns=["ticker", "period_end", "metric", "value", "available_date"])
    out = pd.concat(results, ignore_index=True)
    out["available_date"] = _EPOCH + pd.to_timedelta(out.pop("avail_days"), unit="D")
    return out


def attach_latest_filing(
    metrics: pd.DataFrame, grid: pd.DataFrame, *, max_age_days: int = 200
) -> pd.DataFrame:
    """For each (ticker, date) in ``grid`` and each metric, the value of the most recent fiscal
    quarter that was already public on ``date``. Values whose quarter ended more than
    ``max_age_days`` before ``date`` are treated as stale and left missing."""
    out = grid.loc[:, ["ticker", "date"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    out["ticker"] = out["ticker"].astype(str)
    for name in FIRM_METRICS:
        m = metrics.loc[metrics["metric"] == name, ["ticker", "period_end", "value", "available_date"]]
        if m.empty:
            out[name] = np.nan
            continue
        # A later-filed row can belong to an older quarter (late first report). Keep, for each
        # filing date, only quarters newer than anything already public.
        m = m.sort_values(["ticker", "available_date", "period_end"])
        m = m.loc[m["period_end"] >= m.groupby("ticker")["period_end"].cummax()]
        left = out.loc[:, ["ticker", "date"]].assign(_order=np.arange(len(out))).sort_values("date")
        merged = pd.merge_asof(
            left, m.sort_values("available_date"), left_on="date", right_on="available_date",
            by="ticker", direction="backward",
        ).sort_values("_order")
        stale = (merged["date"] - merged["period_end"]).dt.days > max_age_days
        out[name] = merged["value"].where(~stale).to_numpy()
    return out


def compute_industry_fundamentals(
    fundamentals: pd.DataFrame,
    industries: pd.DataFrame,
    month_ends: pd.DatetimeIndex,
    *,
    min_peers: int = 5,
    max_age_days: int = 200,
) -> pd.DataFrame:
    metrics = compute_firm_ttm_metrics(fundamentals)
    tickers = industries["ticker"].astype(str).unique()
    grid = pd.MultiIndex.from_product([tickers, month_ends], names=["ticker", "date"]).to_frame(index=False)
    firm = attach_latest_filing(metrics, grid, max_age_days=max_age_days)
    frame = firm.merge(industries[["ticker", "ff12", "ff49"]], on="ticker", how="left").reset_index(drop=True)
    out = frame.loc[:, ["ticker", "date"]].copy()
    out["ind_rev_growth_yoy"] = _peer_stat(frame, "rev_growth", how="median", min_peers=min_peers)
    out["ind_capex_growth_yoy"] = _peer_stat(frame, "capex_growth", how="median", min_peers=min_peers)
    out["ind_margin_chg_yoy"] = _peer_stat(frame, "margin_chg", how="median", min_peers=min_peers)
    out["firm_rev_growth_vs_ind"] = frame["rev_growth"] - out["ind_rev_growth_yoy"]
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    out["ind_rev_growth_accel"] = out["ind_rev_growth_yoy"] - out.groupby("ticker")["ind_rev_growth_yoy"].shift(3)
    return out


# --------------------------------------------------------------------------- build
def build_industry_features(
    price_panel: pd.DataFrame,
    fundamentals: pd.DataFrame,
    sic_table: pd.DataFrame,
    *,
    ff49_ranges: pd.DataFrame | None = None,
    min_peers: int = 5,
    start_date: str | None = None,
) -> pd.DataFrame:
    """One row per (ticker, month end) with INDUSTRY_FEATURE_COLUMNS, plus ff12/ff49 labels."""
    industries = assign_industries(sic_table, ff49_ranges)
    industries = industries.dropna(subset=["ff12"])
    panel = price_panel.loc[price_panel["ticker"].astype(str).isin(set(industries["ticker"]))]
    monthly = compute_stock_month_returns(panel)
    momentum = compute_industry_momentum(monthly, industries, min_peers=min_peers)
    month_ends = pd.DatetimeIndex(sorted(monthly["date"].unique()))
    fundamentals_part = compute_industry_fundamentals(
        fundamentals, industries, month_ends, min_peers=min_peers
    )
    out = momentum.merge(fundamentals_part, on=["ticker", "date"], how="outer")
    out = out.merge(industries[["ticker", "sic", "ff12", "ff49"]], on="ticker", how="left")
    if start_date is not None:
        out = out.loc[out["date"] >= pd.Timestamp(start_date)]
    out = out.dropna(subset=INDUSTRY_FEATURE_COLUMNS, how="all")
    ordered = ["ticker", "date", *INDUSTRY_FEATURE_COLUMNS, "sic", "ff12", "ff49"]
    return out.loc[:, ordered].sort_values(["date", "ticker"]).reset_index(drop=True)


def load_industry_features(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["date"])
    frame["ticker"] = frame["ticker"].astype(str)
    return frame
