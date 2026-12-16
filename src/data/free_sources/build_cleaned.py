"""Turn the raw free downloads (data/raw/free) into model-ready tables (data/cleaned_free).

The output uses the same layout as data/cleaned so the existing preprocessing runs unchanged:
- fundamental.csv: ticker, date, ratio columns. ``date`` is the SEC filing date (the day the
  numbers became public), so no publish lag is needed for this file.
- economics.csv: date (quarter ends), the 13 macro levels the v2 feature set expects, each as
  known on that date (first-release values when FRED_API_KEY was set, else lagged by release delay).
- no technical.csv: the v2 preprocessor builds price features from the price file.
- data/raw/free/spy_daily.csv: SPY benchmark for the evaluator (Ticker,Date,Adj. Close).
- story.csv.gz: one row per FinBERT-scored FNSPID headline in the old story layout (needs
  scripts/score_news_finbert.py first). FNSPID stops in 2023, so later quarters have no news.
- data/raw/free/us-shareprices-daily.csv: Ticker;Date;Adj. Close (semicolon, like SimFin) for
  the datamodule's return targets.

Survivorship: per-ticker rows are kept only for quarters in which the ticker was an S&P 500
member, so the universe on each date is the index as it was then.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.free_sources import sp500_membership

EPS = 1e-12


# ---------------------------------------------------------------- helpers

def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.astype(float)
    return a.astype(float) / b.where(b.abs() > EPS)


def membership_mask(frame: pd.DataFrame, intervals: pd.DataFrame, today: str | None = None) -> pd.Series:
    """True where (ticker, calendar quarter of date) falls inside a membership interval."""
    today = today or pd.Timestamp.today().strftime("%Y-%m-%d")
    iv = intervals.copy()
    iv.loc[iv["in_latest_snapshot"].astype(str).str.lower() == "true", "end_date"] = today
    iv["start_q"] = pd.to_datetime(iv["start_date"]).dt.to_period("Q")
    iv["end_q"] = pd.to_datetime(iv["end_date"]).dt.to_period("Q")
    quarters = pd.to_datetime(frame["date"]).dt.to_period("Q")
    keep = pd.Series(False, index=frame.index)
    for ticker, grp in iv.groupby("ticker"):
        rows = frame["ticker"].eq(ticker)
        if not rows.any():
            continue
        q = quarters[rows]
        inside = pd.Series(False, index=q.index)
        for start_q, end_q in zip(grp["start_q"], grp["end_q"]):
            inside |= (q >= start_q) & (q <= end_q)
        keep.loc[inside.index] = inside
    return keep


def load_prices(prices_dir: Path) -> pd.DataFrame:
    files = sorted(Path(prices_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No price files in {prices_dir}. Run the prices download first.")
    frame = pd.concat((pd.read_csv(f, usecols=lambda c: c in {"Ticker", "Date", "Adj. Close", "Close"}) for f in files), ignore_index=True)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.dropna(subset=["Adj. Close"]).sort_values(["Ticker", "Date"]).reset_index(drop=True)


# ---------------------------------------------------------------- fundamentals

FLOW_TTM = [
    "revenue", "cost_of_revenue", "gross_profit", "operating_income", "net_income", "depreciation",
    "operating_cash_flow", "capex", "buybacks", "rd_expense",
]


def _ttm(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("period_end").copy()
    ends = pd.to_datetime(group["period_end"])
    span_ok = (ends - ends.shift(3)).dt.days.between(250, 300)
    for col in FLOW_TTM:
        if col not in group.columns:
            group[col] = np.nan
        rolled = group[col].rolling(4, min_periods=4).sum()
        group[f"{col}_ttm"] = rolled.where(span_ok)
    yoy_ok = (ends - ends.shift(4)).dt.days.between(340, 390)
    for col in ["revenue_ttm", "net_income_ttm"]:
        group[f"{col}_lag4"] = group[col].shift(4).where(yoy_ok)
    for col in ["total_assets", "current_assets", "current_liabilities", "long_term_debt", "diluted_shares", "gross_profit_ttm", "revenue_ttm", "operating_cash_flow_ttm"]:
        if col not in group.columns:
            group[col] = np.nan
        group[f"{col}_prev"] = group[col].shift(4).where(yoy_ok)
    return group


def fundamental_features(wide: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """SEC quarterly wide table + prices -> one row per filing with the classic ratios."""
    frame = wide.copy()
    if "gross_profit" not in frame.columns:
        frame["gross_profit"] = np.nan
    if "cost_of_revenue" in frame.columns:
        frame["gross_profit"] = frame["gross_profit"].fillna(frame["revenue"] - frame["cost_of_revenue"])
    frame = pd.concat([_ttm(grp) for _, grp in frame.groupby("ticker", sort=False)], ignore_index=True)
    frame = frame.dropna(subset=["available_date"])
    frame["available_date"] = pd.to_datetime(frame["available_date"])

    # Raw (unadjusted) close on the filing date x shares as reported -> market cap at that time.
    px = prices.loc[:, ["Ticker", "Date", "Close" if "Close" in prices.columns else "Adj. Close"]].rename(
        columns={"Ticker": "ticker", "Date": "available_date"})
    px.columns = ["ticker", "available_date", "close"]
    frame = pd.merge_asof(
        frame.sort_values("available_date"), px.sort_values("available_date"),
        on="available_date", by="ticker", direction="backward", tolerance=pd.Timedelta(days=7),
    )
    mcap = frame["close"] * frame.get("diluted_shares")
    rev, ni = frame["revenue_ttm"], frame["net_income_ttm"]
    ta = frame.get("total_assets")
    ebit = frame["operating_income_ttm"]
    out = pd.DataFrame({"ticker": frame["ticker"], "date": frame["available_date"].dt.strftime("%Y-%m-%d")})
    out["gross_margin"] = _safe_div(frame["gross_profit_ttm"], rev)
    out["net_margin"] = _safe_div(ni, rev)
    out["roa"] = _safe_div(ni, ta)
    out["asset_turnover"] = _safe_div(rev, ta)
    out["current_ratio"] = _safe_div(frame.get("current_assets"), frame.get("current_liabilities"))
    out["debt_to_equity"] = _safe_div(frame.get("total_liabilities"), frame.get("equity"))
    out["fcf_yield"] = _safe_div(frame["operating_cash_flow_ttm"] - frame["capex_ttm"].fillna(0), mcap)
    out["revenue_growth_yoy"] = _safe_div(rev, frame["revenue_ttm_lag4"]) - 1
    # Net-income growth (quarterly EPS for Q4 isn't reported separately, so TTM EPS is unreliable).
    out["eps_growth_yoy"] = _safe_div(ni - frame["net_income_ttm_lag4"], frame["net_income_ttm_lag4"].abs())
    out["rd_intensity"] = _safe_div(frame["rd_expense_ttm"], rev)
    out["capex_to_sales"] = _safe_div(frame["capex_ttm"], rev)
    out["pe_ratio"] = _safe_div(mcap, ni)
    out["ps_ratio"] = _safe_div(mcap, rev)
    ev = mcap + frame.get("long_term_debt").fillna(0) - frame.get("cash").fillna(0)
    ebitda = ebit + frame["depreciation_ttm"].fillna(0)
    out["ev_ebitda"] = _safe_div(ev, ebitda)
    out["buyback_yield"] = _safe_div(frame["buybacks_ttm"], mcap)
    out["log_market_cap"] = np.log(mcap.where(mcap > 0))
    wc = frame.get("current_assets") - frame.get("current_liabilities")
    out["altman_zscore"] = (
        1.2 * _safe_div(wc, ta) + 1.4 * _safe_div(frame.get("retained_earnings"), ta)
        + 3.3 * _safe_div(ebit, ta) + 0.6 * _safe_div(mcap, frame.get("total_liabilities"))
        + 1.0 * _safe_div(rev, ta)
    )
    # Piotroski F-score (9 binary signals vs the same quarter a year earlier).
    roa_prev = _safe_div(frame["net_income_ttm_lag4"], frame["total_assets_prev"])
    lev = _safe_div(frame.get("long_term_debt"), ta)
    lev_prev = _safe_div(frame["long_term_debt_prev"], frame["total_assets_prev"])
    cr_prev = _safe_div(frame["current_assets_prev"], frame["current_liabilities_prev"])
    gm_prev = _safe_div(frame["gross_profit_ttm_prev"], frame["revenue_ttm_prev"])
    at_prev = _safe_div(frame["revenue_ttm_prev"], frame["total_assets_prev"])
    signals = pd.DataFrame({
        "roa_pos": out["roa"] > 0,
        "cfo_pos": frame["operating_cash_flow_ttm"] > 0,
        "roa_up": out["roa"] > roa_prev,
        "accrual": frame["operating_cash_flow_ttm"] > ni,
        "lev_down": lev.fillna(0) <= lev_prev.fillna(0),
        "cr_up": out["current_ratio"] > cr_prev,
        "no_dilution": frame.get("diluted_shares") <= frame["diluted_shares_prev"] * 1.005,
        "gm_up": out["gross_margin"] > gm_prev,
        "at_up": out["asset_turnover"] > at_prev,
    })
    needed = frame[["net_income_ttm_lag4", "total_assets_prev"]].notna().all(axis=1) & rev.notna()
    out["piotroski_fscore"] = signals.sum(axis=1).astype(float).where(needed)
    out = out.replace([np.inf, -np.inf], np.nan)
    feature_cols = [c for c in out.columns if c not in ("ticker", "date")]
    out = out.dropna(subset=feature_cols, how="all")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------- technicals

def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.where(loss > 0))


def technical_features(prices: pd.DataFrame, market_ticker: str | None = None) -> pd.DataFrame:
    """Month-end, scale-free price features per ticker (no raw price levels)."""
    rows = []
    market_ret = None
    if market_ticker and market_ticker in set(prices["Ticker"]):
        m = prices.loc[prices["Ticker"] == market_ticker].set_index("Date")["Adj. Close"]
        market_ret = m.pct_change()
    for ticker, grp in prices.groupby("Ticker"):
        p = grp.set_index("Date")["Adj. Close"].astype(float)
        p = p[~p.index.duplicated()]
        if len(p) < 70:
            continue
        r = p.pct_change()
        feats = pd.DataFrame(index=p.index)
        feats["tech_ret_1m"] = p / p.shift(21) - 1
        feats["tech_ret_3m"] = p / p.shift(63) - 1
        feats["tech_ret_6m"] = p / p.shift(126) - 1
        feats["tech_mom_12_1"] = p.shift(21) / p.shift(252) - 1
        feats["tech_dist_52w_high"] = p / p.rolling(252, min_periods=126).max() - 1
        feats["tech_vol_63d"] = r.rolling(63, min_periods=40).std() * np.sqrt(252)
        sma50 = p.rolling(50, min_periods=40).mean()
        sma200 = p.rolling(200, min_periods=150).mean()
        feats["tech_price_to_sma50"] = p / sma50 - 1
        feats["tech_sma50_to_sma200"] = sma50 / sma200 - 1
        feats["tech_rsi_14"] = _rsi(p, 14)
        if market_ret is not None:
            aligned = pd.concat([r, market_ret], axis=1, join="inner").dropna()
            cov = aligned.iloc[:, 0].rolling(252, min_periods=126).cov(aligned.iloc[:, 1])
            var = aligned.iloc[:, 1].rolling(252, min_periods=126).var()
            feats["tech_beta_252d"] = (cov / var).reindex(feats.index)
        month_end = feats.groupby(feats.index.to_period("M")).tail(1)
        month_end = month_end.assign(ticker=ticker, date=month_end.index.to_period("M").to_timestamp("M").strftime("%Y-%m-%d"))
        rows.append(month_end.reset_index(drop=True))
    out = pd.concat(rows, ignore_index=True)
    cols = ["ticker", "date"] + [c for c in out.columns if c.startswith("tech_")]
    return out.loc[:, cols].dropna(subset=["tech_ret_3m"])


# ---------------------------------------------------------------- macro

# FRED id -> (column name, transform) in the layout the v2 feature set expects
# (raw levels; v2 computes year-over-year changes itself). "yoy_pct" = 12-month % change.
# Market-stress series (VIX, spreads) go into sentiment.csv via scripts/build_fear_greed.py.
MACRO_COLUMNS = {
    "GDPC1": ("econ_real_gdp", "level"),
    "RSAFS": ("econ_retail_sales", "level"),
    "PAYEMS": ("econ_total_nonfarm_payroll", "level"),
    "INDPRO": ("econ_industrial_production_total_index", "level"),
    "HOUST": ("econ_housing_starts_total_units", "level"),
    "RMFSL": ("econ_retail_money_funds", "level"),
    "ICSA": ("econ_initial_claims", "level"),
    "FEDFUNDS": ("econ_federal_funds_rate", "level"),
    "UNRATE": ("econ_unemployment_rate", "level"),
    "CPIAUCSL": ("econ_inflation_rate", "yoy_pct"),
    "UMCSENT": ("econ_consumer_sentiment", "level"),
    "RECPROUSM156N": ("econ_smoothed_us_recession_probabilities", "level"),
    "MORTGAGE30US": ("econ_mortgage_30y_fixed_average", "level"),
}
# Release delay used when no first-release (ALFRED) file exists.
DEFAULT_RELEASE_LAG_DAYS = {"GDPC1": 60, "UMCSENT": 0, "RECPROUSM156N": 35}
MONTHLY_LAG_DAYS = 30


def _known_series(free_dir: Path, series_id: str) -> pd.Series | None:
    """Values indexed by the date they became known, including the transform."""
    latest_path = free_dir / "fred" / f"{series_id}.csv"
    first_path = free_dir / "fred_first_release" / f"{series_id}.csv"
    if not latest_path.is_file():
        return None
    _, transform = MACRO_COLUMNS[series_id]
    if first_path.is_file():
        data = pd.read_csv(first_path)
        obs = pd.to_datetime(data["date"])
        values = pd.Series(data["value"].astype(float).values, index=obs)
        known_at = pd.Series(pd.to_datetime(data["realtime_start"]).values, index=obs)
    else:
        data = pd.read_csv(latest_path)
        obs = pd.to_datetime(data["date"])
        values = pd.Series(data["value"].astype(float).values, index=obs)
        freq_days = obs.diff().dt.days.median() if len(obs) > 2 else 1
        if freq_days <= 7:
            lag = 1  # daily/weekly market data: usable the next day
        else:
            lag = DEFAULT_RELEASE_LAG_DAYS.get(series_id, MONTHLY_LAG_DAYS) + int(freq_days)
        known_at = pd.Series((obs + pd.Timedelta(days=lag)).values, index=obs)
    if transform == "yoy_pct":
        yearly = values.resample("D").last().ffill()
        prev = yearly.reindex(values.index - pd.DateOffset(years=1))
        values = pd.Series(100 * (values.values / prev.values - 1), index=values.index)
    result = pd.Series(values.values, index=pd.DatetimeIndex(known_at.values)).dropna()
    return result[~result.index.duplicated(keep="last")].sort_index()


def economics_features(free_dir: Path, start: str = "2000-01-01", end: str | None = None) -> pd.DataFrame:
    """One row per calendar quarter end with each value as it was known on that date.

    Values are already dated by availability, so run preprocessing with
    economics_publish_lag_days=0.
    """
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    month_ends = pd.date_range(start, end, freq="QE")
    out = pd.DataFrame({"date": month_ends})
    for series_id, (column, _) in MACRO_COLUMNS.items():
        known = _known_series(free_dir, series_id)
        if known is None or known.empty:
            continue
        out[column] = known.reindex(known.index.union(month_ends)).ffill().reindex(month_ends).values
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out


# ---------------------------------------------------------------- driver

def build(free_dir: Path, out_dir: Path, start: str = "2009-01-01", market_ticker: str = "SPY") -> dict[str, int]:
    free_dir, out_dir = Path(free_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    intervals = sp500_membership.load(free_dir)
    prices = load_prices(free_dir / "prices")
    counts: dict[str, int] = {}

    # Price file for return targets (semicolon, SimFin layout).
    price_out = free_dir / "us-shareprices-daily.csv"
    prices.loc[prices["Ticker"] != market_ticker, ["Ticker", "Date", "Adj. Close"]].assign(
        Date=lambda f: f["Date"].dt.strftime("%Y-%m-%d")
    ).to_csv(price_out, sep=";", index=False)
    counts["price_rows"] = int((prices["Ticker"] != market_ticker).sum())

    wide_path = free_dir / "fundamentals_quarterly.csv"
    fundamentals = fundamental_features(pd.read_csv(wide_path, dtype={"ticker": str}), prices)
    fundamentals = fundamentals.loc[fundamentals["date"] >= start]
    fundamentals = fundamentals.loc[membership_mask(fundamentals, intervals)]
    fundamentals.to_csv(out_dir / "fundamental.csv", index=False)
    counts["fundamental_rows"] = len(fundamentals)

    # Price-based features are built by the v2 preprocessor from the price file, so no
    # technical.csv is written (technical_features() is kept for other uses).
    spy = prices.loc[prices["Ticker"] == market_ticker, ["Ticker", "Date", "Adj. Close"]]
    if not spy.empty:
        spy.assign(Date=spy["Date"].dt.strftime("%Y-%m-%d")).to_csv(free_dir / "spy_daily.csv", index=False)
        counts["spy_rows"] = len(spy)

    economics = economics_features(free_dir, start=start)
    economics.to_csv(out_dir / "economics.csv", index=False)
    counts["economics_rows"] = len(economics)

    story = story_rows(free_dir / "news_scored.csv.gz", start=start)
    story = story.loc[membership_mask(story, intervals)] if not story.empty else story
    story.to_csv(out_dir / "story.csv.gz", index=False)
    counts["story_rows"] = len(story)
    return counts


STORY_COLUMNS = ["ticker", "date", "ticker_sentiment_score", "overall_sentiment_score",
                 "ticker_relevance_score", "ticker_sentiment_label", "topics_json"]


def story_rows(scored_path: Path, start: str | None = None) -> pd.DataFrame:
    """FinBERT-scored headlines -> rows in the old Alpha Vantage story layout.

    ``date`` is the publication day + 1, so a headline is only used from the next day.
    Missing scored file -> empty table (news simply absent).
    """
    if not Path(scored_path).is_file():
        return pd.DataFrame(columns=STORY_COLUMNS)
    news = pd.read_csv(scored_path)
    score = news["score_adj"] if "score_adj" in news.columns else news["p_positive"] - news["p_negative"]
    label = news[["p_positive", "p_negative", "p_neutral"]].idxmax(axis=1).map(
        {"p_positive": "Bullish", "p_negative": "Bearish", "p_neutral": "Neutral"})
    out = pd.DataFrame({
        "ticker": news["ticker"].astype(str),
        "date": (pd.to_datetime(news["published_at"]).dt.normalize() + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"),
        "ticker_sentiment_score": score.round(4),
        "overall_sentiment_score": score.round(4),
        "ticker_relevance_score": 1.0,
        "ticker_sentiment_label": label,
        "topics_json": "[]",
    })
    if start:
        out = out.loc[out["date"] >= start]
    return out.reset_index(drop=True)
