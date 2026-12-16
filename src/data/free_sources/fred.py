"""Macro and market-stress series from FRED (St. Louis Fed).

Two modes:
- No key: downloads the latest values from fredgraph.csv (same as the FRED website download).
  Fine for market series (VIX, yields, spreads) that are never revised.
- With FRED_API_KEY (free at fred.stlouisfed.org > My Account > API Keys): also downloads
  ALFRED first-release values ("initial release only") for revised series such as GDP, CPI
  and payrolls, saved with the date each value was first published. That removes the macro
  look-ahead. Files: fred/<ID>.csv (latest) and fred_first_release/<ID>.csv.

Output per series: data/raw/free/fred/<SERIES_ID>.csv with columns date,value.
First-release files have date,value,realtime_start (= publication date).
"""

from __future__ import annotations

import io
import urllib.parse
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import NotFoundError, RateLimiter, fetch_bytes, fetch_json, get_secret

# fred.stlouisfed.org silently stalls on unfamiliar User-Agents; the stock urllib one works.
FRED_HEADERS = {"User-Agent": "Python-urllib/3"}
FREDGRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
API_URL = "https://api.stlouisfed.org/fred/series/observations"

# Series id -> short description. Revised series get first-release files when a key is set.
DEFAULT_SERIES: dict[str, str] = {
    # Market stress / fear & greed inputs (daily, not revised)
    "VIXCLS": "CBOE VIX",
    "BAMLH0A0HYM2": "ICE BofA US high-yield OAS",
    "BAA10Y": "Moody's Baa yield minus 10y Treasury",
    "DGS10": "10-year Treasury yield",
    "DGS2": "2-year Treasury yield",
    "DGS3MO": "3-month Treasury yield",
    "T10Y2Y": "10y minus 2y Treasury spread",
    "DCOILWTICO": "WTI crude oil price",
    "DTWEXBGS": "Broad US dollar index",
    "FEDFUNDS": "Effective fed funds rate",
    "MORTGAGE30US": "30-year mortgage rate",
    # Economy (revised; first release matters)
    "GDPC1": "Real GDP",
    "CPIAUCSL": "CPI, all items",
    "CPILFESL": "Core CPI",
    "PCEPI": "PCE price index",
    "UNRATE": "Unemployment rate",
    "PAYEMS": "Nonfarm payrolls",
    "ICSA": "Initial jobless claims",
    "INDPRO": "Industrial production",
    "RSAFS": "Retail sales",
    "HOUST": "Housing starts",
    "UMCSENT": "UMich consumer sentiment",
    "M2SL": "M2 money stock",
    "RMFSL": "Retail money market funds",
    "RECPROUSM156N": "Smoothed US recession probabilities",
}
REVISED_SERIES = {"GDPC1", "CPIAUCSL", "CPILFESL", "PCEPI", "UNRATE", "PAYEMS", "ICSA", "INDPRO", "RSAFS", "HOUST", "UMCSENT", "M2SL", "RMFSL", "RECPROUSM156N"}


def parse_fredgraph(text: str, series_id: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    date_col = next((c for c in frame.columns if c.lower() in ("date", "observation_date")), frame.columns[0])
    value_col = series_id if series_id in frame.columns else frame.columns[-1]
    out = pd.DataFrame({"date": pd.to_datetime(frame[date_col]), "value": pd.to_numeric(frame[value_col], errors="coerce")})
    out = out.dropna(subset=["value"])
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.reset_index(drop=True)


def parse_first_release(payload: dict) -> pd.DataFrame:
    rows = payload.get("observations", [])
    if not rows:
        return pd.DataFrame(columns=["date", "value", "realtime_start"])
    frame = pd.DataFrame(rows)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"]).loc[:, ["date", "value", "realtime_start"]]
    return frame.sort_values("date").drop_duplicates("date", keep="first").reset_index(drop=True)


def download(
    out_dir: Path,
    series: list[str] | None = None,
    start_date: str = "1990-01-01",
    env_file: str | Path | None = None,
) -> dict[str, int]:
    series_ids = series or list(DEFAULT_SERIES)
    latest_dir = Path(out_dir) / "fred"
    first_dir = Path(out_dir) / "fred_first_release"
    latest_dir.mkdir(parents=True, exist_ok=True)
    api_key = get_secret("FRED_API_KEY", env_file)
    limiter = RateLimiter(0.6)  # FRED API allows 120 requests/minute
    counts = {"saved": 0, "first_release": 0, "not_found": 0}
    for series_id in series_ids:
        limiter.wait()
        query = urllib.parse.urlencode({"id": series_id, "cosd": start_date})
        try:
            latest = parse_fredgraph(fetch_bytes(f"{FREDGRAPH_URL}?{query}", headers=FRED_HEADERS, timeout=30).decode("utf-8"), series_id)
        except NotFoundError:
            counts["not_found"] += 1
            print(f"  {series_id}: not found on FRED")
            continue
        latest.to_csv(latest_dir / f"{series_id}.csv", index=False)
        counts["saved"] += 1
        note = f"{len(latest)} values {latest['date'].iloc[0]} to {latest['date'].iloc[-1]}" if len(latest) else "no values"
        if api_key and series_id in REVISED_SERIES:
            limiter.wait()
            params = urllib.parse.urlencode({
                "series_id": series_id,
                "api_key": api_key,
                "file_type": "json",
                "observation_start": start_date,
                "realtime_start": "1776-07-04",
                "realtime_end": "9999-12-31",
                "output_type": 4,  # initial release only
            })
            first = parse_first_release(fetch_json(f"{API_URL}?{params}", headers=FRED_HEADERS, timeout=30))
            first_dir.mkdir(parents=True, exist_ok=True)
            first.to_csv(first_dir / f"{series_id}.csv", index=False)
            counts["first_release"] += 1
            note += f"; first release: {len(first)} values"
        print(f"  {series_id}: {note}")
    if not api_key:
        print("  (No FRED_API_KEY: skipped first-release values. Macro features should then be lagged by the release delay.)")
    return counts
