"""Historical S&P 500 membership (free, GitHub: hanshof/sp500_constituents, MIT licence).

The source CSV has one row per date on which the index changed: ``date,tickers`` where
``tickers`` is a comma-separated list of every member on that date. We turn it into
membership intervals (one row per ticker per continuous stretch in the index), which is
small and easy to query: "was X in the S&P 500 on date d?".

Note: tickers are as of the date (e.g. FB before 2022, META after). A ticker symbol can be
reused by a different company years later; check odd price histories by hand.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import fetch_bytes

SOURCE_URL = (
    "https://raw.githubusercontent.com/hanshof/sp500_constituents/main/"
    "sp_500_historical_components.csv"
)


def download_raw(url: str = SOURCE_URL) -> pd.DataFrame:
    return parse_raw(fetch_bytes(url).decode("utf-8"))


def parse_raw(text: str) -> pd.DataFrame:
    frame = pd.read_csv(io.StringIO(text))
    if not {"date", "tickers"}.issubset(frame.columns):
        raise ValueError(f"Unexpected membership columns: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def to_intervals(raw: pd.DataFrame, as_of: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """Snapshot rows -> intervals with columns ticker, start_date, end_date.

    ``end_date`` is the last date the ticker was still a member (inclusive). For tickers
    still in the last snapshot it is ``as_of`` (default: the last snapshot date), and
    ``in_latest_snapshot`` is True.
    """
    snapshots = [
        (row.date, {t.strip() for t in str(row.tickers).split(",") if t.strip()})
        for row in raw.itertuples(index=False)
    ]
    if not snapshots:
        return pd.DataFrame(columns=["ticker", "start_date", "end_date", "in_latest_snapshot"])
    last_date = snapshots[-1][0]
    as_of_ts = pd.Timestamp(as_of) if as_of is not None else last_date

    open_since: dict[str, pd.Timestamp] = {}
    rows: list[dict[str, object]] = []
    for date, members in snapshots:
        for ticker in list(open_since):
            if ticker not in members:
                # Left the index: last member day is the day before this snapshot.
                rows.append(
                    {
                        "ticker": ticker,
                        "start_date": open_since.pop(ticker),
                        "end_date": date - pd.Timedelta(days=1),
                        "in_latest_snapshot": False,
                    }
                )
        for ticker in members:
            open_since.setdefault(ticker, date)
    for ticker, start in open_since.items():
        rows.append(
            {"ticker": ticker, "start_date": start, "end_date": as_of_ts, "in_latest_snapshot": True}
        )
    intervals = pd.DataFrame(rows).sort_values(["ticker", "start_date"]).reset_index(drop=True)
    intervals["start_date"] = pd.to_datetime(intervals["start_date"]).dt.strftime("%Y-%m-%d")
    intervals["end_date"] = pd.to_datetime(intervals["end_date"]).dt.strftime("%Y-%m-%d")
    return intervals


def members_on(intervals: pd.DataFrame, date: str | pd.Timestamp) -> list[str]:
    day = pd.Timestamp(date).strftime("%Y-%m-%d")
    mask = (intervals["start_date"] <= day) & (intervals["end_date"] >= day)
    return sorted(intervals.loc[mask, "ticker"].unique())


def tickers_between(intervals: pd.DataFrame, start: str, end: str) -> list[str]:
    """Every ticker that was a member at any point in [start, end]."""
    start_s = pd.Timestamp(start).strftime("%Y-%m-%d")
    end_s = pd.Timestamp(end).strftime("%Y-%m-%d")
    mask = (intervals["end_date"] >= start_s) & (intervals["start_date"] <= end_s)
    return sorted(intervals.loc[mask, "ticker"].unique())


def save(intervals: pd.DataFrame, raw: pd.DataFrame, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_out = raw.copy()
    raw_out["date"] = raw_out["date"].dt.strftime("%Y-%m-%d")
    raw_out.to_csv(out_dir / "sp500_membership_snapshots.csv", index=False)
    path = out_dir / "sp500_membership.csv"
    intervals.to_csv(path, index=False)
    return path


def load(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "sp500_membership.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_free_data.py membership")
    return pd.read_csv(path, dtype={"ticker": str, "start_date": str, "end_date": str})
