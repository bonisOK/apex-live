"""Fallback daily prices from Yahoo Finance via the ``yfinance`` package (free, no key).

Used for tickers beyond Tiingo's free 500-unique-tickers-per-month cap. Yahoo has no history
for most delisted companies, so Tiingo stays the main source. Output files have the same
layout as the Tiingo ones (data/raw/free/prices/<TICKER>.csv), so everything downstream is
the same. Install with ``pip install yfinance``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def to_yahoo_symbol(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def normalise(ticker: str, frame: pd.DataFrame) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["Ticker", "Date", "Adj. Close", "Close", "Open", "High", "Low", "Volume"])
    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.droplevel(-1, axis=1) if frame.columns.nlevels > 1 else frame
    frame = frame.reset_index().rename(columns={"Adj Close": "Adj. Close"})
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    out = pd.DataFrame({"Ticker": ticker, "Date": pd.to_datetime(frame[date_col]).dt.strftime("%Y-%m-%d")})
    for col in ["Adj. Close", "Close", "Open", "High", "Low", "Volume"]:
        if col in frame.columns:
            out[col] = frame[col].values
    return out.dropna(subset=["Adj. Close"]).drop_duplicates("Date").reset_index(drop=True)


def download(tickers: list[str], out_dir: Path, start_date: str = "1996-01-01") -> dict[str, int]:
    import yfinance as yf

    prices_dir = Path(out_dir) / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)
    status_path = Path(out_dir) / "prices_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {}
    counts = {"saved": 0, "already_had": 0, "not_found": 0}
    for ticker in tickers:
        path = prices_dir / f"{ticker}.csv"
        if path.is_file():
            counts["already_had"] += 1
            continue
        raw = yf.download(to_yahoo_symbol(ticker), start=start_date, auto_adjust=False, progress=False, threads=False)
        prices = normalise(ticker, raw)
        if prices.empty:
            status[ticker] = "not_found_yahoo"
            counts["not_found"] += 1
            print(f"  {ticker}: not on Yahoo")
        else:
            prices.to_csv(path, index=False)
            status[ticker] = "ok_yahoo"
            counts["saved"] += 1
            print(f"  {ticker}: {len(prices)} days {prices['Date'].iloc[0]} to {prices['Date'].iloc[-1]} (Yahoo)")
        status_path.write_text(json.dumps(status, indent=1, sort_keys=True))
    return counts
