"""Incremental data refresh for the live "predict next quarter" command.

Only touches what changed since the last run:
* S&P 500 membership and FRED macro: small, re-downloaded every time.
* Prices: Yahoo Finance re-download (full history, consistent dividend adjustment) for current
  members + SPY whose file is older than ``max_age_hours``. Delisted names keep their files.
* SEC fundamentals: companyfacts re-downloaded for current members whose file is older than
  ``max_age_days`` (new 10-Q/10-K filings show up within a few days).
* Finnhub news: only the window since the newest headline already saved, appended (deduped by url).
"""
from __future__ import annotations

import gzip
import time
from pathlib import Path

import pandas as pd

from src.data.free_sources import fred, news_recent, sec_edgar, sp500_membership, yahoo
from src.data.free_sources.http import DownloadError, NotFoundError, RateLimiter, fetch_json, get_secret


def _age_hours(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 3600.0 if path.is_file() else float("inf")


def update_membership(free_dir: Path) -> list[str]:
    raw = sp500_membership.download_raw()
    intervals = sp500_membership.to_intervals(raw)
    sp500_membership.save(intervals, raw, free_dir)
    return current_members(free_dir)


def current_members(free_dir: Path) -> list[str]:
    intervals = sp500_membership.load(free_dir)
    return sp500_membership.members_on(intervals, intervals["end_date"].max())


def update_macro(free_dir: Path, env_file: Path) -> dict:
    return fred.download(free_dir, env_file=env_file)


def update_prices(tickers: list[str], free_dir: Path, start: str = "1996-01-01", max_age_hours: float = 20.0,
                  batch_size: int = 50) -> dict[str, int]:
    import yfinance as yf

    prices_dir = Path(free_dir) / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tickers if _age_hours(prices_dir / f"{t}.csv") > max_age_hours]
    counts = {"refreshed": 0, "fresh_already": len(tickers) - len(todo), "failed": 0}
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        symbols = [yahoo.to_yahoo_symbol(t) for t in chunk]
        raw = yf.download(symbols, start=start, auto_adjust=False, progress=False, threads=True, group_by="ticker")
        for ticker, symbol in zip(chunk, symbols):
            try:
                frame = raw[symbol] if len(symbols) > 1 else raw
                prices = yahoo.normalise(ticker, frame)
            except (KeyError, ValueError):
                prices = pd.DataFrame()
            if prices.empty:
                counts["failed"] += 1  # keep the old file
                continue
            prices.to_csv(prices_dir / f"{ticker}.csv", index=False)
            counts["refreshed"] += 1
        print(f"  prices {min(i + batch_size, len(todo))}/{len(todo)}", flush=True)
    return counts


def update_fundamentals(tickers: list[str], free_dir: Path, env_file: Path, start: str = "2009-01-01",
                        max_age_days: float = 7.0) -> dict[str, int]:
    downloader = sec_edgar.EdgarDownloader.from_env(env_file, Path(free_dir), start_date=start)
    out_dir = downloader.per_ticker_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mapping = downloader.ticker_map()
    counts = {"refreshed": 0, "fresh_already": 0, "unmapped": 0, "failed": 0}
    for ticker in tickers:
        path = out_dir / f"{ticker}.csv"
        if _age_hours(path) <= max_age_days * 24:
            counts["fresh_already"] += 1
            continue
        cik = mapping.get(sec_edgar.normalise_ticker(ticker))
        if cik is None:
            counts["unmapped"] += 1
            continue
        try:
            facts = downloader._get(sec_edgar.COMPANY_FACTS_URL.format(cik=cik))
        except (NotFoundError, DownloadError) as exc:
            counts["failed"] += 1
            print(f"  {ticker}: {exc}")
            continue
        sec_edgar.extract_concepts(facts, ticker, start_date=start).to_csv(path, index=False)
        counts["refreshed"] += 1
    return counts


def update_finnhub(tickers: list[str], free_dir: Path, env_file: Path, default_days: int = 30) -> dict[str, int]:
    key = get_secret("FINNHUB_API_KEY", env_file)
    if not key:
        print("  FINNHUB_API_KEY missing: skipping news update")
        return {"skipped": len(tickers)}
    path = Path(free_dir) / "news_finnhub.csv.gz"
    today = pd.Timestamp.today().normalize()
    seen: set[str] = set()
    start = today - pd.Timedelta(days=default_days)
    if path.is_file():
        old = pd.read_csv(path, usecols=["published_at", "url"])
        seen = set(old["url"].dropna().astype(str))
        last = pd.to_datetime(old["published_at"], errors="coerce").max()
        if pd.notna(last):
            start = min(today, last.normalize() - pd.Timedelta(days=3))
    windows = list(pd.date_range(start, today, freq="30D")) + [today + pd.Timedelta(days=1)]
    limiter = RateLimiter(1.1)
    counts = {"tickers": 0, "new_headlines": 0, "failed": 0}
    import urllib.parse

    for ticker in tickers:
        frames = []
        for w_start, w_end in zip(windows[:-1], windows[1:]):
            query = urllib.parse.urlencode({"symbol": ticker, "from": w_start.strftime("%Y-%m-%d"),
                                            "to": min(w_end - pd.Timedelta(days=1), today).strftime("%Y-%m-%d"), "token": key})
            limiter.wait()
            try:
                items = fetch_json(f"{news_recent.FINNHUB_URL}?{query}", timeout=30, backoff_seconds=30)
            except DownloadError:
                counts["failed"] += 1
                continue
            if isinstance(items, list):
                frames.append(news_recent.parse_finnhub(ticker, items))
        if frames:
            news = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["url"])
            news = news[~news["url"].astype(str).isin(seen)]
            if len(news):
                news_recent._append(path, news)
                seen.update(news["url"].astype(str))
                counts["new_headlines"] += len(news)
        counts["tickers"] += 1
    print(f"  Finnhub window {start:%Y-%m-%d}..{today:%Y-%m-%d}")
    return counts
