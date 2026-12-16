"""News headlines from the GDELT DOC 2.0 API (free, no key) to fill the 2024 news gap.

FNSPID ends in 2023 and the Finnhub / Yahoo files start in 2025, so 2024 has almost no
company headlines. GDELT indexes worldwide online news since 2017 and can be searched by
words. We search each company's short name per calendar quarter and keep English article
titles. Matching by name is noisy (e.g. "Apple" the fruit), which the news-in-context step
handles by scoring relevance to the company's core business.

GDELT asks for gentle use; we wait ``min_interval_seconds`` (default 6 s) between calls.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import DownloadError, RateLimiter, fetch_bytes

DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"


def gdelt_url(name: str, start: pd.Timestamp, end: pd.Timestamp, max_records: int = 250) -> str:
    query = f'"{name}" sourcelang:english'
    params = {
        "query": query,
        "mode": "ArtList",
        "format": "json",
        "maxrecords": str(max_records),
        "sort": "HybridRel",
        "startdatetime": start.strftime("%Y%m%d000000"),
        "enddatetime": end.strftime("%Y%m%d235959"),
    }
    return f"{DOC_API}?{urllib.parse.urlencode(params)}"


def parse_articles(payload: bytes) -> list[dict]:
    try:
        data = json.loads(payload.decode("utf-8", "replace"))
    except ValueError:
        return []
    rows = []
    for article in data.get("articles", []) or []:
        title = str(article.get("title", "")).strip()
        seen = str(article.get("seendate", ""))
        if not title or len(seen) < 8:
            continue
        rows.append({"published_at": pd.to_datetime(seen[:8], format="%Y%m%d", errors="coerce"), "title": title, "url": article.get("url", ""), "publisher": article.get("domain", "")})
    return rows


def fetch_gdelt_news(
    names: pd.DataFrame,
    out_path: Path,
    start: str = "2024-01-01",
    end: str = "2025-03-31",
    min_interval_seconds: float = 6.0,
) -> pd.DataFrame:
    """names: ticker, name. Resumable: (ticker, quarter) pairs already in out_path are skipped."""
    out_path = Path(out_path)
    done: set[tuple[str, str]] = set()
    progress = out_path.with_suffix(".progress.json")
    if progress.is_file():
        done = {tuple(x) for x in json.loads(progress.read_text())}
    limiter = RateLimiter(min_interval_seconds)
    quarters = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="Q")
    for row in names.itertuples(index=False):
        for quarter in quarters:
            key = (row.ticker, str(quarter))
            if key in done:
                continue
            limiter.wait()
            try:
                payload = fetch_bytes(gdelt_url(row.name, quarter.start_time, quarter.end_time), timeout=60, max_retries=2, backoff_seconds=10)
            except DownloadError as exc:
                print(f"  {row.ticker} {quarter}: failed ({exc})")
                continue
            articles = parse_articles(payload)
            if articles:
                frame = pd.DataFrame(articles).assign(ticker=row.ticker, source="gdelt")
                frame.to_csv(out_path, mode="a", header=not out_path.is_file(), index=False, compression="gzip")
            done.add(key)
            progress.write_text(json.dumps(sorted(done)))
        print(f"  {row.ticker}: done")
    return pd.read_csv(out_path) if out_path.is_file() else pd.DataFrame()
