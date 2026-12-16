"""S&P 500 news headlines 1999-2023 from FNSPID (Hugging Face: Zihan1004/FNSPID).

The source file is ~23 GB (it includes full article bodies), far too big to keep. This
downloader never stores it: it reads it in 32 MB byte ranges (HTTP Range requests), parses
each piece, keeps only the headline rows for our tickers and dates, and appends them to a
gzip-compressed CSV. Only ~32 MB is in memory at a time and nothing big touches the disk.

It is resumable: progress (byte offset + rows kept) is saved in ``news_fnspid.progress.json``
after every piece, so a stalled or stopped run continues where it left off. Each request has
a timeout, so a dead connection fails fast and is retried instead of hanging for hours.

Kept columns: published_at (UTC), ticker, title, url, publisher. Summaries and article
bodies are dropped. Expect a few hundred MB compressed at most.

Sentiment: score titles with FinBERT afterwards (scripts/score_news_finbert.py).
Timestamps: treat a headline as usable from the NEXT day to avoid look-ahead.
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import DownloadError, fetch_bytes

NEWS_URL = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/"
    "nasdaq_exteral_data.csv"
)
KEEP = {
    "Date": "published_at",
    "Stock_symbol": "ticker",
    "Article_title": "title",
    "Url": "url",
    "Publisher": "publisher",
}
OUT_COLUMNS = list(KEEP.values())
CHUNK_BYTES = 32 * 1024 * 1024


def filter_chunk(chunk: pd.DataFrame, tickers: set[str] | None, start: str | None, end: str | None) -> pd.DataFrame:
    cols = [c for c in KEEP if c in chunk.columns]
    out = chunk.loc[:, cols].rename(columns=KEEP)
    if "ticker" not in out.columns or "published_at" not in out.columns:
        raise ValueError(f"Unexpected FNSPID columns: {list(chunk.columns)}")
    out["ticker"] = out["ticker"].astype(str).str.upper().str.strip()
    if tickers is not None:
        out = out.loc[out["ticker"].isin(tickers)]
    stamps = pd.to_datetime(out["published_at"].astype(str).str.replace(" UTC", "", regex=False), errors="coerce", utc=True)
    out = out.assign(published_at=stamps).dropna(subset=["published_at", "title"])
    if start:
        out = out.loc[out["published_at"] >= pd.Timestamp(start, tz="UTC")]
    if end:
        out = out.loc[out["published_at"] < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)]
    out["published_at"] = out["published_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in OUT_COLUMNS:
        if col not in out.columns:
            out[col] = None
    return out.loc[:, OUT_COLUMNS]


def _content_length(url: str) -> int:
    import urllib.request

    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "Python-urllib/3"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        content_range = resp.headers.get("Content-Range", "")
    if "/" not in content_range:
        raise DownloadError(f"Server didn't report a size for {url}")
    return int(content_range.rsplit("/", 1)[1])


class RangeLineReader:
    """Streams a remote file as text lines using Range requests, starting at ``offset``.

    ``consumed`` is the byte offset just after the last line handed out. A csv.reader fed
    from ``lines()`` keeps its quote state across chunks (article bodies contain newlines),
    and after each finished record ``consumed`` is exactly where the next record starts, so
    it is a safe resume point.
    """

    def __init__(self, url: str, offset: int, total: int, chunk_bytes: int = CHUNK_BYTES) -> None:
        self.url, self.next_fetch, self.total, self.chunk_bytes = url, offset, total, chunk_bytes
        self.consumed = offset

    def _fetch(self) -> bytes:
        end = min(self.next_fetch + self.chunk_bytes, self.total) - 1
        data = fetch_bytes(
            self.url,
            headers={"Range": f"bytes={self.next_fetch}-{end}", "User-Agent": "Python-urllib/3"},
            timeout=120,
            max_retries=6,
            backoff_seconds=10,
        )
        self.next_fetch = end + 1
        return data

    def lines(self):
        carry = b""
        while self.next_fetch < self.total:
            data = carry + self._fetch()
            parts = data.split(b"\n")
            carry = parts.pop()  # incomplete last line (b"" if data ended with a newline)
            for part in parts:
                self.consumed += len(part) + 1
                yield part.decode("utf-8", errors="replace") + "\n"
        if carry:
            self.consumed += len(carry)
            yield carry.decode("utf-8", errors="replace")


def download(
    output: Path,
    tickers: list[str] | None = None,
    start: str | None = None,
    end: str | None = None,
    source: str = NEWS_URL,
    chunk_bytes: int = CHUNK_BYTES,
) -> int:
    """Stream ``source`` and append filtered headlines to ``output`` (.csv.gz). Resumable."""
    output = Path(output)
    if output.suffix != ".gz":
        output = output.with_name(output.name + ".gz") if output.suffix == ".csv" else output.with_suffix(".csv.gz")
    output.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output.with_name("news_fnspid.progress.json")
    wanted = None
    if tickers:
        wanted = {t.upper().replace("-", ".") for t in tickers} | {t.upper().replace(".", "-") for t in tickers}

    total = _content_length(source)
    progress = json.loads(progress_path.read_text()) if progress_path.is_file() else {}
    if progress.get("source") != source or progress.get("total") != total or not output.is_file():
        # Fresh start: read the header line first.
        head = fetch_bytes(source, headers={"Range": "bytes=0-65535", "User-Agent": "Python-urllib/3"}, timeout=60)
        first_line = head.split(b"\n", 1)[0].decode("utf-8").lstrip("﻿")
        header = next(csv.reader([first_line]))
        progress = {"source": source, "total": total, "offset": len(first_line.encode("utf-8")) + 1, "kept": 0, "header": header}
        with gzip.open(output, "wt", newline="") as fh:
            fh.write(",".join(OUT_COLUMNS) + "\n")
        progress_path.write_text(json.dumps(progress))
    header = progress["header"]

    reader = RangeLineReader(source, progress["offset"], total, chunk_bytes)
    width = len(header)
    batch: list[list[str]] = []

    def flush() -> None:
        frame = pd.DataFrame(batch, columns=header)
        kept = filter_chunk(frame, wanted, start, end) if not frame.empty else frame
        if len(kept):
            with gzip.open(output, "at", newline="") as fh:
                kept.to_csv(fh, header=False, index=False)
        progress["offset"] = reader.consumed
        progress["kept"] += int(len(kept))
        progress_path.write_text(json.dumps(progress))
        batch.clear()
        print(
            f"  {100 * reader.consumed / total:5.1f}%  kept {progress['kept']:,} headlines "
            f"({output.stat().st_size / 1e6:.0f} MB on disk)",
            flush=True,
        )

    # Article bodies can be far longer than csv's default 128 KB field limit.
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    for row in csv.reader(reader.lines()):
        if len(row) == width:
            batch.append(row)
        if len(batch) >= 50_000:
            flush()
    flush()
    print(f"Finished: {progress['kept']:,} headlines in {output}", file=sys.stderr)
    return int(progress["kept"])
