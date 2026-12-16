"""Recent per-stock news to extend FNSPID (which ends in 2023).

- Finnhub company news (free key, FINNHUB_API_KEY): about the last 12 months on the free
  plan, 60 requests/minute. Queried month by month per ticker so busy tickers aren't cut off.
- Hugging Face "Brianferrell787/financial-news-multisource", subset yahoo_finance_articles
  (2025, tickers in extra_fields["stocks"]). Free, but gated: needs HF_TOKEN and accepting
  the dataset terms (non-commercial research/education). Only that subset is downloaded,
  one parquet shard at a time, and filtered right away.

Both write gzip CSVs with the same columns as FNSPID (published_at, ticker, title, url,
publisher) plus ``source``, so FinBERT scoring and the builder treat all news the same.
"""

from __future__ import annotations

import gzip
import json
import urllib.parse
from pathlib import Path

import pandas as pd

from src.data.free_sources.http import DownloadError, RateLimiter, fetch_json, get_secret

OUT_COLUMNS = ["published_at", "ticker", "title", "url", "publisher", "source"]
FINNHUB_URL = "https://finnhub.io/api/v1/company-news"
HF_REPO = "Brianferrell787/financial-news-multisource"
HF_SUBSETS = ("yahoo_finance_articles",)


def _append(path: Path, frame: pd.DataFrame) -> None:
    new = not path.is_file()
    with gzip.open(path, "at", newline="") as fh:
        frame.loc[:, OUT_COLUMNS].to_csv(fh, header=new, index=False)


# ---------------------------------------------------------------- Finnhub

def parse_finnhub(ticker: str, items: list[dict]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame(columns=OUT_COLUMNS)
    frame = pd.DataFrame(items)
    out = pd.DataFrame({
        "published_at": pd.to_datetime(frame["datetime"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S"),
        "ticker": ticker,
        "title": frame.get("headline"),
        "url": frame.get("url"),
        "publisher": frame.get("source"),
        "source": "finnhub",
    })
    return out.dropna(subset=["title"]).drop_duplicates(subset=["url"]).reset_index(drop=True)


def download_finnhub(tickers: list[str], out_dir: Path, env_file: str | Path, start: str | None = None, end: str | None = None) -> dict[str, int]:
    key = get_secret("FINNHUB_API_KEY", env_file)
    if not key:
        raise SystemExit(f"FINNHUB_API_KEY is missing. Free key at finnhub.io; add FINNHUB_API_KEY=... to {env_file}")
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    start_ts = pd.Timestamp(start) if start else end_ts - pd.DateOffset(years=1)
    out_dir = Path(out_dir)
    output = out_dir / "news_finnhub.csv.gz"
    done_path = out_dir / "news_finnhub.done.json"
    done = set(json.loads(done_path.read_text())) if done_path.is_file() else set()
    limiter = RateLimiter(1.1)
    months = pd.date_range(start_ts, end_ts, freq="MS").union([start_ts])
    counts = {"tickers": 0, "headlines": 0, "skipped": 0}
    for ticker in tickers:
        if ticker in done:
            counts["skipped"] += 1
            continue
        symbol = ticker  # Finnhub uses class-share tickers like BRK.B as is
        frames = []
        for m_start in months:
            m_end = min(m_start + pd.offsets.MonthEnd(0), end_ts)
            query = urllib.parse.urlencode({"symbol": symbol, "from": m_start.strftime("%Y-%m-%d"), "to": m_end.strftime("%Y-%m-%d"), "token": key})
            limiter.wait()
            try:
                items = fetch_json(f"{FINNHUB_URL}?{query}", timeout=30, backoff_seconds=30)
            except DownloadError as exc:
                print(f"  {ticker} {m_start:%Y-%m}: {exc}")
                continue
            if isinstance(items, list):
                frames.append(parse_finnhub(ticker, items))
        news = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["url"]) if frames else pd.DataFrame(columns=OUT_COLUMNS)
        if len(news):
            _append(output, news)
        done.add(ticker)
        done_path.write_text(json.dumps(sorted(done)))
        counts["tickers"] += 1
        counts["headlines"] += len(news)
        print(f"  {ticker}: {len(news)} headlines")
    return counts


# ---------------------------------------------------------------- Hugging Face multisource

def parse_multisource(frame: pd.DataFrame, tickers: set[str], subset: str) -> pd.DataFrame:
    rows = []
    for date, text, extra in zip(frame["date"], frame["text"], frame["extra_fields"]):
        try:
            fields = json.loads(extra) if isinstance(extra, str) else (extra or {})
        except json.JSONDecodeError:
            continue
        stocks = fields.get("stocks") or []
        if isinstance(stocks, str):
            stocks = [stocks]
        title = str(text).split("\n\n", 1)[0].strip()
        for stock in stocks:
            symbol = str(stock).upper().strip()
            if symbol in tickers and title:
                rows.append((date, symbol, title, fields.get("url"), fields.get("publisher") or fields.get("source"), subset))
    out = pd.DataFrame(rows, columns=OUT_COLUMNS)
    if out.empty:
        return out
    stamps = pd.to_datetime(out["published_at"], errors="coerce", utc=True)
    out = out.assign(published_at=stamps.dt.strftime("%Y-%m-%d %H:%M:%S")).dropna(subset=["published_at"])
    return out


def download_multisource(tickers: list[str], out_dir: Path, env_file: str | Path, subsets: tuple[str, ...] = HF_SUBSETS, start: str = "2024-01-01") -> dict[str, int]:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    token = get_secret("HF_TOKEN", env_file)
    if not token:
        raise SystemExit(
            "HF_TOKEN is missing. Make a free Hugging Face account, accept the terms on "
            f"huggingface.co/datasets/{HF_REPO}, create a read token and add HF_TOKEN=... to {env_file}"
        )
    wanted = {t.upper() for t in tickers} | {t.upper().replace(".", "-") for t in tickers}
    out_dir = Path(out_dir)
    output = out_dir / "news_multisource.csv.gz"
    done_path = out_dir / "news_multisource.done.json"
    done = set(json.loads(done_path.read_text())) if done_path.is_file() else set()
    api = HfApi(token=token)
    files = [f for f in api.list_repo_files(HF_REPO, repo_type="dataset") if f.endswith(".parquet") and any(f.startswith(f"data/{s}/") for s in subsets)]
    counts = {"shards": 0, "headlines": 0}
    for name in files:
        if name in done:
            continue
        local = hf_hub_download(HF_REPO, name, repo_type="dataset", token=token, cache_dir=str(out_dir / ".hf_tmp"))
        subset = name.split("/")[1]
        for batch in pq.ParquetFile(local).iter_batches(batch_size=100_000, columns=["date", "text", "extra_fields"]):
            news = parse_multisource(batch.to_pandas(), wanted, subset)
            news = news.loc[news["published_at"] >= start] if len(news) else news
            if len(news):
                _append(output, news)
                counts["headlines"] += len(news)
        Path(local).unlink(missing_ok=True)  # keep disk use small: drop each shard after use
        done.add(name)
        done_path.write_text(json.dumps(sorted(done)))
        counts["shards"] += 1
        print(f"  {name}: total kept {counts['headlines']:,}")
    return counts
