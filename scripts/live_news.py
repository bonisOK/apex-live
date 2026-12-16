"""Incremental news for the live job, without keeping headline text.

Fetches Finnhub company news since the newest headline already scored, scores the new headlines with
FinBERT, and appends only the scores (published_at, ticker, source, p_positive, p_negative, p_neutral)
to data/raw/free/news_scored.csv.gz. Headline text and URLs are never stored: a set of URL hashes from
the last 14 days (data/raw/free/news_seen.json) stops the same story being counted twice.
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
from pathlib import Path

import pandas as pd

from src.data.free_sources import news_recent
from src.data.free_sources.http import DownloadError, RateLimiter, fetch_json, get_secret
from src.live.news_scoring import KEY, PROBS, adjust_scores


def _h(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def update(tickers: list[str], free_dir: Path, env_file: Path | None = None,
           model_name: str = "ProsusAI/finbert", batch_size: int = 64) -> dict[str, int]:
    free_dir = Path(free_dir)
    key = get_secret("FINNHUB_API_KEY", env_file)
    if not key:
        print("  FINNHUB_API_KEY missing: news not updated")
        return {"skipped": len(tickers)}
    scored_path, seen_path = free_dir / "news_scored.csv.gz", free_dir / "news_seen.json"
    scored = pd.read_csv(scored_path)
    seen = set(json.loads(seen_path.read_text())["hashes"]) if seen_path.is_file() else set()
    today = pd.Timestamp.today().normalize()
    fin = scored.loc[scored["source"] == "finnhub", "published_at"]
    last = pd.to_datetime(fin, errors="coerce").max() if len(fin) else today - pd.Timedelta(days=30)
    start = min(today, last.normalize() - pd.Timedelta(days=3))
    windows = list(pd.date_range(start, today, freq="30D")) + [today + pd.Timedelta(days=1)]
    limiter, frames, failed = RateLimiter(1.1), [], 0
    for ticker in tickers:
        for w0, w1 in zip(windows[:-1], windows[1:]):
            q = urllib.parse.urlencode({"symbol": ticker, "from": f"{w0:%Y-%m-%d}",
                                        "to": f"{min(w1 - pd.Timedelta(days=1), today):%Y-%m-%d}", "token": key})
            limiter.wait()
            try:
                items = fetch_json(f"{news_recent.FINNHUB_URL}?{q}", timeout=30, backoff_seconds=30)
            except DownloadError:
                failed += 1
                continue
            if isinstance(items, list) and items:
                frames.append(news_recent.parse_finnhub(ticker, items))
    if not frames:
        return {"new_headlines": 0, "failed": failed}
    news = pd.concat(frames, ignore_index=True).dropna(subset=["title", "url"])
    news["h"] = news["url"].astype(str).map(_h)
    news = news.drop_duplicates(["ticker", "h"])
    news = news[~(news["ticker"] + ":" + news["h"]).isin(seen)]
    news["source"] = "finnhub"
    old_keys = set(map(tuple, scored[KEY].astype(str).values))
    news = news[[tuple(r) not in old_keys for r in news[KEY].astype(str).values]]
    if news.empty:
        return {"new_headlines": 0, "failed": failed}

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    titles = news["title"].astype(str).unique().tolist()
    probs = []
    with torch.no_grad():
        for s in range(0, len(titles), batch_size):
            b = tok(titles[s:s + batch_size], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**b).logits, dim=-1).float().cpu())
    table = pd.DataFrame(torch.cat(probs).numpy(), columns=[f"p_{n}" for n in labels])
    table["title"] = titles
    new = news.merge(table, on="title", how="left")[KEY + PROBS]

    allf = pd.concat([scored[KEY + PROBS], new], ignore_index=True)
    allf["score"] = allf["p_positive"] - allf["p_negative"]
    allf = adjust_scores(allf)
    allf.sort_values(["published_at", "ticker"]).to_csv(scored_path, index=False, compression="gzip")
    cutoff = f"{today - pd.Timedelta(days=14):%Y-%m-%d}"
    recent = news[news["published_at"].astype(str) >= cutoff]
    keep = seen | set(recent["ticker"] + ":" + recent["h"])
    seen_path.write_text(json.dumps({"hashes": sorted(keep)[-200000:]}))
    return {"new_headlines": int(len(new)), "failed": failed}
