"""Incremental FinBERT scoring: reuse scores already in news_scored.csv.gz, score only new headlines.

Same inputs, model and output layout as scripts/score_news_finbert.py (which scores everything,
~2.5 h). Re-runs take minutes because only headlines not yet scored go through the model.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

INPUTS = {"fnspid": "news_fnspid.csv.gz", "multisource": "news_multisource.csv.gz", "finnhub": "news_finnhub.csv.gz"}
KEY = ["published_at", "ticker", "source"]
PROBS = ["p_positive", "p_negative", "p_neutral"]


def load_all(free_dir: Path) -> pd.DataFrame:
    frames = []
    for default_source, name in INPUTS.items():
        path = Path(free_dir) / name
        if not path.is_file():
            continue
        frame = pd.read_csv(path, usecols=lambda c: c in {"published_at", "ticker", "title", "source"})
        if "source" not in frame.columns:
            frame["source"] = default_source
        frame["source"] = frame["source"].fillna(default_source)
        frames.append(frame)
    news = pd.concat(frames, ignore_index=True).dropna(subset=["title"])
    return news.drop_duplicates(subset=["ticker", "published_at", "title"]).reset_index(drop=True)


def adjust_scores(news: pd.DataFrame, reference: str = "fnspid") -> pd.DataFrame:
    stats = news.groupby("source")["score"].agg(["mean", "std"])
    ref = stats.loc[reference] if reference in stats.index else stats.iloc[0]
    adj = pd.Series(index=news.index, dtype=float)
    for source, idx in news.groupby("source").groups.items():
        s = stats.loc[source]
        std = s["std"] if s["std"] > 0 else 1.0
        adj.loc[idx] = (news.loc[idx, "score"] - s["mean"]) / std * ref["std"] + ref["mean"]
    news["score_adj"] = adj.clip(-1, 1)
    return news


def merge_existing(news: pd.DataFrame, existing: pd.DataFrame | None) -> pd.DataFrame:
    """Attach probabilities already scored (matched on published_at, ticker, source)."""
    if existing is None or existing.empty:
        return news.assign(**{p: float("nan") for p in PROBS})
    old = existing.loc[:, KEY + PROBS].drop_duplicates(KEY)
    return news.merge(old, on=KEY, how="left")


def score_incremental(free_dir: Path, model_name: str = "ProsusAI/finbert", batch_size: int = 128) -> dict[str, int]:
    free_dir = Path(free_dir)
    out = free_dir / "news_scored.csv.gz"
    news = load_all(free_dir)
    existing = pd.read_csv(out, usecols=KEY + PROBS) if out.is_file() else None
    news = merge_existing(news, existing)
    todo = news["p_positive"].isna()
    titles = news.loc[todo, "title"].astype(str).unique().tolist()
    if titles:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
        probs = []
        with torch.no_grad():
            for start in range(0, len(titles), batch_size):
                batch = tokenizer(titles[start:start + batch_size], padding=True, truncation=True, max_length=64,
                                  return_tensors="pt").to(device)
                probs.append(torch.softmax(model(**batch).logits, dim=-1).float().cpu())
        table = pd.DataFrame(torch.cat(probs).numpy(), columns=[f"p_{n}" for n in labels])
        table["title"] = titles
        filled = news.loc[todo, ["title"]].merge(table, on="title", how="left")
        for p in PROBS:
            news.loc[todo, p] = filled[p].values
    news["score"] = news["p_positive"] - news["p_negative"]
    news = adjust_scores(news)
    cols = ["published_at", "ticker", "source"] + PROBS + ["score", "score_adj"]
    news.loc[:, cols].round(4).to_csv(out, index=False)
    return {"rows": int(len(news)), "newly_scored_titles": len(titles)}
