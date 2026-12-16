"""Company "story" inputs: what the company says (filings) and what the news says, in context.

Three groups of per-(ticker, month-end) features. Every row dated ``d`` only uses filings
with ``available_date <= d`` (the day after SEC acceptance) and news published before ``d``.

1. Event flags (``ev_*``, free, no LLM) from 8-K item numbers:
   restructuring (2.05), impairment (2.06), restatement (4.02), auditor change (4.01),
   officer change (5.02), material agreement (1.01), acquisition/disposal done (2.01),
   new debt (2.03), and how many 8-Ks were filed.
2. Filing change (``fs_*``, free, no LLM), the "Lazy Prices" idea: how much the Risk
   Factors and MD&A text changed versus the same filing a year earlier. Big rewrites tend
   to come before bad news.
3. Story card (``sc_*``, LLM) from MD&A + Risk Factors with the company name hidden. Fixed
   fact questions (demand trend, margin pressure, guidance, dependence on one product or
   market, turnaround, investment phase, lost customer, legal trouble, liquidity warning,
   management change, clarity) answered as small integers. The LLM also writes a short
   anonymised summary that the news step uses as context.
4. News in context (``nc_*``, LLM): each week's headlines for a company are read together
   with its latest story summary: is it about the core business, does it confirm or break
   the story, is the effect temporary or lasting, is it a surprise.

Missing values stay missing (the preprocessor fills them with the train median), except
event counts, which are 0 when nothing was filed.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column lists
# ---------------------------------------------------------------------------

EVENT_ITEMS: dict[str, tuple[list[str], int]] = {
    # feature: (8-K item numbers, look-back days)
    "ev_restructuring_90d": (["2.05"], 91),
    "ev_impairment_90d": (["2.06"], 91),
    "ev_restatement_365d": (["4.02"], 365),
    "ev_auditor_change_365d": (["4.01"], 365),
    "ev_officer_change_90d": (["5.02"], 91),
    "ev_material_agreement_90d": (["1.01", "1.02"], 91),
    "ev_acquisition_90d": (["2.01"], 91),
    "ev_new_debt_90d": (["2.03"], 91),
}
EVENT_FEATURE_COLUMNS = [*EVENT_ITEMS, "ev_8k_count_90d"]

FILING_CHANGE_COLUMNS = ["fs_risk_similarity", "fs_mdna_similarity", "fs_risk_length_chg", "fs_filing_age"]

# name -> (minimum, maximum, question). Asked about the text only; never about the stock.
STORY_QUESTIONS: dict[str, tuple[int, int, str]] = {
    "demand_trend": (-2, 2, "How does management describe demand / sales volume for its main products versus the prior period? -2 clearly weaker, 0 stable or not discussed, 2 clearly stronger."),
    "margin_trend": (-2, 2, "How are margins / profitability described? -2 under clear pressure (costs, pricing, competition), 0 stable or not discussed, 2 clearly improving."),
    "guidance": (-2, 2, "Forward-looking statements about the next periods: -2 outlook cut or withdrawn, -1 cautious, 0 none or unchanged, 1 positive, 2 outlook raised."),
    "concentration_risk": (0, 2, "How dependent is the business on one product, one customer, one market or one asset price (e.g. a commodity or crypto prices)? 0 diversified, 1 notable, 2 heavily dependent."),
    "turnaround": (0, 1, "Is the company in a turnaround, restructuring or strategic overhaul (closing units, big layoffs, new strategy to fix losses)? 1 yes, 0 no."),
    "investment_phase": (0, 1, "Is the company in a heavy investment phase (spending now, payoff expected years later: new plants, big R&D programs)? 1 yes, 0 no."),
    "customer_loss": (0, 1, "Does the text mention losing a major customer, contract or market share? 1 yes, 0 no."),
    "legal_regulatory": (0, 2, "New or worsening legal, regulatory, government or accounting problems: 0 none beyond routine, 1 notable, 2 severe (major lawsuit, investigation, ban, restatement)."),
    "liquidity_warning": (0, 1, "Any going-concern doubt, covenant breach risk, refinancing trouble or liquidity warning? 1 yes, 0 no."),
    "management_change": (0, 1, "Does the text mention a change of CEO/CFO or other top managers? 1 yes, 0 no."),
    "clarity": (-2, 2, "How clearly does management explain what drove results? -2 vague boilerplate, 0 average, 2 specific and quantified."),
}
STORY_FEATURE_COLUMNS = [f"sc_{name}" for name in STORY_QUESTIONS] + ["sc_filing_age"]

NEWS_QUESTIONS: dict[str, tuple[int, int, str]] = {
    "core_relevance": (0, 2, "Do these headlines concern the company's core business (as described in the story)? 0 not about it / noise (price moves, generic lists), 1 partly, 2 directly."),
    "story_effect": (-2, 2, "Compared with the story, the news overall: -2 breaks the story (core business hurt), -1 weakens it, 0 neutral, 1 supports it, 2 clearly strengthens it."),
    "persistence": (0, 2, "If the news matters, is its effect likely temporary (0), unclear (1) or lasting / structural (2)?"),
    "surprise": (-2, 2, "Versus what the story led one to expect: -2 much worse than expected, 0 as expected or no information, 2 much better."),
}
NEWS_CONTEXT_COLUMNS = [
    "nc_story_effect",
    "nc_lasting_negative",
    "nc_surprise",
    "nc_core_share",
    "nc_weeks_with_news",
]

NARRATIVE_FEATURE_COLUMNS = EVENT_FEATURE_COLUMNS + FILING_CHANGE_COLUMNS + STORY_FEATURE_COLUMNS + NEWS_CONTEXT_COLUMNS

STORY_MAX_AGE_DAYS = 200   # 10-Qs/10-Ks arrive every ~90 days; older than this = missing
ANNUAL_MAX_AGE_DAYS = 400  # 10-K-only features


# ---------------------------------------------------------------------------
# Month-end grid helpers
# ---------------------------------------------------------------------------


def month_end_grid(tickers: Iterable[str], start: str, end: str) -> pd.DataFrame:
    dates = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="ME")
    grid = pd.MultiIndex.from_product([sorted(set(tickers)), dates], names=["ticker", "date"]).to_frame(index=False)
    return grid


def _asof_latest(grid: pd.DataFrame, events: pd.DataFrame, columns: list[str], max_age_days: int, age_column: str | None = None) -> pd.DataFrame:
    """For each grid row, the latest ``events`` row with available_date <= date (<= max age)."""
    if events.empty:
        out = grid.copy()
        for column in columns:
            out[column] = np.nan
        if age_column:
            out[age_column] = np.nan
        return out
    right = events[["ticker", "available_date", *columns]].sort_values("available_date")
    left = grid.sort_values("date")
    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="available_date",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=max_age_days),
    )
    if age_column:
        merged[age_column] = (merged["date"] - merged["available_date"]).dt.days / 365.0
    return merged.drop(columns=["available_date"]).sort_values(["ticker", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 1. Event flags from 8-K items
# ---------------------------------------------------------------------------


def event_features(index: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Counts of 8-K item types filed in the look-back window before each month end."""
    eightk = index.loc[index["form"].astype(str).str.upper().eq("8-K"), ["ticker", "available_date", "items"]].copy()
    eightk["available_date"] = pd.to_datetime(eightk["available_date"])
    out = grid.copy()
    for column in EVENT_FEATURE_COLUMNS:
        out[column] = 0.0
    if eightk.empty:
        return out
    item_sets = eightk["items"].fillna("").astype(str).str.split(",").apply(lambda xs: {x.strip() for x in xs if x.strip()})
    for ticker, rows in out.groupby("ticker").groups.items():
        mask = eightk["ticker"].eq(ticker)
        if not mask.any():
            continue
        dates = eightk.loc[mask, "available_date"].to_numpy()
        items = item_sets.loc[mask].tolist()
        grid_dates = out.loc[rows, "date"].to_numpy()
        for column, (wanted, days) in {**EVENT_ITEMS, "ev_8k_count_90d": ([], 91)}.items():
            hits = np.array([1.0 if (not wanted or set(wanted) & s) else 0.0 for s in items])
            values = []
            for d in grid_dates:
                window = (dates <= d) & (dates > d - np.timedelta64(days, "D"))
                values.append(float(hits[window].sum()))
            out.loc[rows, column] = values
    out["ev_8k_count_90d"] = np.log1p(out["ev_8k_count_90d"])
    return out


# ---------------------------------------------------------------------------
# 2. Filing change ("Lazy Prices")
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z]{3,}")


def _bag(text: str) -> Counter:
    return Counter(_WORD.findall(str(text or "").lower()))


def cosine_similarity(a: str, b: str) -> float:
    """Cosine similarity of word counts; NaN when either text is empty."""
    ca, cb = _bag(a), _bag(b)
    if not ca or not cb:
        return float("nan")
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb)


def filing_change_rows(sections: pd.DataFrame, min_chars: int = 500) -> pd.DataFrame:
    """Per filing: similarity to the same form ~1 year earlier (10-K vs 10-K, 10-Q vs 10-Q)."""
    rows = []
    if sections.empty:
        return pd.DataFrame(columns=["ticker", "available_date", *FILING_CHANGE_COLUMNS[:-1]])
    frame = sections.copy()
    frame["kind"] = frame["form"].astype(str).str.upper().str[:4]
    for (ticker, kind), group in frame.groupby(["ticker", "kind"], sort=False):
        group = group.sort_values("available_date").reset_index(drop=True)
        for i, row in group.iterrows():
            target = row["available_date"] - pd.Timedelta(days=365)
            earlier = group.loc[:i - 1] if i > 0 else group.iloc[0:0]
            earlier = earlier.loc[(earlier["available_date"] - target).abs() <= pd.Timedelta(days=75)]
            risk_sim = mdna_sim = length_chg = np.nan
            if not earlier.empty:
                prev = earlier.iloc[-1]
                if len(str(row["risk"] or "")) >= min_chars and len(str(prev["risk"] or "")) >= min_chars:
                    risk_sim = cosine_similarity(row["risk"], prev["risk"])
                    length_chg = math.log(len(row["risk"]) / len(prev["risk"]))
                if len(str(row["mdna"] or "")) >= min_chars and len(str(prev["mdna"] or "")) >= min_chars:
                    mdna_sim = cosine_similarity(row["mdna"], prev["mdna"])
            rows.append(
                {
                    "ticker": ticker,
                    "available_date": row["available_date"],
                    "fs_risk_similarity": risk_sim,
                    "fs_mdna_similarity": mdna_sim,
                    "fs_risk_length_chg": length_chg,
                }
            )
    return pd.DataFrame(rows)


def filing_change_features(sections: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Latest risk-factor change (10-K or 10-Q that has one, <= 400 days) and MD&A change (<= 200 days).

    Done per column so a 10-Q without a risk section doesn't hide the last 10-K's value."""
    change = filing_change_rows(sections)
    out = grid.copy()
    specs = [
        (["fs_risk_similarity", "fs_risk_length_chg"], ANNUAL_MAX_AGE_DAYS, None),
        (["fs_mdna_similarity"], STORY_MAX_AGE_DAYS, "fs_filing_age"),
    ]
    for columns, max_age, age_column in specs:
        rows = change.dropna(subset=[columns[0]]) if not change.empty else change
        part = _asof_latest(grid, rows, columns, max_age, age_column=age_column)
        out = out.merge(part, on=["ticker", "date"], how="left")
    return out


# ---------------------------------------------------------------------------
# 3. Story card (LLM) — prompts, schema, parsing
# ---------------------------------------------------------------------------

STORY_SYSTEM = (
    "You read excerpts of a US public company's quarterly or annual report. The company's name "
    "has been replaced by 'the Company'. Answer only from what the text says; do not use outside "
    "knowledge about which company this might be or what happened to it later, and never guess "
    "about stock prices. If the text does not address a question, answer 0 (or the neutral value)."
)


def _schema(questions: dict[str, tuple[int, int, str]], extra: dict | None = None) -> dict:
    properties = {name: {"type": "integer", "description": f"{lo} to {hi}. {q}"} for name, (lo, hi, q) in questions.items()}
    if extra:
        properties.update(extra)
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


STORY_SCHEMA = _schema(
    STORY_QUESTIONS,
    {"summary": {"type": "string", "description": "At most 60 words: what the business does, what drives it now and its main risks, as stated in the text. Say 'the Company', no names."}},
)
NEWS_SCHEMA = _schema(NEWS_QUESTIONS)

NEWS_SYSTEM = (
    "You judge a week of news headlines about one company against that company's own story. "
    "The company's name is replaced by 'the Company'. Use only the story and the headlines; "
    "do not use outside knowledge about which company this is or later events."
)


def story_prompt(form: str, mdna: str, risk: str, mdna_chars: int = 24_000, risk_chars: int = 12_000) -> str:
    questions = "\n".join(f"- {n} ({lo}..{hi}): {q}" for n, (lo, hi, q) in STORY_QUESTIONS.items())
    return (
        f"Report type: {form}\n\n"
        f"=== Management's Discussion and Analysis (excerpt) ===\n{str(mdna or '')[:mdna_chars] or '(not found)'}\n\n"
        f"=== Risk Factors (excerpt) ===\n{str(risk or '')[:risk_chars] or '(not found)'}\n\n"
        f"Questions:\n{questions}\n- summary: at most 60 words, no names.\n"
        "Answer with the JSON object only."
    )


def news_prompt(summary: str, headlines: list[str], max_headlines: int = 15) -> str:
    questions = "\n".join(f"- {n} ({lo}..{hi}): {q}" for n, (lo, hi, q) in NEWS_QUESTIONS.items())
    lines = "\n".join(f"- {h}" for h in headlines[:max_headlines])
    return (
        f"The Company's story (from its latest report): {summary or '(no report available)'}\n\n"
        f"This week's headlines:\n{lines}\n\nQuestions:\n{questions}\nAnswer with the JSON object only."
    )


def clip_answers(answer: dict, questions: dict[str, tuple[int, int, str]]) -> dict:
    """Keep known keys, clip to the allowed range; bad values -> NaN."""
    out = {}
    for name, (lo, hi, _) in questions.items():
        value = answer.get(name)
        try:
            out[name] = float(min(hi, max(lo, int(value))))
        except (TypeError, ValueError):
            out[name] = float("nan")
    return out


def story_rows_from_answers(answers: pd.DataFrame) -> pd.DataFrame:
    """answers: ticker, available_date, answer_json -> one row per filing with sc_* + summary."""
    rows = []
    for row in answers.itertuples(index=False):
        try:
            payload = json.loads(row.answer_json)
        except (TypeError, ValueError):
            continue
        values = clip_answers(payload, STORY_QUESTIONS)
        record = {"ticker": row.ticker, "available_date": pd.Timestamp(row.available_date), "summary": str(payload.get("summary", ""))[:600]}
        record.update({f"sc_{k}": v for k, v in values.items()})
        rows.append(record)
    return pd.DataFrame(rows)


def story_features(story_rows: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in STORY_FEATURE_COLUMNS if c != "sc_filing_age"]
    if story_rows.empty:
        story_rows = pd.DataFrame(columns=["ticker", "available_date", *columns])
    return _asof_latest(grid, story_rows, columns, STORY_MAX_AGE_DAYS, age_column="sc_filing_age")


# ---------------------------------------------------------------------------
# 4. News in context (LLM)
# ---------------------------------------------------------------------------


def weekly_news_groups(news: pd.DataFrame, max_headlines: int = 15) -> pd.DataFrame:
    """news: ticker, published_at, title -> one row per (ticker, week) with deduped headlines.

    ``week_end`` is the Sunday ending the week; the group is usable from the next day.
    """
    return news_groups(news, max_headlines=max_headlines, period="week")


def news_groups(news: pd.DataFrame, max_headlines: int = 15, period: str = "week") -> pd.DataFrame:
    """Group headlines per (ticker, period); ``week_end`` = last day covered, usable the next day.

    period "week": Monday..Sunday. period "month": ends 7 days before each month end (e.g. Feb 25..Mar 24), so a
    month-end rebalance sees news up to a week old (same worst case as weekly) with ~4x fewer groups.
    """
    frame = news[["ticker", "published_at", "title"]].dropna().copy()
    frame["published_at"] = pd.to_datetime(frame["published_at"], errors="coerce", format="mixed")
    frame = frame.dropna(subset=["published_at"])
    if getattr(frame["published_at"].dt, "tz", None) is not None:
        frame["published_at"] = frame["published_at"].dt.tz_localize(None)
    frame["title"] = frame["title"].astype(str).str.strip()
    frame = frame.loc[frame["title"].str.len() >= 15]
    day = frame["published_at"].dt.normalize()
    if period == "week":
        frame["week_end"] = day + pd.to_timedelta(6 - frame["published_at"].dt.weekday, unit="D")
    elif period == "month":
        shifted = day + pd.Timedelta(days=7)
        frame["week_end"] = shifted.dt.to_period("M").dt.end_time.dt.normalize() - pd.Timedelta(days=7)
    else:
        raise ValueError(f"unknown period {period!r}")
    frame = frame.drop_duplicates(["ticker", "week_end", "title"]).sort_values("published_at")
    groups = (
        frame.groupby(["ticker", "week_end"])["title"]
        .apply(lambda s: list(s)[:max_headlines])
        .reset_index(name="headlines")
    )
    groups["available_date"] = groups["week_end"] + pd.Timedelta(days=1)
    return groups


def attach_story_summary(groups: pd.DataFrame, story_rows: pd.DataFrame) -> pd.DataFrame:
    """Latest story summary known before each news week started (as-of, no look-ahead)."""
    if groups.empty:
        return groups.assign(summary="")
    left = groups.assign(_start=groups["week_end"] - pd.Timedelta(days=6)).sort_values("_start")
    if story_rows.empty:
        return left.drop(columns=["_start"]).assign(summary="")
    right = story_rows[["ticker", "available_date", "summary"]].rename(columns={"available_date": "_story_date"}).sort_values("_story_date")
    merged = pd.merge_asof(
        left, right, left_on="_start", right_on="_story_date", by="ticker", direction="backward",
        tolerance=pd.Timedelta(days=STORY_MAX_AGE_DAYS),
    )
    merged["summary"] = merged["summary"].fillna("")
    return merged.drop(columns=["_start", "_story_date"]).sort_values(["ticker", "week_end"]).reset_index(drop=True)


def news_rows_from_answers(answers: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in answers.itertuples(index=False):
        try:
            payload = json.loads(row.answer_json)
        except (TypeError, ValueError):
            continue
        record = {"ticker": row.ticker, "available_date": pd.Timestamp(row.available_date)}
        record.update(clip_answers(payload, NEWS_QUESTIONS))
        rows.append(record)
    return pd.DataFrame(rows)


def news_context_features(news_rows: pd.DataFrame, grid: pd.DataFrame, window_days: int = 91) -> pd.DataFrame:
    """Aggregate weekly answers over the last ``window_days`` before each month end."""
    out = grid.copy()
    for column in NEWS_CONTEXT_COLUMNS:
        out[column] = np.nan
    out["nc_weeks_with_news"] = 0.0
    if news_rows.empty:
        return out
    news_rows = news_rows.sort_values("available_date")
    for ticker, rows in out.groupby("ticker").groups.items():
        sub = news_rows.loc[news_rows["ticker"].eq(ticker)]
        if sub.empty:
            continue
        dates = sub["available_date"].to_numpy()
        rel = sub["core_relevance"].to_numpy(dtype=float)
        eff = sub["story_effect"].to_numpy(dtype=float)
        per = sub["persistence"].to_numpy(dtype=float)
        sur = sub["surprise"].to_numpy(dtype=float)
        records = []
        for d in out.loc[rows, "date"].to_numpy():
            w = (dates <= d) & (dates > d - np.timedelta64(window_days, "D"))
            n = int(w.sum())
            if n == 0:
                records.append([np.nan, np.nan, np.nan, np.nan, 0.0])
                continue
            weights = rel[w]
            effect = float(np.nansum(eff[w] * weights) / weights.sum()) if np.nansum(weights) > 0 else 0.0
            lasting_neg = float(np.nanmean((eff[w] < 0) & (per[w] >= 2) & (rel[w] >= 1)))
            records.append([effect, lasting_neg, float(np.nanmean(sur[w])), float(np.nanmean(rel[w] >= 2)), math.log1p(n)])
        out.loc[rows, NEWS_CONTEXT_COLUMNS] = np.array(records)
    return out


# ---------------------------------------------------------------------------
# Combine + load
# ---------------------------------------------------------------------------


def combine_features(parts: list[pd.DataFrame]) -> pd.DataFrame:
    out = None
    for part in parts:
        keep = ["ticker", "date", *[c for c in part.columns if c in NARRATIVE_FEATURE_COLUMNS]]
        out = part[keep] if out is None else out.merge(part[keep], on=["ticker", "date"], how="outer")
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def load_narrative_features(
    path: str | Path,
    groups: Iterable[str] = ("ev", "fs", "sc", "nc"),
    shuffle_seed: int | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read narrative.csv; keep the chosen groups (prefixes); optionally shuffle across stocks.

    ``shuffle_seed`` (placebo test): within each month the rows are given to randomly chosen
    other stocks, so the inputs keep their distribution but lose their link to the company.
    """
    frame = pd.read_csv(path, parse_dates=["date"])
    prefixes = tuple(f"{g}_" for g in groups)
    # Any column with a chosen prefix (also "em_" text-embedding inputs from build_text_embeddings.py).
    columns = [c for c in frame.columns if c not in ("ticker", "date") and c.startswith(prefixes)]
    frame = frame[["ticker", "date", *columns]]
    if shuffle_seed is not None:
        rng = np.random.default_rng(int(shuffle_seed))
        parts = []
        for _, month in frame.groupby("date", sort=False):
            month = month.copy()
            month[columns] = month[columns].to_numpy()[rng.permutation(len(month))]
            parts.append(month)
        frame = pd.concat(parts, ignore_index=True)
    # A column that is missing everywhere carries nothing; drop it so imputation can't fail.
    columns = [c for c in columns if frame[c].notna().any()]
    return frame[["ticker", "date", *columns]], columns
