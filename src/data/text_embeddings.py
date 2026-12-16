"""Pretrained text embedders for the company-story inputs (free, run locally).

Each model turns text into a vector. We embed:
- each 10-K/10-Q's MD&A and Risk Factors (company name hidden), and
- each company-week of news headlines (joined into one text).

Then we squeeze the vectors into a few inputs per company-month (``em_*``):
- ``em_mdna_pc1..k`` / ``em_risk_pc1..k``  principal components of the latest filing's vectors
- ``em_mdna_yoy`` / ``em_risk_yoy``        similarity to the same kind of filing ~1 year earlier
- ``em_news_pc1..k``                       components of the last 91 days' average news vector
- ``em_news_story_sim``                    how close recent news is to the latest MD&A (on-story vs off-story)

No look-ahead:
- the principal components are fitted ONLY on texts available before ``PCA_FIT_END``
  (2013-12-31, the first walk-forward fold's training end);
- ChronoBERT uses the checkpoint trained on text up to the end of the year BEFORE each text
  (``manelalab/chrono-bert-v1-<year-1>1231``), so it never saw later events;
- other models were trained recently and may "know" later events: compare their results
  before and after the model's training cutoff.
"""

from __future__ import annotations

import gc
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

PCA_FIT_END = pd.Timestamp("2013-12-31")


@dataclass(frozen=True)
class EmbedderSpec:
    name: str
    hf_id: str  # "{vintage}" is filled with YYYY for point-in-time models
    pooling: str  # "mean" | "cls" | "last"
    max_len: int
    point_in_time: bool = False
    first_vintage: int = 1999
    last_vintage: int = 2024
    cutoff_note: str = ""
    query_prefix: str = ""


EMBEDDERS: dict[str, EmbedderSpec] = {
    "chronobert": EmbedderSpec(
        "chronobert", "manelalab/chrono-bert-v1-{vintage}1231", "mean", 512, point_in_time=True,
        cutoff_note="point-in-time: year t-1 checkpoint",
    ),
    "finbert_tone": EmbedderSpec("finbert_tone", "yiyanghkust/finbert-tone", "mean", 512, cutoff_note="BERT pretrained on financial text to ~2019"),
    "secbert": EmbedderSpec("secbert", "nlpaueb/sec-bert-base", "mean", 512, cutoff_note="pretrained on 10-K filings 1993-2019"),
    "qwen3_06b": EmbedderSpec("qwen3_06b", "Qwen/Qwen3-Embedding-0.6B", "last", 512, cutoff_note="trained 2025: may know 2016-2024 outcomes"),
}


# Anchor phrases, fixed up front (2026-12-09) from generic finance language, NOT from looking at
# which companies later did well. Score = cosine(text, phrase) minus the mean over the phrases of
# the same text type, so each score says "how much more this text sounds like X than like the
# other anchors". Names become model inputs an_<name>.
ANCHORS: dict[str, tuple[str, str]] = {
    "mdna_demand_weak": ("mdna", "Demand for our products declined and sales volumes fell compared with the prior year."),
    "mdna_demand_strong": ("mdna", "Strong customer demand drove record revenue growth this year."),
    "mdna_margin_pressure": ("mdna", "Gross margin decreased due to higher costs, pricing pressure and lower utilization."),
    "mdna_restructuring": ("mdna", "We announced a restructuring plan including workforce reductions and facility closures."),
    "mdna_turnaround": ("mdna", "We are executing a turnaround plan to restore growth and profitability."),
    "mdna_investment": ("mdna", "We are investing heavily in new capacity and research and development to support future growth."),
    "risk_liquidity": ("risk", "We may not have sufficient liquidity to meet our debt obligations and continue as a going concern."),
    "risk_customer_conc": ("risk", "A small number of customers account for a large share of our revenue and losing one would hurt results."),
    "risk_litigation": ("risk", "We are subject to government investigations, litigation and regulatory penalties."),
    "risk_supply_chain": ("risk", "Supply chain disruptions and component shortages could harm our operations."),
    "news_guidance_cut": ("news", "Company cuts guidance after missing earnings estimates; shares fall."),
    "news_beat_raise": ("news", "Company beats earnings estimates and raises full-year outlook; shares rise."),
    "news_legal": ("news", "Company faces lawsuit and regulatory investigation."),
    "news_exec_exit": ("news", "Chief executive resigns unexpectedly."),
    "news_deal": ("news", "Company agrees to acquire a rival in a multibillion-dollar deal."),
}
ANCHOR_NAMES = list(ANCHORS)


def anchor_scores(vectors: np.ndarray, kinds: np.ndarray, anchor_vecs: np.ndarray) -> np.ndarray:
    """(n_texts, n_anchors) centred cosine scores; NaN where the anchor is for another text type."""
    raw = vectors @ anchor_vecs.T  # both L2-normalised
    out = np.full(raw.shape, np.nan, dtype=np.float32)
    groups = np.array([ANCHORS[a][0] for a in ANCHOR_NAMES])
    for g in np.unique(groups):
        cols = np.where(groups == g)[0]
        rows = np.where(kinds == g)[0]
        if len(rows):
            block = raw[np.ix_(rows, cols)]
            out[np.ix_(rows, cols)] = block - block.mean(1, keepdims=True)
    return out


def vintage_for(date: pd.Timestamp, spec: EmbedderSpec) -> int:
    """Checkpoint year for a text dated ``date``: the year before, clipped to what exists."""
    return int(min(spec.last_vintage, max(spec.first_vintage, pd.Timestamp(date).year - 1)))


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------


class Encoder:
    """Thin wrapper around a Hugging Face encoder: texts -> L2-normalised float32 vectors."""

    def __init__(self, hf_id: str, pooling: str, max_len: int, device: str | None = None, cache_dir: str | None = None, token: str | None = None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.pooling = pooling
        self.max_len = max_len
        dtype = torch.float16 if device == "mps" else torch.float32
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(hf_id, cache_dir=cache_dir, token=token)
            model = AutoModel.from_pretrained(hf_id, cache_dir=cache_dir, token=token, dtype=dtype)
        except ValueError:
            # Old BERT repos (e.g. yiyanghkust/finbert-tone) have no model_type / tokenizer config,
            # which the Auto classes in transformers 5 need: load them as plain BERT.
            from transformers import BertModel, BertTokenizerFast

            self.tokenizer = BertTokenizerFast.from_pretrained(hf_id, cache_dir=cache_dir, token=token)
            model = BertModel.from_pretrained(hf_id, cache_dir=cache_dir, token=token, dtype=dtype)
        if pooling == "last":
            self.tokenizer.padding_side = "left"
        self.model = model.to(device).eval()

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [t if t else "." for t in texts[i : i + batch_size]]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
                hidden = self.model(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                if self.pooling == "cls":
                    vec = hidden[:, 0]
                elif self.pooling == "last":
                    vec = hidden[:, -1]  # left padding: last position is the last real token
                else:
                    vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                vec = torch.nn.functional.normalize(vec, dim=-1)
                out.append(vec.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device == "mps":
            self.torch.mps.empty_cache()


def embed_by_vintage(
    frame: pd.DataFrame,
    text_column: str,
    date_column: str,
    spec: EmbedderSpec,
    make_encoder: Callable[[str], "Encoder"],
    cache_root: Path | None = None,
    batch_size: int = 16,
    anchors_out: dict | None = None,
) -> np.ndarray:
    """Embed ``frame[text_column]``; point-in-time models use one checkpoint per text year.

    Downloaded checkpoints are deleted after use (``cache_root``) to keep disk use low.
    """
    vectors: np.ndarray | None = None
    if spec.point_in_time:
        vintages = frame[date_column].map(lambda d: vintage_for(d, spec))
        groups = sorted(vintages.unique())
    else:
        vintages = pd.Series(0, index=frame.index)
        groups = [0]
    for vintage in groups:
        rows = np.where(vintages.to_numpy() == vintage)[0]
        hf_id = spec.hf_id.format(vintage=vintage)
        print(f"  {spec.name}: {hf_id} for {len(rows)} texts")
        encoder = make_encoder(hf_id)
        part = encoder.encode(frame[text_column].iloc[rows].tolist(), batch_size=batch_size)
        if anchors_out is not None:  # anchor phrases embedded with the SAME checkpoint as the texts
            avec = encoder.encode([ANCHORS[a][1] for a in ANCHOR_NAMES], batch_size=batch_size)
            kinds = frame["kind"].iloc[rows].replace({"bus": "none"}).to_numpy() if "kind" in frame else np.array([""] * len(rows))
            if "scores" not in anchors_out:
                anchors_out["scores"] = np.full((len(frame), len(ANCHOR_NAMES)), np.nan, dtype=np.float32)
            anchors_out["scores"][rows] = anchor_scores(part, kinds, avec)
        encoder.close()
        if vectors is None:
            vectors = np.zeros((len(frame), part.shape[1]), dtype=np.float32)
        vectors[rows] = part
        if spec.point_in_time and cache_root is not None:
            remove_cached_model(Path(cache_root), hf_id)
    return vectors if vectors is not None else np.zeros((0, 0), dtype=np.float32)


def remove_cached_model(cache_root: Path, hf_id: str) -> None:
    """Delete a downloaded model, including the blob files its snapshot links point to."""
    for path in Path(cache_root).glob(f"models--{hf_id.replace('/', '--')}"):
        for link in path.rglob("*"):
            if link.is_symlink():
                target = link.resolve()
                if target.is_file():
                    target.unlink(missing_ok=True)
        shutil.rmtree(path, ignore_errors=True)


def orphan_blobs(cache_root: Path) -> list[Path]:
    """Blob files under ``cache_root`` that no snapshot link points to (left by older cleanups)."""
    cache_root = Path(cache_root)
    used = {link.resolve() for link in cache_root.rglob("*") if link.is_symlink()}
    blobs = [f for d in cache_root.rglob("blobs") if d.is_dir() for f in d.rglob("*")]  # incl. shared blobs/xx/ layout
    return [f for f in blobs if f.is_file() and not f.is_symlink() and not f.name.startswith(".") and f.resolve() not in used]


# ---------------------------------------------------------------------------
# Reduction to model inputs
# ---------------------------------------------------------------------------


def fit_pca(vectors: np.ndarray, fit_mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and top-k directions from rows in ``fit_mask`` only (no later data)."""
    fit = vectors[fit_mask]
    if len(fit) < k + 1:
        raise ValueError(f"Only {len(fit)} rows before the PCA fit date; need more than {k}")
    mean = fit.mean(0)
    _, _, vt = np.linalg.svd(fit - mean, full_matrices=False)
    return mean, vt[:k]


def project(vectors: np.ndarray, mean: np.ndarray, components: np.ndarray) -> np.ndarray:
    return (vectors - mean) @ components.T


def yoy_similarity(meta: pd.DataFrame, vectors: np.ndarray, window_days: int = 75) -> np.ndarray:
    """Cosine similarity to the same company's same-form filing ~365 days earlier (NaN if none)."""
    out = np.full(len(meta), np.nan, dtype=np.float32)
    kind = meta["form"].astype(str).str.upper().str[:4].to_numpy()
    for (ticker, k), idx in meta.groupby([meta["ticker"], kind]).indices.items():
        idx = idx[np.argsort(meta["available_date"].to_numpy()[idx])]
        dates = meta["available_date"].to_numpy()[idx]
        for j in range(1, len(idx)):
            target = dates[j] - np.timedelta64(365, "D")
            gaps = np.abs((dates[:j] - target) / np.timedelta64(1, "D"))
            best = int(np.argmin(gaps))
            if gaps[best] <= window_days:
                a, b = vectors[idx[j]], vectors[idx[best]]
                if np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0:
                    out[idx[j]] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return out


def filing_inputs(meta: pd.DataFrame, mdna_vec: np.ndarray, risk_vec: np.ndarray, k: int = 6, extra: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Per filing: em_<label>_pc1..k and em_<label>_yoy for mdna, risk (+ extra, e.g. {"bus": ...})."""
    meta = meta.reset_index(drop=True)
    fit = (meta["available_date"] <= PCA_FIT_END).to_numpy()
    rows = meta[["ticker", "available_date"]].copy()
    sections = {"mdna": mdna_vec, "risk": risk_vec, **(extra or {})}
    for label, vec in sections.items():
        has = np.linalg.norm(vec, axis=1) > 0
        cols = [f"em_{label}_pc{i + 1}" for i in range(k)]
        if (fit & has).sum() <= k:
            print(f"  {label}: too few texts before {PCA_FIT_END.date()} for PCA; left empty")
            for c in cols + [f"em_{label}_yoy"]:
                rows[c] = np.nan
            continue
        mean, comps = fit_pca(vec, fit & has, k)
        pcs = project(vec, mean, comps)
        pcs[~has] = np.nan
        for i, c in enumerate(cols):
            rows[c] = pcs[:, i]
        sim = yoy_similarity(meta, vec)
        sim[~has] = np.nan
        rows[f"em_{label}_yoy"] = sim
    return rows


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else np.nan


def news_inputs(
    weeks: pd.DataFrame,
    news_vec: np.ndarray,
    grid: pd.DataFrame,
    story_dates: pd.DataFrame,
    story_vec: np.ndarray,
    k: int = 6,
    window_days: int = 91,
    story_max_age_days: int = 200,
    bus_dates: pd.DataFrame | None = None,
    bus_vec: np.ndarray | None = None,
    news_anchor_scores: np.ndarray | None = None,
    anchor_names: list[str] | None = None,
    bus_max_age_days: int = 400,
) -> pd.DataFrame:
    """Month-end news inputs from the bundles in the last ``window_days``.

    em_news_pc1..k (PCs of the average news vector), em_news_story_sim (vs latest MD&A),
    em_news_bus_sim (vs latest 10-K Business section), em_news_drift (1 - cosine between this
    window's average and the window one month earlier), and an_<news anchor> averages.
    """
    weeks = weeks.reset_index(drop=True)
    fit = (weeks["available_date"] <= PCA_FIT_END).to_numpy()
    if fit.sum() <= k:  # tiny test sets: fall back to the earliest 20% (still before most test folds)
        fit = (weeks["available_date"] <= weeks["available_date"].quantile(0.2)).to_numpy()
    mean, comps = fit_pca(news_vec, fit, k)
    out = grid[["ticker", "date"]].copy()
    anchor_names = anchor_names or []
    cols = [f"em_news_pc{i + 1}" for i in range(k)] + ["em_news_story_sim", "em_news_bus_sim", "em_news_drift"] + [f"an_{a}" for a in anchor_names]
    values = np.full((len(out), len(cols)), np.nan, dtype=np.float32)
    refs = [(story_dates.reset_index(drop=True), story_vec, story_max_age_days, k)]
    if bus_dates is not None and bus_vec is not None and len(bus_vec):
        refs.append((bus_dates.reset_index(drop=True), bus_vec, bus_max_age_days, k + 1))
    ref_index = [r[0].groupby("ticker").indices for r in refs]
    by_ticker_news = weeks.groupby("ticker").indices
    n_all_dates = weeks["available_date"].to_numpy()
    grid_dates = out["date"].to_numpy()
    month = np.timedelta64(31, "D")
    win = np.timedelta64(window_days, "D")
    for ticker, grid_idx in out.groupby("ticker").indices.items():
        n_idx = by_ticker_news.get(ticker)
        if n_idx is None:
            continue
        n_dates = n_all_dates[n_idx]
        for g in grid_idx:
            d = grid_dates[g]
            w = (n_dates <= d) & (n_dates > d - win)
            if not w.any():
                continue
            avg = news_vec[n_idx[w]].mean(0)
            values[g, :k] = project(avg[None, :], mean, comps)[0]
            for (ref_dates, ref_vec, max_age, col), idx_map in zip(refs, ref_index):
                r_idx = idx_map.get(ticker)
                if r_idx is None:
                    continue
                r_dates = ref_dates["available_date"].to_numpy()[r_idx]
                ok = (r_dates <= d) & (r_dates > d - np.timedelta64(max_age, "D"))
                if ok.any():
                    values[g, col] = _cos(avg, ref_vec[r_idx[ok][np.argmax(r_dates[ok])]])
            prev = (n_dates <= d - month) & (n_dates > d - month - win)
            if prev.any():
                values[g, k + 2] = 1.0 - _cos(avg, news_vec[n_idx[prev]].mean(0))
            if news_anchor_scores is not None and anchor_names:
                values[g, k + 3 :] = np.nanmean(news_anchor_scores[n_idx[w]], axis=0)
    out[cols] = values
    return out


def asof_to_grid(grid: pd.DataFrame, rows: pd.DataFrame, columns: Iterable[str], max_age_days: int) -> pd.DataFrame:
    """Latest filing row on or before each month end (within ``max_age_days``), per column group."""
    columns = list(columns)
    right = rows[["ticker", "available_date", *columns]].sort_values("available_date")
    merged = pd.merge_asof(
        grid.sort_values("date"), right, left_on="date", right_on="available_date", by="ticker",
        direction="backward", tolerance=pd.Timedelta(days=max_age_days),
    )
    return merged.drop(columns=["available_date"]).sort_values(["ticker", "date"]).reset_index(drop=True)


def chunk_text(text: str, max_chars: int) -> str:
    """Keep the opening of a section (the overview is where the story is told)."""
    text = " ".join(str(text or "").split())
    return text[:max_chars]


def finite_share(frame: pd.DataFrame) -> pd.Series:
    return frame.notna().mean().round(2)


__all__ = [
    "EMBEDDERS", "EmbedderSpec", "Encoder", "PCA_FIT_END", "asof_to_grid", "chunk_text", "embed_by_vintage",
    "filing_inputs", "fit_pca", "news_inputs", "project", "vintage_for", "yoy_similarity", "finite_share", "math",
]
