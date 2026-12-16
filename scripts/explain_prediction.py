"""Explain the live v5 prediction: which inputs drive each stock's weight.

    nice -n 10 .venv/bin/python scripts/explain_prediction.py [--steps 50] [--repeats 5]

Uses the saved models in models_live/<val_end>/ and the data already in data/live
(no download, like --skip-update), rebuilds the exact input tensor of the latest
prediction, and writes explain/:

- Integrated Gradients (IG) of each stock's score (the logit before softmax and cap)
  with respect to that stock's OWN 12-month input window, baseline = all zeros
  (= the training mean, since inputs are z-scored), summed over the 12 months,
  averaged over the 6 models. For the attention model the other stocks stay at their
  real values, so this is exact per-stock IG even with the cross-stock encoder.
- Group permutation importance on the final weights (6-model average + 5% cap).
  Stock-specific groups are shuffled across stocks; market-wide groups (macro,
  Fear & Greed) are identical for every stock, so shuffling across stocks would do
  nothing: they are instead replaced by the 12-month window of a random other date.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from src.live import predict as live  # noqa: E402
from predict_next_quarter import build_datamodule, load_models  # noqa: E402

OUT = ROOT / "explain"
GROUP_NAMES = {
    "price": "Price / technical (px_*)",
    "fundamentals": "Fundamentals (SEC filings)",
    "news": "News (Finnhub + FinBERT)",
    "macro": "Macro / economy (econ_*)",
    "fear_greed": "Fear & Greed (fg_*)",
    "kronos": "Kronos price forecast (tfm_krn_*)",
}
MARKET_WIDE = {"macro", "fear_greed"}


def group_of(name: str) -> str:
    if name.startswith("tfm_"):
        return "kronos"
    if name.startswith("px_"):
        return "price"
    if name.startswith("fg_"):
        return "fear_greed"
    if name.startswith("econ_"):
        return "macro"
    if name.startswith("news_") or name == "has_news":
        return "news"
    return "fundamentals"


# ---------------------------------------------------------------- model pieces
def attn_history(model, x: torch.Tensor) -> torch.Tensor:
    """[N, S, F] -> per-stock history embedding [N, H] (same as model.forward with full masks)."""
    h = model.input_projection(x) + model.position_embedding[:, : x.shape[1], :]
    h = model.history_encoder(h)
    return model.history_pool(h)


def attn_scores(model, emb: torch.Tensor) -> torch.Tensor:
    """[B, N, H] -> scores [B, N]."""
    c = model.norm(model.ticker_encoder(emb))
    return model.score_head(c).squeeze(-1)


def full_scores(family: str, model, x: torch.Tensor) -> torch.Tensor:
    """x [N, S, F] -> scores [N] (logits before softmax/cap)."""
    if family == "attention":
        return attn_scores(model, attn_history(model, x)[None])[0]
    return model(x[None])["scores"][0]


def own_scores_attention(model, x_path: torch.Tensor, emb_real: torch.Tensor, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """score_i when ONLY stock i's input is x_path[i] and all others stay real.

    Returns (scores [N], emb_path [N, H]) with scores differentiable w.r.t. x_path.
    """
    n = x_path.shape[0]
    emb_path = attn_history(model, x_path)
    out = []
    for start in range(0, n, chunk):
        idx = torch.arange(start, min(start + chunk, n))
        onehot = torch.zeros(len(idx), n, 1)
        onehot[torch.arange(len(idx)), idx, 0] = 1.0
        emb = emb_real[None] * (1 - onehot) + emb_path[None] * onehot
        out.append(attn_scores(model, emb)[torch.arange(len(idx)), idx])
    return torch.cat(out), emb_path


def integrated_gradients(family: str, model, x: torch.Tensor, steps: int, chunk: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IG of score_i w.r.t. stock i's own inputs. Returns (attr [N,S,F], score(x) [N], score(baseline_i) [N])."""
    n = x.shape[0]
    grads = torch.zeros_like(x)
    if family == "attention":
        with torch.no_grad():
            emb_real = attn_history(model, x)
            real = attn_scores(model, emb_real[None])[0]
            base, _ = own_scores_attention(model, torch.zeros_like(x), emb_real, chunk)
        for k in range(steps):
            alpha = (k + 0.5) / steps
            xa = (alpha * x).detach().requires_grad_(True)
            emb_path = attn_history(model, xa)
            g_emb = torch.zeros_like(emb_path)
            emb_leaf = emb_path.detach().requires_grad_(True)
            for start in range(0, n, chunk):
                idx = torch.arange(start, min(start + chunk, n))
                onehot = torch.zeros(len(idx), n, 1)
                onehot[torch.arange(len(idx)), idx, 0] = 1.0
                emb = emb_real[None] * (1 - onehot) + emb_leaf[None] * onehot
                s = attn_scores(model, emb)[torch.arange(len(idx)), idx].sum()
                g_emb += torch.autograd.grad(s, emb_leaf)[0]
            grads += torch.autograd.grad(emb_path, xa, grad_outputs=g_emb)[0]
    else:  # BiLSTM: each stock's score depends only on its own window -> one backward per step
        with torch.no_grad():
            real = full_scores(family, model, x)
            base = full_scores(family, model, torch.zeros_like(x))
        for k in range(steps):
            alpha = (k + 0.5) / steps
            xa = (alpha * x).detach().requires_grad_(True)
            s = full_scores(family, model, xa).sum()
            grads += torch.autograd.grad(s, xa)[0]
    attr = x * grads / steps
    return attr.detach().numpy(), real.numpy(), base.numpy()


# ---------------------------------------------------------------- final weights
def final_weights(models, x: torch.Tensor, tickers: list[str]) -> pd.Series:
    """Same as predict_next_quarter: average 6 capped model weights, renormalise, tidy with 5% cap."""
    n, s, _ = x.shape
    masks = dict(history_attention_mask=torch.ones(1, n, s, dtype=torch.bool),
                 ticker_attention_mask=torch.ones(1, n, dtype=torch.bool))
    with torch.no_grad():
        w = np.mean([m(x[None], **masks)["weights"][0].numpy() for _, _, m in models], axis=0)
    w = pd.Series(w / w.sum(), index=tickers)
    tidy = live.tidy_weights(w.copy(), cap=0.05, floor=1e-4)
    return tidy.reindex(tickers).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None, help="default: newest folder in models_live/")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    model_dir = Path(a.model_dir) if a.model_dir else max(p for p in (ROOT / "models_live").iterdir() if p.is_dir()).relative_to(ROOT)
    dm = build_datamodule(model_dir)
    names = list(dm.feature_names)
    sample = live.latest_sample(dm.combined_frame, names, dm.max_sequence_length)
    x = sample["features"][0]  # [N, S, F]
    tickers = sample["tickers"]
    n, s, f = x.shape
    models = load_models(model_dir, dm)
    print(f"as_of {sample['as_of']:%Y-%m}  stocks {n}  seq {s}  features {f}  models {len(models)}  ({time.time()-t0:.0f}s)", flush=True)

    groups = {nm: group_of(nm) for nm in names}
    meta = json.loads((ROOT / "data/live/qai_preprocess_metadata.json").read_text())
    stats = meta["scaling_stats"]

    # --- check against the saved prediction
    base_w = final_weights(models, x, tickers)
    saved = ROOT / "predictions"
    saved_files = sorted(saved.glob("weights_*.csv"))
    check = {}
    if saved_files:
        sv = pd.read_csv(saved_files[-1]).set_index("ticker")
        check = {"file": saved_files[-1].name,
                 "max_abs_diff_vs_saved_weight": float((base_w.reindex(sv.index).fillna(0) - sv["weight"]).abs().max()),
                 "features_month_saved": str(sv["features_month"].iloc[0])}
        print("check vs saved:", check, flush=True)

    # --- Integrated Gradients per model
    ig_models, real_s, base_s, fam_of = [], [], [], []
    for name, family, model in models:
        t1 = time.time()
        with torch.no_grad():
            ref = model(x[None])["scores"][0]
            mine = full_scores(family, model, x)
        assert torch.allclose(ref, mine, atol=1e-4), f"re-implementation mismatch for {family} {name}"
        attr, real, base = integrated_gradients(family, model, x, a.steps, a.chunk)
        gap = attr.sum(axis=(1, 2)) - (real - base)
        print(f"  {family:9s} run {name}: IG {time.time()-t1:.0f}s; completeness |gap| median "
              f"{np.median(np.abs(gap)):.4f} vs median |score-baseline| {np.median(np.abs(real-base)):.4f}", flush=True)
        ig_models.append(attr.sum(axis=1))  # [N, F] summed over months
        real_s.append(real)
        base_s.append(base)
        fam_of.append(family)
    ig_all = np.stack(ig_models)  # [M, N, F]
    ig = ig_all.mean(axis=0)  # [N, F]
    ig_rel = ig - ig.mean(axis=0, keepdims=True)  # vs the average stock (what matters after softmax)
    gaps = ig_all.sum(axis=2) - (np.stack(real_s) - np.stack(base_s))
    delta = np.stack(real_s) - np.stack(base_s)
    completeness = {"median_abs_gap": float(np.median(np.abs(gaps))),
                    "median_abs_score_minus_baseline": float(np.median(np.abs(delta))),
                    "relative_gap_pct": float(100 * np.median(np.abs(gaps)) / max(np.median(np.abs(delta)), 1e-12)),
                    "corr_sum_ig_vs_delta": float(np.corrcoef(ig_all.sum(axis=2).ravel(), delta.ravel())[0, 1])}

    # family agreement
    fam = np.array(fam_of)
    ig_att = np.abs(ig_all[fam == "attention"].mean(axis=0)).mean(axis=0)
    ig_lstm = np.abs(ig_all[fam == "bilstm"].mean(axis=0)).mean(axis=0)
    rel_att = ig_all[fam == "attention"].mean(axis=0)
    rel_lstm = ig_all[fam == "bilstm"].mean(axis=0)
    rel_att = rel_att - rel_att.mean(axis=0)
    rel_lstm = rel_lstm - rel_lstm.mean(axis=0)
    agree = {"spearman_feature_importance_att_vs_lstm": float(pd.Series(ig_att).corr(pd.Series(ig_lstm), method="spearman")),
             "corr_stock_level_attributions_att_vs_lstm": float(np.corrcoef(rel_att.ravel(), rel_lstm.ravel())[0, 1])}

    # --- permutation importance on final weights
    combined = dm.combined_frame
    month_cols = {g: [nm for nm in names if groups[nm] == g] for g in GROUP_NAMES}
    # market-wide windows from other dates: one value per date (median across stocks)
    per_date = combined.groupby("quarter_end_date")[names].median().sort_index()
    as_of = sample["as_of"]
    candidate_ends = [d for i, d in enumerate(per_date.index) if i >= s - 1 and d < as_of - pd.DateOffset(months=s)]
    perm_rows = {}
    for g, cols in month_cols.items():
        ci = [names.index(c) for c in cols]
        deltas, turns = [], []
        for _ in range(a.repeats):
            xp = x.clone()
            if g in MARKET_WIDE:
                end = candidate_ends[rng.integers(len(candidate_ends))]
                pos = per_date.index.get_loc(end)
                window = torch.tensor(per_date.iloc[pos - s + 1: pos + 1][cols].to_numpy(dtype="float32"))
                xp[:, :, ci] = window[None].expand(n, s, len(ci))
            else:
                perm = torch.tensor(rng.permutation(n))
                xp[:, :, ci] = x[perm][:, :, ci]
            dw = (final_weights(models, xp, tickers) - base_w).abs()
            deltas.append(100 * dw.mean())
            turns.append(100 * 0.5 * dw.sum())
        perm_rows[g] = (float(np.mean(deltas)), float(np.mean(turns)))
        print(f"  permutation {g}: mean |dw| {perm_rows[g][0]:.4f} pp, turnover {perm_rows[g][1]:.1f}%", flush=True)

    # --- tables
    OUT.mkdir(exist_ok=True)
    absig = np.abs(ig).mean(axis=0)
    absrel = np.abs(ig_rel).mean(axis=0)
    gser = pd.Series(groups)
    grp = pd.DataFrame({
        "group": list(GROUP_NAMES),
        "label": [GROUP_NAMES[g] for g in GROUP_NAMES],
        "n_features": [len(month_cols[g]) for g in GROUP_NAMES],
        "shuffle_method": ["random other date (market-wide)" if g in MARKET_WIDE else "shuffled across stocks" for g in GROUP_NAMES],
        "permutation_importance_pp": [perm_rows[g][0] for g in GROUP_NAMES],
        "permutation_turnover_pct": [perm_rows[g][1] for g in GROUP_NAMES],
        "share_of_total_IG_pct": [100 * absig[gser.values == g].sum() / absig.sum() for g in GROUP_NAMES],
        "share_of_relative_IG_pct": [100 * absrel[gser.values == g].sum() / absrel.sum() for g in GROUP_NAMES],
        "share_IG_attention_pct": [100 * ig_att[gser.values == g].sum() / ig_att.sum() for g in GROUP_NAMES],
        "share_IG_bilstm_pct": [100 * ig_lstm[gser.values == g].sum() / ig_lstm.sum() for g in GROUP_NAMES],
    }).sort_values("permutation_importance_pp", ascending=False)
    grp.round(4).to_csv(OUT / "group_importance.csv", index=False)

    top20 = base_w.sort_values(ascending=False).index[:20]
    pos20 = [tickers.index(t) for t in top20]
    feat = pd.DataFrame({
        "feature": names, "group": [groups[nm] for nm in names],
        "mean_abs_IG": absig, "share_pct": 100 * absig / absig.sum(),
        "mean_abs_relative_IG": absrel, "relative_share_pct": 100 * absrel / absrel.sum(),
        "mean_signed_IG_top20": ig[pos20].mean(axis=0),
        "mean_signed_relative_IG_top20": ig_rel[pos20].mean(axis=0),
        "share_attention_pct": 100 * ig_att / ig_att.sum(), "share_bilstm_pct": 100 * ig_lstm / ig_lstm.sum(),
    }).sort_values("mean_abs_IG", ascending=False)
    feat.round(5).to_csv(OUT / "feature_importance.csv", index=False)

    # latest-month values (z) -> raw, and cross-sectional percentile
    # latest month in which each input actually differs across stocks: in a partial month the
    # price inputs are not computed yet and every stock gets the same imputed value
    xs = x.numpy()
    last_real = [s - 1 if groups[names[j]] in MARKET_WIDE else
                 max([t for t in range(s) if xs[:, t, j].std() > 1e-5], default=s - 1) for j in range(f)]
    z_last = np.stack([xs[:, last_real[j], j] for j in range(f)], axis=1)
    month_end = [d for d in sorted(combined["quarter_end_date"].unique()) if d <= as_of][-s:]
    imputed_last = {names[j]: f"{pd.Timestamp(month_end[last_real[j]]):%Y-%m}" for j in range(f) if last_real[j] != s - 1}
    raw_last = np.array([[z_last[i, j] * stats[nm]["std"] + stats[nm]["mean"] if nm in stats else np.nan
                          for j, nm in enumerate(names)] for i in range(n)])
    pct = pd.DataFrame(z_last).rank(pct=True).to_numpy() * 100
    with torch.no_grad():
        ens_score = np.mean([full_scores(fm, m, x).numpy() for (_, fm, m) in models], axis=0)
    precap = np.mean([torch.softmax(torch.tensor(r), 0).numpy() for r in real_s], axis=0)

    held = base_w[base_w > 0].sort_values(ascending=False)
    not_held = [t for t in pd.Series(ens_score, index=tickers).sort_values().index if base_w[t] == 0]
    picks = [(t, "top 10") for t in held.index[:10]] + [(t, "lowest held") for t in held.index[-5:]] + \
            [(t, "lowest scored (not held)") for t in not_held[:5]]

    def describe(i: int, j: int) -> str:
        nm = names[j]
        if groups[nm] in MARKET_WIDE:
            return f"{nm} {ig_rel[i, j]:+.3f} (value {raw_last[i, j]:.3g}, market-wide)"
        return f"{nm} {ig_rel[i, j]:+.3f} (value {raw_last[i, j]:.3g}, pctl {pct[i, j]:.0f})"

    rows = []
    for t, kind in picks:
        i = tickers.index(t)
        order = np.argsort(ig_rel[i])
        r = {"ticker": t, "kind": kind, "final_weight_pct": round(100 * base_w[t], 3),
             "precap_weight_pct": round(100 * precap[i], 3), "ensemble_score": round(float(ens_score[i]), 3),
             "score_rank": int((ens_score > ens_score[i]).sum() + 1)}
        for k, j in enumerate(order[::-1][:3], 1):
            r[f"pos{k}"] = describe(i, j)
        for k, j in enumerate(order[:2], 1):
            r[f"neg{k}"] = describe(i, j)
        r["group_contrib"] = "; ".join(f"{g} {ig_rel[i, gser.values == g].sum():+.2f}" for g in GROUP_NAMES)
        rows.append(r)
    top = pd.DataFrame(rows)
    top.to_csv(OUT / "top_stocks.csv", index=False)

    runtime = time.time() - t0
    info = {"as_of": f"{as_of:%Y-%m}", "model_dir": str(model_dir), "stocks": n, "seq": s, "features": f,
            "ig_steps": a.steps, "perm_repeats": a.repeats, "runtime_s": round(runtime),
            "check_vs_saved": check,
            "inputs_constant_in_latest_month_value_shown_from": imputed_last, "completeness": completeness, "family_agreement": agree,
            "feature_groups": {g: month_cols[g] for g in GROUP_NAMES}}
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2))
    write_summary(OUT / "summary.md", info, grp, feat, top)
    print(f"done in {runtime:.0f}s -> {OUT}")


def write_summary(path: Path, info: dict, grp: pd.DataFrame, feat: pd.DataFrame, top: pd.DataFrame) -> None:
    L = [f"# Why the model picks what it picks ({info['as_of']} prediction)", "",
         f"Model: 6 live v5 models ({info['model_dir']}), {info['stocks']} stocks, {info['seq']}-month window, "
         f"{info['features']} inputs. Integrated Gradients with {info['ig_steps']} steps; permutation with "
         f"{info['perm_repeats']} repeats.", "",
         "## Which input groups matter", "",
         "| Group | # inputs | Shuffle test: avg weight change per stock (pp) | Portfolio turnover caused | Share of IG (raw) | Share of IG (vs avg stock) |",
         "|---|---|---|---|---|---|"]
    for _, r in grp.iterrows():
        L.append(f"| {r['label']} | {r['n_features']} | {r['permutation_importance_pp']:.3f} | {r['permutation_turnover_pct']:.1f}% "
                 f"| {r['share_of_total_IG_pct']:.1f}% | {r['share_of_relative_IG_pct']:.1f}% |")
    L += ["", "Shuffle test: scramble one group of inputs and see how much the final portfolio moves. "
          "Turnover = share of the portfolio that would have to be traded.", "",
          "## Top 15 single inputs (mean |IG| across stocks)", "", "| Feature | Group | Share | Avg push on top-20 holdings (vs avg stock) |", "|---|---|---|---|"]
    for _, r in feat.head(15).iterrows():
        L.append(f"| {r['feature']} | {r['group']} | {r['share_pct']:.1f}% | {r['mean_signed_relative_IG_top20']:+.3f} |")
    L += ["", "## Why each stock", "",
          "Attribution is relative to the average stock (IG minus the cross-stock mean), in score (logit) units. "
          "+0.5 roughly means the input multiplies the stock's pre-cap weight by e^0.5 = 1.65x. Value = latest month; pctl = cross-sectional percentile.", ""]
    for _, r in top.iterrows():
        L.append(f"- **{r['ticker']}** ({r['kind']}, weight {r['final_weight_pct']:.2f}%, score rank {r['score_rank']}): "
                 f"up: {r['pos1']}; {r['pos2']}; {r['pos3']}. down: {r['neg1']}; {r['neg2']}.")
    c, ag = info["completeness"], info["family_agreement"]
    L += ["", "## Checks and caveats", "",
          f"- Rebuilt weights vs saved file: max diff {info['check_vs_saved'].get('max_abs_diff_vs_saved_weight', float('nan')):.2e}.",
          f"- IG completeness: median |sum IG - (score - baseline score)| = {c['median_abs_gap']:.4f} vs median |score - baseline| "
          f"{c['median_abs_score_minus_baseline']:.4f} ({c['relative_gap_pct']:.1f}%); correlation {c['corr_sum_ig_vs_delta']:.3f}.",
          f"- Attention vs BiLSTM: feature-importance rank correlation {ag['spearman_feature_importance_att_vs_lstm']:.2f}; "
          f"stock-level attribution correlation {ag['corr_stock_level_attributions_att_vs_lstm']:.2f}.",
          "- Macro and Fear & Greed inputs are the same for every stock, so they cannot by themselves rank stocks; "
          "they act through interactions (e.g. 'in this macro regime prefer high-beta names'). Raw IG gives them a lot of credit "
          "for shifting all scores together, which the softmax ignores; the 'vs avg stock' column removes that.",
          "- IG is summed over the 12-month window; the value shown is the latest month in which the input differs across stocks.",
          ("- DATA ISSUE: in the latest month these inputs hold one imputed value for every stock (the month is not finished, so they "
           "were not computed yet), so the live prediction gets no fresh signal from them for that month: "
           + ", ".join(f"{k} (value shown from {v})" for k, v in info["inputs_constant_in_latest_month_value_shown_from"].items()) + ".")
          if info["inputs_constant_in_latest_month_value_shown_from"] else "",
          "- An input sitting at percentile ~50 with a round value for many stocks (e.g. rd_intensity) is usually the train-median fill for a missing value.",
          "- Attributions are about this one prediction date, not a general rule the model always follows.",
          "- Baseline = zeros = the training-period average of each input, not the current cross-sectional average."]
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
