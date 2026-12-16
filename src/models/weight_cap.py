"""Per-stock weight cap for long-only softmax portfolios.

``cap_weights`` clips every weight at ``max_weight`` and hands the clipped
excess to the stocks that are still below the cap, in proportion to their
current weight, repeating until nothing is above the cap. The result still
sums to 1, stays long-only, and keeps gradients for the uncapped stocks.

With a cap of c, a portfolio has to hold at least ceil(1 / c) stocks
(5% -> 20 stocks, 10% -> 10, 20% -> 5). If there are fewer valid stocks
than that, the cap is loosened to 1 / n for that sample so it stays feasible.
"""
from __future__ import annotations

import torch


def cap_weights(
    weights: torch.Tensor,
    max_weight: float | None,
    mask: torch.Tensor | None = None,
    max_iters: int = 100,
    tol: float = 1e-6,
    exempt: torch.Tensor | None = None,
) -> torch.Tensor:
    """``exempt`` (bool, same shape) marks rows with no cap (e.g. a CASH asset). Their weight is left
    as the softmax gave it; the stocks share the rest, each capped at ``max_weight`` of the whole
    portfolio, and clipped excess goes only to other stocks."""
    if max_weight is None or max_weight <= 0 or max_weight >= 1:
        return weights

    if mask is None:
        valid = torch.ones_like(weights, dtype=torch.bool)
    else:
        valid = mask.bool()
    if exempt is not None:
        exempt = exempt.bool() & valid
        valid = valid & ~exempt
    n_valid = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(weights.dtype)
    cap = torch.maximum(torch.full_like(n_valid, float(max_weight)), 1.0 / n_valid)
    if exempt is not None:
        cap = torch.where(exempt, torch.ones_like(weights), cap.expand_as(weights))

    w = weights
    for _ in range(max_iters):
        over = w > cap + tol
        if not bool(over.any()):
            break
        clipped = torch.minimum(w, cap)
        excess = (w - clipped).sum(dim=-1, keepdim=True)
        free = valid & (clipped < cap - tol)
        free_mass = (clipped * free).sum(dim=-1, keepdim=True)
        share = torch.where(free, clipped / free_mass.clamp_min(1e-12), torch.zeros_like(clipped))
        w = clipped + excess * share
    return torch.minimum(w, cap)


def materialize_cash_index(model_cfg: dict, feature_names) -> dict:
    """Fill model_cfg['cash_feature_index'] from model_cfg['cash_feature'] and the datamodule's feature names."""
    name = model_cfg.get("cash_feature")
    if name and model_cfg.get("cash_feature_index") is None:
        names = list(feature_names)
        if name not in names:
            raise ValueError(f"cash_feature {name!r} is not an input column")
        model_cfg = dict(model_cfg)
        model_cfg["cash_feature_index"] = names.index(name)
    return model_cfg
