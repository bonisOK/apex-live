"""Learned text themes: squeeze many text-embedding inputs into a few themes the model learns itself.

Instead of hand-written anchor phrases or fixed PCA directions, the text-embedding columns
(e.g. em_mdna_pc1..32, em_risk_pc1..32, em_bus_pc1..32, em_news_pc1..32) go through one small
trainable layer (dropout -> linear, no bias) that outputs ``theme_dim`` themes. That layer is
trained end to end with the portfolio loss, so the themes are whatever directions help returns.
All other inputs pass through unchanged. Heavy input dropout on the text columns, the small
theme count and the optimizer's weight decay guard against memorising noise on a small panel.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import torch
from torch import nn


def theme_column_indices(feature_names: Sequence[str], prefixes: Iterable[str] | None) -> list[int]:
    """Positions of the columns that start with any of ``prefixes`` (empty if none given)."""
    prefixes = tuple(prefixes or ())
    if not prefixes:
        return []
    return [i for i, name in enumerate(feature_names) if name.startswith(prefixes) and re.search(r"\d+$", name)]


def materialize_theme_columns(model_cfg: dict, feature_names: Sequence[str]) -> dict:
    """Fill model_cfg['theme_columns'] from model_cfg['theme_prefixes'] and the datamodule's feature names."""
    if model_cfg.get("theme_prefixes") and not model_cfg.get("theme_columns"):
        cols = theme_column_indices(feature_names, model_cfg["theme_prefixes"])
        if not cols:
            raise ValueError(f"theme_prefixes {model_cfg['theme_prefixes']} match no input column")
        model_cfg = dict(model_cfg)
        model_cfg["theme_columns"] = cols
    return model_cfg


class ThemeBottleneck(nn.Module):
    def __init__(self, input_dim: int, theme_columns: Sequence[int] | None, theme_dim: int = 10, dropout: float = 0.3) -> None:
        super().__init__()
        cols = sorted(int(c) for c in (theme_columns or []))
        self.active = bool(cols)
        rest = [i for i in range(input_dim) if i not in set(cols)]
        self.register_buffer("theme_idx", torch.tensor(cols, dtype=torch.long), persistent=False)
        self.register_buffer("rest_idx", torch.tensor(rest, dtype=torch.long), persistent=False)
        if self.active:
            self.drop = nn.Dropout(dropout)
            self.proj = nn.Linear(len(cols), theme_dim, bias=False)
        self.out_dim = len(rest) + theme_dim if self.active else input_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.active:
            return features
        themes = self.proj(self.drop(features.index_select(-1, self.theme_idx)))
        return torch.cat([features.index_select(-1, self.rest_idx), themes], dim=-1)
