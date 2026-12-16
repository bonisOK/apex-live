from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class QaiPortfolioGrowthLoss:
    use_log_growth: bool = True
    risk_penalty: float = 0.0
    concentration_penalty: float = 0.0
    # Optional extra learning signal (0 = off):
    # rank_loss_weight: ListNet cross-entropy between softmax(model scores) and
    #   softmax(cross-sectionally standardised next-period returns / rank_temperature).
    # variance_penalty: lambda * variance of portfolio returns across the batch (mean-variance).
    rank_loss_weight: float = 0.0
    rank_temperature: float = 1.0
    variance_penalty: float = 0.0
    eps: float = 1e-8

    def __call__(
        self, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        weights = outputs["weights"]
        current_prices = batch["current_prices"]
        future_prices = batch["future_prices"]
        ticker_attention_mask = batch.get("ticker_attention_mask")

        if ticker_attention_mask is not None:
            mask = ticker_attention_mask.float()
            weights = weights * mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(self.eps)

        # current_value = torch.sum(weights * current_prices, dim=-1).clamp_min(self.eps)
        # future_value = torch.sum(weights * future_prices, dim=-1).clamp_min(self.eps)
        # portfolio_growth = future_value / current_value
        # portfolio_return = portfolio_growth - 1.0
        asset_growth = future_prices / current_prices.clamp_min(self.eps)
        if "target_growth" in batch:  # beta-adjusted target (data.residual_beta_path)
            asset_growth = batch["target_growth"]
        portfolio_growth = torch.sum(weights * asset_growth, dim=-1).clamp_min(self.eps)
        portfolio_return = portfolio_growth - 1.0

        if self.use_log_growth:
            base_loss = -torch.mean(torch.log(portfolio_growth.clamp_min(self.eps)))
        else:
            base_loss = -torch.mean(portfolio_return)

        drawdown = torch.clamp(1.0 - portfolio_growth, min=0.0)
        risk_penalty_loss = self.risk_penalty * torch.mean(drawdown)
        concentration = torch.sum(weights.square(), dim=-1)
        concentration_penalty_loss = self.concentration_penalty * torch.mean(concentration)
        variance_penalty_loss = torch.zeros((), device=weights.device)
        if self.variance_penalty and portfolio_return.numel() > 1:
            variance_penalty_loss = self.variance_penalty * torch.var(portfolio_return, unbiased=False)
        rank_loss = torch.zeros((), device=weights.device)
        if self.rank_loss_weight and "scores" in outputs:
            rank_loss = self.rank_loss_weight * _listnet_loss(
                outputs["scores"], asset_growth - 1.0, ticker_attention_mask, self.rank_temperature, self.eps
            )
        loss = base_loss + risk_penalty_loss + concentration_penalty_loss + variance_penalty_loss + rank_loss

        return {
            "loss": loss,
            "regression_loss": loss.detach(),
            "base_loss": base_loss.detach(),
            "risk_penalty_loss": risk_penalty_loss.detach(),
            "concentration_penalty_loss": concentration_penalty_loss.detach(),
            "variance_penalty_loss": variance_penalty_loss.detach(),
            "rank_loss": rank_loss.detach(),
            "concentration": concentration.mean().detach(),
            "portfolio_growth": portfolio_growth.mean().detach(),
            "portfolio_return": portfolio_return.mean().detach(),
        }


def _listnet_loss(
    scores: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor | None,
    temperature: float,
    eps: float,
) -> torch.Tensor:
    """ListNet top-one cross-entropy over the valid tickers of each sample."""
    valid = torch.ones_like(returns, dtype=torch.bool) if mask is None else mask.bool()
    valid = valid & torch.isfinite(returns) & torch.isfinite(scores)
    count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
    r = torch.where(valid, returns, torch.zeros_like(returns))
    mean = r.sum(dim=-1, keepdim=True) / count
    var = (torch.where(valid, r - mean, torch.zeros_like(r)) ** 2).sum(dim=-1, keepdim=True) / count
    z = (r - mean) / (var.sqrt() + eps)
    neg_inf = torch.full_like(z, float("-inf"))
    target = torch.softmax(torch.where(valid, z / max(temperature, eps), neg_inf), dim=-1)
    log_pred = torch.log_softmax(torch.where(valid, scores, neg_inf), dim=-1)
    per_sample = -(torch.where(valid, target * log_pred, torch.zeros_like(z))).sum(dim=-1)
    has_two = valid.sum(dim=-1) > 1
    return per_sample[has_two].mean() if bool(has_two.any()) else per_sample.sum() * 0.0
