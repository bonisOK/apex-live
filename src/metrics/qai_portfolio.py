from __future__ import annotations

import torch


class QaiPortfolioMetrics:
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
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            valid_counts = mask.sum(dim=-1).clamp_min(1.0)
            equal_weights = mask / valid_counts.unsqueeze(-1)
        else:
            valid_counts = torch.full(
                (weights.size(0),),
                float(weights.size(-1)),
                dtype=weights.dtype,
                device=weights.device,
            )
            equal_weights = torch.full_like(weights, 1.0 / weights.size(-1))

        # Total-portfolio return: weights are fractions of money, so the portfolio
        # return is sum_i w_i * r_i (same as the training loss). Masked tickers
        # have zero weight, and their prices may be padding, so zero their returns.
        ticker_returns = future_prices / current_prices.clamp_min(1e-8) - 1.0
        if ticker_attention_mask is not None:
            ticker_returns = torch.where(
                ticker_attention_mask.bool(), ticker_returns, torch.zeros_like(ticker_returns)
            )
        portfolio_return = torch.sum(weights * ticker_returns, dim=-1)
        portfolio_growth = 1.0 + portfolio_return

        benchmark_return = torch.sum(equal_weights * ticker_returns, dim=-1)
        benchmark_growth = 1.0 + benchmark_return

        max_weight = weights.max(dim=-1).values
        effective_holdings = 1.0 / torch.sum(weights.square(), dim=-1).clamp_min(1e-8)

        return {
            "portfolio_growth": portfolio_growth.mean().detach(),
            "portfolio_return": portfolio_return.mean().detach(),
            "equal_weight_growth": benchmark_growth.mean().detach(),
            "equal_weight_return": benchmark_return.mean().detach(),
            "growth_alpha": (portfolio_growth - benchmark_growth).mean().detach(),
            "return_alpha": (portfolio_return - benchmark_return).mean().detach(),
            "max_weight": max_weight.mean().detach(),
            "effective_holdings": effective_holdings.mean().detach(),
        }
