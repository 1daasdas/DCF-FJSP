"""Differential candidate context (DCC) used by the final DCF policy."""

from __future__ import annotations

import torch
from torch import nn

from .layers import relu_mlp


class DifferentialCandidateContext(nn.Module):
    """Aggregate eligible candidates and encode distance from their reference."""

    def __init__(
        self,
        *,
        candidate_dim: int,
        distance_dim: int,
        context_dim: int,
        score_hidden_dim: int,
        score_layers: int,
        difference_scale_initial_value: float,
    ) -> None:
        super().__init__()
        token_dim = candidate_dim + distance_dim
        self.score = relu_mlp(
            input_dim=token_dim,
            hidden_dim=score_hidden_dim,
            output_dim=1,
            layers=score_layers,
        )
        self.context_projection = nn.Sequential(
            nn.Linear(token_dim, context_dim),
            nn.ReLU(),
        )
        self.difference_scale = nn.Parameter(
            torch.tensor(float(difference_scale_initial_value))
        )

    def forward(
        self,
        candidate_tokens: torch.Tensor,
        distance_tokens: torch.Tensor,
        eligible: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (~eligible).all(dim=1).any():
            raise ValueError("each batch item must contain at least one eligible action")

        tokens = torch.cat((candidate_tokens, distance_tokens), dim=-1)
        scores = self.score(tokens).squeeze(-1).masked_fill(~eligible, float("-inf"))
        attention = torch.softmax(scores, dim=1)
        attention = torch.where(eligible, attention, torch.zeros_like(attention))
        attention = attention / attention.sum(dim=1, keepdim=True).clamp(min=1e-9)

        context = (
            attention.unsqueeze(-1) * self.context_projection(tokens)
        ).sum(dim=1)
        reference_distance = (
            attention.unsqueeze(-1) * distance_tokens
        ).sum(dim=1)
        difference = distance_tokens - reference_distance.unsqueeze(1)
        difference = torch.sigmoid(self.difference_scale) * difference
        return difference, context
