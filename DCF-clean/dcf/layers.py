"""Small neural-network building blocks used by the DCF policy."""

from __future__ import annotations

import torch
from torch import nn


class TanhMLP(nn.Module):
    """MLP with tanh hidden activations and a linear output layer."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        layers: int,
    ) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be positive")

        dimensions = [input_dim]
        if layers > 1:
            dimensions.extend([hidden_dim] * (layers - 1))
        dimensions.append(output_dim)
        self.linears = nn.ModuleList(
            nn.Linear(source, target)
            for source, target in zip(dimensions[:-1], dimensions[1:])
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        for layer in self.linears[:-1]:
            hidden = torch.tanh(layer(hidden))
        return self.linears[-1](hidden)


def relu_mlp(
    *, input_dim: int, hidden_dim: int, output_dim: int, layers: int
) -> nn.Sequential:
    """Build an MLP with ReLU hidden activations and a linear output."""
    if layers < 1:
        raise ValueError("layers must be positive")
    modules: list[nn.Module] = []
    current_dim = input_dim
    for _ in range(layers - 1):
        modules.extend((nn.Linear(current_dim, hidden_dim), nn.ReLU()))
        current_dim = hidden_dim
    modules.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*modules)
