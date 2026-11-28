"""Hierarchical exact-ring diffusion encoder used by DCF.

This module intentionally contains only the encoder selected by the final DCF
model. Baseline HGNN, ordinary multi-hop, dual-channel, relation-aware,
processing-time-edge, and ablation variants are not included.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ExactRingDiffusion(nn.Module):
    """Fuse self and exact-hop neighbourhood messages on a heterogeneous graph."""

    def __init__(
        self,
        *,
        operation_input_dim: int,
        machine_input_dim: int,
        operation_output_dim: int | None,
        machine_output_dim: int | None,
        hidden_dim: int,
        hops: int,
    ) -> None:
        super().__init__()
        if hops < 0:
            raise ValueError("hops must be non-negative")

        self.hops = int(hops)
        self.operation_input = nn.Linear(operation_input_dim, hidden_dim)
        self.machine_input = nn.Linear(machine_input_dim, hidden_dim)
        self.hop_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        if operation_output_dim is None:
            self.operation_ffn = None
            self.operation_output = None
            self.register_parameter("operation_gate", None)
        else:
            self.operation_ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.operation_output = nn.Linear(hidden_dim, operation_output_dim)
            self.operation_gate = nn.Parameter(torch.tensor(1.0))
        if machine_output_dim is None:
            self.machine_ffn = None
            self.machine_output = None
            self.register_parameter("machine_gate", None)
        else:
            self.machine_ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.machine_output = nn.Linear(hidden_dim, machine_output_dim)
            self.machine_gate = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _heterogeneous_adjacency(
        predecessor_adjacency: torch.Tensor,
        successor_adjacency: torch.Tensor,
        operation_machine_adjacency: torch.Tensor,
    ) -> torch.Tensor:
        """Build the operation-machine adjacency matrix without self-loops."""
        batch_size, _, machine_count = operation_machine_adjacency.shape
        operation_adjacency = predecessor_adjacency + successor_adjacency
        machine_operation = operation_machine_adjacency.transpose(-1, -2)
        machine_machine = torch.zeros(
            (batch_size, machine_count, machine_count),
            dtype=operation_machine_adjacency.dtype,
            device=operation_machine_adjacency.device,
        )
        top = torch.cat((operation_adjacency, operation_machine_adjacency), dim=-1)
        bottom = torch.cat((machine_operation, machine_machine), dim=-1)
        return torch.cat((top, bottom), dim=-2)

    @staticmethod
    def _exact_hop_adjacencies(adjacency: torch.Tensor, hops: int) -> list[torch.Tensor]:
        """Return the submitted DCF ring construction for hop distances 0..K."""
        batch_size, node_count, _ = adjacency.shape
        identity = torch.eye(
            node_count, dtype=adjacency.dtype, device=adjacency.device
        ).unsqueeze(0).expand(batch_size, node_count, node_count)
        if hops == 0:
            return [identity]

        one_hop = (adjacency > 0).to(adjacency.dtype) * (1.0 - identity)
        rings = [identity, one_hop]
        previous = one_hop
        reached = one_hop > 0

        for _ in range(2, hops + 1):
            paths = torch.bmm(previous, one_hop) > 0
            ring = paths & ~reached
            rings.append(ring.to(adjacency.dtype))
            reached = reached | paths
            previous = paths.to(adjacency.dtype)
        return rings

    def forward(
        self,
        operation_features: torch.Tensor,
        machine_features: torch.Tensor,
        predecessor_adjacency: torch.Tensor,
        successor_adjacency: torch.Tensor,
        operation_machine_adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        initial_operations = self.operation_input(operation_features)
        initial_machines = self.machine_input(machine_features)
        initial_nodes = torch.cat((initial_operations, initial_machines), dim=1)

        adjacency = self._heterogeneous_adjacency(
            predecessor_adjacency,
            successor_adjacency,
            operation_machine_adjacency,
        )
        rings = self._exact_hop_adjacencies(adjacency, self.hops)

        messages = [initial_nodes]
        for ring in rings[1:]:
            degree = ring.sum(dim=-1, keepdim=True)
            transition = ring / degree.clamp(min=1.0)
            messages.append(torch.bmm(transition, initial_nodes))

        stacked = torch.stack(messages, dim=2)
        batch_size, node_count, ring_count, hidden_dim = stacked.shape
        scores = self.hop_score(
            stacked.reshape(batch_size * node_count * ring_count, hidden_dim)
        ).reshape(batch_size, node_count, ring_count, 1)
        fused = (torch.softmax(scores, dim=2) * stacked).sum(dim=2)

        operation_count = operation_features.size(1)
        operation_message = fused[:, :operation_count]
        machine_message = fused[:, operation_count:]

        operation_output = None
        if self.operation_gate is not None:
            operation_hidden = initial_operations + torch.sigmoid(
                self.operation_gate
            ) * (operation_message - initial_operations)
            operation_output = F.elu(
                self.operation_output(self.operation_ffn(operation_hidden))
            )
        machine_output = None
        if self.machine_gate is not None:
            machine_hidden = initial_machines + torch.sigmoid(self.machine_gate) * (
                machine_message - initial_machines
            )
            machine_output = F.elu(
                self.machine_output(self.machine_ffn(machine_hidden))
            )
        return operation_output, machine_output


class HierarchicalRingDiffusion(nn.Module):
    """Two-stage HRD: machine-level diffusion followed by operation diffusion."""

    def __init__(
        self,
        *,
        operation_input_dim: int,
        machine_input_dim: int,
        operation_output_dim: int,
        machine_output_dim: int,
        hidden_dim: int,
        high_level_hops: int,
        low_level_hops: int,
    ) -> None:
        super().__init__()
        self.machine_level = ExactRingDiffusion(
            operation_input_dim=operation_input_dim,
            machine_input_dim=machine_input_dim,
            operation_output_dim=None,
            machine_output_dim=machine_output_dim,
            hidden_dim=hidden_dim,
            hops=high_level_hops,
        )
        self.operation_level = ExactRingDiffusion(
            operation_input_dim=operation_input_dim,
            machine_input_dim=machine_output_dim,
            operation_output_dim=operation_output_dim,
            machine_output_dim=None,
            hidden_dim=hidden_dim,
            hops=low_level_hops,
        )

    def forward(
        self,
        operation_features: torch.Tensor,
        machine_features: torch.Tensor,
        predecessor_adjacency: torch.Tensor,
        successor_adjacency: torch.Tensor,
        operation_machine_adjacency: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, high_level_machines = self.machine_level(
            operation_features,
            machine_features,
            predecessor_adjacency,
            successor_adjacency,
            operation_machine_adjacency,
        )
        if high_level_machines is None:
            raise RuntimeError("the machine-level encoder produced no machine output")
        low_level_operations, _ = self.operation_level(
            operation_features,
            high_level_machines,
            predecessor_adjacency,
            successor_adjacency,
            operation_machine_adjacency,
        )
        if low_level_operations is None:
            raise RuntimeError("the operation-level encoder produced no operation output")
        return low_level_operations, high_level_machines
