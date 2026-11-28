"""Clean model-only implementation of the final DCF policy network."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .context import DifferentialCandidateContext
from .encoder import HierarchicalRingDiffusion
from .layers import TanhMLP


@dataclass(frozen=True)
class DCFOutput:
    """Outputs required for action selection and actor-critic training."""

    action_logits: torch.Tensor
    action_probabilities: torch.Tensor
    state_values: torch.Tensor
    operation_embeddings: torch.Tensor
    machine_embeddings: torch.Tensor
    candidate_context: torch.Tensor


class DCFModel(nn.Module):
    """DCF = hierarchical ring diffusion + distance features + DCC.

    All architecture sizes are supplied by the caller. This repository does
    not embed an experiment configuration or private hyperparameter values.
    Inputs are expected to be normalized by the surrounding environment/data
    pipeline before this model is called.
    """

    distance_feature_dim = 4

    def __init__(
        self,
        *,
        operation_input_dim: int,
        machine_input_dim: int,
        operation_embedding_dim: int,
        machine_embedding_dim: int,
        encoder_hidden_dim: int,
        high_level_hops: int,
        low_level_hops: int,
        actor_hidden_dim: int,
        actor_layers: int,
        critic_hidden_dim: int,
        critic_layers: int,
        context_dim: int,
        context_score_hidden_dim: int,
        context_score_layers: int,
        difference_scale_initial_value: float,
    ) -> None:
        super().__init__()
        self.encoder = HierarchicalRingDiffusion(
            operation_input_dim=operation_input_dim,
            machine_input_dim=machine_input_dim,
            operation_output_dim=operation_embedding_dim,
            machine_output_dim=machine_embedding_dim,
            hidden_dim=encoder_hidden_dim,
            high_level_hops=high_level_hops,
            low_level_hops=low_level_hops,
        )

        candidate_dim = 2 * operation_embedding_dim + 2 * machine_embedding_dim
        self.candidate_context = DifferentialCandidateContext(
            candidate_dim=candidate_dim,
            distance_dim=self.distance_feature_dim,
            context_dim=context_dim,
            score_hidden_dim=context_score_hidden_dim,
            score_layers=context_score_layers,
            difference_scale_initial_value=difference_scale_initial_value,
        )
        actor_input_dim = candidate_dim + 2 * self.distance_feature_dim
        critic_input_dim = operation_embedding_dim + machine_embedding_dim + context_dim
        self.actor = TanhMLP(
            input_dim=actor_input_dim,
            hidden_dim=actor_hidden_dim,
            output_dim=1,
            layers=actor_layers,
        )
        self.critic = TanhMLP(
            input_dim=critic_input_dim,
            hidden_dim=critic_hidden_dim,
            output_dim=1,
            layers=critic_layers,
        )

    @staticmethod
    def build_action_distance_features(
        operation_features: torch.Tensor,
        machine_features: torch.Tensor,
        processing_times: torch.Tensor,
        current_operations: torch.Tensor,
    ) -> torch.Tensor:
        """Build the four DR-FA features for every current job-machine pair.

        The operation feature schema follows the DCF environment: columns 3,
        4 and 5 encode remaining operation count and two time estimates;
        machine column 1 encodes availability. The returned shape is
        ``[batch, jobs, machines, 4]``.
        """
        if operation_features.size(-1) <= 5:
            raise ValueError("operation_features must contain the DCF feature schema")
        if machine_features.size(-1) <= 1:
            raise ValueError("machine_features must contain the DCF feature schema")

        batch_size, job_count = current_operations.shape
        machine_count = machine_features.size(1)
        current_feature_index = current_operations.unsqueeze(-1).expand(
            batch_size, job_count, operation_features.size(-1)
        )
        current_features = operation_features.gather(1, current_feature_index)
        remaining_operations = current_features[..., 3]
        remaining_time = current_features[..., 4] - current_features[..., 5]

        processing_index = current_operations.unsqueeze(-1).expand(
            batch_size, job_count, processing_times.size(-1)
        )
        current_processing_times = processing_times.gather(1, processing_index)
        machine_availability = machine_features[..., 1].unsqueeze(1).expand(
            batch_size, job_count, machine_count
        )

        distance_features = torch.stack(
            (
                remaining_operations.unsqueeze(-1).expand(-1, -1, machine_count),
                remaining_time.unsqueeze(-1).expand(-1, -1, machine_count),
                current_processing_times,
                machine_availability,
            ),
            dim=-1,
        )
        mean = distance_features.mean(dim=(1, 2, 3), keepdim=True)
        std = distance_features.std(dim=(1, 2, 3), keepdim=True) + 1e-5
        return (distance_features - mean) / std

    @staticmethod
    def _pool_operations(
        embeddings: torch.Tensor, valid_operation_mask: torch.Tensor | None
    ) -> torch.Tensor:
        if valid_operation_mask is None:
            return embeddings.mean(dim=1)
        weights = valid_operation_mask.to(embeddings.dtype).unsqueeze(-1)
        return (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        *,
        operation_features: torch.Tensor,
        machine_features: torch.Tensor,
        processing_times: torch.Tensor,
        predecessor_adjacency: torch.Tensor,
        successor_adjacency: torch.Tensor,
        operation_machine_adjacency: torch.Tensor,
        current_operations: torch.Tensor,
        eligible_actions: torch.Tensor,
        valid_operation_mask: torch.Tensor | None = None,
    ) -> DCFOutput:
        """Compute masked action probabilities and the critic value.

        ``current_operations`` has shape ``[batch, jobs]`` and contains the
        operation index currently waiting for each job. ``eligible_actions``
        has shape ``[batch, jobs, machines]``.
        """
        operation_embeddings, machine_embeddings = self.encoder(
            operation_features,
            machine_features,
            predecessor_adjacency,
            successor_adjacency,
            operation_machine_adjacency,
        )
        batch_size, job_count = current_operations.shape
        machine_count = machine_embeddings.size(1)

        gather_index = current_operations.unsqueeze(-1).expand(
            batch_size, job_count, operation_embeddings.size(-1)
        )
        job_embeddings = operation_embeddings.gather(1, gather_index)
        operation_pool = self._pool_operations(
            operation_embeddings, valid_operation_mask
        )
        machine_pool = machine_embeddings.mean(dim=1)

        jobs = job_embeddings.unsqueeze(2).expand(-1, -1, machine_count, -1)
        machines = machine_embeddings.unsqueeze(1).expand(-1, job_count, -1, -1)
        pooled_operations = operation_pool[:, None, None, :].expand(
            -1, job_count, machine_count, -1
        )
        pooled_machines = machine_pool[:, None, None, :].expand(
            -1, job_count, machine_count, -1
        )
        candidate_core = torch.cat(
            (jobs, machines, pooled_operations, pooled_machines), dim=-1
        ).transpose(1, 2)

        distance_features = self.build_action_distance_features(
            operation_features,
            machine_features,
            processing_times,
            current_operations,
        ).transpose(1, 2)
        eligible = eligible_actions.transpose(1, 2).reshape(batch_size, -1).bool()
        core_tokens = candidate_core.reshape(batch_size, -1, candidate_core.size(-1))
        distance_tokens = distance_features.reshape(
            batch_size, -1, self.distance_feature_dim
        )
        differences, context = self.candidate_context(
            core_tokens, distance_tokens, eligible
        )

        actor_features = torch.cat(
            (core_tokens, distance_tokens, differences), dim=-1
        )
        action_logits = self.actor(actor_features).squeeze(-1)
        action_logits = action_logits.masked_fill(~eligible, float("-inf"))
        action_probabilities = torch.softmax(action_logits, dim=1)
        state_values = self.critic(
            torch.cat((operation_pool, machine_pool, context), dim=-1)
        ).squeeze(-1)

        return DCFOutput(
            action_logits=action_logits,
            action_probabilities=action_probabilities,
            state_values=state_values,
            operation_embeddings=operation_embeddings,
            machine_embeddings=machine_embeddings,
            candidate_context=context,
        )
