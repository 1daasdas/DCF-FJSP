"""Runtime interfaces shared by clean DCF training and evaluation code."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch

from .model import DCFModel, DCFOutput


@dataclass(frozen=True)
class DCFObservation:
    """Tensor-only observation consumed by :class:`DCFModel`."""

    operation_features: torch.Tensor
    machine_features: torch.Tensor
    processing_times: torch.Tensor
    predecessor_adjacency: torch.Tensor
    successor_adjacency: torch.Tensor
    operation_machine_adjacency: torch.Tensor
    current_operations: torch.Tensor
    eligible_actions: torch.Tensor
    valid_operation_mask: torch.Tensor | None = None

    @property
    def batch_size(self) -> int:
        return self.operation_features.size(0)

    def to(self, device: torch.device | str) -> "DCFObservation":
        return DCFObservation(
            operation_features=self.operation_features.to(device),
            machine_features=self.machine_features.to(device),
            processing_times=self.processing_times.to(device),
            predecessor_adjacency=self.predecessor_adjacency.to(device),
            successor_adjacency=self.successor_adjacency.to(device),
            operation_machine_adjacency=self.operation_machine_adjacency.to(device),
            current_operations=self.current_operations.to(device),
            eligible_actions=self.eligible_actions.to(device),
            valid_operation_mask=(
                None
                if self.valid_operation_mask is None
                else self.valid_operation_mask.to(device)
            ),
        )

    def detach(self) -> "DCFObservation":
        return DCFObservation(
            operation_features=self.operation_features.detach(),
            machine_features=self.machine_features.detach(),
            processing_times=self.processing_times.detach(),
            predecessor_adjacency=self.predecessor_adjacency.detach(),
            successor_adjacency=self.successor_adjacency.detach(),
            operation_machine_adjacency=self.operation_machine_adjacency.detach(),
            current_operations=self.current_operations.detach(),
            eligible_actions=self.eligible_actions.detach(),
            valid_operation_mask=(
                None
                if self.valid_operation_mask is None
                else self.valid_operation_mask.detach()
            ),
        )

    def index_select(self, indexes: torch.Tensor) -> "DCFObservation":
        def select(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.index_select(0, indexes)

        return DCFObservation(
            operation_features=select(self.operation_features),
            machine_features=select(self.machine_features),
            processing_times=select(self.processing_times),
            predecessor_adjacency=select(self.predecessor_adjacency),
            successor_adjacency=select(self.successor_adjacency),
            operation_machine_adjacency=select(self.operation_machine_adjacency),
            current_operations=select(self.current_operations),
            eligible_actions=select(self.eligible_actions),
            valid_operation_mask=(
                None
                if self.valid_operation_mask is None
                else select(self.valid_operation_mask)
            ),
        )

    @classmethod
    def concatenate(cls, observations: list["DCFObservation"]) -> "DCFObservation":
        if not observations:
            raise ValueError("at least one observation is required")

        def combine(name: str) -> torch.Tensor:
            return torch.cat([getattr(item, name) for item in observations], dim=0)

        masks = [item.valid_operation_mask for item in observations]
        if any(mask is None for mask in masks) and not all(mask is None for mask in masks):
            raise ValueError("valid_operation_mask must be consistently present or absent")
        combined_mask = None
        if masks[0] is not None:
            combined_mask = torch.cat([mask for mask in masks if mask is not None], dim=0)

        return cls(
            operation_features=combine("operation_features"),
            machine_features=combine("machine_features"),
            processing_times=combine("processing_times"),
            predecessor_adjacency=combine("predecessor_adjacency"),
            successor_adjacency=combine("successor_adjacency"),
            operation_machine_adjacency=combine("operation_machine_adjacency"),
            current_operations=combine("current_operations"),
            eligible_actions=combine("eligible_actions"),
            valid_operation_mask=combined_mask,
        )

    def model_inputs(self) -> dict[str, torch.Tensor | None]:
        return {
            "operation_features": self.operation_features,
            "machine_features": self.machine_features,
            "processing_times": self.processing_times,
            "predecessor_adjacency": self.predecessor_adjacency,
            "successor_adjacency": self.successor_adjacency,
            "operation_machine_adjacency": self.operation_machine_adjacency,
            "current_operations": self.current_operations,
            "eligible_actions": self.eligible_actions,
            "valid_operation_mask": self.valid_operation_mask,
        }


class DCFEnvironment(Protocol):
    """Minimal fixed-batch environment interface expected by the runners."""

    def reset(self) -> DCFObservation:
        ...

    def step(
        self, actions: torch.Tensor
    ) -> tuple[DCFObservation, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance with actions shaped ``[3, batch]`` as operation/machine/job."""
        ...


@dataclass(frozen=True)
class TrainingComponents:
    model: DCFModel
    environment: DCFEnvironment
    settings: Any


@dataclass(frozen=True)
class TestingComponents:
    model: DCFModel
    environment: DCFEnvironment


def model_forward(model: DCFModel, observation: DCFObservation) -> DCFOutput:
    return model(**observation.model_inputs())


def flat_actions_to_environment(
    flat_actions: torch.Tensor, current_operations: torch.Tensor
) -> torch.Tensor:
    """Convert machine-major flattened actions to operation/machine/job rows."""
    job_count = current_operations.size(1)
    machines = torch.div(flat_actions, job_count, rounding_mode="floor")
    jobs = flat_actions.remainder(job_count)
    operations = current_operations.gather(1, jobs.unsqueeze(1)).squeeze(1)
    return torch.stack((operations, machines, jobs), dim=0)
