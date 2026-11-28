"""Parameter-free flexible job-shop environment for DCF.

The module contains scheduling mechanics and an ``.fjs`` parser only.  It
does not embed an instance, a dataset path, a random generator, or experiment
hyperparameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch

from .runtime import DCFObservation


@dataclass(frozen=True)
class FJSPInstance:
    """One FJSP instance with contiguous operations for each job.

    ``processing_times`` has shape ``[operations, machines]``.  A positive
    value denotes an eligible operation-machine pair and zero denotes an
    ineligible pair.  ``operations_per_job`` must sum to the operation count.
    """

    processing_times: torch.Tensor
    operations_per_job: torch.Tensor

    def __post_init__(self) -> None:
        processing_times = torch.as_tensor(
            self.processing_times, dtype=torch.float32
        ).detach().clone()
        operations_per_job = torch.as_tensor(
            self.operations_per_job, dtype=torch.long
        ).detach().clone()
        if processing_times.ndim != 2:
            raise ValueError("processing_times must have shape [operations, machines]")
        if operations_per_job.ndim != 1 or operations_per_job.numel() == 0:
            raise ValueError("operations_per_job must be a non-empty vector")
        if bool((operations_per_job <= 0).any()):
            raise ValueError("every job must contain at least one operation")
        if int(operations_per_job.sum()) != processing_times.size(0):
            raise ValueError("operations_per_job must sum to the operation count")
        if processing_times.size(1) == 0:
            raise ValueError("an instance must contain at least one machine")
        if bool((processing_times < 0).any()):
            raise ValueError("processing times cannot be negative")
        if bool((processing_times > 0).sum(dim=1).eq(0).any()):
            raise ValueError("every operation must be eligible on at least one machine")
        object.__setattr__(self, "processing_times", processing_times)
        object.__setattr__(self, "operations_per_job", operations_per_job)

    @property
    def operation_count(self) -> int:
        return self.processing_times.size(0)

    @property
    def machine_count(self) -> int:
        return self.processing_times.size(1)

    @property
    def job_count(self) -> int:
        return self.operations_per_job.numel()

    @classmethod
    def from_fjs_lines(cls, lines: Iterable[str]) -> "FJSPInstance":
        """Parse one conventional FJSP text instance.

        Both zero-based and one-based machine identifiers are accepted.  The
        first non-empty line declares the job and machine counts; each
        following job line contains its operation alternatives.
        """

        content = [line.strip() for line in lines if line.strip()]
        if not content:
            raise ValueError("the FJSP input is empty")
        header = content[0].split()
        if len(header) < 2:
            raise ValueError("the FJSP header must declare jobs and machines")
        job_count, machine_count = int(header[0]), int(header[1])
        if job_count <= 0 or machine_count <= 0:
            raise ValueError("job and machine counts must be positive")
        if len(content) != job_count + 1:
            raise ValueError("the number of job lines does not match the header")

        parsed_jobs: list[list[list[tuple[int, float]]]] = []
        machine_ids: list[int] = []
        for line in content[1:]:
            values = line.split()
            operation_count = int(values[0])
            cursor = 1
            operations: list[list[tuple[int, float]]] = []
            for _ in range(operation_count):
                if cursor >= len(values):
                    raise ValueError("missing operation alternative count")
                alternative_count = int(values[cursor])
                cursor += 1
                if alternative_count <= 0:
                    raise ValueError("every operation needs a machine alternative")
                alternatives: list[tuple[int, float]] = []
                for _ in range(alternative_count):
                    if cursor + 1 >= len(values):
                        raise ValueError("incomplete machine-time pair")
                    machine = int(values[cursor])
                    duration = float(values[cursor + 1])
                    cursor += 2
                    if duration <= 0:
                        raise ValueError("processing times must be positive")
                    machine_ids.append(machine)
                    alternatives.append((machine, duration))
                operations.append(alternatives)
            if cursor != len(values):
                raise ValueError("unexpected values at the end of a job line")
            parsed_jobs.append(operations)

        if not machine_ids:
            raise ValueError("no machine identifiers were found")
        if min(machine_ids) == 0:
            machine_base = 0
            if max(machine_ids) >= machine_count:
                raise ValueError("zero-based machine identifier is out of range")
        elif min(machine_ids) >= 1 and max(machine_ids) <= machine_count:
            machine_base = 1
        else:
            raise ValueError("machine identifiers are neither valid zero- nor one-based IDs")

        operations_per_job = torch.tensor(
            [len(operations) for operations in parsed_jobs], dtype=torch.long
        )
        processing_times = torch.zeros(
            int(operations_per_job.sum()), machine_count, dtype=torch.float32
        )
        operation = 0
        for job in parsed_jobs:
            for alternatives in job:
                for raw_machine, duration in alternatives:
                    machine = raw_machine - machine_base
                    if processing_times[operation, machine] > 0:
                        raise ValueError("an operation repeats the same machine alternative")
                    processing_times[operation, machine] = duration
                operation += 1
        return cls(processing_times, operations_per_job)

    @classmethod
    def from_path(cls, path: str | Path) -> "FJSPInstance":
        """Load an instance path supplied by the caller."""

        with Path(path).open("r", encoding="utf-8") as stream:
            return cls.from_fjs_lines(stream)


class FJSPEnvironment:
    """Fixed-shape vector environment implementing :class:`DCFEnvironment`.

    Instances in one batch must have equal job, machine, and operation counts.
    This keeps every rollout slot active for the same number of dispatches and
    avoids padding private data or silently inventing terminal actions.
    """

    def __init__(
        self,
        instances: Sequence[FJSPInstance],
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if not instances:
            raise ValueError("at least one FJSP instance is required")
        first = instances[0]
        shape = (first.job_count, first.machine_count, first.operation_count)
        if any(
            (item.job_count, item.machine_count, item.operation_count) != shape
            for item in instances
        ):
            raise ValueError(
                "all batched instances must have equal job, machine, and operation counts"
            )
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.batch_size = len(instances)
        self.job_count, self.machine_count, self.operation_count = shape
        self._base_processing_times = torch.stack(
            [item.processing_times for item in instances]
        ).to(self.device)
        self._operations_per_job = torch.stack(
            [item.operations_per_job for item in instances]
        ).to(self.device)
        self._job_starts = torch.cumsum(self._operations_per_job, dim=1) - self._operations_per_job
        self._job_ends = self._job_starts + self._operations_per_job - 1
        self._operation_jobs = self._build_operation_jobs()
        self._predecessor, self._successor = self._build_job_adjacencies()
        self._cumulative = self._build_cumulative_adjacency()
        self.reset()

    @classmethod
    def from_paths(
        cls,
        paths: Sequence[str | Path],
        *,
        device: torch.device | str | None = None,
    ) -> "FJSPEnvironment":
        return cls([FJSPInstance.from_path(path) for path in paths], device=device)

    def _build_operation_jobs(self) -> torch.Tensor:
        rows = []
        for counts in self._operations_per_job:
            rows.append(
                torch.repeat_interleave(
                    torch.arange(self.job_count, device=self.device), counts
                )
            )
        return torch.stack(rows)

    def _build_job_adjacencies(self) -> tuple[torch.Tensor, torch.Tensor]:
        predecessor = torch.zeros(
            self.batch_size,
            self.operation_count,
            self.operation_count,
            dtype=torch.float32,
            device=self.device,
        )
        for batch in range(self.batch_size):
            for start, end in zip(self._job_starts[batch], self._job_ends[batch]):
                if int(end) > int(start):
                    indexes = torch.arange(int(start), int(end), device=self.device)
                    predecessor[batch, indexes, indexes + 1] = 1.0
        return predecessor, predecessor.transpose(1, 2)

    def _build_cumulative_adjacency(self) -> torch.Tensor:
        cumulative = torch.zeros_like(self._predecessor)
        for batch in range(self.batch_size):
            for start, end in zip(self._job_starts[batch], self._job_ends[batch]):
                for operation in range(int(start) + 1, int(end) + 1):
                    cumulative[batch, int(start):operation, operation] = 1.0
        return cumulative

    def reset(self) -> DCFObservation:
        self.processing_times = self._base_processing_times.clone()
        self.operation_machine_adjacency = (self.processing_times > 0).float()
        self._current_operations = self._job_starts.clone()
        self._cumulative_dynamic = self._cumulative.clone()
        self._scheduled_count = torch.zeros(
            self.batch_size, dtype=torch.long, device=self.device
        )
        self._current_time = torch.zeros(
            self.batch_size, dtype=torch.float32, device=self.device
        )
        self._job_processing = torch.zeros(
            self.batch_size, self.job_count, dtype=torch.bool, device=self.device
        )
        self._job_finished = torch.zeros_like(self._job_processing)
        self._machine_processing = torch.zeros(
            self.batch_size, self.machine_count, dtype=torch.bool, device=self.device
        )
        self._machine_ready = torch.zeros(
            self.batch_size, self.machine_count, device=self.device
        )
        self._machine_busy_time = torch.zeros_like(self._machine_ready)
        self._machine_job = torch.full(
            (self.batch_size, self.machine_count),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        self.operation_features = self._initial_operation_features()
        self.machine_features = torch.zeros(
            self.batch_size, self.machine_count, 3, device=self.device
        )
        self.machine_features[..., 0] = self.operation_machine_adjacency.sum(dim=1)
        self._makespan_estimate = self.operation_features[..., 4].max(dim=1).values
        self._done = torch.zeros(
            self.batch_size, dtype=torch.bool, device=self.device
        )
        return self._observation()

    def _initial_operation_features(self) -> torch.Tensor:
        features = torch.zeros(
            self.batch_size, self.operation_count, 6, device=self.device
        )
        alternatives = self.operation_machine_adjacency.sum(dim=2)
        mean_duration = self.processing_times.sum(dim=2) / alternatives.clamp(min=1.0)
        features[..., 1] = alternatives
        features[..., 2] = mean_duration
        features[..., 3] = self._operations_per_job.gather(
            1, self._operation_jobs
        )
        features[..., 5] = torch.bmm(
            mean_duration.unsqueeze(1), self._cumulative_dynamic
        ).squeeze(1)
        job_completion = (features[..., 5] + mean_duration).gather(1, self._job_ends)
        features[..., 4] = job_completion.gather(1, self._operation_jobs)
        return features

    @staticmethod
    def _normalize_nodes(
        values: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if valid_mask is None:
            mean = values.mean(dim=1, keepdim=True)
            std = values.std(
                dim=1,
                keepdim=True,
                unbiased=values.size(1) > 1,
            )
            return (values - mean) / (std + 1e-5)
        weights = valid_mask.to(values.dtype).unsqueeze(-1)
        count = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (values * weights).sum(dim=1, keepdim=True) / count
        variance = ((values - mean).square() * weights).sum(dim=1, keepdim=True) / count
        return (values - mean) / (variance.sqrt() + 1e-5)

    def _eligible_actions(self) -> torch.Tensor:
        current = torch.minimum(self._current_operations, self._job_ends)
        processing = self.processing_times.gather(
            1, current.unsqueeze(-1).expand(-1, -1, self.machine_count)
        )
        jobs = (~self._job_processing & ~self._job_finished).unsqueeze(-1)
        machines = (~self._machine_processing).unsqueeze(1)
        return jobs & machines & processing.gt(0)

    def _observation(self) -> DCFObservation:
        processing_mean = self.processing_times.mean()
        processing_std = self.processing_times.std(
            unbiased=self.processing_times.numel() > 1
        )
        normalized_processing = (
            self.processing_times - processing_mean
        ) / (processing_std + 1e-5)
        return DCFObservation(
            operation_features=self._normalize_nodes(self.operation_features),
            machine_features=self._normalize_nodes(self.machine_features),
            processing_times=normalized_processing,
            predecessor_adjacency=self._predecessor,
            successor_adjacency=self._successor,
            operation_machine_adjacency=self.operation_machine_adjacency,
            current_operations=torch.minimum(self._current_operations, self._job_ends),
            eligible_actions=self._eligible_actions(),
            valid_operation_mask=torch.ones(
                self.batch_size,
                self.operation_count,
                dtype=torch.bool,
                device=self.device,
            ),
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[DCFObservation, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.long)
        if actions.shape != (3, self.batch_size):
            raise ValueError("actions must have shape [3, batch]")
        if bool(self._done.any()):
            raise RuntimeError("reset the environment after the batch terminates")
        operations, machines, jobs = actions
        batch = torch.arange(self.batch_size, device=self.device)
        if bool(((jobs < 0) | (jobs >= self.job_count)).any()):
            raise ValueError("job index is out of range")
        if bool(((machines < 0) | (machines >= self.machine_count)).any()):
            raise ValueError("machine index is out of range")
        expected_operations = self._current_operations[batch, jobs]
        if not torch.equal(operations, expected_operations):
            raise ValueError("an action does not select the job's current operation")
        eligible = self._eligible_actions()
        if not bool(eligible[batch, jobs, machines].all()):
            raise ValueError("an action selects an ineligible operation-machine pair")

        self._scheduled_count += 1
        selected_adjacency = torch.zeros(
            self.batch_size, self.machine_count, device=self.device
        )
        selected_adjacency[batch, machines] = 1.0
        self.operation_machine_adjacency[batch, operations] = selected_adjacency
        self.processing_times *= self.operation_machine_adjacency
        durations = self.processing_times[batch, operations, machines]

        self.operation_features[batch, operations, :3] = torch.stack(
            (torch.ones_like(durations), torch.ones_like(durations), durations), dim=1
        )
        previous = operations - 1
        has_previous = operations > self._job_starts[batch, jobs]
        self._cumulative_dynamic[
            batch[has_previous], previous[has_previous]
        ] = 0.0
        for row, start, end in zip(
            batch.tolist(),
            self._job_starts[batch, jobs].tolist(),
            self._job_ends[batch, jobs].tolist(),
        ):
            self.operation_features[row, start : end + 1, 3] -= 1.0

        self.operation_features[batch, operations, 5] = self._current_time
        scheduled = self.operation_features[..., 0]
        mean_duration = self.operation_features[..., 2]
        actual_starts = self.operation_features[..., 5] * scheduled
        estimates = torch.bmm(
            (actual_starts + mean_duration).unsqueeze(1), self._cumulative_dynamic
        ).squeeze(1) * (1.0 - scheduled)
        self.operation_features[..., 5] = actual_starts + estimates
        job_completion = (
            self.operation_features[..., 5] + mean_duration
        ).gather(1, self._job_ends)
        self.operation_features[..., 4] = job_completion.gather(
            1, self._operation_jobs
        )

        completion = self._current_time + durations
        self._machine_ready[batch, machines] = completion
        self._machine_busy_time[batch, machines] += durations
        self._machine_job[batch, machines] = jobs
        self._machine_processing[batch, machines] = True
        self.machine_features[..., 0] = self.operation_machine_adjacency.sum(dim=1)
        self.machine_features[batch, machines, 1] = completion
        self._update_utilization(epsilon=1e-9)

        self._current_operations[batch, jobs] += 1
        self._job_processing[batch, jobs] = True
        self._job_finished = self._current_operations > self._job_ends
        self._done = self._job_finished.all(dim=1)
        new_estimate = self.operation_features[..., 4].max(dim=1).values
        rewards = self._makespan_estimate - new_estimate
        self._makespan_estimate = new_estimate
        self._advance_until_dispatchable()

        info = {
            "makespan": self._makespan_estimate.detach().clone(),
            "time": self._current_time.detach().clone(),
        }
        return self._observation(), rewards, self._done.clone(), info

    def _update_utilization(self, *, epsilon: float) -> None:
        elapsed = self._current_time.unsqueeze(1)
        used = torch.minimum(self._machine_busy_time, elapsed)
        self.machine_features[..., 2] = used / (elapsed + epsilon)

    def _advance_until_dispatchable(self) -> None:
        while True:
            eligible = self._eligible_actions().flatten(1).any(dim=1)
            needs_advance = ~eligible & ~self._done
            if not bool(needs_advance.any()):
                return
            future = torch.where(
                self._machine_processing
                & (self._machine_ready > self._current_time.unsqueeze(1)),
                self._machine_ready,
                torch.full_like(self._machine_ready, float("inf")),
            )
            next_time = future.min(dim=1).values
            if bool(torch.isinf(next_time[needs_advance]).any()):
                raise RuntimeError("the environment reached a scheduling deadlock")
            self._current_time = torch.where(
                needs_advance, next_time, self._current_time
            )
            completed = (
                self._machine_processing
                & self._machine_ready.le(self._current_time.unsqueeze(1))
                & needs_advance.unsqueeze(1)
            )
            completed_indexes = completed.nonzero(as_tuple=False)
            if completed_indexes.numel():
                completed_batches = completed_indexes[:, 0]
                completed_machines = completed_indexes[:, 1]
                completed_jobs = self._machine_job[
                    completed_batches, completed_machines
                ]
                self._job_processing[completed_batches, completed_jobs] = False
            self._machine_processing[completed] = False
            self._update_utilization(epsilon=1e-5)

