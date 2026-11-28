"""In-memory random FJSP instance generation used during DCF training."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from .environment import FJSPInstance


def generate_training_batch(
    *,
    jobs: int,
    machines: int,
    batch_size: int,
    operations_per_job_min: int,
    operations_per_job_max: int,
    eligible_machines_min: int,
    eligible_machines_max: int,
    processing_time_mean_min: int,
    processing_time_mean_max: int,
    processing_time_deviation: float,
    rng: random.Random | None = None,
    operations_per_job: Sequence[int] | None = None,
) -> list[FJSPInstance]:
    """Generate one fixed-shape training batch without writing data files.

    All instances share the same operations-per-job vector, matching the
    parallel batch construction used by the original training program.
    """

    if jobs <= 0 or machines <= 0 or batch_size <= 0:
        raise ValueError("jobs, machines, and batch_size must be positive")
    if not 1 <= operations_per_job_min <= operations_per_job_max:
        raise ValueError("invalid operations-per-job range")
    if not 1 <= eligible_machines_min <= eligible_machines_max <= machines:
        raise ValueError("invalid eligible-machines range")
    if not 1 <= processing_time_mean_min <= processing_time_mean_max:
        raise ValueError("invalid processing-time range")
    if not 0.0 <= processing_time_deviation < 1.0:
        raise ValueError("processing_time_deviation must be in [0, 1)")

    source = rng if rng is not None else random
    if operations_per_job is None:
        shared_counts = [
            source.randint(operations_per_job_min, operations_per_job_max)
            for _ in range(jobs)
        ]
    else:
        shared_counts = [int(value) for value in operations_per_job]
        if len(shared_counts) != jobs or any(value <= 0 for value in shared_counts):
            raise ValueError("operations_per_job must contain one positive value per job")

    operation_count = sum(shared_counts)
    instances: list[FJSPInstance] = []
    for _ in range(batch_size):
        option_counts = [
            source.randint(eligible_machines_min, eligible_machines_max)
            for _ in range(operation_count)
        ]
        machine_options = [
            sorted(source.sample(range(machines), count)) for count in option_counts
        ]
        means = [
            source.randint(processing_time_mean_min, processing_time_mean_max)
            for _ in range(operation_count)
        ]
        processing_times = torch.zeros(operation_count, machines, dtype=torch.float32)
        for operation, (options, mean) in enumerate(zip(machine_options, means)):
            low = max(
                processing_time_mean_min,
                round(mean * (1.0 - processing_time_deviation)),
            )
            high = min(
                processing_time_mean_max,
                round(mean * (1.0 + processing_time_deviation)),
            )
            for machine in options:
                processing_times[operation, machine] = source.randint(low, high)
        instances.append(
            FJSPInstance(
                processing_times=processing_times,
                operations_per_job=torch.tensor(shared_counts, dtype=torch.long),
            )
        )
    return instances
