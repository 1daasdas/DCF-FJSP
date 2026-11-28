"""Train DCF from config.json using automatically generated instances."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from dcf import DCFModel, FJSPEnvironment, FJSPInstance, generate_training_batch
from dcf.ppo import PPOSettings, PPOTrainer
from dcf.runtime import flat_actions_to_environment, model_forward


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError("config root must be a JSON object")
    return value


def section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"config section {name!r} must be an object")
    return value


def require_complete(values: dict[str, Any], name: str) -> None:
    missing = [f"{name}.{key}" for key, value in values.items() if value is None]
    if missing:
        raise ValueError("fill null config fields: " + ", ".join(sorted(missing)))


def select_scale(config: dict[str, Any], name: str) -> tuple[int, int]:
    data = section(config, "data")
    primary = data["primary_training_scale"]
    scales = [primary, *data.get("additional_in_scale_training_scales", [])]
    if name == "primary":
        return int(primary["jobs"]), int(primary["machines"])
    for scale in scales:
        jobs, machines = int(scale["jobs"]), int(scale["machines"])
        if name == f"{jobs}x{machines}":
            return jobs, machines
    available = ", ".join(["primary", *[f"{s['jobs']}x{s['machines']}" for s in scales]])
    raise ValueError(f"unknown scale {name!r}; choose from {available}")


def build_trainer(config: dict[str, Any], device: torch.device) -> PPOTrainer:
    architecture = section(config, "architecture")
    if not architecture.get("dr_fa_enabled") or not architecture.get("dcc_enabled"):
        raise ValueError("DR-FA and DCC must be enabled for DCF")
    model_values = dict(section(config, "model"))
    ppo_values = dict(section(config, "ppo"))
    require_complete(model_values, "model")
    require_complete(ppo_values, "ppo")
    if section(config, "optimizer").get("name") != "Adam":
        raise ValueError("only the configured Adam optimizer is supported")
    model = DCFModel(**model_values).to(device)
    ppo_values["adam_betas"] = tuple(ppo_values["adam_betas"])
    return PPOTrainer(model, PPOSettings(**ppo_values))


def generate_environment(
    config: dict[str, Any], jobs: int, machines: int, batch_size: int,
    device: torch.device,
) -> FJSPEnvironment:
    generation = section(config, "generation")
    min_operations = int(machines * float(generation["operations_per_job_min_ratio"]))
    max_operations = int(machines * float(generation["operations_per_job_max_ratio"]))
    raw_max = generation["eligible_machines_per_operation_max"]
    eligible_max = machines if raw_max == "all" else int(raw_max)
    instances = generate_training_batch(
        jobs=jobs,
        machines=machines,
        batch_size=batch_size,
        operations_per_job_min=min_operations,
        operations_per_job_max=max_operations,
        eligible_machines_min=int(generation["eligible_machines_per_operation_min"]),
        eligible_machines_max=eligible_max,
        processing_time_mean_min=int(generation["processing_time_mean_min"]),
        processing_time_mean_max=int(generation["processing_time_mean_max"]),
        processing_time_deviation=float(generation["processing_time_deviation"]),
    )
    return FJSPEnvironment(instances, device=device)


def load_validation_instances(
    config_path: Path, data: dict[str, Any]
) -> list[FJSPInstance]:
    folder = Path(data["validation_directory"])
    if not folder.is_absolute():
        folder = config_path.resolve().parent / folder
    paths = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".fjs", ".txt"}
    )
    expected = int(data["validation_batch_size"])
    if len(paths) != expected:
        raise ValueError(
            f"expected {expected} validation instances in {folder}, found {len(paths)}"
        )
    return [FJSPInstance.from_path(path) for path in paths]


@torch.no_grad()
def validate_model(
    model: DCFModel,
    instances: list[FJSPInstance],
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    groups: dict[tuple[int, int, int], list[FJSPInstance]] = defaultdict(list)
    for instance in instances:
        shape = (instance.job_count, instance.machine_count, instance.operation_count)
        groups[shape].append(instance)
    was_training = model.training
    model.eval()
    makespans: list[float] = []
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            environment = FJSPEnvironment(group[start : start + batch_size], device=device)
            observation = environment.reset().to(device)
            while True:
                output = model_forward(model, observation)
                flat_actions = output.action_probabilities.argmax(dim=1)
                actions = flat_actions_to_environment(
                    flat_actions, observation.current_operations
                )
                observation, _, terminals, info = environment.step(actions)
                if bool(terminals.all()):
                    makespans.extend(info["makespan"].cpu().tolist())
                    break
                observation = observation.to(device)
    model.train(was_training)
    return sum(makespans) / len(makespans)


def save_checkpoint(
    path: Path,
    trainer: PPOTrainer,
    completed: int,
    best_validation_makespan: float,
    validation_makespan: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": trainer.model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "completed_updates": completed,
        "best_validation_makespan": best_validation_makespan,
    }
    if validation_makespan is not None:
        checkpoint["validation_makespan"] = validation_makespan
    torch.save(checkpoint, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DCF from generated instances")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--scale", default="primary")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir", type=Path, default=Path("save/train"))
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training = section(config, "training")
    data = section(config, "data")
    generation = section(config, "generation")
    updates = int(args.updates or training["iterations"])
    batch_size = int(args.batch_size or data["training_batch_size"])
    refresh_interval = int(generation["refresh_interval"])
    validation_interval = int(training["validation_interval"])
    validation_batch_size = int(data["validation_batch_size"])
    if (
        updates <= 0
        or batch_size <= 0
        or refresh_interval <= 0
        or validation_interval <= 0
        or validation_batch_size <= 0
        or args.save_every < 0
    ):
        raise ValueError("updates, batch size, and refresh interval must be positive")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    jobs, machines = select_scale(config, args.scale)
    trainer = build_trainer(config, device)
    validation_instances = load_validation_instances(args.config, data)
    first = 1
    best_validation_makespan = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        trainer.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        first = int(checkpoint.get("completed_updates", 0)) + 1
        best_validation_makespan = float(
            checkpoint.get("best_validation_makespan", float("inf"))
        )

    environment: FJSPEnvironment | None = None
    for update in range(first, updates + 1):
        if environment is None or (update - 1) % refresh_interval == 0:
            environment = generate_environment(
                config, jobs, machines, batch_size, device
            )
            print(
                f"generated batch: scale={jobs}x{machines} batch={batch_size} "
                f"operations={environment.operation_count}"
            )
        stats = trainer.train_update(environment)
        print(
            f"update={update} reward={stats.mean_reward:.6f} "
            f"policy_loss={stats.policy_loss:.6f} value_loss={stats.value_loss:.6f} "
            f"entropy={stats.entropy:.6f}"
        )
        if args.save_every and update % args.save_every == 0:
            save_checkpoint(
                args.output_dir / f"checkpoint_{update}.pt",
                trainer,
                update,
                best_validation_makespan,
            )
        if update % validation_interval == 0 or update == updates:
            validation_makespan = validate_model(
                trainer.model,
                validation_instances,
                batch_size=validation_batch_size,
                device=device,
            )
            print(
                f"validation update={update} "
                f"mean_makespan={validation_makespan:.6f}"
            )
            if validation_makespan < best_validation_makespan:
                best_validation_makespan = validation_makespan
                save_checkpoint(
                    args.output_dir / "checkpoint_best.pt",
                    trainer,
                    update,
                    best_validation_makespan,
                    validation_makespan,
                )
                print(f"saved best checkpoint at update={update}")
    save_checkpoint(
        args.output_dir / "checkpoint_final.pt",
        trainer,
        updates,
        best_validation_makespan,
    )


if __name__ == "__main__":
    main()
