"""Evaluate a DCF checkpoint on the included validation or public split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.distributions import Categorical

from dcf import DCFModel, FJSPEnvironment, FJSPInstance
from dcf.runtime import flat_actions_to_environment, model_forward


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise TypeError("config root must be a JSON object")
    return value


def dataset_path(root: Path, split: str) -> Path:
    paths = {
        "validation": root / "data" / "validation" / "1005",
        "public": root / "data" / "test" / "public",
    }
    if split not in paths:
        raise ValueError(f"unknown split {split!r}")
    return paths[split]


@torch.no_grad()
def solve_instance(
    model: DCFModel,
    instance: FJSPInstance,
    *,
    samples: int,
    device: torch.device,
) -> float:
    environment = FJSPEnvironment([instance] * samples, device=device)
    observation = environment.reset().to(device)
    while True:
        output = model_forward(model, observation)
        if samples == 1:
            flat_actions = output.action_probabilities.argmax(dim=1)
        else:
            flat_actions = Categorical(probs=output.action_probabilities).sample()
        actions = flat_actions_to_environment(flat_actions, observation.current_operations)
        observation, _, terminals, info = environment.step(actions)
        if bool(terminals.all()):
            return float(info["makespan"].min())
        observation = observation.to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a DCF checkpoint")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "public"), default="public")
    parser.add_argument("--sampling", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    model_values = config.get("model")
    inference = config.get("inference")
    if not isinstance(model_values, dict) or not isinstance(inference, dict):
        raise ValueError("config must contain model and inference objects")
    if any(value is None for value in model_values.values()):
        raise ValueError("model config contains null values")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model = DCFModel(**model_values).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    model.eval()

    root = args.config.resolve().parent
    folder = dataset_path(root, args.split)
    paths = sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in {".fjs", ".txt"}
    )
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise FileNotFoundError(f"no FJSP instances found in {folder}")
    samples = int(inference["sampling_schedules_per_instance"]) if args.sampling else 1
    makespans: list[float] = []
    for path in paths:
        makespan = solve_instance(
            model, FJSPInstance.from_path(path), samples=samples, device=device
        )
        makespans.append(makespan)
        print(f"{path.name}: makespan={makespan:.6f}")
    values = torch.tensor(makespans)
    strategy = f"sampling-{samples}" if args.sampling else "greedy"
    print(f"split={args.split} strategy={strategy} instances={len(makespans)}")
    print(f"mean_makespan={float(values.mean()):.6f}")


if __name__ == "__main__":
    main()
