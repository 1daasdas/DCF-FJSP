# DCF

Clean implementation of the DCF model for flexible job-shop scheduling.

## Environment

- Python 3.9 or newer
- PyTorch

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

## Training

Training instances are generated automatically in memory. No training dataset
is read from `data/` and no generated instance is written to disk.

```bash
python train.py
```

The command reads `config.json`, trains the primary 10x5 model for the
configured 1000 iterations, evaluates all 100 instances in the 1005 validation
split at the configured interval, and writes checkpoints under `save/train/`.
`checkpoint_best.pt` has the lowest validation mean makespan, while
`checkpoint_final.pt` contains the model after the final training iteration.
Useful overrides are:

```bash
python train.py --scale 15x10
python train.py --scale 20x5
python train.py --updates 1 --batch-size 2 --device cpu
```

`--scale primary`, `--scale 15x10`, and `--scale 20x5` select the scales listed
in `config.json`. The generator uses one common operations-per-job shape within
each parallel batch and refreshes the generated batch at the configured
interval.

## Evaluation

The included data are separated from generated training instances:

- `data/validation/1005/`: validation instances.
- `data/test/public/`: public benchmark instances.

Greedy evaluation:

```bash
python test.py --checkpoint save/train/checkpoint_final.pt --split validation
python test.py --checkpoint save/train/checkpoint_final.pt --split public
```

Sampling-based evaluation uses the configured 100 schedules per instance and
keeps the schedule with the smallest makespan:

```bash
python test.py --checkpoint save/train/checkpoint_final.pt --split public --sampling
```

## Configuration

`config.json` contains the model, PPO, generation, training, and inference
settings needed by the released code. Checkpoints, logs, results, IDE files,
and local virtual environments are excluded by `.gitignore`.
