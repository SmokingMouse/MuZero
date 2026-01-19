# Quickstart: 7x7 Connect Four MuZero Training (Full MCTS)

## Prerequisites

- Python 3.11
- Local machine with CPU support

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Train

```bash
python -m muzero.cli.main train --config configs/train.yaml
```

Expected outputs:
- Run directory with metrics logs
- At least one checkpoint
- Self-play/training repeats `self_play_iterations` times using the latest model

## Evaluate

```bash
python -m muzero.cli.main eval --checkpoint runs/<run_id>/checkpoints/latest.pt
```

Expected outputs:
- Win/draw/loss summary in run directory

## Resume

```bash
python -m muzero.cli.main resume --checkpoint runs/<run_id>/checkpoints/latest.pt
```

Expected outputs:
- New checkpoints and metrics appended to the same run

## Monitor Progress

```bash
python -m muzero.cli.main status --run-id <run_id>
```

Expected outputs:
- JSON status including stage, last_step, total_steps, progress, and checkpoint path

## TensorBoard Loss

```bash
tensorboard --logdir runs/<run_id>/tensorboard
```

Expected outputs:
- Scalar plots for loss/total, loss/policy, loss/value, loss/reward

## Fast Validation

```bash
python -m muzero.cli.main train --config configs/smoke.yaml
```

## Notes

- MCTS simulations per move are configured in the training config.
- `self_play_iterations` controls how many self-play → train cycles occur per run.
