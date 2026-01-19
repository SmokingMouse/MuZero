# MuZero 7x7 Connect Four

Simple MuZero-style training loop for 7x7 connect four with Ray-managed
self-play and evaluation.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Train

```bash
python -m muzero.cli.main train --config configs/train.yaml
```

### Evaluate

```bash
python -m muzero.cli.main eval --checkpoint runs/<run_id>/checkpoints/latest.pt --baseline random
```

### Resume

```bash
python -m muzero.cli.main resume --checkpoint runs/<run_id>/checkpoints/latest.pt
```

### Fast Validation

```bash
python -m muzero.cli.main train --config configs/smoke.yaml
```

### MCTS Settings

MCTS simulations and exploration settings live in the training config:

- `mcts_simulations`
- `c_puct`
- `dirichlet_alpha`
- `dirichlet_fraction`
