from __future__ import annotations

import random
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def persist_seed(run_dir: str | Path, seed: int) -> None:
    path = Path(run_dir) / "seed.txt"
    path.write_text(str(seed), encoding="utf-8")


def load_seed(run_dir: str | Path, fallback: int) -> int:
    path = Path(run_dir) / "seed.txt"
    if not path.exists():
        return fallback
    raw = path.read_text(encoding="utf-8").strip()
    return int(raw) if raw else fallback
