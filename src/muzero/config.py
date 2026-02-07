from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class TrainingConfig:
    board_size: str = "7x7"
    self_play_games: int = 100
    self_play_iterations: int = 1
    training_steps: int = 200
    checkpoint_interval: int = 50
    batch_size: int = 32
    learning_rate: float = 0.001
    replay_buffer_size: int = 2000
    unroll_steps: int = 5
    num_self_play_workers: int = 2
    mcts_simulations: int = 50
    c_puct: float = 1.25
    dirichlet_alpha: float = 0.3
    dirichlet_fraction: float = 0.25
    discount: float = 1.0
    seed: int = 0
    run_name: str = "default"
    tensorboard_log_dir: str = "tensorboard"

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        return cls(**data)


@dataclass
class EvalConfig:
    games: int = 50
    seed: int = 0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalConfig":
        return cls(**data)


@dataclass
class MCTSConfig:
    simulations_per_move: int
    c_puct: float
    dirichlet_alpha: float
    dirichlet_fraction: float
    discount: float


def build_mcts_config(config: TrainingConfig) -> MCTSConfig:
    return MCTSConfig(
        simulations_per_move=config.mcts_simulations,
        c_puct=config.c_puct,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_fraction=config.dirichlet_fraction,
        discount=config.discount,
    )


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_training_config(path: str | Path) -> TrainingConfig:
    data = load_yaml(path)
    return TrainingConfig.from_dict(data)


def load_eval_config(path: str | Path) -> EvalConfig:
    data = load_yaml(path)
    return EvalConfig.from_dict(data)
