from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Literal

from muzero.config import TrainingConfig


Baseline = Literal["random", "greedy"]


@dataclass
class TrainingRequest:
    config: TrainingConfig
    seed: int

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingRequest":
        return cls(config=TrainingConfig.from_dict(data["config"]), seed=int(data["seed"]))


@dataclass
class ResumeRequest:
    checkpoint_path: str

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResumeRequest":
        return cls(checkpoint_path=str(data["checkpoint_path"]))


@dataclass
class EvaluateRequest:
    checkpoint_path: str
    games: int
    baseline: Baseline

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluateRequest":
        return cls(
            checkpoint_path=str(data["checkpoint_path"]),
            games=int(data["games"]),
            baseline=data["baseline"],
        )


@dataclass
class RunStatus:
    run_id: str
    status: str
    metrics_path: str
    latest_checkpoint_path: str | None = None


@dataclass
class EvaluationResult:
    run_id: str
    games: int
    wins: int
    draws: int
    losses: int
    baseline: Baseline
    summary_path: str | None = None
