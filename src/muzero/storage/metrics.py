from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable

from torch.utils.tensorboard import SummaryWriter


@dataclass
class MetricEvent:
    step: int
    loss: float
    policy_loss: float
    value_loss: float
    reward_loss: float
    # recon_loss: float


class MetricsLogger:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.events_path = self.run_dir / "metrics" / "events.jsonl"
        self.summary_path = self.run_dir / "metrics" / "summary.csv"
        self.events_path.parent.mkdir(parents=True, exist_ok=True)

    def log_event(self, event: MetricEvent) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(event)) + "\n")

    def write_summary(self, summary: Dict[str, float]) -> None:
        self.summary_path.parent.mkdir(parents=True, exist_ok=True)
        with self.summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "value"])
            for key, value in summary.items():
                writer.writerow([key, value])

    def write_iteration_summary(self, iteration: int, summary: Dict[str, float]) -> None:
        path = self.run_dir / "metrics" / f"summary_iter_{iteration}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["metric", "value"])
            for key, value in summary.items():
                writer.writerow([key, value])


class EvaluationSummary:
    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / "metrics" / "evaluation.json"

    def write(self, result: Dict[str, int]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)


class TensorboardLogger:
    def __init__(self, run_dir: str | Path, log_dir_name: str, purge_step: int | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.log_dir = self.run_dir / log_dir_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        if purge_step is None:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        else:
            self.writer = SummaryWriter(log_dir=str(self.log_dir), purge_step=purge_step)

    def log_scalars(self, scalars: Dict[str, float], step: int) -> None:
        for key, value in scalars.items():
            self.writer.add_scalar(key, value, step)

    def close(self) -> None:
        self.writer.close()
