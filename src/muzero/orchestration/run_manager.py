from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

from muzero.config import TrainingConfig, build_mcts_config
from muzero.games.connect4 import Connect4Game
from muzero.orchestration.ray_workers import run_self_play_parallel
from muzero.seed import load_seed, persist_seed
from muzero.storage.metrics import MetricsLogger, TensorboardLogger
from muzero.storage.replay_buffer import ReplayBuffer
from muzero.trainer import load_training_state, train_steps
from muzero.orchestration.contracts import (
    EvaluateRequest,
    EvaluationResult,
    ResumeRequest,
    RunStatus,
    TrainingRequest,
)


class RunManager:
    def __init__(self, base_dir: str | Path = "runs") -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def create_run(self, config: TrainingConfig) -> Dict[str, Any]:
        timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        run_id = f"{config.run_name}-{timestamp}"
        run_dir = self.base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(exist_ok=True)
        (run_dir / "metrics").mkdir(exist_ok=True)
        self._write_yaml(run_dir / "config.yaml", asdict(config))
        persist_seed(run_dir, config.seed)
        self._write_status(run_dir, "running")
        self.update_metadata(
            run_dir,
            status="running",
            stage="initializing",
            last_checkpoint=None,
            last_step=0,
            total_steps=config.training_steps * config.self_play_iterations,
            progress=0.0,
        )
        return {"run_id": run_id, "run_dir": run_dir}

    def load_run(self, run_id: str) -> Dict[str, Any]:
        run_dir = self.base_dir / run_id
        if not run_dir.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")
        return {"run_id": run_id, "run_dir": run_dir}

    def mark_status(self, run_dir: Path, status: str) -> None:
        self._write_status(run_dir, status)
        self.update_metadata(run_dir, status=status)

    def update_progress(
        self,
        run_dir: Path,
        stage: str,
        step: int,
        total_steps: int,
        last_checkpoint: Optional[str] = None,
    ) -> None:
        progress = 0.0 if total_steps <= 0 else min(1.0, step / total_steps)
        payload: Dict[str, Any] = {
            "stage": stage,
            "last_step": step,
            "total_steps": total_steps,
            "progress": progress,
        }
        if last_checkpoint is not None:
            payload["last_checkpoint"] = last_checkpoint
        self.update_metadata(run_dir, **payload)

    def update_metadata(self, run_dir: Path, **fields: Any) -> None:
        metadata = self.read_metadata(run_dir)
        metadata.update(fields)
        metadata["updated_at"] = datetime.utcnow().isoformat() + "Z"
        with open(run_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    @staticmethod
    def read_metadata(run_dir: Path) -> Dict[str, Any]:
        path = run_dir / "metadata.json"
        if not path.exists():
            return {"status": "unknown", "stage": "unknown", "last_checkpoint": None, "last_step": 0}
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _write_status(run_dir: Path, status: str) -> None:
        (run_dir / "status.txt").write_text(status, encoding="utf-8")

    @staticmethod
    def _write_yaml(path: Path, data: Dict[str, Any]) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False)

    @staticmethod
    def find_run_dir_from_checkpoint(checkpoint_path: str | Path) -> Path:
        checkpoint_path = Path(checkpoint_path)
        return checkpoint_path.parents[1]

    @staticmethod
    def read_config(run_dir: Path) -> TrainingConfig:
        with open(run_dir / "config.yaml", "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return TrainingConfig.from_dict(data)

    def build_status(self, run_id: str) -> RunStatus:
        run_info = self.load_run(run_id)
        run_dir = run_info["run_dir"]
        metadata = self.read_metadata(run_dir)
        metrics_path = str(run_dir / "metrics")
        return RunStatus(
            run_id=run_id,
            status=metadata.get("status", "unknown"),
            metrics_path=metrics_path,
            latest_checkpoint_path=metadata.get("last_checkpoint"),
        )

    def handle_train_request(self, request: TrainingRequest) -> RunStatus:
        run_info = self.create_run(request.config)
        self.update_metadata(run_info["run_dir"], seed=request.seed)
        return self.build_status(run_info["run_id"])

    def handle_get_run(self, run_id: str) -> RunStatus:
        return self.build_status(run_id)

    def handle_stop_run(self, run_id: str) -> RunStatus:
        run_info = self.load_run(run_id)
        self.mark_status(run_info["run_dir"], "stopped")
        return self.build_status(run_id)

    def handle_resume_request(self, run_id: str, request: ResumeRequest) -> RunStatus:
        run_info = self.load_run(run_id)
        self.mark_status(run_info["run_dir"], "running")
        self.update_metadata(run_info["run_dir"], last_checkpoint=request.checkpoint_path)
        return self.build_status(run_id)

    def handle_evaluate_request(
        self,
        run_id: str,
        request: EvaluateRequest,
        result: Dict[str, int],
        summary_path: str | None = None,
    ) -> EvaluationResult:
        return EvaluationResult(
            run_id=run_id,
            games=request.games,
            wins=result["wins"],
            draws=result["draws"],
            losses=result["losses"],
            baseline=request.baseline,
            summary_path=summary_path,
        )

    def record_evaluation(self, run_dir: Path, result: Dict[str, int], summary_path: str) -> None:
        self.update_metadata(
            run_dir,
            evaluation_summary=summary_path,
            evaluation_wins=result.get("wins"),
            evaluation_draws=result.get("draws"),
            evaluation_losses=result.get("losses"),
        )

    def run_training_loop(
        self,
        config: TrainingConfig,
        run_dir: str | Path,
        resume_checkpoint: Optional[str | Path] = None,
    ) -> None:
        run_dir = Path(run_dir)
        config.seed = load_seed(run_dir, config.seed)
        game = Connect4Game()
        network, optimizer, decoder_optimizer, start_step = load_training_state(
            config, resume_checkpoint=resume_checkpoint
        )
        buffer = ReplayBuffer(config.replay_buffer_size, action_size=game.action_size)
        mcts_config = build_mcts_config(config)
        rng = np.random.default_rng(config.seed)
        metrics = MetricsLogger(run_dir)
        tensorboard = TensorboardLogger(
            run_dir,
            config.tensorboard_log_dir,
            purge_step=start_step if resume_checkpoint else None,
        )

        total_loss = 0.0
        total_policy = 0.0
        total_value = 0.0
        total_reward = 0.0
        total_recon = 0.0
        global_step = start_step
        total_steps = config.training_steps * config.self_play_iterations

        for iteration in range(config.self_play_iterations):
            self.update_progress(run_dir, stage="self_play", step=global_step, total_steps=total_steps)
            episodes = run_self_play_parallel(
                network.state_dict(),
                games=config.self_play_games,
                seed=config.seed + iteration,
                num_workers=config.num_self_play_workers,
                max_moves=game.max_moves,
                mcts_config=mcts_config,
            )
            buffer.add_episodes(episodes)

            global_step, totals, latest = train_steps(
                config=config,
                run_dir=run_dir,
                network=network,
                optimizer=optimizer,
                decoder_optimizer=decoder_optimizer,
                buffer=buffer,
                rng=rng,
                metrics=metrics,
                tensorboard=tensorboard,
                start_step=global_step,
                steps=config.training_steps,
            )
            total_loss += totals["loss"]
            total_policy += totals["policy_loss"]
            total_value += totals["value_loss"]
            total_reward += totals["reward_loss"]
            total_recon += totals["recon_loss"]

            if latest is not None:
                self.update_progress(
                    run_dir,
                    stage="training",
                    step=global_step,
                    total_steps=total_steps,
                    last_checkpoint=latest,
                )
            else:
                self.update_progress(run_dir, stage="training", step=global_step, total_steps=total_steps)

            self.write_iteration_summary(
                run_dir,
                iteration=iteration + 1,
                steps=config.training_steps,
                totals=totals,
            )

        steps = max(1, total_steps - start_step)
        metrics.write_summary(
            {
                "avg_loss": total_loss / steps,
                "avg_policy_loss": total_policy / steps,
                "avg_value_loss": total_value / steps,
                "avg_reward_loss": total_reward / steps,
                "avg_recon_loss": total_recon / steps,
            }
        )
        tensorboard.close()

    @staticmethod
    def write_iteration_summary(
        run_dir: Path,
        iteration: int,
        steps: int,
        totals: Dict[str, float],
    ) -> None:
        metrics = MetricsLogger(run_dir)
        metrics.write_iteration_summary(
            iteration=iteration,
            summary={
                "avg_loss": totals["loss"] / max(1, steps),
                "avg_policy_loss": totals["policy_loss"] / max(1, steps),
                "avg_value_loss": totals["value_loss"] / max(1, steps),
                "avg_reward_loss": totals["reward_loss"] / max(1, steps),
                "avg_recon_loss": totals["recon_loss"] / max(1, steps),
            },
        )
