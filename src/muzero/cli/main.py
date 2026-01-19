from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from muzero.config import EvalConfig, TrainingConfig, build_mcts_config, load_eval_config, load_training_config
from muzero.games.connect4 import Connect4Game
from muzero.mcts import run_mcts
from muzero.network import MuZeroNetwork
from muzero.orchestration.ray_workers import run_eval_parallel
from muzero.orchestration.run_manager import RunManager
from muzero.storage.checkpoints import load_checkpoint
from muzero.storage.metrics import EvaluationSummary


def _add_train_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="Path to training config YAML")


def _add_eval_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--games", type=int, default=None, help="Number of evaluation games")
    parser.add_argument("--config", help="Optional eval config YAML")
    parser.add_argument("--baseline", choices=["random", "greedy"], default="random")


def _add_resume_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")


def _add_stop_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", required=True, help="Run identifier to mark stopped")


def _add_status_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-id", required=True, help="Run identifier to inspect")


def _add_play_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--human-player", type=int, choices=[1, -1], default=1, help="Human player id (1 or -1)")


def main() -> None:
    parser = argparse.ArgumentParser(description="MuZero 7x7 connect four CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Start a training run")
    _add_train_args(train_parser)

    eval_parser = subparsers.add_parser("eval", help="Evaluate a checkpoint")
    _add_eval_args(eval_parser)

    resume_parser = subparsers.add_parser("resume", help="Resume training from a checkpoint")
    _add_resume_args(resume_parser)

    stop_parser = subparsers.add_parser("stop", help="Mark a run as stopped")
    _add_stop_args(stop_parser)

    status_parser = subparsers.add_parser("status", help="Show run status and progress")
    _add_status_args(status_parser)

    play_parser = subparsers.add_parser("play", help="Play against a trained agent")
    _add_play_args(play_parser)

    args = parser.parse_args()
    manager = RunManager()

    if args.command == "train":
        config = load_training_config(args.config)
        run_info = manager.create_run(config)
        manager.run_training_loop(config, run_info["run_dir"])
        manager.mark_status(run_info["run_dir"], "completed")
        print(f"Run completed: {run_info['run_id']}")
        return

    if args.command == "resume":
        checkpoint_path = Path(args.checkpoint)
        run_dir = manager.find_run_dir_from_checkpoint(checkpoint_path)
        config = manager.read_config(run_dir)
        manager.mark_status(run_dir, "running")
        manager.run_training_loop(config, run_dir, resume_checkpoint=checkpoint_path)
        manager.mark_status(run_dir, "completed")
        print(f"Resumed run: {run_dir.name}")
        return

    if args.command == "eval":
        checkpoint = load_checkpoint(args.checkpoint)
        network = MuZeroNetwork()
        network.load_state_dict(checkpoint["model_state"])
        if args.config:
            eval_config = load_eval_config(args.config)
        else:
            eval_config = EvalConfig(games=args.games or 50)
        if args.games is not None:
            eval_config.games = args.games
        run_dir = manager.find_run_dir_from_checkpoint(args.checkpoint)
        train_config = manager.read_config(run_dir)
        mcts_config = build_mcts_config(train_config)
        results = run_eval_parallel(
            network.state_dict(),
            eval_config.games,
            eval_config.seed,
            mcts_config,
            args.baseline,
        )
        summary = EvaluationSummary(run_dir)
        summary.write(results)
        manager.record_evaluation(run_dir, results, str(summary.path))
        print(f"Evaluation results: {results}")
        return

    if args.command == "stop":
        run_info = manager.load_run(args.run_id)
        manager.mark_status(run_info["run_dir"], "stopped")
        print(f"Run stopped: {args.run_id}")
        return

    if args.command == "status":
        status = manager.build_status(args.run_id)
        metadata = manager.read_metadata(manager.load_run(args.run_id)["run_dir"])
        payload = {**metadata, **status.__dict__}
        print(json.dumps(payload, indent=2))
        return

    if args.command == "play":
        checkpoint = load_checkpoint(args.checkpoint)
        network = MuZeroNetwork()
        network.load_state_dict(checkpoint["model_state"])
        run_dir = manager.find_run_dir_from_checkpoint(args.checkpoint)
        config = manager.read_config(run_dir)
        mcts_config = build_mcts_config(config)
        game = Connect4Game()
        rng = np.random.default_rng(config.seed)
        state = game.initial_state()
        human_player = args.human_player

        while not state.terminal:
            print(game.render(state))
            if state.current_player == human_player:
                legal_moves = game.legal_moves(state)
                move = None
                while move not in legal_moves:
                    raw = input(f"Choose move from {legal_moves}: ")
                    if raw.isdigit():
                        move = int(raw)
                state = game.apply_move(state, move)
            else:
                search = run_mcts(game, network, state, mcts_config, rng, add_dirichlet_noise=False)
                state = game.apply_move(state, search.action)

        print(game.render(state))
        if state.winner == 0:
            print("Game ended in a draw.")
        elif state.winner == human_player:
            print("You win!")
        else:
            print("AI wins!")
        return


if __name__ == "__main__":
    main()
