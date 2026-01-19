from __future__ import annotations

from dataclasses import asdict
from typing import Dict, List

import ray

from muzero.config import MCTSConfig
from muzero.evaluation import evaluate_policy
from muzero.games.connect4 import Connect4Game
from muzero.network import MuZeroNetwork
from muzero.self_play import Episode, generate_self_play


def init_ray() -> None:
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, runtime_env={"excludes": ["runs/"]})


@ray.remote
def self_play_task(
    weights: Dict[str, object],
    games: int,
    seed: int,
    max_moves: int,
    mcts_config: Dict[str, float],
) -> List[Episode]:
    game = Connect4Game()
    network = MuZeroNetwork()
    network.load_state_dict(weights)
    config = MCTSConfig(**mcts_config)
    return generate_self_play(
        game, network, games=games, seed=seed, max_moves=max_moves, mcts_config=config
    )


@ray.remote
def eval_task(
    weights: Dict[str, object],
    games: int,
    seed: int,
    mcts_config: Dict[str, float],
    baseline: str,
) -> Dict[str, int]:
    game = Connect4Game()
    network = MuZeroNetwork()
    network.load_state_dict(weights)
    config = MCTSConfig(**mcts_config)
    return evaluate_policy(
        game, network, games=games, seed=seed, mcts_config=config, baseline=baseline
    )


def run_self_play_parallel(
    weights: Dict[str, object],
    games: int,
    seed: int,
    num_workers: int,
    max_moves: int,
    mcts_config: MCTSConfig,
) -> List[Episode]:
    init_ray()
    per_worker = max(1, games // num_workers)
    remaining = games
    tasks = []
    payload = asdict(mcts_config)
    for idx in range(num_workers):
        count = per_worker if remaining > per_worker else remaining
        if count <= 0:
            break
        tasks.append(
            self_play_task.remote(weights, count, seed + idx, max_moves, payload)
        )
        remaining -= count
    results = ray.get(tasks)
    episodes: List[Episode] = []
    for chunk in results:
        episodes.extend(chunk)
    return episodes


def run_eval_parallel(
    weights: Dict[str, object],
    games: int,
    seed: int,
    mcts_config: MCTSConfig,
    baseline: str,
) -> Dict[str, int]:
    init_ray()
    payload = asdict(mcts_config)
    result = ray.get(eval_task.remote(weights, games, seed, payload, baseline))
    return result
