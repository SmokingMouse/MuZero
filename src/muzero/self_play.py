from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from muzero.config import MCTSConfig
from muzero.games.connect4 import Connect4Game, GameState
from muzero.mcts import run_mcts
from muzero.network import MuZeroNetwork


@dataclass
class StepSample:
    state: np.ndarray
    action: int
    reward: float
    policy_target: np.ndarray
    value_target: float


@dataclass
class Episode:
    steps: List[StepSample]
    winner: int
    moves: List[int]


def play_episode(
    game: Connect4Game,
    network: MuZeroNetwork,
    max_moves: int,
    rng: np.random.Generator,
    mcts_config: MCTSConfig,
) -> Episode:
    state = game.initial_state()
    moves: List[int] = []
    step_states: List[Tuple[np.ndarray, int, float, np.ndarray, int]] = []

    while not state.terminal and state.move_count < max_moves:
        search = run_mcts(game, network, state, mcts_config, rng, add_dirichlet_noise=True)
        action = search.action
        policy_target = search.policy
        encoded = game.encode(state)
        current_player = state.current_player

        next_state = game.apply_move(state, action)
        reward = 0.0
        if next_state.terminal:
            reward = game.outcome_value(next_state.winner, current_player)

        moves.append(action)
        step_states.append((encoded, action, reward, policy_target, current_player))
        state = next_state

    winner = state.winner if state.winner is not None else 0
    steps: List[StepSample] = []
    for encoded, action, reward, policy_target, player in step_states:
        value_target = game.outcome_value(winner, player)
        steps.append(
            StepSample(
                state=encoded,
                action=action,
                reward=reward,
                policy_target=policy_target,
                value_target=value_target,
            )
        )

    return Episode(steps=steps, winner=winner, moves=moves)


def generate_self_play(
    game: Connect4Game,
    network: MuZeroNetwork,
    games: int,
    seed: int,
    max_moves: int,
    mcts_config: MCTSConfig,
) -> List[Episode]:
    rng = np.random.default_rng(seed)
    episodes: List[Episode] = []
    for _ in range(games):
        episodes.append(play_episode(game, network, max_moves=max_moves, rng=rng, mcts_config=mcts_config))
    return episodes
