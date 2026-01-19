from __future__ import annotations

from typing import Dict

import numpy as np

from muzero.config import MCTSConfig
from muzero.games.connect4 import Connect4Game
from muzero.mcts import run_mcts
from muzero.network import MuZeroNetwork


def evaluate_policy(
    game: Connect4Game,
    network: MuZeroNetwork,
    games: int,
    seed: int,
    mcts_config: MCTSConfig,
    baseline: str,
) -> Dict[str, int]:
    rng = np.random.default_rng(seed)
    wins = draws = losses = 0

    for _ in range(games):
        state = game.initial_state()
        while not state.terminal:
            legal_moves = game.legal_moves(state)
            if state.current_player == 1:
                search = run_mcts(game, network, state, mcts_config, rng, add_dirichlet_noise=False)
                action = search.action
            else:
                action = _baseline_action(game, network, state, legal_moves, rng, baseline)
            state = game.apply_move(state, action)

        if state.winner == 1:
            wins += 1
        elif state.winner == 0:
            draws += 1
        else:
            losses += 1

    return {"games": games, "wins": wins, "draws": draws, "losses": losses, "baseline": baseline}


def _baseline_action(
    game: Connect4Game,
    network: MuZeroNetwork,
    state,
    legal_moves,
    rng: np.random.Generator,
    baseline: str,
) -> int:
    if baseline == "greedy":
        policy, _value = network.predict_policy_value(game.encode(state))
        masked = np.full_like(policy, -1e9)
        masked[legal_moves] = policy[legal_moves]
        return int(np.argmax(masked))
    return int(rng.choice(legal_moves))
