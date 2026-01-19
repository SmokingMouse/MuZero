from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from muzero.config import MCTSConfig
from muzero.games.connect4 import Connect4Game, GameState
from muzero.network import MuZeroNetwork


@dataclass
class SearchNode:
    prior: float
    state: GameState
    latent: torch.Tensor
    reward: float = 0.0
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[int, "SearchNode"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


@dataclass
class SearchResult:
    action: int
    policy: np.ndarray


def run_mcts(
    game: Connect4Game,
    network: MuZeroNetwork,
    root_state: GameState,
    config: MCTSConfig,
    rng: np.random.Generator,
    add_dirichlet_noise: bool = True,
) -> SearchResult:
    observation = torch.from_numpy(game.encode(root_state)).unsqueeze(0).float()
    latent, policy_logits, value = network.initial_inference(observation)
    policy = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()[0]
    legal_moves = game.legal_moves(root_state)
    policy = _mask_policy(policy, legal_moves)

    root = SearchNode(prior=1.0, state=root_state, latent=latent)
    _expand_root(root, policy, legal_moves, config, rng, add_dirichlet_noise)

    for _ in range(config.simulations_per_move):
        node = root
        search_path = [node]
        actions = []

        while node.children:
            action, node = _select_child(node, config)
            actions.append(action)
            search_path.append(node)

        parent = search_path[-2]
        action = actions[-1] if actions else None
        if action is not None:
            value_leaf = _expand_node(game, network, parent, action, node)
        else:
            value_leaf = float(value.cpu().numpy()[0])

        _backpropagate(search_path, value_leaf)

    action = _select_action(root, rng)
    policy_target = _visit_count_policy(root, game.legal_moves(root_state))
    return SearchResult(action=action, policy=policy_target)


def _expand_root(
    root: SearchNode,
    policy: np.ndarray,
    legal_moves: List[int],
    config: MCTSConfig,
    rng: np.random.Generator,
    add_dirichlet_noise: bool,
) -> None:
    priors = policy.copy()
    if add_dirichlet_noise and legal_moves:
        noise = rng.dirichlet([config.dirichlet_alpha] * len(legal_moves))
        for idx, move in enumerate(legal_moves):
            priors[move] = (
                priors[move] * (1.0 - config.dirichlet_fraction)
                + noise[idx] * config.dirichlet_fraction
            )
    for move in legal_moves:
        root.children[move] = SearchNode(prior=float(priors[move]), state=root.state, latent=root.latent)


def _expand_node(
    game: Connect4Game,
    network: MuZeroNetwork,
    parent: SearchNode,
    action: int,
    node: SearchNode,
) -> float:
    next_state = game.apply_move(parent.state, action)
    action_tensor = network.action_to_tensor(action)
    latent, reward, policy_logits, value = network.recurrent_inference(parent.latent, action_tensor)
    policy = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()[0]
    if next_state.terminal:
        node.state = next_state
        node.latent = latent
        node.reward = float(reward.squeeze(0).item())
        return game.outcome_value(next_state.winner, next_state.current_player)

    legal_moves = game.legal_moves(next_state)
    policy = _mask_policy(policy, legal_moves)

    node.state = next_state
    node.latent = latent
    node.reward = float(reward.squeeze(0).item())

    for move in legal_moves:
        node.children[move] = SearchNode(prior=float(policy[move]), state=next_state, latent=latent)

    return float(value.squeeze(0).item())


def _select_child(node: SearchNode, config: MCTSConfig) -> Tuple[int, SearchNode]:
    best_score = -float("inf")
    best_action = 0
    best_child = None
    total_visits = max(1, node.visit_count)
    for action, child in node.children.items():
        prior_score = config.c_puct * child.prior * np.sqrt(total_visits) / (1 + child.visit_count)
        score = -child.value + prior_score
        if score > best_score:
            best_score = score
            best_action = action
            best_child = child
    return best_action, best_child


def _backpropagate(search_path: List[SearchNode], value: float, discount: float = 1.0) -> None:
    for node in reversed(search_path):
        node.value_sum += value
        node.visit_count += 1
        value = node.reward - discount * value


def _visit_count_policy(root: SearchNode, legal_moves: List[int]) -> np.ndarray:
    action_size = int(root.state.board.shape[1])
    policy = np.zeros(action_size, dtype=np.float32)
    visit_counts = np.array([root.children[move].visit_count for move in legal_moves], dtype=np.float32)
    if visit_counts.sum() == 0:
        for move in legal_moves:
            policy[move] = 1.0 / len(legal_moves)
    else:
        for idx, move in enumerate(legal_moves):
            policy[move] = visit_counts[idx] / visit_counts.sum()
    return policy


def _select_action(root: SearchNode, rng: np.random.Generator) -> int:
    actions = list(root.children.keys())
    if not actions:
        return 0
    visits = np.array([root.children[a].visit_count for a in actions], dtype=np.float32)
    if visits.sum() == 0:
        return int(rng.choice(actions))
    probs = visits / visits.sum()
    return int(rng.choice(actions, p=probs))


def _mask_policy(policy: np.ndarray, legal_moves: List[int]) -> np.ndarray:
    masked = np.zeros_like(policy)
    if not legal_moves:
        return masked
    masked[legal_moves] = policy[legal_moves]
    total = masked.sum()
    if total <= 0:
        masked[legal_moves] = 1.0 / len(legal_moves)
    else:
        masked = masked / total
    return masked
