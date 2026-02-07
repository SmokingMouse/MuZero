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
    latent: torch.Tensor
    # [CHANGE] state 不再是必须的，因为隐空间节点没有真实 State
    state: Optional[GameState] = None  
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
    # 1. 初始推理 (Root) - 这里依然需要真实 State 来启动
    observation = torch.from_numpy(game.encode(root_state)).unsqueeze(0).float()
    latent, policy_logits, value = network.initial_inference(observation)
    
    policy = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()[0]
    
    # Root 处我们依然知道规则，所以可以 mask
    legal_moves = game.legal_moves(root_state)
    policy = _mask_policy(policy, legal_moves)

    # [CHANGE] Root 节点包含 state，但后续子节点将不再包含
    root = SearchNode(prior=1.0, state=root_state, latent=latent)
    
    # Root 扩展
    _expand_root(root, policy, legal_moves, config, rng, add_dirichlet_noise)

    for _ in range(config.simulations_per_move):
        node = root
        search_path = [node]
        actions = []

        # --- SELECTION ---
        while node.children:
            action, node = _select_child(node, config)
            actions.append(action)
            search_path.append(node)

        # --- EXPANSION ---
        parent = search_path[-2]
        action = actions[-1] if actions else None
        
        if action is not None:
            # [CHANGE] 移除 game 参数，不再传入真实游戏环境
            value_leaf = _expand_node(network, parent, action, node)
        else:
            value_leaf = float(value.cpu().numpy()[0])

        # --- BACKPROPAGATION ---
        _backpropagate(search_path, value_leaf, config.discount)

    # 生成最终动作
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
    # Root 的孩子节点依然没有 latent (等待被 expand 时计算)，但我们可以初始化结构
    for move in legal_moves:
        # [CHANGE] 子节点不再持有 state
        root.children[move] = SearchNode(prior=float(priors[move]), state=None, latent=root.latent)

def _expand_node(
    # [CHANGE] 移除了 game: Connect4Game 参数
    network: MuZeroNetwork,
    parent: SearchNode,
    action: int,
    node: SearchNode,
) -> float:
    """
    MuZero 核心修改：完全在隐空间进行推演
    """
    # 1. 准备动作 Tensor
    action_tensor = network.action_to_tensor(action)
    
    # 2. [CHANGE] 调用 动力学网络 (Dynamics Function)
    # 输入: 父节点隐状态 + 动作
    # 输出: 下一个隐状态, 预测奖励, 策略Logits, 预测价值
    next_latent, pred_reward, policy_logits, pred_value = network.recurrent_inference(
        parent.latent, action_tensor
    )
    
    # 3. [CHANGE] 更新当前节点信息
    # 我们不再知道 next_state，也不再检查 terminal
    node.latent = next_latent
    
    # [CHANGE] 使用网络预测的 Reward，而不是环境给的 Reward
    node.reward = float(pred_reward.squeeze(0).item()) 

    # 4. 处理 Policy
    policy = torch.softmax(policy_logits, dim=-1).detach().cpu().numpy()[0]

    # [CHANGE] 关键点：在隐空间我们不知道 Legal Moves。
    # 标准 MuZero 做法：不 Mask (假设所有动作在隐空间都是合法的)，让网络自己学会在非法动作上输出低概率。
    # 或者：如果你所有的动作空间都是固定的（比如棋盘大小固定），则遍历所有动作。
    action_space_size = len(policy) 
    all_moves = list(range(action_space_size))

    # 实例化子节点 (此时子节点还没有 latent，等待下一次被访问时计算)
    # 注意：这里我们无法像 Root 那样过滤 illegal moves，这会导致树稍微变大，这是 MuZero 的代价
    for move in all_moves:
        node.children[move] = SearchNode(prior=float(policy[move]), state=None, latent=next_latent)

    # 5. [CHANGE] 返回网络预测的 Value
    return float(pred_value.squeeze(0).item())

def _select_child(node: SearchNode, config: MCTSConfig) -> Tuple[int, SearchNode]:
    best_score = -float("inf")
    best_action = 0
    best_child = None
    total_visits = max(1, node.visit_count)
    
    for action, child in node.children.items():
        # [CHANGE] 这里的逻辑不变，但在隐空间中 policy 可能会对非法动作给非零分
        # 网络训练好后，非法动作的 prior 会趋近于 0
        prior_score = config.c_puct * child.prior * np.sqrt(total_visits) / (1 + child.visit_count)
        
        # [NOTE] MuZero 中 value 可能没有归一化，通常需要 MinMaxNormalize，这里为了简化省略
        score = child.value + prior_score
        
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
