from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple  # 补充 Tuple

import numpy as np
import torch

from muzero.self_play import Episode, StepSample


@dataclass
class Batch:
    states: torch.Tensor
    actions: torch.Tensor
    policy_targets: torch.Tensor
    value_targets: torch.Tensor
    reward_targets: torch.Tensor
    state_targets: torch.Tensor
    masks: torch.Tensor  # [修复] 必须在这里声明 masks 字段


class ReplayBuffer:
    def __init__(self, capacity: int, action_size: int) -> None:
        self.capacity = capacity
        self.action_size = action_size
        self.episodes: List[Episode] = []
        self.total_steps = 0

    def add_episodes(self, episodes: List[Episode]) -> None:
        for episode in episodes:
            self.episodes.append(episode)
            self.total_steps += len(episode.steps)
        while self.total_steps > self.capacity and self.episodes:
            dropped = self.episodes.pop(0)
            self.total_steps -= len(dropped.steps)

    def _eligible_start_indices(self, episode: Episode, unroll_steps: int) -> List[int]:
        # [修复] 直接返回全量索引，删除了后面的死代码
        return list(range(len(episode.steps)))

    def sample_sequences(
        self,
        batch_size: int,
        unroll_steps: int,
        rng: np.random.Generator,
    ) -> Batch:
        eligible: List[Tuple[int, int]] = []
        for ep_idx, episode in enumerate(self.episodes):
            for start in self._eligible_start_indices(episode, unroll_steps):
                eligible.append((ep_idx, start))

        if not eligible:
            raise ValueError("Replay buffer is empty.")

        indices = rng.choice(len(eligible), size=batch_size, replace=len(eligible) < batch_size)
        
        # 初始化容器
        batch_states = []
        batch_policies = []
        batch_values = []
        batch_rewards = []
        batch_actions = []
        batch_state_targets = []
        batch_masks = [] 

        for idx in indices:
            ep_idx, start = eligible[idx]
            episode = self.episodes[ep_idx]

            # 初始状态 (Root State)
            batch_states.append(episode.steps[start].state)
            
            # 单条轨迹的容器
            traj_policies = []
            traj_values = []
            traj_rewards = []
            traj_actions = []
            traj_state_targets = []
            traj_masks = []

            # Unroll 循环
            for k in range(unroll_steps):
                curr_idx = start + k
                
                # --- 真实数据 ---
                if curr_idx < len(episode.steps):
                    step = episode.steps[curr_idx]
                    
                    traj_policies.append(step.policy_target)
                    traj_values.append(step.value_target)
                    traj_rewards.append(step.reward)
                    traj_actions.append(step.action)
                    traj_state_targets.append(step.state)
                    
                    traj_masks.append(1.0) # Mask = 1
                
                # --- 填充数据 (Padding) ---
                else:
                    # 使用第一步的 shape 生成全0数据，保证 tensor 堆叠时不报错
                    traj_policies.append(np.zeros_like(episode.steps[0].policy_target))
                    traj_values.append(0.0)
                    traj_rewards.append(0.0)
                    traj_actions.append(0) 
                    traj_state_targets.append(np.zeros_like(episode.steps[0].state))
                    
                    traj_masks.append(0.0) # Mask = 0 (关键)

            # [修复] 缩进必须在这里！等待 traj 列表收集满 unroll_steps 个数据后，再加入 batch
            batch_policies.append(traj_policies)
            batch_values.append(traj_values)
            batch_rewards.append(traj_rewards)
            batch_actions.append(traj_actions)
            batch_state_targets.append(traj_state_targets)
            batch_masks.append(traj_masks)

        # 转换为 Tensor
        states = torch.from_numpy(np.stack(batch_states)).float()
        policies = torch.from_numpy(np.array(batch_policies)).float()
        values = torch.from_numpy(np.array(batch_values)).float()
        rewards = torch.from_numpy(np.array(batch_rewards)).float()
        state_targets = torch.from_numpy(np.array(batch_state_targets)).float()
        masks = torch.from_numpy(np.array(batch_masks)).float()

        # 处理 Action One-Hot
        # 注意：这里对于 Padding 的部分，action index 是 0，
        # 会导致 actions tensor 在 index 0 处为 1.0。
        # 但因为 Mask 对应位置是 0，Loss 乘以后会抵消，所以是安全的。
        actions = torch.zeros(len(batch_actions), unroll_steps, self.action_size)
        for batch_idx, actions_for_seq in enumerate(batch_actions):
            for step_idx, action in enumerate(actions_for_seq):
                actions[batch_idx, step_idx, action] = 1.0

        return Batch(
            states=states,
            actions=actions,
            policy_targets=policies,
            value_targets=values,
            reward_targets=rewards,
            state_targets=state_targets,
            masks=masks, # 对应 dataclass 新增字段
        )