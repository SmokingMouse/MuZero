from __future__ import annotations

from dataclasses import dataclass
from typing import List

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
        max_start = len(episode.steps) - unroll_steps
        if max_start < 0:
            return []
        return list(range(max_start + 1))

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
            raise ValueError("Replay buffer has no sequences long enough for unroll_steps.")

        indices = rng.choice(len(eligible), size=batch_size, replace=len(eligible) < batch_size)
        batch_states = []
        batch_policies = []
        batch_values = []
        batch_rewards = []
        batch_actions = []
        batch_state_targets = []

        for idx in indices:
            ep_idx, start = eligible[idx]
            episode = self.episodes[ep_idx]
            window = episode.steps[start : start + unroll_steps]
            batch_states.append(window[0].state)
            batch_policies.append([step.policy_target for step in window])
            batch_values.append([step.value_target for step in window])
            batch_rewards.append([step.reward for step in window])
            batch_actions.append([step.action for step in window])
            batch_state_targets.append([step.state for step in window])

        states = torch.from_numpy(np.stack(batch_states)).float()
        policies = torch.from_numpy(np.array(batch_policies)).float()
        values = torch.from_numpy(np.array(batch_values)).float()
        rewards = torch.from_numpy(np.array(batch_rewards)).float()
        actions = torch.zeros(len(batch_actions), unroll_steps, self.action_size)
        for batch_idx, actions_for_seq in enumerate(batch_actions):
            for step_idx, action in enumerate(actions_for_seq):
                actions[batch_idx, step_idx, action] = 1.0
        state_targets = torch.from_numpy(np.array(batch_state_targets)).float()

        return Batch(
            states=states,
            actions=actions,
            policy_targets=policies,
            value_targets=values,
            reward_targets=rewards,
            state_targets=state_targets,
        )
