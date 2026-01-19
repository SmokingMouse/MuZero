from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import nn


class MuZeroNetwork(nn.Module):
    def __init__(self, board_rows: int = 7, board_cols: int = 7, latent_dim: int = 128) -> None:
        super().__init__()
        self.board_rows = board_rows
        self.board_cols = board_cols
        self.latent_dim = latent_dim
        self.representation = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * board_rows * board_cols, latent_dim),
            nn.ReLU(),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + board_cols, latent_dim),
            nn.ReLU(),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, board_cols),
        )
        self.value_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, board_rows * board_cols * 2),
        )

    def initial_inference(self, observation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.representation(observation)
        policy_logits = self.policy_head(latent)
        value = self.value_head(latent)
        return latent, policy_logits, value

    def recurrent_inference(
        self, latent: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        concat = torch.cat([latent, action], dim=-1)
        next_latent = self.dynamics(concat)
        reward = self.reward_head(next_latent)
        policy_logits = self.policy_head(next_latent)
        value = self.value_head(next_latent)
        return next_latent, reward, policy_logits, value

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        logits = self.decoder(latent)
        return logits.view(-1, 2, self.board_rows, self.board_cols)

    def predict_policy_value(self, encoded_state: np.ndarray) -> Tuple[np.ndarray, float]:
        self.eval()
        with torch.no_grad():
            obs = torch.from_numpy(encoded_state).unsqueeze(0).float()
            _latent, policy_logits, value = self.initial_inference(obs)
            policy = torch.softmax(policy_logits, dim=-1).cpu().numpy()[0]
            return policy, float(value.cpu().numpy()[0])

    def action_to_tensor(self, action: int) -> torch.Tensor:
        one_hot = torch.zeros(self.board_cols, dtype=torch.float32)
        one_hot[action] = 1.0
        return one_hot.unsqueeze(0)
