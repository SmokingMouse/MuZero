from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from muzero.config import TrainingConfig
from muzero.network import MuZeroNetwork
from muzero.seed import set_seed
from muzero.storage.replay_buffer import ReplayBuffer
from muzero.storage.checkpoints import load_checkpoint, save_checkpoint
from muzero.storage.metrics import MetricEvent, MetricsLogger, TensorboardLogger


def train_steps(
    config: TrainingConfig,
    run_dir: str | Path,
    network: MuZeroNetwork,
    optimizer: torch.optim.Optimizer,
    decoder_optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    rng: np.random.Generator,
    metrics: MetricsLogger,
    tensorboard: TensorboardLogger,
    start_step: int,
    steps: int,
) -> Tuple[int, Dict[str, float], Optional[str]]:
    run_dir = Path(run_dir)
    progress_interval = max(1, config.checkpoint_interval // 2)
    totals = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "reward_loss": 0.0,
        "recon_loss": 0.0,
    }
    latest_checkpoint: Optional[str] = None

    for offset in range(steps):
        step = start_step + offset
        batch = buffer.sample_sequences(config.batch_size, config.unroll_steps+1, rng)
        optimizer.zero_grad()
        latent, policy_logits, values = network.initial_inference(batch.states)
        log_probs = torch.log_softmax(policy_logits, dim=-1)
        policy_loss = -(batch.policy_targets[:, 0] * log_probs).sum(dim=-1)
        value_loss = (values.squeeze(-1) - batch.value_targets[:, 0]) ** 2
        # reward_loss = torch.tensor(0.0, dtype=torch.float32)
        reward_loss = torch.zeros_like(value_loss)
        # recon_loss = torch.tensor(0.0, dtype=torch.float32)

        for unroll_idx in range(config.unroll_steps):
            current_mask = batch.masks[:, unroll_idx+1]

            latent, reward_pred, policy_logits, values = network.recurrent_inference(
                latent,
                batch.actions[:, unroll_idx, :],
            )
            # reward_loss = reward_loss + torch.mean(
                # (reward_pred.squeeze(-1) - batch.reward_targets[:, unroll_idx]) ** 2
            # )
            current_reward_loss = (reward_pred.squeeze(-1) - batch.reward_targets[:, unroll_idx]) ** 2
            reward_loss += current_reward_loss * current_mask


            log_probs = torch.log_softmax(policy_logits, dim=-1)
            # Policy
            curr_policy_loss = -(batch.policy_targets[:, unroll_idx + 1] * log_probs).sum(dim=-1)
            policy_loss += curr_policy_loss * current_mask
            
            # Value
            curr_value_loss = (values.squeeze(-1) - batch.value_targets[:, unroll_idx + 1]) ** 2
            value_loss += curr_value_loss * current_mask

        policy_loss = policy_loss.mean(-1) / config.unroll_steps
        value_loss = value_loss.mean(-1) / config.unroll_steps
        reward_loss = reward_loss.mean(-1) / config.unroll_steps
        # recon_loss = recon_loss / config.unroll_steps
        loss = policy_loss + value_loss + reward_loss
        loss.backward()

        total_norm = torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)

        optimizer.step()
        decoder_optimizer.zero_grad()
        # recon_loss.backward()
        decoder_optimizer.step()

        totals["loss"] += float(loss.item())
        totals["policy_loss"] += float(policy_loss.item())
        totals["value_loss"] += float(value_loss.item())
        totals["reward_loss"] += float(reward_loss.item())
        # totals["recon_loss"] += float(recon_loss.item())

        metrics.log_event(
            MetricEvent(
                step=step + 1,
                loss=float(loss.item()),
                policy_loss=float(policy_loss.item()),
                value_loss=float(value_loss.item()),
                reward_loss=float(reward_loss.item()),
                # recon_loss=float(recon_loss.item()),
            )
        )
        tensorboard.log_scalars(
            {
                "loss/total": float(loss.item()),
                "loss/policy": float(policy_loss.item()),
                "loss/value": float(value_loss.item()),
                "loss/reward": float(reward_loss.item()),
                "grad/total_norm": float(total_norm.item())
                # "loss/reconstruction": float(recon_loss.item()),
            },
            step=step + 1,
        )

        if (step + 1) % config.checkpoint_interval == 0:
            latest_checkpoint = _save_checkpoint(run_dir, network, optimizer, decoder_optimizer, step + 1)
        elif (step + 1) % progress_interval == 0:
            pass

    final_step = start_step + steps
    if final_step % config.checkpoint_interval != 0:
        latest_checkpoint = _save_checkpoint(run_dir, network, optimizer, decoder_optimizer, final_step)

    return final_step, totals, latest_checkpoint


def load_training_state(
    config: TrainingConfig,
    resume_checkpoint: Optional[str | Path] = None,
) -> Tuple[MuZeroNetwork, torch.optim.Optimizer, torch.optim.Optimizer, int]:
    set_seed(config.seed)
    network = MuZeroNetwork()
    decoder_params = list(network.decoder.parameters())
    main_params = [param for name, param in network.named_parameters() if not name.startswith("decoder.")]
    optimizer = torch.optim.Adam(main_params, lr=config.learning_rate)
    decoder_optimizer = torch.optim.Adam(decoder_params, lr=config.learning_rate)
    start_step = 0

    if resume_checkpoint:
        payload = load_checkpoint(resume_checkpoint)
        network.load_state_dict(payload["model_state"])
        optimizer.load_state_dict(payload["optimizer_state"])
        if "decoder_optimizer_state" in payload:
            decoder_optimizer.load_state_dict(payload["decoder_optimizer_state"])
        start_step = int(payload.get("step", 0))

    return network, optimizer, decoder_optimizer, start_step


def _save_checkpoint(
    run_dir: Path,
    network: MuZeroNetwork,
    optimizer: torch.optim.Optimizer,
    decoder_optimizer: torch.optim.Optimizer,
    step: int,
) -> str:
    checkpoints_dir = run_dir / "checkpoints"
    payload = {
        "step": step,
        "model_state": network.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "decoder_optimizer_state": decoder_optimizer.state_dict(),
    }
    step_path = checkpoints_dir / f"step_{step}.pt"
    save_checkpoint(step_path, payload)
    latest_path = checkpoints_dir / "latest.pt"
    save_checkpoint(latest_path, payload)
    return str(latest_path)
