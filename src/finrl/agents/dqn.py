"""From-scratch NumPy DQN and Double DQN agents."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from finrl.agents.replay import ReplayBuffer, TransitionBatch
from finrl.nn.adam import Adam
from finrl.nn.layers import (
    MLP,
    FloatArray,
    LossType,
    clip_grad_norm,
    huber_td_loss_and_grad,
    mse_td_loss_and_grad,
)

TargetUpdateMode = Literal["soft", "hard"]


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters controlling both vanilla DQN (v1 settings) and Double DQN."""

    obs_dim: int
    n_actions: int
    hidden_dim: int = 64
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 20_000
    min_buffer_size: int = 500
    double_dqn: bool = True
    loss_type: LossType = "huber"
    huber_delta: float = 1.0
    grad_clip_norm: float | None = 10.0
    target_update_mode: TargetUpdateMode = "soft"
    tau: float = 0.005
    target_update_every: int = 200
    train_freq: int = 1
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DQNAgent:
    """Pure-NumPy DQN / Double DQN with isolated RNG, manual backprop, and Adam."""

    def __init__(self, config: DQNConfig, seed: int) -> None:
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.q_net = MLP(config.obs_dim, config.hidden_dim, config.n_actions, self.rng)
        self.target_net = MLP(config.obs_dim, config.hidden_dim, config.n_actions, self.rng)
        self.target_net.copy_from(self.q_net)
        self.optimizer = Adam(self.q_net.named_parameters(), lr=config.lr)
        self.buffer = ReplayBuffer(config.buffer_capacity, config.obs_dim)
        self.global_step = 0
        self.update_count = 0

    def current_epsilon(self) -> float:
        c = self.config
        if c.eps_decay_steps <= 0:
            return c.eps_end
        frac = min(1.0, self.global_step / c.eps_decay_steps)
        return float(c.eps_start + frac * (c.eps_end - c.eps_start))

    def select_action(self, obs: NDArray[np.float64], epsilon: float = 0.0) -> int:
        if epsilon > 0.0 and float(self.rng.random()) < epsilon:
            return int(self.rng.integers(0, self.config.n_actions))
        q_vals, _ = self.q_net.forward(np.asarray(obs, dtype=np.float64))
        return int(np.argmax(q_vals[0]))

    def compute_td_targets(self, batch: TransitionBatch) -> FloatArray:
        """Compute DQN or Double DQN targets, bootstrapping on non-terminal/truncated steps."""
        if self.config.double_dqn:
            online_next_q, _ = self.q_net.forward(batch.next_obs)
            best_actions = np.argmax(online_next_q, axis=1)
            target_next_q, _ = self.target_net.forward(batch.next_obs)
            bootstrap_q = target_next_q[np.arange(len(best_actions)), best_actions]
        else:
            target_next_q, _ = self.target_net.forward(batch.next_obs)
            bootstrap_q = np.max(target_next_q, axis=1)
        targets: FloatArray = batch.rewards + self.config.gamma * bootstrap_q * (
            1.0 - batch.terminated
        )
        return targets

    def update_from_batch(self, batch: TransitionBatch) -> dict[str, float]:
        """Run one gradient step on a provided TransitionBatch."""
        targets = self.compute_td_targets(batch)
        q_pred, cache = self.q_net.forward(batch.obs)
        if self.config.loss_type == "mse":
            loss, dout = mse_td_loss_and_grad(q_pred, batch.actions, targets)
        else:
            loss, dout = huber_td_loss_and_grad(
                q_pred, batch.actions, targets, delta=self.config.huber_delta
            )

        grads = self.q_net.backward(cache, dout)
        if self.config.grad_clip_norm is not None:
            grads, grad_norm = clip_grad_norm(grads, self.config.grad_clip_norm)
        else:
            grad_norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads.values())))

        self.optimizer.step(self.q_net.named_parameters(), grads)
        self.update_count += 1

        if self.config.target_update_mode == "soft":
            self.target_net.polyak_update_from(self.q_net, self.config.tau)

        return {
            "loss": loss,
            "grad_norm": grad_norm,
            "q_mean": float(np.mean(q_pred)),
        }

    def observe_and_learn(
        self,
        obs: NDArray[np.float64],
        action: int,
        reward: float,
        next_obs: NDArray[np.float64],
        terminated: bool,
    ) -> dict[str, float] | None:
        """Store transition (with `terminated` flag only) and update when ready."""
        self.buffer.push(
            np.asarray(obs, dtype=np.float64),
            action,
            reward,
            np.asarray(next_obs, dtype=np.float64),
            terminated,
        )
        self.global_step += 1

        metrics: dict[str, float] | None = None
        if (
            len(self.buffer) >= max(self.config.batch_size, self.config.min_buffer_size)
            and self.global_step % self.config.train_freq == 0
        ):
            batch = self.buffer.sample(self.config.batch_size, self.rng)
            metrics = self.update_from_batch(batch)

        if (
            self.config.target_update_mode == "hard"
            and self.global_step % self.config.target_update_every == 0
        ):
            self.target_net.copy_from(self.q_net)

        return metrics

    def get_weights(self) -> dict[str, FloatArray]:
        return self.q_net.state_dict()

    def set_weights(self, weights: dict[str, FloatArray]) -> None:
        self.q_net.load_state_dict(weights)
