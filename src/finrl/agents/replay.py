"""Fixed-capacity uniform experience replay buffer with explicit RNG seeding."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class TransitionBatch:
    """Mini-batch of transitions sampled from replay memory."""

    obs: FloatArray
    actions: IntArray
    rewards: FloatArray
    next_obs: FloatArray
    terminated: FloatArray  # 1.0 ONLY for true terminal states; 0.0 for truncated or continuing


class ReplayBuffer:
    """Circular array-backed replay buffer storing `terminated` (never `truncated`)."""

    def __init__(self, capacity: int, obs_dim: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self.capacity = capacity
        self.obs_dim = obs_dim
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float64)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float64)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float64)
        self._terminated = np.zeros(capacity, dtype=np.float64)
        self._ptr = 0
        self._size = 0

    def push(
        self,
        obs: FloatArray,
        action: int,
        reward: float,
        next_obs: FloatArray,
        terminated: bool,
    ) -> None:
        self._obs[self._ptr] = obs
        self._actions[self._ptr] = action
        self._rewards[self._ptr] = reward
        self._next_obs[self._ptr] = next_obs
        self._terminated[self._ptr] = 1.0 if terminated else 0.0
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> TransitionBatch:
        if batch_size > self._size:
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from buffer with size={self._size}"
            )
        idx = rng.integers(0, self._size, size=batch_size)
        return TransitionBatch(
            obs=self._obs[idx].copy(),
            actions=self._actions[idx].copy(),
            rewards=self._rewards[idx].copy(),
            next_obs=self._next_obs[idx].copy(),
            terminated=self._terminated[idx].copy(),
        )

    def __len__(self) -> int:
        return self._size
