"""From-scratch NumPy Adam optimizer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class Adam:
    """Standard Adam optimizer updating parameter arrays in place."""

    def __init__(
        self,
        params: dict[str, FloatArray],
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: dict[str, FloatArray] = {k: np.zeros_like(v) for k, v in params.items()}
        self.v: dict[str, FloatArray] = {k: np.zeros_like(v) for k, v in params.items()}

    def step(
        self,
        params: dict[str, FloatArray],
        grads: dict[str, FloatArray],
    ) -> None:
        self.t += 1
        bias_corr1 = 1.0 - self.beta1**self.t
        bias_corr2 = 1.0 - self.beta2**self.t
        for name, param in params.items():
            g = grads[name]
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * g
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[name] / bias_corr1
            v_hat = self.v[name] / bias_corr2
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
