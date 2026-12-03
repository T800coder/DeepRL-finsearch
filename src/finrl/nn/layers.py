"""From-scratch NumPy neural network layers, losses, and gradient utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
LossType = Literal["mse", "huber"]


class Linear:
    """Affine layer y = x @ W + b with Glorot uniform initialization."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rng: np.random.Generator,
    ) -> None:
        limit = float(np.sqrt(6.0 / (in_dim + out_dim)))
        self.W: FloatArray = rng.uniform(-limit, limit, size=(in_dim, out_dim)).astype(np.float64)
        self.b: FloatArray = np.zeros(out_dim, dtype=np.float64)

    def forward(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        out: FloatArray = x @ self.W + self.b
        return out, x

    def backward(
        self, x: FloatArray, dout: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        dW: FloatArray = x.T @ dout
        db: FloatArray = dout.sum(axis=0)
        dx: FloatArray = dout @ self.W.T
        return dx, dW, db


class Tanh:
    """Elementwise hyperbolic tangent activation."""

    @staticmethod
    def forward(z: FloatArray) -> tuple[FloatArray, FloatArray]:
        a: FloatArray = np.tanh(z)
        return a, a

    @staticmethod
    def backward(a: FloatArray, da: FloatArray) -> FloatArray:
        dz: FloatArray = da * (1.0 - a * a)
        return dz


@dataclass(frozen=True)
class MLPCache:
    """Activations cached during MLP forward pass for exact backpropagation."""

    x: FloatArray
    a1: FloatArray
    a2: FloatArray


class MLP:
    """Two-hidden-layer tanh MLP with linear output head (in_dim -> H -> H -> out_dim)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        rng: np.random.Generator,
    ) -> None:
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.l1 = Linear(in_dim, hidden_dim, rng)
        self.l2 = Linear(hidden_dim, hidden_dim, rng)
        self.l3 = Linear(hidden_dim, out_dim, rng)

    def named_parameters(self) -> dict[str, FloatArray]:
        return {
            "W1": self.l1.W,
            "b1": self.l1.b,
            "W2": self.l2.W,
            "b2": self.l2.b,
            "W3": self.l3.W,
            "b3": self.l3.b,
        }

    def forward(self, x: FloatArray) -> tuple[FloatArray, MLPCache]:
        x2d = np.asarray(x, dtype=np.float64)
        if x2d.ndim == 1:
            x2d = x2d[None, :]
        z1, x_cache = self.l1.forward(x2d)
        a1, _ = Tanh.forward(z1)
        z2, _ = self.l2.forward(a1)
        a2, _ = Tanh.forward(z2)
        q_vals, _ = self.l3.forward(a2)
        return q_vals, MLPCache(x=x_cache, a1=a1, a2=a2)

    def backward(self, cache: MLPCache, dout: FloatArray) -> dict[str, FloatArray]:
        da2, dW3, db3 = self.l3.backward(cache.a2, dout)
        dz2 = Tanh.backward(cache.a2, da2)
        da1, dW2, db2 = self.l2.backward(cache.a1, dz2)
        dz1 = Tanh.backward(cache.a1, da1)
        _, dW1, db1 = self.l1.backward(cache.x, dz1)
        return {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
        }

    def copy_from(self, other: MLP) -> None:
        for name, param in self.named_parameters().items():
            np.copyto(param, other.named_parameters()[name])

    def polyak_update_from(self, other: MLP, tau: float) -> None:
        if not 0.0 < tau <= 1.0:
            raise ValueError(f"tau must be in (0, 1], got {tau}")
        other_params = other.named_parameters()
        for name, param in self.named_parameters().items():
            param *= 1.0 - tau
            param += tau * other_params[name]

    def state_dict(self) -> dict[str, FloatArray]:
        return {k: v.copy() for k, v in self.named_parameters().items()}

    def load_state_dict(self, state: dict[str, FloatArray]) -> None:
        for name, param in self.named_parameters().items():
            np.copyto(param, state[name])


def mse_td_loss_and_grad(
    q_pred: FloatArray,
    actions: IntArray,
    targets: FloatArray,
) -> tuple[float, FloatArray]:
    """Mean squared TD error L = mean((Q(s, a) - y)^2) and exact dL/dQ."""
    batch = q_pred.shape[0]
    row_idx = np.arange(batch)
    td_error = q_pred[row_idx, actions] - targets
    loss = float(np.mean(td_error * td_error))
    dout = np.zeros_like(q_pred)
    dout[row_idx, actions] = (2.0 / batch) * td_error
    return loss, dout


def huber_td_loss_and_grad(
    q_pred: FloatArray,
    actions: IntArray,
    targets: FloatArray,
    delta: float = 1.0,
) -> tuple[float, FloatArray]:
    """Huber (Smooth L1) TD loss and exact dL/dQ.

    For residual e = Q(s, a) - y:
      L_i = 0.5 * e^2                     if |e| <= delta
            delta * (|e| - 0.5 * delta)   if |e| > delta
      dL/de_i = clip(e, -delta, delta) / batch
    """
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0, got {delta}")
    batch = q_pred.shape[0]
    row_idx = np.arange(batch)
    td_error = q_pred[row_idx, actions] - targets
    abs_err = np.abs(td_error)
    quadratic = np.minimum(abs_err, delta)
    linear = abs_err - quadratic
    loss = float(np.mean(0.5 * quadratic * quadratic + delta * linear))
    dout = np.zeros_like(q_pred)
    dout[row_idx, actions] = np.clip(td_error, -delta, delta) / batch
    return loss, dout


def clip_grad_norm(
    grads: dict[str, FloatArray],
    max_norm: float,
) -> tuple[dict[str, FloatArray], float]:
    """Clip global L2 gradient norm in-place-safe manner; returns (clipped_grads, raw_norm)."""
    if max_norm <= 0.0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")
    total_sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = float(np.sqrt(total_sq))
    if norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        return {k: g * scale for k, g in grads.items()}, norm
    return grads, norm
