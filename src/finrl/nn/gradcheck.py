"""Numerical finite-difference gradient verification for from-scratch NumPy layers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from finrl.nn.layers import (
    MLP,
    FloatArray,
    IntArray,
    LossType,
    huber_td_loss_and_grad,
    mse_td_loss_and_grad,
)


def numerical_gradient(
    loss_fn: Callable[[], float],
    param: FloatArray,
    eps: float = 1e-5,
) -> FloatArray:
    """Compute central-difference numerical gradient d(loss_fn)/d(param)."""
    num_grad = np.zeros_like(param)
    for idx in np.ndindex(param.shape):
        orig = float(param[idx])
        param[idx] = orig + eps
        loss_plus = loss_fn()
        param[idx] = orig - eps
        loss_minus = loss_fn()
        param[idx] = orig
        num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
    return num_grad


def relative_error(analytic: NDArray[np.float64], numeric: NDArray[np.float64]) -> float:
    """Compute robust relative L2 error ||a - n|| / max(1e-8, ||a|| + ||n||)."""
    diff = float(np.linalg.norm(analytic - numeric))
    denom = max(1e-8, float(np.linalg.norm(analytic) + np.linalg.norm(numeric)))
    return diff / denom


def max_elementwise_relative_error(
    analytic: NDArray[np.float64],
    numeric: NDArray[np.float64],
) -> float:
    """Compute max elementwise relative error |a - n| / max(1e-6, |a| + |n|)."""
    denom = np.maximum(1e-6, np.abs(analytic) + np.abs(numeric))
    return float(np.max(np.abs(analytic - numeric) / denom))


def check_mlp_gradients(
    net: MLP,
    x: FloatArray,
    actions: IntArray,
    targets: FloatArray,
    loss_type: LossType = "huber",
    huber_delta: float = 1.0,
    eps: float = 1e-5,
) -> dict[str, dict[str, float]]:
    """Verify analytic vs numerical gradients for every parameter tensor of `net`."""

    def forward_loss() -> float:
        q_pred, _ = net.forward(x)
        if loss_type == "mse":
            loss, _ = mse_td_loss_and_grad(q_pred, actions, targets)
        else:
            loss, _ = huber_td_loss_and_grad(q_pred, actions, targets, delta=huber_delta)
        return loss

    q_pred, cache = net.forward(x)
    if loss_type == "mse":
        _, dout = mse_td_loss_and_grad(q_pred, actions, targets)
    else:
        _, dout = huber_td_loss_and_grad(q_pred, actions, targets, delta=huber_delta)
    analytic_grads = net.backward(cache, dout)

    errors: dict[str, dict[str, float]] = {}
    for name, param in net.named_parameters().items():
        num_g = numerical_gradient(forward_loss, param, eps=eps)
        ana_g = analytic_grads[name]
        errors[name] = {
            "rel_l2_error": relative_error(ana_g, num_g),
            "max_elem_rel_error": max_elementwise_relative_error(ana_g, num_g),
        }
    return errors
