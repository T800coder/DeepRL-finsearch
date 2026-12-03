"""Automated verifier for the D15 closed-book hand-rebuild exercise.

Checks a candidate Python module implementing:
  1. `tanh_layer_forward(x, W, b) -> (a, cache)`
  2. `tanh_layer_backward(dout, cache) -> (dx, dW, db)`
  3. `dqn_batch_loss_and_grad(q_online, q_next_online, q_next_target, actions,
     rewards, terminated, gamma, double_dqn=True) -> (loss, dQ)`

Runs exact formula comparison AND numerical finite-difference gradient checks (< 1e-5).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np

from finrl.nn.gradcheck import numerical_gradient, relative_error


def verify_d15_file(path: Path) -> dict[str, Any]:
    """Load `path` and verify D15 implementations against analytic & numerical checks."""
    spec = importlib.util.spec_from_file_location("d15_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(2026)
    x = rng.normal(size=(6, 4))
    W = rng.normal(scale=0.5, size=(4, 5))
    b = rng.normal(scale=0.2, size=(5,))
    dout = rng.normal(size=(6, 5))

    # 1. Tanh layer forward check
    a, cache = mod.tanh_layer_forward(x, W, b)
    a_ref = np.tanh(x @ W + b)
    fwd_err = float(np.max(np.abs(a - a_ref)))

    # 2. Tanh layer backward check (vs reference AND numerical finite diff)
    dx, dW, db = mod.tanh_layer_backward(dout, cache)

    def scalar_loss() -> float:
        out, _ = mod.tanh_layer_forward(x, W, b)
        return float(np.sum(out * dout))

    num_dx = numerical_gradient(scalar_loss, x, eps=1e-5)
    num_dW = numerical_gradient(scalar_loss, W, eps=1e-5)
    num_db = numerical_gradient(scalar_loss, b, eps=1e-5)

    dx_err = relative_error(dx, num_dx)
    dW_err = relative_error(dW, num_dW)
    db_err = relative_error(db, num_db)

    # 3. DQN / Double DQN single-batch TD loss & dQ check
    q_online = rng.normal(size=(8, 2))
    q_next_online = rng.normal(size=(8, 2))
    q_next_target = rng.normal(size=(8, 2))
    actions = rng.integers(0, 2, size=8).astype(np.int64)
    rewards = rng.normal(size=8)
    terminated = np.array([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    gamma = 0.99

    loss_val, dQ = mod.dqn_batch_loss_and_grad(
        q_online, q_next_online, q_next_target, actions, rewards, terminated, gamma, double_dqn=True
    )

    best_next = np.argmax(q_next_online, axis=1)
    y_ref = rewards + gamma * q_next_target[np.arange(8), best_next] * (1.0 - terminated)
    q_taken = q_online[np.arange(8), actions]
    # Accept either mean((q - y)^2) or 0.5*mean((q - y)^2) as long as dQ matches numerical grad!
    def q_loss_fn() -> float:
        lv, _ = mod.dqn_batch_loss_and_grad(
            q_online,
            q_next_online,
            q_next_target,
            actions,
            rewards,
            terminated,
            gamma,
            double_dqn=True,
        )
        return float(lv)

    num_dQ = numerical_gradient(q_loss_fn, q_online, eps=1e-5)
    dQ_err = relative_error(dQ, num_dQ)

    # Verify terminated=1 zeroes bootstrap while terminated=0 keeps bootstrap
    mse_full = float(np.mean((q_taken - y_ref) ** 2))
    mse_half = 0.5 * mse_full
    loss_matches_ddqn_target = bool(
        np.isclose(loss_val, mse_full, rtol=1e-6) or np.isclose(loss_val, mse_half, rtol=1e-6)
    )

    passed = bool(
        fwd_err < 1e-10
        and dx_err < 1e-5
        and dW_err < 1e-5
        and db_err < 1e-5
        and dQ_err < 1e-5
        and loss_matches_ddqn_target
    )
    return {
        "passed": passed,
        "forward_max_abs_err": fwd_err,
        "dx_rel_err": dx_err,
        "dW_rel_err": dW_err,
        "db_rel_err": db_err,
        "dQ_rel_err": dQ_err,
        "loss_matches_ddqn_target": loss_matches_ddqn_target,
    }
