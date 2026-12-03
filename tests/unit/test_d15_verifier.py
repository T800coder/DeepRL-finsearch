"""Unit tests for the D15 hand-rebuild verifier."""

from __future__ import annotations

from pathlib import Path

from finrl.nn.d15_verifier import verify_d15_file


def test_d15_verifier_accepts_correct_implementation_and_rejects_buggy(tmp_path: Path) -> None:
    good = tmp_path / "good_d15.py"
    good.write_text(
        """
import numpy as np

def tanh_layer_forward(x, W, b):
    z = x @ W + b
    a = np.tanh(z)
    return a, (x, W, a)

def tanh_layer_backward(dout, cache):
    x, W, a = cache
    dz = dout * (1.0 - a * a)
    dx = dz @ W.T
    dW = x.T @ dz
    db = dz.sum(axis=0)
    return dx, dW, db

def dqn_batch_loss_and_grad(
    q_online, q_next_online, q_next_target, actions, rewards, terminated, gamma, double_dqn=True
):
    batch = q_online.shape[0]
    rows = np.arange(batch)
    if double_dqn:
        best_a = np.argmax(q_next_online, axis=1)
        next_q = q_next_target[rows, best_a]
    else:
        next_q = np.max(q_next_target, axis=1)
    y = rewards + gamma * next_q * (1.0 - terminated)
    err = q_online[rows, actions] - y
    loss = float(np.mean(err * err))
    dQ = np.zeros_like(q_online)
    dQ[rows, actions] = (2.0 / batch) * err
    return loss, dQ
""",
        encoding="utf-8",
    )
    res_good = verify_d15_file(good)
    assert res_good["passed"] is True

    # Buggy submission: drops (1 - a^2) in tanh backward
    bad = tmp_path / "bad_d15.py"
    bad.write_text(
        good.read_text(encoding="utf-8").replace("dout * (1.0 - a * a)", "dout"),
        encoding="utf-8",
    )
    res_bad = verify_d15_file(bad)
    assert res_bad["passed"] is False
