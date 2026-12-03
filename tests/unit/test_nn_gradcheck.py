"""Numerical gradient checks for every layer of the from-scratch NumPy MLP (guards v1 defect 8)."""

from __future__ import annotations

import numpy as np
import pytest

from finrl.nn.adam import Adam
from finrl.nn.gradcheck import check_mlp_gradients
from finrl.nn.layers import MLP, clip_grad_norm


@pytest.mark.parametrize("loss_type", ["mse", "huber"])
def test_mlp_gradients_match_numerical_under_1e_5(loss_type: str) -> None:
    rng = np.random.default_rng(7)
    net = MLP(in_dim=5, hidden_dim=12, out_dim=3, rng=rng)
    x = rng.normal(size=(8, 5))
    actions = rng.integers(0, 3, size=8).astype(np.int64)
    # Include both small (quadratic) and large (linear) residuals for Huber
    targets = np.array([-3.5, 0.2, 4.1, -0.1, 2.7, -2.9, 0.05, 1.8], dtype=np.float64)

    errors = check_mlp_gradients(
        net,
        x,
        actions,
        targets,
        loss_type=loss_type,  # type: ignore[arg-type]
        huber_delta=1.0,
        eps=1e-5,
    )
    for name, metrics in errors.items():
        assert metrics["rel_l2_error"] < 1e-5, f"{loss_type} {name} rel_l2={metrics}"
        assert metrics["max_elem_rel_error"] < 1e-5, f"{loss_type} {name} max_elem={metrics}"


def test_mlp_64x64_matches_pytorch_autograd_exact() -> None:
    """Cross-check full 10->64->64->2 network gradients against PyTorch autograd."""
    import torch

    rng = np.random.default_rng(123)
    net = MLP(in_dim=10, hidden_dim=64, out_dim=2, rng=rng)
    x_np = rng.normal(size=(16, 10))
    actions_np = rng.integers(0, 2, size=16).astype(np.int64)
    targets_np = rng.normal(size=16)

    from finrl.nn.layers import huber_td_loss_and_grad

    q_np, cache = net.forward(x_np)
    loss_np, dout = huber_td_loss_and_grad(q_np, actions_np, targets_np, delta=1.0)
    grads_np = net.backward(cache, dout)

    # Mirror in PyTorch
    t_params = {
        k: torch.tensor(v.copy(), dtype=torch.float64, requires_grad=True)
        for k, v in net.named_parameters().items()
    }
    x_t = torch.tensor(x_np, dtype=torch.float64)
    a1 = torch.tanh(x_t @ t_params["W1"] + t_params["b1"])
    a2 = torch.tanh(a1 @ t_params["W2"] + t_params["b2"])
    q_t = a2 @ t_params["W3"] + t_params["b3"]
    q_taken = q_t[torch.arange(16), torch.tensor(actions_np)]
    loss_t = torch.nn.functional.huber_loss(
        q_taken, torch.tensor(targets_np, dtype=torch.float64), delta=1.0, reduction="mean"
    )
    loss_t.backward()  # type: ignore[no-untyped-call]

    assert np.isclose(loss_np, float(loss_t.item()), rtol=1e-10, atol=1e-12)
    for k, g_np in grads_np.items():
        g_t = t_params[k].grad.detach().numpy()  # type: ignore[union-attr]
        assert np.allclose(g_np, g_t, rtol=1e-10, atol=1e-12), f"mismatch on {k}"


def test_adam_step_matches_pytorch_and_clip_bounds_norm() -> None:
    import torch

    w_init = np.array([3.0, -4.0], dtype=np.float64)
    params = {"w": w_init.copy()}
    opt = Adam(params, lr=0.1)

    w_t = torch.tensor(w_init.copy(), dtype=torch.float64, requires_grad=True)
    t_opt = torch.optim.Adam([w_t], lr=0.1)

    for _ in range(120):
        grads = {"w": 2.0 * params["w"]}
        clipped, raw_norm = clip_grad_norm(grads, max_norm=2.0)
        if raw_norm > 2.0:
            assert np.isclose(np.linalg.norm(clipped["w"]), 2.0, atol=1e-6)
        opt.step(params, clipped)

        t_opt.zero_grad()
        loss_t = (w_t * w_t).sum()
        loss_t.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_([w_t], max_norm=2.0)
        t_opt.step()

    assert np.allclose(params["w"], w_t.detach().numpy(), rtol=1e-5, atol=1e-6)
    assert np.linalg.norm(params["w"]) < 0.05
