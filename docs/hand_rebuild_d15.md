# D15 Closed-Book Hand-Rebuild Exercise (Phase 1 Defensibility Gate)

**Format:** Typed Python file (copy `docs/hand_rebuild_d15_template.py` to `docs/hand_rebuild_d15_attempt.py`).  
**Suggested time limit:** 30–45 minutes, closed-book (no peeking at `src/finrl/nn/` or `src/finrl/agents/`).

## Task

Write three pure-NumPy functions from memory:

1. `tanh_layer_forward(x, W, b) -> (a, cache)`
   - Affine transform `z = x @ W + b`, followed by `a = tanh(z)`.
   - Return `(a, cache)` where `cache` stores whatever you need for the backward pass.

2. `tanh_layer_backward(dout, cache) -> (dx, dW, db)`
   - Given upstream gradient `dout = dL / da` of shape `(B, out_dim)`, compute exact gradients:
     - `dx = dL / dx` of shape `(B, in_dim)`
     - `dW = dL / dW` of shape `(in_dim, out_dim)`
     - `db = dL / db` of shape `(out_dim,)`

3. `dqn_batch_loss_and_grad(q_online, q_next_online, q_next_target, actions, rewards, terminated, gamma, double_dqn=True) -> (loss, dQ)`
   - Compute the mini-batch TD target `y_i` (using online network for `argmax` and target network for evaluation when `double_dqn=True`, bootstrapping whenever `terminated[i] == 0.0`).
   - Compute squared TD loss (either `mean((Q(s, a) - y)^2)` or `0.5 * mean((Q(s, a) - y)^2)`).
   - Return `(loss, dQ)` where `dQ` has the same shape as `q_online` and is zero for untaken actions.

## Verification

Run the automated gradient-check and Double-DQN target verifier:

```bash
.venv/bin/finrl check-d15 docs/hand_rebuild_d15_attempt.py
```

Pass criteria: forward error `< 1e-10`, all backward gradients (`dx, dW, db, dQ`) match central finite differences to `< 1e-5` relative error, and TD targets correctly decouple selection/evaluation and zero bootstrap only on `terminated == 1`.
