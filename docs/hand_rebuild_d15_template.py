"""D15 closed-book hand-rebuild starter template.

Copy this file to `docs/hand_rebuild_d15_attempt.py`, fill in the three functions
from memory (30-45 min, closed-book), and run:
    .venv/bin/finrl check-d15 docs/hand_rebuild_d15_attempt.py
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def tanh_layer_forward(
    x: FloatArray,
    W: FloatArray,
    b: FloatArray,
) -> tuple[FloatArray, Any]:
    """Compute a = tanh(x @ W + b) and return (a, cache)."""
    raise NotImplementedError


def tanh_layer_backward(
    dout: FloatArray,
    cache: Any,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute (dx, dW, db) given upstream gradient dout = dL/da."""
    raise NotImplementedError


def dqn_batch_loss_and_grad(
    q_online: FloatArray,
    q_next_online: FloatArray,
    q_next_target: FloatArray,
    actions: IntArray,
    rewards: FloatArray,
    terminated: FloatArray,
    gamma: float,
    double_dqn: bool = True,
) -> tuple[float, FloatArray]:
    """Compute mini-batch TD loss and dL/d(q_online)."""
    raise NotImplementedError
