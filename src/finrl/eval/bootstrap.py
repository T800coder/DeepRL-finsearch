"""Circular 20-day moving-block bootstrap for out-of-sample return intervals.

Spec section 'Evaluation protocol':
  - Block bootstrap over days (20-day blocks) for return metrics.
  - Cross-seed spread is reported separately and NEVER mixed with bootstrap day uncertainty.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from finrl.eval.metrics import annualized_return_from_log

FloatArray = NDArray[np.float64]


def _sample_block_indices(
    n: int,
    block_size: int,
    n_boot: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Generate `(n_boot, n)` circular block-bootstrap index matrix."""
    n_blocks = (n + block_size - 1) // block_size
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block_size, dtype=np.int64)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def block_bootstrap_return_ci(
    step_log_returns: FloatArray,
    benchmark_log_returns: FloatArray | None = None,
    block_size: int = 20,
    n_boot: int = 2_000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute 20-day block bootstrap 95% CI for annualized return and paired excess return."""
    r = np.asarray(step_log_returns, dtype=np.float64)
    n = len(r)
    if n < block_size:
        raise ValueError(f"Need at least block_size={block_size} days, got {n}")

    rng = np.random.default_rng(seed)
    idx = _sample_block_indices(n, block_size, n_boot, rng)
    r_boot = r[idx]
    ann_boot = np.expm1(np.mean(r_boot, axis=1) * 252.0)

    point = annualized_return_from_log(r)
    lo, hi = np.quantile(ann_boot, [alpha / 2.0, 1.0 - alpha / 2.0])
    out: dict[str, Any] = {
        "block_size": block_size,
        "n_boot": n_boot,
        "alpha": alpha,
        "ann_return": {
            "point": float(point),
            "ci_low": float(lo),
            "ci_high": float(hi),
        },
    }

    if benchmark_log_returns is not None:
        b = np.asarray(benchmark_log_returns, dtype=np.float64)
        if b.shape != r.shape:
            raise ValueError(f"Benchmark shape {b.shape} != strategy shape {r.shape}")
        b_boot = b[idx]
        b_ann_boot = np.expm1(np.mean(b_boot, axis=1) * 252.0)
        excess_boot = ann_boot - b_ann_boot
        ex_point = point - annualized_return_from_log(b)
        ex_lo, ex_hi = np.quantile(excess_boot, [alpha / 2.0, 1.0 - alpha / 2.0])
        out["excess_ann_return"] = {
            "point": float(ex_point),
            "ci_low": float(ex_lo),
            "ci_high": float(ex_hi),
            "excludes_zero": bool(ex_lo > 0.0 or ex_hi < 0.0),
        }

    return out
