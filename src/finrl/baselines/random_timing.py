"""Random-timing null distribution matched to an agent's exposure and turnover."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from finrl.env.costs import BASE_COST_BPS, TRADING_DAYS_PER_YEAR, bps_to_rate

FloatArray = NDArray[np.float64]


def _calibrated_markov_probs(target_exposure: float, switch_rate: float) -> tuple[float, float]:
    """Calibrate 2-state Markov transition probs (p01, p10) for stationary mean p and switch q."""
    p = float(np.clip(target_exposure, 0.0, 1.0))
    if p <= 1e-6:
        return 0.0, 1.0
    if p >= 1.0 - 1e-6:
        return 1.0, 0.0
    max_q = 2.0 * min(p, 1.0 - p)
    q = float(np.clip(switch_rate, 0.0, max_q))
    p01 = min(1.0, q / (2.0 * (1.0 - p)))
    p10 = min(1.0, q / (2.0 * p))
    return p01, p10


def sample_random_timing_distribution(
    df: pd.DataFrame,
    target_exposure: float,
    target_n_trades: int,
    cost_bps: float = BASE_COST_BPS,
    n_paths: int = 1_000,
    seed: int = 12345,
) -> dict[str, Any]:
    """Simulate `n_paths` random binary paths matching target exposure and trade rate."""
    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 rows for random timing null distribution")

    rng = np.random.default_rng(seed)
    switch_rate = float(target_n_trades) / float(n)
    p01, p10 = _calibrated_markov_probs(target_exposure, switch_rate)

    # Generate (n_paths, n) binary position paths via calibrated Markov chain
    pos = np.zeros((n_paths, n), dtype=np.float64)
    u = rng.random(size=(n_paths, n))
    cur = (rng.random(size=n_paths) < target_exposure).astype(np.float64)
    for t in range(n):
        if t > 0:
            go_long = (cur == 0.0) & (u[:, t] < p01)
            go_flat = (cur == 1.0) & (u[:, t] < p10)
            cur = np.where(go_long, 1.0, np.where(go_flat, 0.0, cur))
        pos[:, t] = cur

    # Exact vectorized accounting identical to simulate_positions (starting flat prev=0)
    asset_rets = df["holding_log_ret"].to_numpy(dtype=np.float64)[None, :]
    rf_logs = df["rf_daily_log"].to_numpy(dtype=np.float64)[None, :]
    cost_rate = bps_to_rate(cost_bps)

    prev = np.zeros_like(pos)
    prev[:, 1:] = pos[:, :-1]
    turnovers = np.abs(pos - prev)
    step_rets = pos * asset_rets + (1.0 - pos) * rf_logs - cost_rate * turnovers

    total_logs = np.sum(step_rets, axis=1)
    ann_returns = np.expm1(total_logs * (TRADING_DAYS_PER_YEAR / float(n)))

    excess = step_rets - rf_logs
    ex_std = np.std(excess, axis=1, ddof=1)
    sharpes = np.where(
        ex_std > 1e-12,
        (np.mean(excess, axis=1) / np.where(ex_std > 1e-12, ex_std, 1.0))
        * math.sqrt(TRADING_DAYS_PER_YEAR),
        0.0,
    )

    return {
        "n_paths": n_paths,
        "target_exposure": float(target_exposure),
        "target_n_trades": int(target_n_trades),
        "achieved_mean_exposure": float(np.mean(pos)),
        "achieved_mean_trades": float(np.mean(np.sum(turnovers > 0.5, axis=1))),
        "ann_returns": ann_returns,
        "sharpes": sharpes,
        "summary": {
            "ann_return_mean": float(np.mean(ann_returns)),
            "ann_return_std": float(np.std(ann_returns, ddof=1)),
            "ann_return_p05": float(np.quantile(ann_returns, 0.05)),
            "ann_return_p50": float(np.quantile(ann_returns, 0.50)),
            "ann_return_p95": float(np.quantile(ann_returns, 0.95)),
            "sharpe_mean": float(np.mean(sharpes)),
            "sharpe_p50": float(np.quantile(sharpes, 0.50)),
        },
    }


def percentile_in_null(value: float, null_values: FloatArray) -> float:
    """Return percentile rank in [0, 100] of `value` within `null_values`."""
    return float(100.0 * np.mean(null_values <= value))
