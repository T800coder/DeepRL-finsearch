"""Exposure-matched constant-fraction benchmark (guards v1 defect 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from finrl.env.costs import BASE_COST_BPS
from finrl.env.trading_env import SimulationResult, simulate_positions

FloatArray = NDArray[np.float64]


def exposure_matched_simulation(
    df: pd.DataFrame,
    avg_exposure: float,
    cost_bps: float = BASE_COST_BPS,
) -> SimulationResult:
    """Simulate constant exposure `avg_exposure` in [0, 1] through the unified engine."""
    w = float(np.clip(avg_exposure, 0.0, 1.0))
    positions: FloatArray = np.full(len(df), w, dtype=np.float64)
    return simulate_positions(df, positions, cost_bps=cost_bps, initial_position=0.0)
