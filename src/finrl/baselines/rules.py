"""Deterministic rule-based trading baselines (Buy & Hold, Cash, 200d SMA, 12m Momentum)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def buy_and_hold_positions(df: pd.DataFrame) -> FloatArray:
    """Always long (position = 1.0)."""
    return np.ones(len(df), dtype=np.float64)


def cash_positions(df: pd.DataFrame) -> FloatArray:
    """Always flat in 91-day T-bills (position = 0.0)."""
    return np.zeros(len(df), dtype=np.float64)


def sma200_positions(df: pd.DataFrame) -> FloatArray:
    """Long when Close_t > SMA_200_t; flat otherwise (strictly causal at Close_t)."""
    close = df["Close"].to_numpy(dtype=np.float64)
    sma200 = df["sma_200"].to_numpy(dtype=np.float64)
    return np.where(np.isfinite(sma200) & (close > sma200), 1.0, 0.0).astype(np.float64)


def momentum_12m_positions(df: pd.DataFrame) -> FloatArray:
    """Long when trailing 252-day log return > 0; flat otherwise (strictly causal at Close_t)."""
    ret252 = df["ret_252d"].to_numpy(dtype=np.float64)
    return np.where(np.isfinite(ret252) & (ret252 > 0.0), 1.0, 0.0).astype(np.float64)
