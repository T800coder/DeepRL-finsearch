"""Transaction cost and risk-free rate accounting helpers."""

from __future__ import annotations

import math

BASE_COST_BPS: float = 10.0
COST_GRID_BPS: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)
TRADING_DAYS_PER_YEAR: int = 252


def bps_to_rate(bps: float) -> float:
    """Convert basis points (e.g. 10.0) to decimal cost rate (0.0010)."""
    if bps < 0.0:
        raise ValueError(f"cost bps must be non-negative, got {bps}")
    return bps / 10_000.0


def annual_pct_to_daily_rf_log(
    annual_yield_pct: float,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Convert an annual percentage yield (e.g. 6.5) to daily log risk-free return."""
    if annual_yield_pct < -50.0:
        raise ValueError(f"implausible annual yield pct: {annual_yield_pct}")
    return math.log1p(annual_yield_pct / 100.0) / float(trading_days)


def step_log_return(
    target_position: float,
    prev_position: float,
    open_entry: float,
    open_exit: float,
    rf_daily_log: float,
    cost_rate: float,
) -> tuple[float, float, float, float]:
    """Compute single-step portfolio log return under next-open execution.

    Formula (DESIGN.md section 5):
        r_t = a_t * ln(O_{t+2} / O_{t+1}) + (1 - a_t) * r^f_t - c * |a_t - a_{t-1}|

    Returns:
        (net_log_ret, asset_log_ret, turnover, cost_paid)
    """
    if open_entry <= 0.0 or open_exit <= 0.0:
        raise ValueError(f"Open prices must be positive: entry={open_entry}, exit={open_exit}")
    if not 0.0 <= target_position <= 1.0:
        raise ValueError(f"target_position must be in [0, 1], got {target_position}")
    if not 0.0 <= prev_position <= 1.0:
        raise ValueError(f"prev_position must be in [0, 1], got {prev_position}")
    if cost_rate < 0.0:
        raise ValueError(f"cost_rate must be >= 0, got {cost_rate}")

    asset_log_ret = math.log(open_exit / open_entry)
    turnover = abs(target_position - prev_position)
    cost_paid = cost_rate * turnover
    net_log_ret = (
        target_position * asset_log_ret
        + (1.0 - target_position) * rf_daily_log
        - cost_paid
    )
    return net_log_ret, asset_log_ret, turnover, cost_paid
