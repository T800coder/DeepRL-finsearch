"""Return, risk, behaviour, and significance metrics (DESIGN.md section 6 & Principle 4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from finrl.env.costs import TRADING_DAYS_PER_YEAR
from finrl.env.trading_env import SimulationResult

FloatArray = NDArray[np.float64]


def max_drawdown(equity: FloatArray) -> float:
    """Maximum peak-to-trough drawdown as a negative fraction (e.g. -0.25)."""
    eq = np.asarray(equity, dtype=np.float64)
    running_max = np.maximum.accumulate(eq)
    dd = eq / running_max - 1.0
    return float(np.min(dd))


def annualized_return_from_log(step_log_returns: FloatArray) -> float:
    """Compound annualized return (CAGR) from daily log returns."""
    n = len(step_log_returns)
    if n == 0:
        return 0.0
    total_log = float(np.sum(step_log_returns))
    return float(math.expm1(total_log * (TRADING_DAYS_PER_YEAR / float(n))))


def stitch_simulations(sims: list[SimulationResult]) -> SimulationResult:
    """Join yearly out-of-sample SimulationResults into one continuous equity curve."""
    if not sims:
        raise ValueError("Cannot stitch empty list of SimulationResult")
    dates = np.concatenate([s.dates for s in sims])
    entry_dates = np.concatenate([s.entry_dates for s in sims])
    exit_dates = np.concatenate([s.exit_dates for s in sims])
    positions = np.concatenate([s.positions for s in sims])
    step_rets = np.concatenate([s.step_log_returns for s in sims])
    asset_rets = np.concatenate([s.asset_log_returns for s in sims])
    rf_logs = np.concatenate([s.rf_daily_logs for s in sims])
    turnovers = np.concatenate([s.turnovers for s in sims])
    costs = np.concatenate([s.costs_paid for s in sims])

    equity = np.empty(len(step_rets) + 1, dtype=np.float64)
    equity[0] = 1.0
    equity[1:] = np.exp(np.cumsum(step_rets))

    return SimulationResult(
        dates=dates,
        entry_dates=entry_dates,
        exit_dates=exit_dates,
        positions=positions,
        step_log_returns=step_rets,
        asset_log_returns=asset_rets,
        rf_daily_logs=rf_logs,
        turnovers=turnovers,
        costs_paid=costs,
        equity=equity,
        n_trades=sum(s.n_trades for s in sims),
        total_cost_paid=float(np.sum(costs)),
        avg_exposure=float(np.mean(positions)),
    )


def compute_strategy_metrics(
    sim: SimulationResult,
    buy_hold: SimulationResult | None = None,
    exposure_matched: SimulationResult | None = None,
    allow_annualize: bool = True,
) -> dict[str, Any]:
    """Compute full return/risk/behaviour metrics.

    Principle 4: windows under one trading year (< 200 days) or when `allow_annualize=False`
    NEVER report annualized return, volatility, or Sharpe — only plain period returns.
    """
    n_days = len(sim.step_log_returns)
    period_return = float(sim.equity[-1] / sim.equity[0] - 1.0)
    mdd = max_drawdown(sim.equity)
    can_ann = bool(allow_annualize and n_days >= 200)

    ann_return: float | None = None
    ann_vol: float | None = None
    sharpe: float | None = None
    excess_vs_bh: float | None = None
    excess_vs_em: float | None = None

    if can_ann:
        ann_return = annualized_return_from_log(sim.step_log_returns)
        ann_vol = float(np.std(sim.step_log_returns, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
        excess_daily = sim.step_log_returns - sim.rf_daily_logs
        ex_std = float(np.std(excess_daily, ddof=1))
        sharpe = (
            float((np.mean(excess_daily) / ex_std) * math.sqrt(TRADING_DAYS_PER_YEAR))
            if ex_std > 1e-12
            else 0.0
        )
        if buy_hold is not None:
            excess_vs_bh = ann_return - annualized_return_from_log(buy_hold.step_log_returns)
        if exposure_matched is not None:
            excess_vs_em = ann_return - annualized_return_from_log(
                exposure_matched.step_log_returns
            )
    else:
        if buy_hold is not None:
            bh_period = float(buy_hold.equity[-1] / buy_hold.equity[0] - 1.0)
            excess_vs_bh = period_return - bh_period
        if exposure_matched is not None:
            em_period = float(exposure_matched.equity[-1] / exposure_matched.equity[0] - 1.0)
            excess_vs_em = period_return - em_period

    ann_turnover = (
        float(np.sum(sim.turnovers) * (TRADING_DAYS_PER_YEAR / float(n_days)))
        if n_days > 0
        else 0.0
    )
    return {
        "n_days": n_days,
        "annualized": can_ann,
        "period_return": period_return,
        "ann_return": ann_return,
        "excess_vs_buy_hold": excess_vs_bh,
        "excess_vs_exposure_matched": excess_vs_em,
        "ann_vol": ann_vol,
        "sharpe_rf": sharpe,
        "max_drawdown": mdd,
        "avg_exposure": sim.avg_exposure,
        "ann_turnover": ann_turnover,
        "n_trades": sim.n_trades,
        "total_cost_paid": sim.total_cost_paid,
    }


def metrics_by_year(
    sims_by_year: dict[int, SimulationResult],
    bh_by_year: dict[int, SimulationResult],
) -> list[dict[str, Any]]:
    """Produce per-year breakdown rows alongside pooled metrics (guards regime masking)."""
    rows: list[dict[str, Any]] = []
    for yr in sorted(sims_by_year):
        m = compute_strategy_metrics(sims_by_year[yr], buy_hold=bh_by_year.get(yr))
        rows.append({"year": yr, **m})
    return rows


def fold_summary_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(records)
