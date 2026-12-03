"""Tests for simulator accounting, signal timing, baseline sanity, and truncation.

Guards v1 defects 1, 5, 6, 7, 10, 13.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.data.features import build_trading_dataset
from finrl.env.costs import annual_pct_to_daily_rf_log, bps_to_rate
from finrl.env.trading_env import TradingEnv, evaluate_policy_on_env, simulate_positions


def _synthetic_ohlcv(n: int = 120, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(0.0005, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=n)))
    vol = rng.integers(10_000, 50_000, size=n)
    df = pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )
    rf = pd.Series(annual_pct_to_daily_rf_log(6.0), index=dates)
    return df, rf


def test_accounting_invariants_buy_and_hold_cash_and_exposure_matched() -> None:
    ohlcv, rf = _synthetic_ohlcv(n=120, seed=11)
    ds = build_trading_dataset(ohlcv, rf)
    n = len(ds)
    cost_bps = 10.0
    c = bps_to_rate(cost_bps)

    # Buy and hold (starting flat -> 1 entry trade of cost c)
    bh = simulate_positions(ds, np.ones(n, dtype=np.float64), cost_bps=cost_bps)
    assert np.isclose(bh.equity[-1], float(np.prod(np.exp(bh.step_log_returns))), rtol=1e-12)
    expected_bh = float(ds["open_exit"].iloc[-1] / ds["open_entry"].iloc[0]) * float(np.exp(-c))
    assert np.isclose(bh.equity[-1], expected_bh, rtol=1e-10)
    assert bh.n_trades == 1
    assert np.isclose(bh.total_cost_paid, c, rtol=1e-12)

    # Cash (always flat -> earns exact T-bill rate, 0 trades, 0 cost)
    cash = simulate_positions(ds, np.zeros(n, dtype=np.float64), cost_bps=cost_bps)
    expected_cash = float(np.exp(np.sum(ds["rf_daily_log"].to_numpy())))
    assert np.isclose(cash.equity[-1], expected_cash, rtol=1e-12)
    assert cash.n_trades == 0
    assert cash.total_cost_paid == 0.0

    # Exposure-matched at 100% equals Buy & Hold; at 0% equals Cash
    em100 = simulate_positions(ds, np.full(n, 1.0), cost_bps=cost_bps)
    em0 = simulate_positions(ds, np.full(n, 0.0), cost_bps=cost_bps)
    assert np.allclose(em100.equity, bh.equity, rtol=1e-12)
    assert np.allclose(em0.equity, cash.equity, rtol=1e-12)


def test_signal_timing_oracle_beats_causal_and_shift_changes_result() -> None:
    """Guards v1 defects 1, 6, 10: oracle sees tomorrow's holding return; shifting changes PnL."""
    ohlcv, rf = _synthetic_ohlcv(n=200, seed=19)
    ds = build_trading_dataset(ohlcv, rf)
    n = len(ds)

    oracle_pos = (ds["holding_log_ret"].to_numpy() > ds["rf_daily_log"].to_numpy()).astype(
        np.float64
    )
    oracle = simulate_positions(ds, oracle_pos, cost_bps=10.0)
    bh = simulate_positions(ds, np.ones(n, dtype=np.float64), cost_bps=10.0)
    causal_signal = (ds["ret_1d"].to_numpy() > 0.0).astype(np.float64)
    causal = simulate_positions(ds, causal_signal, cost_bps=10.0)
    shifted_signal = np.concatenate(([0.0], causal_signal[:-1]))
    shifted = simulate_positions(ds, shifted_signal, cost_bps=10.0)

    assert oracle.equity[-1] > bh.equity[-1] * 1.5
    assert oracle.equity[-1] > causal.equity[-1] * 1.5
    assert not np.isclose(causal.equity[-1], shifted.equity[-1], rtol=1e-6)


def test_trading_env_truncation_and_policy_equivalence() -> None:
    """Guards v1 defect 7: window end sets truncated=True, terminated=False."""
    ohlcv, rf = _synthetic_ohlcv(n=100, seed=5)
    ds = build_trading_dataset(ohlcv, rf)

    # Training mode with random window
    train_env = TradingEnv(ds, cost_bps=10.0, random_window=True, window_length=30)
    _, _ = train_env.reset(seed=7)
    steps = 0
    while True:
        _, _, terminated, truncated, _ = train_env.step(1)
        steps += 1
        assert terminated is False
        if truncated:
            break
    assert steps == 30

    # Evaluation mode matches simulate_positions identically
    eval_env = TradingEnv(ds, cost_bps=10.0, random_window=False)
    res_env = evaluate_policy_on_env(eval_env, lambda obs: 1 if obs[0] > 0 else 0)
    expected_pos = (eval_env.features[:, 0] > 0).astype(np.float64)
    res_sim = simulate_positions(ds, expected_pos, cost_bps=10.0)
    assert np.allclose(res_env.equity, res_sim.equity, rtol=1e-12)
