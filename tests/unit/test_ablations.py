"""Unit tests for Phase 5 ablations, volatility-penalised rewards, and Stage 2 helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.data.features import build_trading_dataset
from finrl.data.splits import make_walk_forward_folds
from finrl.data.stage2 import STAGE2_TICKERS
from finrl.env.trading_env import TradingEnv, evaluate_policy_on_env, simulate_positions
from finrl.eval.ablations import _stage2_pooled_worker, compute_same_close_fill_audit


def _synthetic_ohlcv(n: int = 1500, seed: int = 123) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=n)
    rets = rng.normal(0.0004, 0.012, size=n)
    closes = 100.0 * np.exp(np.cumsum(rets))
    opens = closes * np.exp(rng.normal(0.0, 0.002, size=n))
    highs = np.maximum(opens, closes) * 1.005
    lows = np.minimum(opens, closes) * 0.995
    df = pd.DataFrame(
        {
            "Date": dates,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": np.full(n, 100_000, dtype=np.int64),
        }
    )
    rf = pd.Series(np.full(n, 0.0002), index=dates)
    return df, rf


def test_vol_penalty_changes_training_reward_not_accounting() -> None:
    raw, rf = _synthetic_ohlcv(80)
    ds = build_trading_dataset(raw, rf)

    env0 = TradingEnv(ds, cost_bps=10.0, random_window=False, vol_penalty=0.0)
    env5 = TradingEnv(ds, cost_bps=10.0, random_window=False, vol_penalty=5.0)
    env0.reset(seed=0)
    env5.reset(seed=0)

    diffs = 0
    for _ in range(15):
        _, r0, _, _, info0 = env0.step(1)
        _, r5, _, _, info5 = env5.step(1)
        assert np.isclose(info0["net_log_ret"], info5["net_log_ret"])
        assert np.isclose(info0["equity"], info5["equity"])
        if abs(info0["net_log_ret"]) > 1e-6:
            assert r5 < r0
            diffs += 1
    assert diffs > 0

    sim0 = evaluate_policy_on_env(env0, lambda _: 1)
    sim5 = evaluate_policy_on_env(env5, lambda _: 1)
    assert np.allclose(sim0.equity, sim5.equity)


def test_cost_monotonicity_and_same_close_audit() -> None:
    raw, rf = _synthetic_ohlcv(1500, seed=7)
    ds = build_trading_dataset(raw, rf)
    folds = make_walk_forward_folds(ds, test_years=(2017, 2018))
    stitched = pd.concat([f.test_df for f in folds], ignore_index=True)

    # Active fluctuating position series so higher cost strictly lowers total return
    pos = np.resize(np.array([1.0, 0.0]), len(stitched))
    eq_0 = simulate_positions(stitched, pos, cost_bps=0.0).equity[-1]
    eq_5 = simulate_positions(stitched, pos, cost_bps=5.0).equity[-1]
    eq_10 = simulate_positions(stitched, pos, cost_bps=10.0).equity[-1]
    eq_20 = simulate_positions(stitched, pos, cost_bps=20.0).equity[-1]
    assert eq_0 > eq_5 > eq_10 > eq_20

    # Synthetic P3-shaped curves DF for same-close fill audit
    n = len(stitched)
    ones = np.ones(n, dtype=np.float64)
    alt = pos.copy()
    curves_df = pd.DataFrame(
        {
            "Date": stitched["Date"],
            "pos_buy_and_hold": ones,
            "pos_sma_200": ones,
            "pos_momentum_12m": ones,
            "pos_logistic_regression": alt,
            "pos_gradient_boosted_tree": alt,
        }
    )
    audit = compute_same_close_fill_audit(ds, folds, curves_df, cost_bps=10.0)
    assert "ret_1d_positive_signal" in audit["strategies"]
    assert np.isfinite(audit["strategies"]["ret_1d_positive_signal"]["same_close_inflation_ann"])


def test_stage2_pooled_worker_deterministic_on_two_stocks() -> None:
    assert len(STAGE2_TICKERS) == 10
    raw1, rf1 = _synthetic_ohlcv(1200, seed=11)
    raw2, rf2 = _synthetic_ohlcv(1200, seed=22)
    ds1 = build_trading_dataset(raw1, rf1)
    ds2 = build_trading_dataset(raw2, rf2)
    f1 = make_walk_forward_folds(ds1, test_years=(2017,))[0]
    f2 = make_walk_forward_folds(ds2, test_years=(2017,))[0]

    stock_folds = {"AAA.NS": f1, "BBB.NS": f2}
    params = {"lr": 1e-3, "gamma": 0.99, "tau": 0.02}
    res_a = _stage2_pooled_worker((1, 0, f1, stock_folds, params, 10.0))
    res_b = _stage2_pooled_worker((1, 0, f1, stock_folds, params, 10.0))
    assert res_a["test_ann"] == res_b["test_ann"]
    assert res_a["panel_sims"] == res_b["panel_sims"]
