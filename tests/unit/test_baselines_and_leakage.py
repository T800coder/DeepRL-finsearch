"""Unit tests for all 9 baselines, 5 leakage checks, config ledger, and Principle 4 metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.baselines.arima import fit_predict_arima_fold
from finrl.baselines.exposure_matched import exposure_matched_simulation
from finrl.baselines.logistic import fit_predict_logistic_fold
from finrl.baselines.random_timing import percentile_in_null, sample_random_timing_distribution
from finrl.baselines.rules import (
    buy_and_hold_positions,
    cash_positions,
    momentum_12m_positions,
    sma200_positions,
)
from finrl.baselines.tree import (
    DEFAULT_TREE_GRID,
    fit_predict_tree_fold,
    summarize_importance_stability,
)
from finrl.data.features import build_trading_dataset
from finrl.data.splits import make_walk_forward_folds
from finrl.env.costs import annual_pct_to_daily_rf_log
from finrl.env.trading_env import simulate_positions
from finrl.eval.bootstrap import block_bootstrap_return_ci
from finrl.eval.leakage import run_all_five_leakage_checks
from finrl.eval.ledger import ConfigLedger
from finrl.eval.metrics import annualized_return_from_log, compute_strategy_metrics


def _synthetic_multi_year_ohlcv(seed: int = 123) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    n = len(dates)
    rets = rng.normal(0.00035, 0.011, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.002, size=n))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=n)))
    vol = rng.integers(50_000, 200_000, size=n)
    df = pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )
    rf = pd.Series(annual_pct_to_daily_rf_log(6.0), index=dates)
    return df, rf


def test_rules_exposure_matched_and_random_timing_baselines() -> None:
    ohlcv, rf = _synthetic_multi_year_ohlcv(seed=7)
    ds = build_trading_dataset(ohlcv, rf)
    n = len(ds)

    bh = buy_and_hold_positions(ds)
    ca = cash_positions(ds)
    sma = sma200_positions(ds)
    mom = momentum_12m_positions(ds)

    assert np.all(bh == 1.0)
    assert np.all(ca == 0.0)
    assert set(np.unique(sma)).issubset({0.0, 1.0})
    assert set(np.unique(mom)).issubset({0.0, 1.0})
    assert len(sma) == n and len(mom) == n

    em = exposure_matched_simulation(ds, avg_exposure=0.45, cost_bps=10.0)
    assert np.isclose(em.avg_exposure, 0.45)

    rt = sample_random_timing_distribution(
        ds, target_exposure=0.5, target_n_trades=40, cost_bps=10.0, n_paths=200, seed=11
    )
    assert rt["n_paths"] == 200
    assert 0.35 <= rt["achieved_mean_exposure"] <= 0.65
    p = percentile_in_null(rt["summary"]["ann_return_p50"], rt["ann_returns"])
    assert 45.0 <= p <= 55.0


def test_logistic_arima_tree_and_five_leakage_checks() -> None:
    ohlcv, rf = _synthetic_multi_year_ohlcv(seed=21)
    ds = build_trading_dataset(ohlcv, rf)
    folds = make_walk_forward_folds(ds, test_years=(2018, 2019, 2020))
    ledger = ConfigLedger()

    # Run 5 leakage checks (using HistGradientBoostingClassifier fallback explicitly)
    leak = run_all_five_leakage_checks(ohlcv, folds, backend="HistGradientBoostingClassifier")
    assert leak["all_passed"] is True
    assert len(leak["checks"]) == 5

    tree_infos = []
    small_grid = DEFAULT_TREE_GRID[:6]
    for fold in folds:
        lr_pos, _ = fit_predict_logistic_fold(fold, ledger=ledger, phase="P3")
        assert len(lr_pos) == len(fold.test_df)

        ar_pos, _ = fit_predict_arima_fold(fold, full_dataset=ds, ledger=ledger, phase="P3")
        assert len(ar_pos) == len(fold.test_df)

        tr_pos, tr_info = fit_predict_tree_fold(
            fold,
            ledger=ledger,
            phase="P3",
            grid=small_grid,
            seed=42 + fold.fold_id,
            backend="HistGradientBoostingClassifier",
        )
        assert len(tr_pos) == len(fold.test_df)
        assert tr_info["configs_evaluated"] == len(small_grid)
        assert len(tr_info["gain_importance"]) == 9
        assert len(tr_info["perm_importance_val"]) == 9
        tree_infos.append(tr_info)

    counts = ledger.counts_by_strategy()
    assert counts["gradient_boosted_tree"] == len(small_grid) * len(folds)
    assert counts["arima_2_0_2"] == len(folds)
    assert counts["logistic_regression"] == 7 * len(folds)

    stability = summarize_importance_stability(tree_infos)
    assert stability["n_folds"] == len(folds)
    assert len(stability["per_feature"]) == 9


def test_principle4_no_annualising_short_windows_and_bootstrap_ci() -> None:
    ohlcv, rf = _synthetic_multi_year_ohlcv(seed=33)
    ds = build_trading_dataset(ohlcv, rf)

    short_ds = ds.iloc[:30].reset_index(drop=True)
    sim_short = simulate_positions(short_ds, np.ones(len(short_ds)), cost_bps=10.0)
    m_short = compute_strategy_metrics(sim_short)
    assert m_short["annualized"] is False
    assert m_short["ann_return"] is None
    assert m_short["ann_vol"] is None
    assert m_short["sharpe_rf"] is None

    long_sim = simulate_positions(ds, np.ones(len(ds)), cost_bps=10.0)
    cash_sim = simulate_positions(ds, np.zeros(len(ds)), cost_bps=10.0)
    m_long = compute_strategy_metrics(long_sim, buy_hold=long_sim, exposure_matched=cash_sim)
    assert m_long["annualized"] is True
    assert np.isclose(
        m_long["excess_vs_exposure_matched"],
        annualized_return_from_log(long_sim.step_log_returns)
        - annualized_return_from_log(cash_sim.step_log_returns),
    )

    boot = block_bootstrap_return_ci(
        long_sim.step_log_returns,
        benchmark_log_returns=cash_sim.step_log_returns,
        block_size=20,
        n_boot=200,
        seed=5,
    )
    assert boot["ann_return"]["ci_low"] <= boot["ann_return"]["ci_high"]
    assert boot["excess_ann_return"]["ci_low"] <= boot["excess_ann_return"]["ci_high"]
