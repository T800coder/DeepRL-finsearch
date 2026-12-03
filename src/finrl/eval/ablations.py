"""Phase 5 structured ablations, Stage 2 pooled 10-stock training, and same-close fill audit.

Implements the 5 one-change-at-a-time ablations from Spec Section "Ablations":
  1. DQN (v1 settings) vs Double DQN (pulled from frozen Phase 4 run).
  2. Random-window episodes + random start vs v1-style chronological fixed start.
  3. Transaction cost sensitivity at 0, 5, 10, 20 bps (baselines + Double DQN) + same-close audit.
  4. Net log return reward vs volatility-penalised reward (`r_t - lambda * r_t^2`).
  5. Single ETF (`NIFTYBEES.NS`) vs pooled training across 10 liquid Nifty stocks.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finrl import __version__
from finrl.agents.dqn import DQNAgent, DQNConfig
from finrl.baselines.exposure_matched import exposure_matched_simulation
from finrl.baselines.random_timing import percentile_in_null, sample_random_timing_distribution
from finrl.baselines.rules import buy_and_hold_positions
from finrl.config import load_paths
from finrl.data.features import build_trading_dataset
from finrl.data.fetch import load_reconciled_data
from finrl.data.splits import DEFAULT_TEST_YEARS, WalkForwardFold, make_walk_forward_folds
from finrl.data.stage2 import STAGE2_SELECTION_RULE, STAGE2_TICKERS, load_stage2_datasets
from finrl.env.costs import BASE_COST_BPS, bps_to_rate
from finrl.env.trading_env import (
    SimulationResult,
    TradingEnv,
    evaluate_policy_on_env,
    simulate_positions,
)
from finrl.eval.bootstrap import block_bootstrap_return_ci
from finrl.eval.ledger import ConfigLedger
from finrl.eval.metrics import (
    annualized_return_from_log,
    compute_strategy_metrics,
    stitch_simulations,
)
from finrl.eval.walkforward import RL_SEEDS, _git_commit, _make_dqn_config

DEFAULT_VOL_PENALTY_LAMBDA = 5.0
COST_GRID_BPS: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)


def _load_frozen_p4_params(p4_path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    if not p4_path.is_file():
        raise FileNotFoundError("Phase 4 evaluation must run before Phase 5 (`finrl eval-agents`).")
    p4_data = json.loads(p4_path.read_text(encoding="utf-8"))
    raw = p4_data["manifest"]["fold1_frozen_hyperparams"]
    params = {"lr": float(raw["lr"]), "gamma": float(raw["gamma"]), "tau": float(raw["tau"])}
    return params, p4_data


def _train_single_fold_agent(
    fold: WalkForwardFold,
    cfg: DQNConfig,
    seed: int,
    cost_bps: float,
    vol_penalty: float = 0.0,
    random_window: bool = True,
    random_start_position: bool = True,
    max_total_steps: int = 15_120,
    eval_every_steps: int = 2_520,
) -> tuple[float, float, SimulationResult, SimulationResult]:
    """Train Double DQN on one fold under configurable window/cost/reward settings."""
    train_env = TradingEnv(
        fold.train_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=random_window,
        window_length=252,
        random_start_position=random_start_position,
        vol_penalty=vol_penalty,
    )
    train_eval_env = TradingEnv(
        fold.train_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )
    val_eval_env = TradingEnv(
        fold.val_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )
    test_eval_env = TradingEnv(
        fold.test_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )

    agent = DQNAgent(cfg, seed=seed)
    best_val_ret = -float("inf")
    best_weights = agent.get_weights()

    steps_done = 0
    ep = 0
    next_eval = eval_every_steps
    while steps_done < max_total_steps:
        ep += 1
        obs, _ = train_env.reset(seed=seed * 10_000 + ep)
        while steps_done < max_total_steps:
            eps = agent.current_epsilon()
            action = agent.select_action(obs, epsilon=eps)
            next_obs, reward, terminated, truncated, _ = train_env.step(action)
            agent.observe_and_learn(obs, action, reward, next_obs, terminated=terminated)
            obs = next_obs
            steps_done += 1
            if steps_done >= next_eval or steps_done >= max_total_steps:
                val_sim = evaluate_policy_on_env(
                    val_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
                )
                val_ret = annualized_return_from_log(val_sim.step_log_returns)
                if val_ret >= best_val_ret:
                    best_val_ret = val_ret
                    best_weights = agent.get_weights()
                next_eval += eval_every_steps
            if terminated or truncated:
                break

    agent.set_weights(best_weights)
    train_sim = evaluate_policy_on_env(
        train_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    train_ann = annualized_return_from_log(train_sim.step_log_returns)
    test_sim = evaluate_policy_on_env(
        test_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    em_sim = exposure_matched_simulation(fold.test_df, test_sim.avg_exposure, cost_bps=cost_bps)
    return train_ann, best_val_ret, test_sim, em_sim


def _ablation_fold_seed_worker(
    task: tuple[WalkForwardFold, str, int, dict[str, float], float, float, bool],
) -> dict[str, Any]:
    fold, tag, seed, params, cost_bps, vol_penalty, fixed_start = task
    cfg = _make_dqn_config(
        "double_dqn", lr=params["lr"], gamma=params["gamma"], tau=params["tau"]
    )
    train_ann, val_ann, test_sim, em_sim = _train_single_fold_agent(
        fold=fold,
        cfg=cfg,
        seed=seed,
        cost_bps=cost_bps,
        vol_penalty=vol_penalty,
        random_window=not fixed_start,
        random_start_position=not fixed_start,
    )
    return {
        "variant": tag,
        "fold_id": fold.fold_id,
        "test_year": fold.test_year,
        "seed": seed,
        "train_ann": float(train_ann),
        "val_ann": float(val_ann),
        "test_ann": annualized_return_from_log(test_sim.step_log_returns),
        "test_sim": test_sim,
        "em_sim": em_sim,
    }


def _stage2_pooled_worker(
    task: tuple[
        int,
        int,
        WalkForwardFold,
        dict[str, WalkForwardFold],
        dict[str, float],
        float,
    ],
) -> dict[str, Any]:
    """Train one shared Double DQN across 10 pooled Nifty stocks; score on NIFTYBEES + panel."""
    fold_id, seed, nifty_fold, stock_folds, params, cost_bps = task
    cfg = _make_dqn_config(
        "double_dqn", lr=params["lr"], gamma=params["gamma"], tau=params["tau"]
    )
    tickers = tuple(sorted(stock_folds.keys()))
    train_envs = {
        t: TradingEnv(
            stock_folds[t].train_df,
            scaler=stock_folds[t].scaler,
            cost_bps=cost_bps,
            random_window=True,
            window_length=252,
            random_start_position=True,
        )
        for t in tickers
    }
    val_env = TradingEnv(
        nifty_fold.val_df,
        scaler=nifty_fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )
    nifty_test_env = TradingEnv(
        nifty_fold.test_df,
        scaler=nifty_fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )
    nifty_train_env = TradingEnv(
        nifty_fold.train_df,
        scaler=nifty_fold.scaler,
        cost_bps=cost_bps,
        random_window=False,
        random_start_position=False,
    )

    agent = DQNAgent(cfg, seed=seed)
    ep_rng = np.random.default_rng(seed * 1009 + fold_id)
    best_val_ret = -float("inf")
    best_weights = agent.get_weights()

    n_episodes = 60
    for ep in range(1, n_episodes + 1):
        chosen = tickers[int(ep_rng.integers(0, len(tickers)))]
        env = train_envs[chosen]
        obs, _ = env.reset(seed=seed * 10_000 + fold_id * 100 + ep)
        while True:
            eps = agent.current_epsilon()
            action = agent.select_action(obs, epsilon=eps)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.observe_and_learn(obs, action, reward, next_obs, terminated=terminated)
            obs = next_obs
            if terminated or truncated:
                break

        if ep % 10 == 0 or ep == n_episodes:
            val_sim = evaluate_policy_on_env(
                val_env, lambda s: agent.select_action(s, epsilon=0.0)
            )
            val_ret = annualized_return_from_log(val_sim.step_log_returns)
            if val_ret >= best_val_ret:
                best_val_ret = val_ret
                best_weights = agent.get_weights()

    agent.set_weights(best_weights)
    nifty_train_sim = evaluate_policy_on_env(
        nifty_train_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    nifty_test_sim = evaluate_policy_on_env(
        nifty_test_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    nifty_em_sim = exposure_matched_simulation(
        nifty_fold.test_df, nifty_test_sim.avg_exposure, cost_bps=cost_bps
    )

    panel_sims: dict[str, dict[str, float]] = {}
    for t in tickers:
        sf = stock_folds[t]
        t_env = TradingEnv(sf.test_df, scaler=sf.scaler, cost_bps=cost_bps, random_window=False)
        t_sim = evaluate_policy_on_env(t_env, lambda s: agent.select_action(s, epsilon=0.0))
        bh_sim = simulate_positions(sf.test_df, buy_and_hold_positions(sf.test_df), cost_bps)
        em_s = exposure_matched_simulation(sf.test_df, t_sim.avg_exposure, cost_bps=cost_bps)
        panel_sims[t] = {
            "ann_return": annualized_return_from_log(t_sim.step_log_returns),
            "bh_ann_return": annualized_return_from_log(bh_sim.step_log_returns),
            "em_ann_return": annualized_return_from_log(em_s.step_log_returns),
            "avg_exposure": float(t_sim.avg_exposure),
            "n_trades": float(t_sim.n_trades),
        }

    return {
        "fold_id": fold_id,
        "test_year": nifty_fold.test_year,
        "seed": seed,
        "train_ann": annualized_return_from_log(nifty_train_sim.step_log_returns),
        "val_ann": float(best_val_ret),
        "test_ann": annualized_return_from_log(nifty_test_sim.step_log_returns),
        "test_sim": nifty_test_sim,
        "em_sim": nifty_em_sim,
        "panel_sims": panel_sims,
    }


def _summarize_variant_records(
    records: list[dict[str, Any]],
    folds: list[WalkForwardFold],
    seeds: tuple[int, ...],
    cost_bps: float,
    stitched_test_df: pd.DataFrame,
    include_random_timing: bool = True,
) -> dict[str, Any]:
    """Compute seed spread, 20-day block bootstrap CI, overfit gap, and optional null %ile."""
    by_sf = {(int(r["seed"]), int(r["test_year"])): r for r in records}
    bh_yearly = [
        simulate_positions(f.test_df, buy_and_hold_positions(f.test_df), cost_bps=cost_bps)
        for f in folds
    ]
    bh_stitched = stitch_simulations(bh_yearly)

    seed_metrics: list[dict[str, Any]] = []
    seed_stitched: dict[int, SimulationResult] = {}
    seed_em_stitched: dict[int, SimulationResult] = {}
    for s in seeds:
        sims = [by_sf[(s, f.test_year)]["test_sim"] for f in folds]
        ems = [by_sf[(s, f.test_year)]["em_sim"] for f in folds]
        st = stitch_simulations(sims)
        em_st = stitch_simulations(ems)
        seed_stitched[s] = st
        seed_em_stitched[s] = em_st
        m = compute_strategy_metrics(st, buy_hold=bh_stitched, exposure_matched=em_st)
        seed_metrics.append({"seed": s, **m})

    ret_mat = np.vstack([seed_stitched[s].step_log_returns for s in seeds])
    em_mat = np.vstack([seed_em_stitched[s].step_log_returns for s in seeds])
    boot = block_bootstrap_return_ci(
        np.mean(ret_mat, axis=0),
        benchmark_log_returns=np.mean(em_mat, axis=0),
        block_size=20,
        n_boot=2_000,
        seed=2026,
    )

    ann_rets = [float(m["ann_return"]) for m in seed_metrics]
    ex_bh = [float(m["excess_vs_buy_hold"]) for m in seed_metrics]
    ex_em = [float(m["excess_vs_exposure_matched"]) for m in seed_metrics]
    sharpes = [float(m["sharpe_rf"]) for m in seed_metrics]
    vols = [float(m["ann_vol"]) for m in seed_metrics]
    mdds = [float(m["max_drawdown"]) for m in seed_metrics]
    exps = [float(m["avg_exposure"]) for m in seed_metrics]
    trades = [int(m["n_trades"]) for m in seed_metrics]

    mean_exp = float(np.mean(exps))
    mean_trades = int(round(float(np.mean(trades))))
    rt_pct: float | None = None
    rt_summary: dict[str, float] | None = None
    if include_random_timing:
        rt = sample_random_timing_distribution(
            stitched_test_df,
            target_exposure=mean_exp,
            target_n_trades=mean_trades,
            cost_bps=cost_bps,
            n_paths=1_000,
            seed=9001,
        )
        rt_pct = percentile_in_null(float(np.mean(ann_rets)), rt["ann_returns"])
        rt_summary = rt["summary"]

    overfit_per_fold: list[dict[str, Any]] = []
    for f in folds:
        sub = [r for r in records if int(r["test_year"]) == f.test_year]
        tr = float(np.mean([r["train_ann"] for r in sub]))
        va = float(np.mean([r["val_ann"] for r in sub]))
        te = float(np.mean([r["test_ann"] for r in sub]))
        overfit_per_fold.append(
            {
                "fold_id": f.fold_id,
                "test_year": f.test_year,
                "train_ann_mean": tr,
                "val_ann_mean": va,
                "test_ann_mean": te,
                "train_minus_test_gap": tr - te,
            }
        )

    mean_gap = float(np.mean([row["train_minus_test_gap"] for row in overfit_per_fold]))
    return {
        "cost_bps": float(cost_bps),
        "n_seeds": len(seeds),
        "bh_ann_return": float(annualized_return_from_log(bh_stitched.step_log_returns)),
        "seed_spread": {
            "ann_return_mean": float(np.mean(ann_rets)),
            "ann_return_std": float(np.std(ann_rets, ddof=1)) if len(seeds) > 1 else 0.0,
            "ann_return_min": float(np.min(ann_rets)),
            "ann_return_max": float(np.max(ann_rets)),
            "excess_vs_buy_hold_mean": float(np.mean(ex_bh)),
            "excess_vs_exposure_matched_mean": float(np.mean(ex_em)),
            "excess_vs_exposure_matched_std": (
                float(np.std(ex_em, ddof=1)) if len(seeds) > 1 else 0.0
            ),
            "ann_vol_mean": float(np.mean(vols)),
            "sharpe_rf_mean": float(np.mean(sharpes)),
            "max_drawdown_mean": float(np.mean(mdds)),
            "avg_exposure_mean": mean_exp,
            "n_trades_mean": float(np.mean(trades)),
        },
        "bootstrap_20d_on_seed_mean_curve": boot,
        "random_timing_percentile": rt_pct,
        "random_timing_null_summary": rt_summary,
        "mean_train_minus_test_gap": mean_gap,
        "overfitting_per_fold": overfit_per_fold,
        "per_seed": seed_metrics,
    }


def compute_same_close_fill_audit(
    dataset: pd.DataFrame,
    folds: list[WalkForwardFold],
    p3_curves_df: pd.DataFrame,
    cost_bps: float = BASE_COST_BPS,
) -> dict[str, Any]:
    """Quantify look-ahead inflation when signals fill at same Close_t instead of Open_{t+1}."""
    work = dataset.copy()
    work["same_close_asset_log_ret"] = np.log(work["Close"] / work["Close"].shift(1))
    work["Date"] = pd.to_datetime(work["Date"])
    by_date = work.set_index("Date")

    # Map stitched test dates to folds to reconstruct baseline positions and ret_1d>0
    p3_dates = pd.to_datetime(p3_curves_df["Date"])
    test_dfs = pd.concat([f.test_df for f in folds], ignore_index=True)
    ret_1d_pos = (test_dfs["ret_1d"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64)

    strategies: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {
        "buy_and_hold": p3_curves_df["pos_buy_and_hold"].to_numpy(dtype=np.float64),
        "sma_200": p3_curves_df["pos_sma_200"].to_numpy(dtype=np.float64),
        "momentum_12m": p3_curves_df["pos_momentum_12m"].to_numpy(dtype=np.float64),
        "logistic_regression": p3_curves_df["pos_logistic_regression"].to_numpy(dtype=np.float64),
        "gradient_boosted_tree": p3_curves_df["pos_gradient_boosted_tree"].to_numpy(
            dtype=np.float64
        ),
        "ret_1d_positive_signal": ret_1d_pos,
    }

    # Same-bar close fill: action decided using close[t] holds close[t-1] -> close[t]
    # (the exact v1 defect 6 where signal from day t close captures day t move!)
    close_prev = by_date.loc[p3_dates, "same_close_asset_log_ret"].to_numpy(dtype=np.float64)
    rf_logs = test_dfs["rf_daily_log"].to_numpy(dtype=np.float64)
    cost_rate = bps_to_rate(cost_bps)

    rows: dict[str, dict[str, float]] = {}
    for name, pos in strategies.items():
        causal_sim = simulate_positions(test_dfs, pos, cost_bps=cost_bps)
        causal_ann = annualized_return_from_log(causal_sim.step_log_returns)

        turns = np.abs(np.diff(np.concatenate([[0.0], pos])))
        same_close_rets = pos * close_prev + (1.0 - pos) * rf_logs - cost_rate * turns
        same_close_ann = annualized_return_from_log(same_close_rets)
        rows[name] = {
            "causal_next_open_ann": float(causal_ann),
            "buggy_same_close_ann": float(same_close_ann),
            "same_close_inflation_ann": float(same_close_ann - causal_ann),
        }

    return {
        "cost_bps": cost_bps,
        "n_test_days": int(len(test_dfs)),
        "note": (
            "Defect 6 audit comparing causal Open[t+1]->Open[t+2] execution against "
            "buggy same-bar Close[t-1]->Close[t] signal fill at 10 bps."
        ),
        "strategies": rows,
    }


def _baseline_cost_sensitivity(
    folds: list[WalkForwardFold],
    p3_curves_df: pd.DataFrame,
) -> dict[str, dict[str, Any]]:
    """Replay frozen P3 baseline positions at 0, 5, 10, 20 bps through `simulate_positions`."""
    strategy_cols = {
        "buy_and_hold": "pos_buy_and_hold",
        "cash": "pos_cash",
        "sma_200": "pos_sma_200",
        "momentum_12m": "pos_momentum_12m",
        "logistic_regression": "pos_logistic_regression",
        "arima_2_0_2": "pos_arima_2_0_2",
        "gradient_boosted_tree": "pos_gradient_boosted_tree",
    }
    fold_slices: list[tuple[WalkForwardFold, slice]] = []
    offset = 0
    for f in folds:
        n = len(f.test_df)
        fold_slices.append((f, slice(offset, offset + n)))
        offset += n

    out: dict[str, dict[str, Any]] = {}
    for bps in COST_GRID_BPS:
        bps_key = f"{int(bps)}bps"
        bh_st = stitch_simulations(
            [
                simulate_positions(
                    f.test_df,
                    p3_curves_df[strategy_cols["buy_and_hold"]].to_numpy(dtype=np.float64)[sl],
                    cost_bps=bps,
                )
                for f, sl in fold_slices
            ]
        )
        per_strat: dict[str, dict[str, Any]] = {}
        for sname, col in strategy_cols.items():
            pos_all = p3_curves_df[col].to_numpy(dtype=np.float64)
            yearly_sims = [
                simulate_positions(f.test_df, pos_all[sl], cost_bps=bps) for f, sl in fold_slices
            ]
            st = stitch_simulations(yearly_sims)
            em_st = stitch_simulations(
                [
                    exposure_matched_simulation(f.test_df, ysim.avg_exposure, cost_bps=bps)
                    for (f, _), ysim in zip(fold_slices, yearly_sims, strict=True)
                ]
            )
            m = compute_strategy_metrics(st, buy_hold=bh_st, exposure_matched=em_st)
            per_strat[sname] = {
                "ann_return": float(m["ann_return"]),
                "excess_vs_exposure_matched": float(m["excess_vs_exposure_matched"]),
                "total_cost_paid": float(m["total_cost_paid"]),
                "n_trades": int(m["n_trades"]),
            }
        out[bps_key] = per_strat
    return out


def _run_variant(
    tag: str,
    folds: list[WalkForwardFold],
    params: dict[str, float],
    cost_bps: float,
    vol_penalty: float,
    fixed_start: bool,
    stitched_test_df: pd.DataFrame,
    out_file: Path,
) -> dict[str, Any]:
    workers = min(8, os.cpu_count() or 4)
    tasks = [
        (f, tag, s, params, cost_bps, vol_penalty, fixed_start)
        for f in folds
        for s in RL_SEEDS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_ablation_fold_seed_worker, tasks))

    summary = _summarize_variant_records(
        records, folds, RL_SEEDS, cost_bps=cost_bps, stitched_test_df=stitched_test_df
    )
    summary["variant"] = tag
    summary["hyperparams"] = params
    summary["vol_penalty"] = float(vol_penalty)
    summary["fixed_start"] = fixed_start
    summary["configs_evaluated"] = len(records)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _run_stage2_pooled(
    nifty_folds: list[WalkForwardFold],
    rf_daily: pd.Series,
    params: dict[str, float],
    cost_bps: float,
    stitched_test_df: pd.DataFrame,
    out_file: Path,
) -> dict[str, Any]:
    stock_datasets = load_stage2_datasets(rf_daily)
    stock_folds_by_year: dict[int, dict[str, WalkForwardFold]] = {
        f.test_year: {} for f in nifty_folds
    }
    test_years = tuple(f.test_year for f in nifty_folds)
    for ticker, ds in stock_datasets.items():
        sfolds = make_walk_forward_folds(ds, test_years=test_years)
        for sf in sfolds:
            stock_folds_by_year[sf.test_year][ticker] = sf

    workers = min(8, os.cpu_count() or 4)
    tasks = [
        (f.fold_id, s, f, stock_folds_by_year[f.test_year], params, cost_bps)
        for f in nifty_folds
        for s in RL_SEEDS
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_stage2_pooled_worker, tasks))

    nifty_summary = _summarize_variant_records(
        records,
        nifty_folds,
        RL_SEEDS,
        cost_bps=cost_bps,
        stitched_test_df=stitched_test_df,
        include_random_timing=True,
    )

    # Aggregate 10-stock OOS panel performance (average across 10 stocks × 9 folds × 10 seeds)
    per_stock_rows: list[dict[str, Any]] = []
    for ticker in STAGE2_TICKERS:
        seed_means_ann: list[float] = []
        seed_means_bh: list[float] = []
        seed_means_em: list[float] = []
        seed_means_exp: list[float] = []
        for s in RL_SEEDS:
            sub = [r["panel_sims"][ticker] for r in records if int(r["seed"]) == s]
            seed_means_ann.append(float(np.mean([x["ann_return"] for x in sub])))
            seed_means_bh.append(float(np.mean([x["bh_ann_return"] for x in sub])))
            seed_means_em.append(float(np.mean([x["em_ann_return"] for x in sub])))
            seed_means_exp.append(float(np.mean([x["avg_exposure"] for x in sub])))
        ann_m = float(np.mean(seed_means_ann))
        bh_m = float(np.mean(seed_means_bh))
        em_m = float(np.mean(seed_means_em))
        per_stock_rows.append(
            {
                "ticker": ticker,
                "pooled_ddqn_mean_yr_ann": ann_m,
                "buy_and_hold_mean_yr_ann": bh_m,
                "exposure_matched_mean_yr_ann": em_m,
                "excess_vs_em_mean_yr_ann": ann_m - em_m,
                "avg_exposure_mean": float(np.mean(seed_means_exp)),
            }
        )

    equal_weight_panel = {
        "n_stocks": len(STAGE2_TICKERS),
        "pooled_ddqn_equal_weight_yr_ann": float(
            np.mean([r["pooled_ddqn_mean_yr_ann"] for r in per_stock_rows])
        ),
        "buy_and_hold_equal_weight_yr_ann": float(
            np.mean([r["buy_and_hold_mean_yr_ann"] for r in per_stock_rows])
        ),
        "exposure_matched_equal_weight_yr_ann": float(
            np.mean([r["exposure_matched_mean_yr_ann"] for r in per_stock_rows])
        ),
        "excess_vs_em_equal_weight_yr_ann": float(
            np.mean([r["excess_vs_em_mean_yr_ann"] for r in per_stock_rows])
        ),
        "avg_exposure_mean": float(np.mean([r["avg_exposure_mean"] for r in per_stock_rows])),
    }

    payload: dict[str, Any] = {
        "variant": "stage2_pooled_10stocks",
        "selection_rule": STAGE2_SELECTION_RULE,
        "tickers": list(STAGE2_TICKERS),
        "cost_bps": float(cost_bps),
        "configs_evaluated": len(records),
        "niftybees_transfer": nifty_summary,
        "panel_10stocks_equal_weight": equal_weight_panel,
        "panel_per_stock": per_stock_rows,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _build_cost_summary(
    folds: list[WalkForwardFold],
    dataset: pd.DataFrame,
    p3_curves_df: pd.DataFrame,
    p4_data: dict[str, Any],
    p5_dir: Path,
) -> dict[str, Any]:
    c0 = json.loads((p5_dir / "ablation_cost_0bps.json").read_text("utf-8"))
    c5 = json.loads((p5_dir / "ablation_cost_5bps.json").read_text("utf-8"))
    c20 = json.loads((p5_dir / "ablation_cost_20bps.json").read_text("utf-8"))

    dd10 = p4_data["double_dqn"]
    dd10_entry = {
        "cost_bps": 10.0,
        "seed_spread": dd10["seed_spread"],
        "bootstrap_20d_on_seed_mean_curve": dd10["bootstrap_20d_on_seed_mean_curve"],
        "random_timing_percentile": dd10["random_timing_null"]["agent_percentile"],
        "note": "Loaded directly from frozen Phase 4 evaluation",
    }

    payload: dict[str, Any] = {
        "double_dqn_by_cost_bps": {
            "0bps": c0,
            "5bps": c5,
            "10bps": dd10_entry,
            "20bps": c20,
        },
        "baselines_by_cost_bps": _baseline_cost_sensitivity(folds, p3_curves_df),
        "same_close_fill_audit": compute_same_close_fill_audit(
            dataset, folds, p3_curves_df, cost_bps=BASE_COST_BPS
        ),
    }
    (p5_dir / "ablation_cost_sensitivity.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def _finalize_p5_summary(
    p3_dir: Path,
    p4_data: dict[str, Any],
    p5_dir: Path,
    root: Path,
    cost_summary: dict[str, Any],
    fixed_start: dict[str, Any],
    vol_penalty: dict[str, Any],
    stage2: dict[str, Any],
) -> dict[str, Any]:
    p4_ddqn = p4_data["double_dqn"]
    p4_v1 = p4_data["dqn_v1_settings"]
    p4_overfit_df = pd.read_csv(p4_dir_path(root) / "overfitting_diagnostic.csv")
    p4_ddqn_gap = float(
        p4_overfit_df[p4_overfit_df["agent"] == "double_dqn"]["train_minus_test_gap"].mean()
    )
    p4_v1_gap = float(
        p4_overfit_df[p4_overfit_df["agent"] == "dqn_v1_settings"]["train_minus_test_gap"].mean()
    )

    # Record every P5 fold/seed evaluation cleanly in configurations ledger
    ledger = ConfigLedger()
    params = p4_data["manifest"]["fold1_frozen_hyperparams"]
    variants_for_ledger = [
        ("ablation_fixed_start", fixed_start, 10.0),
        ("ablation_cost_0bps", cost_summary["double_dqn_by_cost_bps"]["0bps"], 0.0),
        ("ablation_cost_5bps", cost_summary["double_dqn_by_cost_bps"]["5bps"], 5.0),
        ("ablation_cost_20bps", cost_summary["double_dqn_by_cost_bps"]["20bps"], 20.0),
        ("ablation_vol_penalty", vol_penalty, 10.0),
        ("ablation_stage2_pooled", stage2["niftybees_transfer"], 10.0),
    ]
    for strat_name, vdata, bps in variants_for_ledger:
        for row in vdata["overfitting_per_fold"]:
            for seed in RL_SEEDS:
                ledger.record(
                    phase="P5",
                    strategy=strat_name,
                    fold_id=int(row["fold_id"]),
                    test_year=int(row["test_year"]),
                    config_id=f"{strat_name}_seed{seed}",
                    params={**params, "cost_bps": bps},
                    val_metric_name="val_ann_return_fold_mean",
                    val_metric_value=float(row["val_ann_mean"]),
                    selected=True,
                )
    ledger.save_csv(p5_dir / "configurations_ledger.csv")

    p3_configs = int(len(pd.read_csv(p3_dir / "configurations_ledger.csv")))
    p4_configs = int(p4_data["manifest"]["p4_total_configs"])
    p5_configs = int(len(ledger.entries))

    def _row_from_variant(
        label: str, ablation_group: str, vd: dict[str, Any], gap: float
    ) -> dict[str, Any]:
        sp = vd["seed_spread"]
        bt = vd["bootstrap_20d_on_seed_mean_curve"]
        ex_b = bt["excess_ann_return"]
        return {
            "ablation": ablation_group,
            "variant": label,
            "cost_bps": float(vd.get("cost_bps", 10.0)),
            "ann_return_mean": float(sp["ann_return_mean"]),
            "ann_return_std": float(sp["ann_return_std"]),
            "excess_vs_em_mean": float(sp["excess_vs_exposure_matched_mean"]),
            "boot_excess_point": float(ex_b["point"]),
            "boot_excess_ci_low": float(ex_b["ci_low"]),
            "boot_excess_ci_high": float(ex_b["ci_high"]),
            "sharpe_rf_mean": float(sp["sharpe_rf_mean"]),
            "max_drawdown_mean": float(sp["max_drawdown_mean"]),
            "avg_exposure_mean": float(sp["avg_exposure_mean"]),
            "n_trades_mean": float(sp["n_trades_mean"]),
            "random_timing_pct": vd.get("random_timing_percentile"),
            "train_minus_test_gap": float(gap),
        }

    p4_ddqn_wrapped = {
        **p4_ddqn,
        "cost_bps": 10.0,
        "random_timing_percentile": p4_ddqn["random_timing_null"]["agent_percentile"],
    }
    p4_v1_wrapped = {
        **p4_v1,
        "cost_bps": 10.0,
        "random_timing_percentile": p4_v1["random_timing_null"]["agent_percentile"],
    }

    by_cost = cost_summary["double_dqn_by_cost_bps"]
    c0, c5, c20 = by_cost["0bps"], by_cost["5bps"], by_cost["20bps"]
    s2_tr = stage2["niftybees_transfer"]
    table_rows = [
        _row_from_variant(
            "Double DQN (Base: Random Window, 10 bps)",
            "baseline_rl",
            p4_ddqn_wrapped,
            p4_ddqn_gap,
        ),
        _row_from_variant("DQN (v1 settings, 10 bps)", "1_algo", p4_v1_wrapped, p4_v1_gap),
        _row_from_variant(
            "Double DQN (Fixed Chronological Start)",
            "2_episode_start",
            fixed_start,
            fixed_start["mean_train_minus_test_gap"],
        ),
        _row_from_variant(
            "Double DQN (0 bps cost)", "3_cost", c0, c0["mean_train_minus_test_gap"]
        ),
        _row_from_variant(
            "Double DQN (5 bps cost)", "3_cost", c5, c5["mean_train_minus_test_gap"]
        ),
        _row_from_variant(
            "Double DQN (20 bps cost)", "3_cost", c20, c20["mean_train_minus_test_gap"]
        ),
        _row_from_variant(
            "Double DQN (Vol Penalty lambda=5.0)",
            "4_reward",
            vol_penalty,
            vol_penalty["mean_train_minus_test_gap"],
        ),
        _row_from_variant(
            "Stage 2 Pooled (10 stocks -> NIFTYBEES)",
            "5_pooling",
            s2_tr,
            s2_tr["mean_train_minus_test_gap"],
        ),
    ]
    pd.DataFrame(table_rows).to_csv(p5_dir / "ablations_table.csv", index=False)

    summary_payload: dict[str, Any] = {
        "manifest": {
            "phase": "P5",
            "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(root),
            "package_version": __version__,
            "test_years": list(DEFAULT_TEST_YEARS),
            "rl_seeds": list(RL_SEEDS),
            "fold1_frozen_hyperparams": params,
            "p5_configs_tried": ledger.counts_by_strategy(),
            "p5_total_configs": p5_configs,
            "p3_plus_p4_plus_p5_total_configs": p3_configs + p4_configs + p5_configs,
        },
        "ablations_table": table_rows,
        "cost_sensitivity": cost_summary,
        "fixed_start": fixed_start,
        "vol_penalty": vol_penalty,
        "stage2_pooled": stage2,
    }
    out_json = p5_dir / "ablations_summary.json"
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    summary_payload["written_to"] = str(out_json)
    return summary_payload


def p4_dir_path(root: Path) -> Path:
    return root / "runs" / "p4"


def run_phase5_ablations(only: str = "all") -> dict[str, Any]:
    """Run all 5 Phase 5 ablations (or one named stage) using frozen Fold-1 hyperparams."""
    paths = load_paths()
    p3_dir = paths.runs_dir / "p3"
    p4_dir = paths.runs_dir / "p4"
    p5_dir = paths.runs_dir / "p5"
    p5_dir.mkdir(parents=True, exist_ok=True)

    params, p4_data = _load_frozen_p4_params(p4_dir / "agent_evaluation.json")
    ohlcv, rf_daily, _ = load_reconciled_data()
    dataset = build_trading_dataset(ohlcv, rf_daily)
    folds = make_walk_forward_folds(dataset, test_years=DEFAULT_TEST_YEARS)
    stitched_test_df = pd.concat([f.test_df for f in folds], ignore_index=True)
    p3_curves_df = pd.read_csv(p3_dir / "baselines_stitched_curves.csv")

    valid = {
        "all",
        "fixed_start",
        "cost_0",
        "cost_5",
        "cost_20",
        "cost_summary",
        "vol_penalty",
        "stage2_pooled",
        "finalize",
    }
    if only not in valid:
        raise ValueError(f"Unknown --only '{only}'. Valid choices: {sorted(valid)}")

    if only in ("all", "fixed_start"):
        _run_variant(
            "ablation_fixed_start",
            folds,
            params,
            cost_bps=BASE_COST_BPS,
            vol_penalty=0.0,
            fixed_start=True,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_fixed_start.json",
        )
    if only in ("all", "cost_0"):
        _run_variant(
            "ablation_cost_0bps",
            folds,
            params,
            cost_bps=0.0,
            vol_penalty=0.0,
            fixed_start=False,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_cost_0bps.json",
        )
    if only in ("all", "cost_5"):
        _run_variant(
            "ablation_cost_5bps",
            folds,
            params,
            cost_bps=5.0,
            vol_penalty=0.0,
            fixed_start=False,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_cost_5bps.json",
        )
    if only in ("all", "cost_20"):
        _run_variant(
            "ablation_cost_20bps",
            folds,
            params,
            cost_bps=20.0,
            vol_penalty=0.0,
            fixed_start=False,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_cost_20bps.json",
        )
    if only in ("all", "vol_penalty"):
        _run_variant(
            "ablation_vol_penalty",
            folds,
            params,
            cost_bps=BASE_COST_BPS,
            vol_penalty=DEFAULT_VOL_PENALTY_LAMBDA,
            fixed_start=False,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_vol_penalty.json",
        )
    if only in ("all", "stage2_pooled"):
        _run_stage2_pooled(
            folds,
            rf_daily,
            params,
            cost_bps=BASE_COST_BPS,
            stitched_test_df=stitched_test_df,
            out_file=p5_dir / "ablation_stage2_pooled.json",
        )

    if only == "cost_summary":
        return _build_cost_summary(folds, dataset, p3_curves_df, p4_data, p5_dir)

    if only in ("all", "finalize"):
        cost_summary = _build_cost_summary(folds, dataset, p3_curves_df, p4_data, p5_dir)
        fixed_start = json.loads((p5_dir / "ablation_fixed_start.json").read_text("utf-8"))
        vol_pen = json.loads((p5_dir / "ablation_vol_penalty.json").read_text("utf-8"))
        stage2 = json.loads((p5_dir / "ablation_stage2_pooled.json").read_text("utf-8"))
        return _finalize_p5_summary(
            p3_dir, p4_data, p5_dir, paths.root, cost_summary, fixed_start, vol_pen, stage2
        )

    return {"stage": only, "p5_dir": str(p5_dir)}
