"""Phase 4 walk-forward RL evaluation pipeline, Fold-1 grid search, and 6-week appendix."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finrl import __version__
from finrl.agents.dqn import DQNAgent, DQNConfig
from finrl.baselines.arima import fit_predict_arima_fold
from finrl.baselines.exposure_matched import exposure_matched_simulation
from finrl.baselines.random_timing import percentile_in_null, sample_random_timing_distribution
from finrl.baselines.rules import buy_and_hold_positions, cash_positions, sma200_positions
from finrl.config import load_paths
from finrl.data.features import FEATURE_COLS, build_trading_dataset
from finrl.data.fetch import load_reconciled_data
from finrl.data.splits import (
    DEFAULT_TEST_YEARS,
    FeatureScaler,
    WalkForwardFold,
    make_walk_forward_folds,
)
from finrl.env.costs import BASE_COST_BPS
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

RL_SEEDS: tuple[int, ...] = tuple(range(10))
SB3_SEEDS: tuple[int, ...] = (0, 1, 2)
FOLD1_GRID: tuple[dict[str, float], ...] = tuple(
    {"lr": lr, "gamma": g, "tau": t}
    for lr, g, t in product((5e-4, 1e-3), (0.95, 0.99), (0.005, 0.01, 0.02))
)


def _git_commit(root: Path) -> str:
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return f"{rev}{'-dirty' if dirty else ''}" if rev else "unknown"


def _make_dqn_config(
    agent_kind: str,
    lr: float,
    gamma: float,
    tau: float,
    obs_dim: int = 10,
    n_actions: int = 2,
) -> DQNConfig:
    if agent_kind == "double_dqn":
        return DQNConfig(
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_dim=64,
            lr=lr,
            gamma=gamma,
            batch_size=64,
            buffer_capacity=20_000,
            min_buffer_size=256,
            double_dqn=True,
            loss_type="huber",
            huber_delta=1.0,
            grad_clip_norm=10.0,
            target_update_mode="soft",
            tau=tau,
            train_freq=2,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_steps=10_000,
        )
    if agent_kind == "dqn_v1_settings":
        return DQNConfig(
            obs_dim=obs_dim,
            n_actions=n_actions,
            hidden_dim=64,
            lr=1e-3,
            gamma=0.99,
            batch_size=64,
            buffer_capacity=20_000,
            min_buffer_size=256,
            double_dqn=False,
            loss_type="mse",
            grad_clip_norm=None,
            target_update_mode="hard",
            target_update_every=500,
            train_freq=2,
            eps_start=1.0,
            eps_end=0.05,
            eps_decay_steps=10_000,
        )
    raise ValueError(f"Unknown agent_kind: {agent_kind}")


def _train_one_agent_on_fold(
    fold: WalkForwardFold,
    cfg: DQNConfig,
    seed: int,
    n_episodes: int,
    eval_every_episodes: int,
    cost_bps: float,
) -> tuple[DQNAgent, float, float, SimulationResult]:
    """Train `DQNAgent` on 252-day random windows, select best val checkpoint, return sims."""
    train_env = TradingEnv(
        fold.train_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=True,
        window_length=252,
        random_start_position=True,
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

    for ep in range(1, n_episodes + 1):
        obs, _ = train_env.reset(seed=seed * 10_000 + ep)
        while True:
            eps = agent.current_epsilon()
            action = agent.select_action(obs, epsilon=eps)
            next_obs, reward, terminated, truncated, _ = train_env.step(action)
            agent.observe_and_learn(obs, action, reward, next_obs, terminated=terminated)
            obs = next_obs
            if terminated or truncated:
                break

        if ep % eval_every_episodes == 0 or ep == n_episodes:
            val_sim = evaluate_policy_on_env(
                val_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
            )
            val_ret = annualized_return_from_log(val_sim.step_log_returns)
            if val_ret >= best_val_ret:
                best_val_ret = val_ret
                best_weights = agent.get_weights()

    agent.set_weights(best_weights)
    train_greedy_sim = evaluate_policy_on_env(
        train_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    train_ann = annualized_return_from_log(train_greedy_sim.step_log_returns)
    test_sim = evaluate_policy_on_env(
        test_eval_env, lambda s: agent.select_action(s, epsilon=0.0)
    )
    return agent, train_ann, best_val_ret, test_sim


def _fold1_grid_worker(
    task: tuple[WalkForwardFold, dict[str, float], float, int],
) -> dict[str, Any]:
    fold1, params, cost_bps, seed = task
    cfg = _make_dqn_config(
        "double_dqn", lr=params["lr"], gamma=params["gamma"], tau=params["tau"]
    )
    _, _, val_ret, _ = _train_one_agent_on_fold(
        fold=fold1,
        cfg=cfg,
        seed=seed,
        n_episodes=40,
        eval_every_episodes=10,
        cost_bps=cost_bps,
    )
    return {"params": params, "val_ann_return": float(val_ret)}


def _rl_fold_seed_worker(
    task: tuple[WalkForwardFold, str, int, dict[str, float], float],
) -> dict[str, Any]:
    fold, agent_kind, seed, params, cost_bps = task
    cfg = _make_dqn_config(
        agent_kind, lr=params["lr"], gamma=params["gamma"], tau=params["tau"]
    )
    _, train_ann, val_ann, test_sim = _train_one_agent_on_fold(
        fold=fold,
        cfg=cfg,
        seed=seed,
        n_episodes=60,
        eval_every_episodes=10,
        cost_bps=cost_bps,
    )
    em_sim = exposure_matched_simulation(fold.test_df, test_sim.avg_exposure, cost_bps=cost_bps)
    return {
        "agent_kind": agent_kind,
        "fold_id": fold.fold_id,
        "test_year": fold.test_year,
        "seed": seed,
        "train_ann": float(train_ann),
        "val_ann": float(val_ann),
        "test_ann": annualized_return_from_log(test_sim.step_log_returns),
        "test_sim": test_sim,
        "em_sim": em_sim,
    }


def _sb3_fold_seed_worker(task: tuple[WalkForwardFold, int, float]) -> dict[str, Any]:
    import torch
    from stable_baselines3 import DQN as SB3_DQN

    torch.set_num_threads(1)
    fold, seed, cost_bps = task
    train_env = TradingEnv(
        fold.train_df,
        scaler=fold.scaler,
        cost_bps=cost_bps,
        random_window=True,
        window_length=252,
        random_start_position=True,
    )
    val_env = TradingEnv(fold.val_df, scaler=fold.scaler, cost_bps=cost_bps, random_window=False)
    test_env = TradingEnv(fold.test_df, scaler=fold.scaler, cost_bps=cost_bps, random_window=False)

    train_env.reset(seed=seed)
    model = SB3_DQN(
        "MlpPolicy",
        train_env,
        learning_rate=1e-3,
        buffer_size=20_000,
        learning_starts=256,
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=250,
        exploration_fraction=0.5,
        exploration_final_eps=0.05,
        policy_kwargs={"net_arch": [64, 64]},
        seed=seed,
        device="cpu",
        verbose=0,
    )

    def fast_greedy(obs: np.ndarray[Any, np.dtype[np.float64]]) -> int:
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            q = model.q_net(t)
            return int(torch.argmax(q, dim=1).item())

    best_val = -float("inf")
    best_state: dict[str, Any] | None = None
    for _ in range(3):
        model.learn(total_timesteps=5_000, reset_num_timesteps=False, progress_bar=False)
        val_sim = evaluate_policy_on_env(val_env, fast_greedy)
        val_ret = annualized_return_from_log(val_sim.step_log_returns)
        if val_ret >= best_val:
            best_val = val_ret
            best_state = {k: v.clone() for k, v in model.policy.state_dict().items()}

    if best_state is not None:
        model.policy.load_state_dict(best_state)

    test_sim = evaluate_policy_on_env(test_env, fast_greedy)
    em_sim = exposure_matched_simulation(fold.test_df, test_sim.avg_exposure, cost_bps=cost_bps)
    return {
        "fold_id": fold.fold_id,
        "test_year": fold.test_year,
        "seed": seed,
        "val_ann": float(best_val),
        "test_sim": test_sim,
        "em_sim": em_sim,
    }


def _run_6wk_appendix(
    paths_root: Path,
    rf_daily: pd.Series,
    best_params: dict[str, float],
    cost_bps: float,
) -> dict[str, Any]:
    """Rerun the original 6-week NIFTY100 (^CNX100) window through the corrected simulator.

    Principle 4: plain period returns ONLY (`allow_annualize=False`), no annualized numbers.
    """
    cnx_path = paths_root / "data" / "raw" / "cnx100_yahoo.csv"
    cnx = pd.read_csv(cnx_path, parse_dates=["Date"])
    ds = build_trading_dataset(cnx, rf_daily)

    win_start = pd.Timestamp("2026-06-12")
    win_end = pd.Timestamp("2026-07-24")
    train_df = ds[ds["exit_date"] < win_start].reset_index(drop=True)
    test_df = ds[(ds["Date"] >= win_start) & (ds["Date"] <= win_end)].reset_index(drop=True)
    if len(train_df) < 200 or len(test_df) < 20:
        raise ValueError(
            f"Insufficient ^CNX100 rows for 6-week appendix: "
            f"train={len(train_df)}, test={len(test_df)}"
        )

    scaler = FeatureScaler.fit(train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    bh_sim = simulate_positions(test_df, buy_and_hold_positions(test_df), cost_bps=cost_bps)
    ca_sim = simulate_positions(test_df, cash_positions(test_df), cost_bps=cost_bps)
    sma_sim = simulate_positions(test_df, sma200_positions(test_df), cost_bps=cost_bps)

    # Corrected-timing ARIMA(2,0,2)
    dummy_fold = WalkForwardFold(
        fold_id=0,
        test_year=2026,
        val_year=2026,
        train_df=train_df,
        val_df=train_df.iloc[-60:].reset_index(drop=True),
        test_df=test_df,
        scaler=scaler,
        purged_train_rows=0,
        purged_val_rows=0,
    )
    ar_pos, _ = fit_predict_arima_fold(dummy_fold, full_dataset=ds, order=(2, 0, 2))
    ar_sim = simulate_positions(test_df, ar_pos, cost_bps=cost_bps)

    # Double DQN 5-seed average plain period return
    cfg = _make_dqn_config(
        "double_dqn",
        lr=best_params["lr"],
        gamma=best_params["gamma"],
        tau=best_params["tau"],
    )
    ddqn_period_rets: list[float] = []
    ddqn_exposures: list[float] = []
    ddqn_trades: list[int] = []
    ddqn_mdds: list[float] = []
    for s in range(5):
        train_env = TradingEnv(
            train_df,
            scaler=scaler,
            cost_bps=cost_bps,
            random_window=True,
            window_length=200,
            random_start_position=True,
        )
        test_env = TradingEnv(test_df, scaler=scaler, cost_bps=cost_bps, random_window=False)
        agent = DQNAgent(cfg, seed=s)
        for ep in range(1, 31):
            obs, _ = train_env.reset(seed=s * 1000 + ep)
            while True:
                a = agent.select_action(obs, epsilon=agent.current_epsilon())
                nobs, r, term, trunc, _ = train_env.step(a)
                agent.observe_and_learn(obs, a, r, nobs, terminated=term)
                obs = nobs
                if term or trunc:
                    break
        def _greedy_6wk(
            obs_vec: np.ndarray[Any, np.dtype[np.float64]],
            trained_agent: DQNAgent = agent,
        ) -> int:
            return trained_agent.select_action(obs_vec, epsilon=0.0)

        sim = evaluate_policy_on_env(test_env, _greedy_6wk)
        m = compute_strategy_metrics(sim, buy_hold=bh_sim, allow_annualize=False)
        ddqn_period_rets.append(float(m["period_return"]))
        ddqn_exposures.append(float(m["avg_exposure"]))
        ddqn_trades.append(int(m["n_trades"]))
        ddqn_mdds.append(float(m["max_drawdown"]))

    em_ddqn = exposure_matched_simulation(
        test_df, float(np.mean(ddqn_exposures)), cost_bps=cost_bps
    )
    em_m = compute_strategy_metrics(em_ddqn, buy_hold=bh_sim, allow_annualize=False)

    strategies: dict[str, Any] = {}
    for name, sim in (
        ("buy_and_hold", bh_sim),
        ("cash", ca_sim),
        ("sma_200", sma_sim),
        ("arima_2_0_2", ar_sim),
        ("exposure_matched_to_ddqn", em_ddqn),
    ):
        strategies[name] = compute_strategy_metrics(sim, buy_hold=bh_sim, allow_annualize=False)

    strategies["double_dqn_5seed_mean"] = {
        "n_days": len(test_df),
        "annualized": False,
        "period_return_mean": float(np.mean(ddqn_period_rets)),
        "period_return_min": float(np.min(ddqn_period_rets)),
        "period_return_max": float(np.max(ddqn_period_rets)),
        "excess_vs_buy_hold_period": float(np.mean(ddqn_period_rets))
        - float(strategies["buy_and_hold"]["period_return"]),
        "excess_vs_exposure_matched_period": float(np.mean(ddqn_period_rets))
        - float(em_m["period_return"]),
        "max_drawdown_mean": float(np.mean(ddqn_mdds)),
        "avg_exposure_mean": float(np.mean(ddqn_exposures)),
        "n_trades_mean": float(np.mean(ddqn_trades)),
    }

    return {
        "window_start": str(test_df["Date"].iloc[0].date()),
        "window_end": str(test_df["Date"].iloc[-1].date()),
        "n_days": int(len(test_df)),
        "cost_bps": cost_bps,
        "note": (
            "Corrected next-open simulator; Principle 4 enforced "
            "(no annualized short-window metrics)."
        ),
        "strategies": strategies,
    }


def _aggregate_agent_seeds(
    records: list[dict[str, Any]],
    folds: list[WalkForwardFold],
    seeds: tuple[int, ...],
    bh_stitched: SimulationResult,
    p3_summary: dict[str, Any],
    stitched_test_df: pd.DataFrame,
    cost_bps: float,
) -> dict[str, Any]:
    by_seed_fold: dict[tuple[int, int], dict[str, Any]] = {
        (int(r["seed"]), int(r["test_year"])): r for r in records
    }
    seed_metrics: list[dict[str, Any]] = []
    seed_stitched: dict[int, SimulationResult] = {}
    seed_em_stitched: dict[int, SimulationResult] = {}

    for s in seeds:
        sims = [by_seed_fold[(s, f.test_year)]["test_sim"] for f in folds]
        ems = [by_seed_fold[(s, f.test_year)]["em_sim"] for f in folds]
        st = stitch_simulations(sims)
        em_st = stitch_simulations(ems)
        seed_stitched[s] = st
        seed_em_stitched[s] = em_st
        m = compute_strategy_metrics(st, buy_hold=bh_stitched, exposure_matched=em_st)
        seed_metrics.append({"seed": s, **m})

    # Seed-mean daily log return curve (for 20-day block bootstrap CI without mixing seed spread)
    ret_matrix = np.vstack([seed_stitched[s].step_log_returns for s in seeds])
    em_ret_matrix = np.vstack([seed_em_stitched[s].step_log_returns for s in seeds])
    mean_daily_ret = np.mean(ret_matrix, axis=0)
    mean_em_daily_ret = np.mean(em_ret_matrix, axis=0)

    boot = block_bootstrap_return_ci(
        mean_daily_ret,
        benchmark_log_returns=mean_em_daily_ret,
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
    costs = [float(m["total_cost_paid"]) for m in seed_metrics]

    mean_exp = float(np.mean(exps))
    mean_trades = int(round(float(np.mean(trades))))
    rt = sample_random_timing_distribution(
        stitched_test_df,
        target_exposure=mean_exp,
        target_n_trades=mean_trades,
        cost_bps=cost_bps,
        n_paths=1_000,
        seed=9001,
    )
    mean_seed_ann = float(np.mean(ann_rets))
    rt_pct = percentile_in_null(mean_seed_ann, rt["ann_returns"])

    # Share of seeds beating each P3 baseline on annualized return
    beat_shares: dict[str, dict[str, Any]] = {}
    for bname, bmetrics in p3_summary.items():
        if bmetrics.get("ann_return") is None or bname == "random_timing_1000_ref":
            continue
        b_ret = float(bmetrics["ann_return"])
        wins = sum(1 for r in ann_rets if r > b_ret)
        beat_shares[bname] = {
            "baseline_ann_return": b_ret,
            "seeds_beating": wins,
            "total_seeds": len(seeds),
            "share": wins / float(len(seeds)),
        }

    # Per-year seed mean and spread
    per_year: list[dict[str, Any]] = []
    for f in folds:
        yr = f.test_year
        yr_rets = [
            annualized_return_from_log(by_seed_fold[(s, yr)]["test_sim"].step_log_returns)
            for s in seeds
        ]
        yr_em_rets = [
            annualized_return_from_log(by_seed_fold[(s, yr)]["em_sim"].step_log_returns)
            for s in seeds
        ]
        yr_exps = [float(by_seed_fold[(s, yr)]["test_sim"].avg_exposure) for s in seeds]
        per_year.append(
            {
                "year": yr,
                "ann_return_mean": float(np.mean(yr_rets)),
                "ann_return_std": float(np.std(yr_rets, ddof=1)) if len(seeds) > 1 else 0.0,
                "ann_return_min": float(np.min(yr_rets)),
                "ann_return_max": float(np.max(yr_rets)),
                "exposure_matched_ann_return_mean": float(np.mean(yr_em_rets)),
                "excess_vs_em_mean": float(np.mean(np.array(yr_rets) - np.array(yr_em_rets))),
                "avg_exposure_mean": float(np.mean(yr_exps)),
            }
        )

    return {
        "n_seeds": len(seeds),
        "seed_spread": {
            "ann_return_mean": mean_seed_ann,
            "ann_return_std": float(np.std(ann_rets, ddof=1)) if len(seeds) > 1 else 0.0,
            "ann_return_min": float(np.min(ann_rets)),
            "ann_return_max": float(np.max(ann_rets)),
            "excess_vs_buy_hold_mean": float(np.mean(ex_bh)),
            "excess_vs_exposure_matched_mean": float(np.mean(ex_em)),
            "excess_vs_exposure_matched_std": (
                float(np.std(ex_em, ddof=1)) if len(seeds) > 1 else 0.0
            ),
            "excess_vs_exposure_matched_min": float(np.min(ex_em)),
            "excess_vs_exposure_matched_max": float(np.max(ex_em)),
            "ann_vol_mean": float(np.mean(vols)),
            "sharpe_rf_mean": float(np.mean(sharpes)),
            "max_drawdown_mean": float(np.mean(mdds)),
            "avg_exposure_mean": mean_exp,
            "n_trades_mean": float(np.mean(trades)),
            "total_cost_paid_mean": float(np.mean(costs)),
        },
        "bootstrap_20d_on_seed_mean_curve": boot,
        "random_timing_null": {
            "n_paths": 1_000,
            "agent_percentile": rt_pct,
            "null_summary": rt["summary"],
            "null_ann_returns_sample": [float(x) for x in rt["ann_returns"][:200]],
        },
        "beat_baseline_shares": beat_shares,
        "per_year": per_year,
        "per_seed": seed_metrics,
        "seed_stitched": seed_stitched,
        "seed_em_stitched": seed_em_stitched,
    }


def run_phase4_evaluation(
    cost_bps: float = BASE_COST_BPS,
    test_years: tuple[int, ...] = DEFAULT_TEST_YEARS,
    rl_seeds: tuple[int, ...] = RL_SEEDS,
    sb3_seeds: tuple[int, ...] = SB3_SEEDS,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Phase 4 walk-forward RL evaluation using frozen Phase 3 baselines."""
    paths = load_paths()
    p3_dir = paths.runs_dir / "p3"
    p3_summary_path = p3_dir / "baselines_summary.json"
    p3_ledger_path = p3_dir / "configurations_ledger.csv"
    if not p3_summary_path.is_file():
        raise FileNotFoundError(
            "Phase 3 baselines must be run and frozen before Phase 4 (`finrl baselines`)."
        )

    p3_data = json.loads(p3_summary_path.read_text(encoding="utf-8"))
    p3_summary = p3_data["baselines_summary"]

    target_dir = out_dir or (paths.runs_dir / "p4")
    target_dir.mkdir(parents=True, exist_ok=True)

    ohlcv, rf_daily, raw_manifest = load_reconciled_data()
    dataset = build_trading_dataset(ohlcv, rf_daily)
    folds = make_walk_forward_folds(dataset, test_years=test_years)
    stitched_test_df = pd.concat([f.test_df for f in folds], ignore_index=True)

    # Buy & Hold stitched reference
    bh_yearly = [
        simulate_positions(f.test_df, buy_and_hold_positions(f.test_df), cost_bps=cost_bps)
        for f in folds
    ]
    bh_stitched = stitch_simulations(bh_yearly)

    ledger = ConfigLedger()
    workers = min(6, os.cpu_count() or 4)

    # 1. Fold 1 validation-only hyperparameter grid (12 configs)
    fold1_tasks = [(folds[0], p, cost_bps, 0) for p in FOLD1_GRID]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        grid_results = list(pool.map(_fold1_grid_worker, fold1_tasks))

    best_grid_idx = int(np.argmax([r["val_ann_return"] for r in grid_results]))
    best_params = dict(grid_results[best_grid_idx]["params"])
    for i, r in enumerate(grid_results):
        p = r["params"]
        ledger.record(
            phase="P4",
            strategy="double_dqn_fold1_grid",
            fold_id=1,
            test_year=folds[0].test_year,
            config_id=f"ddqn_lr{p['lr']}_g{p['gamma']}_tau{p['tau']}",
            params=p,
            val_metric_name="val_ann_return",
            val_metric_value=r["val_ann_return"],
            selected=(i == best_grid_idx),
        )

    # 2. Full 9 folds x 10 seeds for Double DQN & DQN (v1 settings)
    rl_tasks: list[tuple[WalkForwardFold, str, int, dict[str, float], float]] = []
    for agent_kind in ("double_dqn", "dqn_v1_settings"):
        for f in folds:
            for s in rl_seeds:
                p_used = (
                    best_params
                    if agent_kind == "double_dqn"
                    else {"lr": 1e-3, "gamma": 0.99, "tau": 1.0}
                )
                rl_tasks.append((f, agent_kind, s, p_used, cost_bps))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        rl_records = list(pool.map(_rl_fold_seed_worker, rl_tasks))

    for rec in rl_records:
        p_rec = (
            best_params
            if rec["agent_kind"] == "double_dqn"
            else {"lr": 1e-3, "gamma": 0.99}
        )
        ledger.record(
            phase="P4",
            strategy=str(rec["agent_kind"]),
            fold_id=int(rec["fold_id"]),
            test_year=int(rec["test_year"]),
            config_id=f"{rec['agent_kind']}_seed{rec['seed']}",
            params=p_rec,
            val_metric_name="val_ann_return",
            val_metric_value=float(rec["val_ann"]),
            selected=True,
        )

    # 3. SB3 DQN cross-check across 9 folds x 3 seeds
    sb3_tasks = [(f, s, cost_bps) for f in folds for s in sb3_seeds]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        sb3_records = list(pool.map(_sb3_fold_seed_worker, sb3_tasks))

    for rec in sb3_records:
        ledger.record(
            phase="P4",
            strategy="sb3_dqn_crosscheck",
            fold_id=int(rec["fold_id"]),
            test_year=int(rec["test_year"]),
            config_id=f"sb3_seed{rec['seed']}",
            params={"lr": 1e-3, "gamma": 0.99},
            val_metric_name="val_ann_return",
            val_metric_value=float(rec["val_ann"]),
            selected=True,
        )

    # 4. Aggregate each agent across seeds
    ddqn_recs = [r for r in rl_records if r["agent_kind"] == "double_dqn"]
    v1_recs = [r for r in rl_records if r["agent_kind"] == "dqn_v1_settings"]

    ddqn_agg = _aggregate_agent_seeds(
        ddqn_recs, folds, rl_seeds, bh_stitched, p3_summary, stitched_test_df, cost_bps
    )
    v1_agg = _aggregate_agent_seeds(
        v1_recs, folds, rl_seeds, bh_stitched, p3_summary, stitched_test_df, cost_bps
    )
    sb3_agg = _aggregate_agent_seeds(
        sb3_records, folds, sb3_seeds, bh_stitched, p3_summary, stitched_test_df, cost_bps
    )

    # 5. Overfitting diagnostic (train vs val vs test per fold)
    overfit_rows: list[dict[str, Any]] = []
    for agent_kind, recs in (("double_dqn", ddqn_recs), ("dqn_v1_settings", v1_recs)):
        for f in folds:
            sub = [r for r in recs if r["test_year"] == f.test_year]
            tr = float(np.mean([r["train_ann"] for r in sub]))
            va = float(np.mean([r["val_ann"] for r in sub]))
            te = float(np.mean([r["test_ann"] for r in sub]))
            overfit_rows.append(
                {
                    "agent": agent_kind,
                    "fold_id": f.fold_id,
                    "test_year": f.test_year,
                    "train_ann_return_mean": tr,
                    "val_ann_return_mean": va,
                    "test_ann_return_mean": te,
                    "train_minus_test_gap": tr - te,
                }
            )
    pd.DataFrame(overfit_rows).to_csv(target_dir / "overfitting_diagnostic.csv", index=False)

    # 6. Stitched curves CSV (for plotting Double DQN mean + min/max band & Exposure-Matched)
    ddqn_eq_mat = np.vstack([ddqn_agg["seed_stitched"][s].equity[1:] for s in rl_seeds])
    ddqn_em_mat = np.vstack([ddqn_agg["seed_em_stitched"][s].equity[1:] for s in rl_seeds])
    v1_eq_mat = np.vstack([v1_agg["seed_stitched"][s].equity[1:] for s in rl_seeds])
    sb3_eq_mat = np.vstack([sb3_agg["seed_stitched"][s].equity[1:] for s in sb3_seeds])

    curves_df = pd.DataFrame(
        {
            "Date": stitched_test_df["Date"],
            "equity_double_dqn_mean": np.mean(ddqn_eq_mat, axis=0),
            "equity_double_dqn_min": np.min(ddqn_eq_mat, axis=0),
            "equity_double_dqn_max": np.max(ddqn_eq_mat, axis=0),
            "equity_ddqn_exposure_matched_mean": np.mean(ddqn_em_mat, axis=0),
            "equity_dqn_v1_mean": np.mean(v1_eq_mat, axis=0),
            "equity_sb3_mean": np.mean(sb3_eq_mat, axis=0),
        }
    )
    curves_df.to_csv(target_dir / "stitched_agent_curves.csv", index=False)

    # Per-year agent CSV
    per_year_rows: list[dict[str, Any]] = []
    for agent_name, agg in (
        ("double_dqn", ddqn_agg),
        ("dqn_v1_settings", v1_agg),
        ("sb3_dqn_crosscheck", sb3_agg),
    ):
        for row in agg["per_year"]:
            per_year_rows.append({"agent": agent_name, **row})
    pd.DataFrame(per_year_rows).to_csv(target_dir / "per_year_agent.csv", index=False)

    # 7. FinSearch 6-week NIFTY100 appendix
    appendix = _run_6wk_appendix(paths.root, rf_daily, best_params, cost_bps)
    (target_dir / "appendix_6wk_nifty100.json").write_text(
        json.dumps(appendix, indent=2), encoding="utf-8"
    )

    # 8. Persist P4 + combined configurations ledger
    ledger.save_csv(target_dir / "configurations_ledger.csv")
    p3_ledger_rows = pd.read_csv(p3_ledger_path) if p3_ledger_path.is_file() else pd.DataFrame()
    combined_total_configs = int(len(p3_ledger_rows) + len(ledger.entries))

    # Strip non-JSON SimulationResult objects before serializing summary
    def _clean_agg(agg: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in agg.items() if k not in ("seed_stitched", "seed_em_stitched")}

    payload: dict[str, Any] = {
        "manifest": {
            "phase": "P4",
            "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(paths.root),
            "package_version": __version__,
            "python": sys.version.split()[0],
            "cost_bps": cost_bps,
            "test_years": list(test_years),
            "n_test_days": int(len(stitched_test_df)),
            "rl_seeds": list(rl_seeds),
            "sb3_seeds": list(sb3_seeds),
            "fold1_frozen_hyperparams": best_params,
            "fold1_grid_size": len(FOLD1_GRID),
            "raw_data_hashes": {
                k: v["sha256"] for k, v in (raw_manifest.get("files") or {}).items()
            },
            "p4_configs_tried": ledger.counts_by_strategy(),
            "p4_total_configs": len(ledger.entries),
            "p3_plus_p4_total_configs": combined_total_configs,
        },
        "double_dqn": _clean_agg(ddqn_agg),
        "dqn_v1_settings": _clean_agg(v1_agg),
        "sb3_dqn_crosscheck": _clean_agg(sb3_agg),
        "overfitting_diagnostic": overfit_rows,
        "appendix_6wk_nifty100": appendix,
    }
    out_json = target_dir / "agent_evaluation.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["written_to"] = str(out_json)
    return payload
