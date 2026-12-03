"""Phase 3 walk-forward baseline evaluation pipeline (all 9 baselines, frozen before RL)."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from finrl import __version__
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
    detect_tree_backend,
    fit_predict_tree_fold,
    summarize_importance_stability,
)
from finrl.config import load_paths
from finrl.data.features import build_trading_dataset
from finrl.data.fetch import load_reconciled_data
from finrl.data.splits import DEFAULT_TEST_YEARS, make_walk_forward_folds
from finrl.env.costs import BASE_COST_BPS
from finrl.env.trading_env import SimulationResult, simulate_positions
from finrl.eval.bootstrap import block_bootstrap_return_ci
from finrl.eval.leakage import run_all_five_leakage_checks
from finrl.eval.ledger import ConfigLedger
from finrl.eval.metrics import (
    annualized_return_from_log,
    compute_strategy_metrics,
    metrics_by_year,
    stitch_simulations,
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


def run_phase3_baselines(
    cost_bps: float = BASE_COST_BPS,
    test_years: tuple[int, ...] = DEFAULT_TEST_YEARS,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run all 9 baselines across expanding walk-forward folds and freeze results under runs/p3/."""
    paths = load_paths()
    target_dir = out_dir or (paths.runs_dir / "p3")
    target_dir.mkdir(parents=True, exist_ok=True)

    ohlcv, rf_daily, raw_manifest = load_reconciled_data()
    dataset = build_trading_dataset(ohlcv, rf_daily)
    folds = make_walk_forward_folds(dataset, test_years=test_years)

    backend = detect_tree_backend()
    ledger = ConfigLedger()

    # 1. Run all 5 leakage checks FIRST
    leakage_report = run_all_five_leakage_checks(ohlcv, folds, backend=backend)
    if not leakage_report["all_passed"]:
        raise RuntimeError(f"Leakage checks failed: {leakage_report}")

    # 2. Evaluate deterministic rules + supervised models + ARIMA per fold
    per_strategy_yearly: dict[str, dict[int, SimulationResult]] = {
        "buy_and_hold": {},
        "cash": {},
        "sma_200": {},
        "momentum_12m": {},
        "logistic_regression": {},
        "arima_2_0_2": {},
        "gradient_boosted_tree": {},
    }
    lr_fold_infos: list[dict[str, Any]] = []
    arima_fold_infos: list[dict[str, Any]] = []
    tree_fold_infos: list[dict[str, Any]] = []

    for fold in folds:
        tdf = fold.test_df
        yr = fold.test_year

        per_strategy_yearly["buy_and_hold"][yr] = simulate_positions(
            tdf, buy_and_hold_positions(tdf), cost_bps=cost_bps
        )
        per_strategy_yearly["cash"][yr] = simulate_positions(
            tdf, cash_positions(tdf), cost_bps=cost_bps
        )
        per_strategy_yearly["sma_200"][yr] = simulate_positions(
            tdf, sma200_positions(tdf), cost_bps=cost_bps
        )
        per_strategy_yearly["momentum_12m"][yr] = simulate_positions(
            tdf, momentum_12m_positions(tdf), cost_bps=cost_bps
        )

        # Record fixed rules in ledger (1 config each per fold)
        for rule_name in ("buy_and_hold", "cash", "sma_200", "momentum_12m"):
            ledger.record(
                phase="P3",
                strategy=rule_name,
                fold_id=fold.fold_id,
                test_year=yr,
                config_id=f"{rule_name}_fixed",
                params={},
                val_metric_name="fixed_rule",
                val_metric_value=0.0,
                selected=True,
            )

        lr_pos, lr_info = fit_predict_logistic_fold(fold, ledger=ledger, phase="P3")
        per_strategy_yearly["logistic_regression"][yr] = simulate_positions(
            tdf, lr_pos, cost_bps=cost_bps
        )
        lr_fold_infos.append({"year": yr, **lr_info})

        ar_pos, ar_info = fit_predict_arima_fold(
            fold, full_dataset=dataset, order=(2, 0, 2), ledger=ledger, phase="P3"
        )
        per_strategy_yearly["arima_2_0_2"][yr] = simulate_positions(
            tdf, ar_pos, cost_bps=cost_bps
        )
        arima_fold_infos.append({"year": yr, **ar_info})

        tr_pos, tr_info = fit_predict_tree_fold(
            fold,
            ledger=ledger,
            phase="P3",
            grid=DEFAULT_TREE_GRID,
            seed=42 + fold.fold_id,
            backend=backend,
        )
        per_strategy_yearly["gradient_boosted_tree"][yr] = simulate_positions(
            tdf, tr_pos, cost_bps=cost_bps
        )
        tree_fold_infos.append({"year": yr, **tr_info})

    # 3. Stitch 9 yearly test folds into continuous OOS curves
    stitched: dict[str, SimulationResult] = {
        name: stitch_simulations([per_strategy_yearly[name][f.test_year] for f in folds])
        for name in per_strategy_yearly
    }
    stitched_test_df = pd.concat([f.test_df for f in folds], ignore_index=True)
    bh_stitched = stitched["buy_and_hold"]

    # 4. Compute exposure-matched benchmark for each active baseline (fold-by-fold exposure)
    #    plus random-timing (1,000 paths) null distribution for each active baseline!
    summary_rows: dict[str, dict[str, Any]] = {}
    per_year_rows: list[dict[str, Any]] = []

    for name, sim in stitched.items():
        em_yearly = [
            exposure_matched_simulation(
                f.test_df,
                per_strategy_yearly[name][f.test_year].avg_exposure,
                cost_bps=cost_bps,
            )
            for f in folds
        ]
        em_stitched = stitch_simulations(em_yearly)
        m = compute_strategy_metrics(sim, buy_hold=bh_stitched, exposure_matched=em_stitched)
        boot = block_bootstrap_return_ci(
            sim.step_log_returns,
            benchmark_log_returns=em_stitched.step_log_returns,
            block_size=20,
            n_boot=2_000,
            seed=2026,
        )

        rt_percentile: float | None = None
        rt_summary: dict[str, float] | None = None
        if name not in ("buy_and_hold", "cash"):
            rt = sample_random_timing_distribution(
                stitched_test_df,
                target_exposure=sim.avg_exposure,
                target_n_trades=sim.n_trades,
                cost_bps=cost_bps,
                n_paths=1_000,
                seed=7000 + abs(hash(name)) % 1000,
            )
            rt_percentile = percentile_in_null(
                annualized_return_from_log(sim.step_log_returns), rt["ann_returns"]
            )
            rt_summary = rt["summary"]

        summary_rows[name] = {
            **m,
            "bootstrap_20d": boot,
            "exposure_matched_ann_return": annualized_return_from_log(em_stitched.step_log_returns),
            "random_timing_percentile": rt_percentile,
            "random_timing_null": rt_summary,
        }
        yearly = metrics_by_year(per_strategy_yearly[name], per_strategy_yearly["buy_and_hold"])
        for yr_row in yearly:
            per_year_rows.append({"strategy": name, **yr_row})

    # Also explicitly add standalone Exposure-Matched (50% reference) & Random-Timing (50% ref)
    # so all 9 named baselines appear directly in the frozen P3 table
    em_50_yearly = [
        exposure_matched_simulation(f.test_df, 0.5, cost_bps=cost_bps) for f in folds
    ]
    em_50 = stitch_simulations(em_50_yearly)
    summary_rows["exposure_matched_50pct_ref"] = {
        **compute_strategy_metrics(em_50, buy_hold=bh_stitched, exposure_matched=em_50),
        "bootstrap_20d": block_bootstrap_return_ci(
            em_50.step_log_returns,
            benchmark_log_returns=bh_stitched.step_log_returns,
            block_size=20,
            n_boot=2_000,
            seed=2026,
        ),
        "note": "Reference 50% constant exposure; agent-matched exposure computed per fold in P4",
    }

    rt_tree_sim = stitched["gradient_boosted_tree"]
    rt_50 = sample_random_timing_distribution(
        stitched_test_df,
        target_exposure=rt_tree_sim.avg_exposure,
        target_n_trades=rt_tree_sim.n_trades,
        cost_bps=cost_bps,
        n_paths=1_000,
        seed=8888,
    )
    summary_rows["random_timing_1000_ref"] = {
        "n_days": len(stitched_test_df),
        "annualized": True,
        "ann_return": rt_50["summary"]["ann_return_mean"],
        "ann_return_std_across_paths": rt_50["summary"]["ann_return_std"],
        "ann_return_p05": rt_50["summary"]["ann_return_p05"],
        "ann_return_p50": rt_50["summary"]["ann_return_p50"],
        "ann_return_p95": rt_50["summary"]["ann_return_p95"],
        "sharpe_rf": rt_50["summary"]["sharpe_mean"],
        "avg_exposure": rt_50["achieved_mean_exposure"],
        "n_trades": round(rt_50["achieved_mean_trades"], 1),
        "note": "1,000 Markov paths matched to tree baseline exposure/trades; P4 matches RL agent",
    }

    tree_importance = summarize_importance_stability(tree_fold_infos)

    # 5. Persist frozen P3 artifacts
    ledger_path = target_dir / "configurations_ledger.csv"
    ledger.save_csv(ledger_path)

    per_year_df = pd.DataFrame(per_year_rows)
    per_year_path = target_dir / "baselines_per_year.csv"
    per_year_df.to_csv(per_year_path, index=False)

    # Save stitched daily curves for P4 plotting
    curves_df = pd.DataFrame({"Date": stitched_test_df["Date"]})
    for name, sim in stitched.items():
        curves_df[f"equity_{name}"] = sim.equity[1:]
        curves_df[f"pos_{name}"] = sim.positions
    curves_path = target_dir / "baselines_stitched_curves.csv"
    curves_df.to_csv(curves_path, index=False)

    leakage_path = target_dir / "leakage_checks.json"
    leakage_path.write_text(json.dumps(leakage_report, indent=2), encoding="utf-8")

    importance_path = target_dir / "tree_importance.json"
    importance_path.write_text(
        json.dumps(
            {"backend": backend, "stability": tree_importance, "per_fold": tree_fold_infos},
            indent=2,
        ),
        encoding="utf-8",
    )

    result: dict[str, Any] = {
        "manifest": {
            "phase": "P3",
            "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(paths.root),
            "package_version": __version__,
            "python": sys.version.split()[0],
            "cost_bps": cost_bps,
            "test_years": list(test_years),
            "n_test_days": int(len(stitched_test_df)),
            "tree_backend": backend,
            "tree_grid_size_per_fold": len(DEFAULT_TREE_GRID),
            "raw_data_hashes": {
                k: v["sha256"] for k, v in (raw_manifest.get("files") or {}).items()
            },
            "configs_tried_by_strategy": ledger.counts_by_strategy(),
            "total_configs_tried": len(ledger.entries),
        },
        "leakage_checks": leakage_report,
        "baselines_summary": summary_rows,
        "logistic_fold_diagnostics": lr_fold_infos,
        "arima_fold_diagnostics": arima_fold_infos,
        "tree_importance_stability": tree_importance,
    }
    summary_path = target_dir / "baselines_summary.json"
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["written_to"] = str(summary_path)
    return result
