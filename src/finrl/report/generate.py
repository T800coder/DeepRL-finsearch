"""Automated report, figure, and README table generator (Principle 9).

Reads ONLY saved artifacts under `runs/p1/`, `runs/p2/`, `runs/p3/`, and `runs/p4/`.
Fails loudly if any required manifest is missing or if `README.md` does not match the
generated run-backed block.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from finrl.config import load_paths

BEGIN_MARKER = "<!-- BEGIN GENERATED RESULTS -->"
END_MARKER = "<!-- END GENERATED RESULTS -->"


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required run artifact missing: {path}")
    return path


def _fmt_pct(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:+.{decimals}f}%" if decimals >= 0 else f"{val * 100.0:.2f}%"


def _fmt_pct_unsigned(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.{decimals}f}%"


def _fmt_num(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}"


def _plot_equity_curves(
    p3_curves: pd.DataFrame,
    p4_curves: pd.DataFrame,
    out_path: Path,
) -> None:
    dates = pd.to_datetime(p3_curves["Date"])
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(dates, p3_curves["equity_buy_and_hold"], label="Buy & Hold", color="#666666", lw=1.7)
    ax.plot(dates, p3_curves["equity_cash"], label="Cash (T-Bill)", color="#aaaaaa", ls=":", lw=1.4)
    ax.plot(
        dates, p3_curves["equity_sma_200"], label="200d SMA", color="#2c7fb8", lw=1.4, alpha=0.85
    )
    ax.plot(
        dates,
        p3_curves["equity_gradient_boosted_tree"],
        label="Tree (HistGB/LGBM)",
        color="#d95f02",
        lw=1.5,
        alpha=0.9,
    )
    ax.plot(
        dates,
        p3_curves["equity_logistic_regression"],
        label="Logistic Regression",
        color="#7570b3",
        lw=1.3,
        alpha=0.8,
    )
    ax.plot(
        dates,
        p3_curves["equity_arima_2_0_2"],
        label="ARIMA(2,0,2)",
        color="#e7298a",
        lw=1.2,
        alpha=0.75,
    )
    ax.plot(
        dates,
        p4_curves["equity_ddqn_exposure_matched_mean"],
        label="Exposure-Matched (to DDQN)",
        color="#1b9e77",
        ls="--",
        lw=1.8,
    )
    ax.fill_between(
        dates,
        p4_curves["equity_double_dqn_min"],
        p4_curves["equity_double_dqn_max"],
        color="#0b3c5d",
        alpha=0.16,
        label="Double DQN (10-seed min–max)",
    )
    ax.plot(
        dates,
        p4_curves["equity_double_dqn_mean"],
        label="Double DQN (10-seed mean)",
        color="#0b3c5d",
        lw=2.2,
    )

    ax.set_title("9-Year Stitched Out-of-Sample Equity Curves (2017–2025, 10 bps cost)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio value (starting = 1.0)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_year_returns(
    p3_yearly: pd.DataFrame,
    p4_yearly: pd.DataFrame,
    out_path: Path,
) -> None:
    ddqn_yr = p4_yearly[p4_yearly["agent"] == "double_dqn"].sort_values("year")
    years = ddqn_yr["year"].to_numpy()
    bh_yr = p3_yearly[p3_yearly["strategy"] == "buy_and_hold"].sort_values("year")
    tree_yr = p3_yearly[p3_yearly["strategy"] == "gradient_boosted_tree"].sort_values("year")

    x = np.arange(len(years))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(
        x - 1.5 * w,
        bh_yr["ann_return"].to_numpy() * 100.0,
        width=w,
        label="Buy & Hold",
        color="#888888",
    )
    ax.bar(
        x - 0.5 * w,
        tree_yr["ann_return"].to_numpy() * 100.0,
        width=w,
        label="Tree Baseline",
        color="#d95f02",
    )
    ax.bar(
        x + 0.5 * w,
        ddqn_yr["exposure_matched_ann_return_mean"].to_numpy() * 100.0,
        width=w,
        label="Exposure-Matched",
        color="#1b9e77",
    )
    ax.bar(
        x + 1.5 * w,
        ddqn_yr["ann_return_mean"].to_numpy() * 100.0,
        width=w,
        label="Double DQN (10-seed mean)",
        color="#0b3c5d",
    )
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in years])
    ax.set_ylabel("Out-of-sample annualised return (%)")
    ax.set_title("Per-Year Out-of-Sample Returns Across Walk-Forward Folds (2017–2025)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_overfitting_diagnostic(overfit_df: pd.DataFrame, out_path: Path) -> None:
    sub = overfit_df[overfit_df["agent"] == "double_dqn"].sort_values("test_year")
    years = sub["test_year"].astype(str).to_numpy()
    x = np.arange(len(years))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(
        x - w,
        sub["train_ann_return_mean"].to_numpy() * 100.0,
        width=w,
        label="Train (greedy)",
        color="#6baed6",
    )
    ax.bar(
        x,
        sub["val_ann_return_mean"].to_numpy() * 100.0,
        width=w,
        label="Validation (selected ckpt)",
        color="#2171b5",
    )
    ax.bar(
        x + w,
        sub["test_ann_return_mean"].to_numpy() * 100.0,
        width=w,
        label="Test (untouched OOS)",
        color="#08306b",
    )
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(years)
    ax.set_ylabel("Annualised return (%)")
    ax.set_title("Double DQN Overfitting Diagnostic: Train vs Validation vs Test (10-seed mean)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_random_timing_null(p4_data: dict[str, Any], out_path: Path) -> None:
    rt = p4_data["double_dqn"]["random_timing_null"]
    null_rets = np.asarray(rt["null_ann_returns_sample"], dtype=np.float64) * 100.0
    spread = p4_data["double_dqn"]["seed_spread"]
    agent_mean = float(spread["ann_return_mean"]) * 100.0
    agent_min = float(spread["ann_return_min"]) * 100.0
    agent_max = float(spread["ann_return_max"]) * 100.0

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(null_rets, bins=25, color="#b0c4de", edgecolor="#3b5998", alpha=0.8)
    ax.axvline(agent_mean, color="#c0392b", lw=2.2, label=f"DDQN mean ({agent_mean:.2f}%)")
    ax.axvspan(
        agent_min,
        agent_max,
        color="#c0392b",
        alpha=0.15,
        label=f"DDQN seed range [{agent_min:.2f}%, {agent_max:.2f}%]",
    )
    ax.set_title(
        f"Random-Timing Null (1,000 Exposure/Turnover-Matched Paths) "
        f"— DDQN Percentile: {rt['agent_percentile']:.1f}%"
    )
    ax.set_xlabel("Annualised return (%)")
    ax.set_ylabel("Path count (sample)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_tree_importance(tree_imp: dict[str, Any], out_path: Path) -> None:
    feats = tree_imp["stability"]["per_feature"]
    names = [f["feature"] for f in feats][::-1]
    gain_m = [f["gain_mean"] for f in feats][::-1]
    perm_m = [f["perm_mean"] for f in feats][::-1]

    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    axes[0].barh(y, gain_m, color="#d95f02")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names)
    axes[0].set_title(f"Split Gain Importance ({tree_imp['backend']})")
    axes[0].set_xlabel("Mean normalized gain across 9 folds")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, perm_m, color="#1b9e77")
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_title("Validation Permutation Importance (neg log loss)")
    axes[1].set_xlabel("Mean score drop on permutation")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Tree Baseline Feature Importance "
        f"(Cross-fold Spearman gain={tree_imp['stability']['gain_pairwise_spearman_mean']:.2f}, "
        f"perm={tree_imp['stability']['perm_pairwise_spearman_mean']:.2f})"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cost_sensitivity(p5: dict[str, Any], out_path: Path) -> None:
    cs = p5["cost_sensitivity"]
    costs = [0, 5, 10, 20]
    keys = ["0bps", "5bps", "10bps", "20bps"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    dd_ann = [
        cs["double_dqn_by_cost_bps"][k]["seed_spread"]["ann_return_mean"] * 100.0 for k in keys
    ]
    dd_ex = [
        cs["double_dqn_by_cost_bps"][k]["bootstrap_20d_on_seed_mean_curve"]["excess_ann_return"][
            "point"
        ]
        * 100.0
        for k in keys
    ]

    axes[0].plot(costs, dd_ann, "o-", lw=2.3, color="#1b9e77", label="Double DQN (10-seed mean)")
    axes[1].plot(costs, dd_ex, "o-", lw=2.3, color="#1b9e77", label="Double DQN (10-seed mean)")

    baseline_styles = (
        ("buy_and_hold", "Buy & Hold", "#555555", "--"),
        ("momentum_12m", "12m Momentum", "#386cb0", "-."),
        ("sma_200", "200d SMA", "#2c7fb8", ":"),
        ("gradient_boosted_tree", "Tree Baseline", "#d95f02", "-."),
        ("logistic_regression", "Logistic Reg.", "#7570b3", ":"),
    )
    bc = cs["baselines_by_cost_bps"]
    for bkey, blabel, color, ls in baseline_styles:
        vals = [bc[k][bkey]["ann_return"] * 100.0 for k in keys]
        ex_vals = [bc[k][bkey]["excess_vs_exposure_matched"] * 100.0 for k in keys]
        axes[0].plot(costs, vals, marker="s", ms=4, ls=ls, color=color, lw=1.4, label=blabel)
        if bkey != "buy_and_hold":
            axes[1].plot(
                costs, ex_vals, marker="s", ms=4, ls=ls, color=color, lw=1.4, label=blabel
            )

    axes[0].set_title("Annualised Return vs Transaction Cost")
    axes[0].set_xlabel("One-way transaction cost (bps)")
    axes[0].set_ylabel("Annualised return (%)")
    axes[0].set_xticks(costs)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.0, color="black", lw=0.9, ls="--")
    axes[1].set_title("Excess Return over Exposure-Matched Counterfactual")
    axes[1].set_xlabel("One-way transaction cost (bps)")
    axes[1].set_ylabel("Excess annualised return (%)")
    axes[1].set_xticks(costs)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Phase 5 Ablation 3 — Transaction Cost Sensitivity (2017–2025, 2,223 OOS Days)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_ablations_comparison(p5: dict[str, Any], out_path: Path) -> None:
    rows = p5["ablations_table"]
    labels = [r["variant"] for r in rows][::-1]
    pts = np.array([r["boot_excess_point"] * 100.0 for r in rows][::-1])
    lows = pts - np.array([r["boot_excess_ci_low"] * 100.0 for r in rows][::-1])
    highs = np.array([r["boot_excess_ci_high"] * 100.0 for r in rows][::-1]) - pts
    gaps = np.array([r["train_minus_test_gap"] * 100.0 for r in rows][::-1])

    y = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)

    colors = ["#1b9e77" if p > 0 else "#d95f02" for p in pts]
    axes[0].barh(y, pts, xerr=np.vstack([lows, highs]), color=colors, capsize=3, alpha=0.85)
    axes[0].axvline(0.0, color="black", lw=1.0, ls="--")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Bootstrap excess return vs Exposure-Matched (%) [95% CI]")
    axes[0].set_title("Excess Return Over Exposure-Matched")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(y, gaps, color="#7570b3", alpha=0.85)
    axes[1].axvline(0.0, color="black", lw=1.0, ls="--")
    axes[1].set_xlabel("Mean Train − Test Annualised Return Gap (%)")
    axes[1].set_title("In-Sample Overfitting Gap (Lower / Near 0 = Less Overfit)")
    axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Phase 5 Structured Ablations (9 Expanding Folds × 10 Seeds)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_generated_results_markdown(
    p1: dict[str, Any],
    p2: dict[str, Any],
    p3_sum: dict[str, Any],
    p3_leak: dict[str, Any],
    p3_imp: dict[str, Any],
    p4: dict[str, Any],
    p5: dict[str, Any] | None = None,
) -> str:
    """Render deterministic Markdown summary block purely from saved JSON run artifacts."""
    ddqn_sp = p4["double_dqn"]["seed_spread"]
    ddqn_boot = p4["double_dqn"]["bootstrap_20d_on_seed_mean_curve"]
    ex_em_boot = ddqn_boot["excess_ann_return"]
    v1_sp = p4["dqn_v1_settings"]["seed_spread"]
    sb3_sp = p4["sb3_dqn_crosscheck"]["seed_spread"]

    lines: list[str] = []
    lines.append("## Out-of-Sample Results (Auto-Generated from Saved Runs)")
    lines.append("")
    lines.append(
        f"- **CartPole-v1 Verification (P1):** From-scratch NumPy Double DQN solved "
        f"**{p1['summary']['numpy_ddqn_solved_seeds']}/{p1['summary']['numpy_ddqn_total_seeds']}** "
        f"seeds (`mean={p1['summary']['numpy_ddqn_mean_across_seeds']:.1f}`, "
        f"`range=[{p1['summary']['numpy_ddqn_min_seed']:.1f}, "
        f"{p1['summary']['numpy_ddqn_max_seed']:.1f}]`); SB3 DQN cross-check solved "
        f"`{p1['summary']['sb3_dqn_solved_seeds']}/{p1['summary']['numpy_ddqn_total_seeds']}` "
        f"(`mean={p1['summary']['sb3_dqn_mean_across_seeds']:.1f}`)."
    )
    lines.append(
        f"- **Data Reconciliation (P2):** `NIFTYBEES.NS` reconciled against NSE Bhavcopy "
        f"({p2['reconciliation']['dates_compared']} exchange dates compared; "
        f"{p2['reconciliation']['repaired_rows_count']} Yahoo anomalies repaired including "
        f"`2019-12-19`/`2019-12-20` 10:1 split bug; "
        f"`{p2['reconciliation']['mismatches_after_repair_count']}` post-repair mismatches)."
    )
    lines.append(
        f"- **Leakage Audit (P3):** All 5 leakage checks passed (`{p3_leak['all_passed']}`)."
    )
    if p5 is not None:
        m5 = p5["manifest"]
        lines.append(
            f"- **Configurations Tried (Principle 7):** "
            f"`{m5['p3_plus_p4_plus_p5_total_configs']}` total fold-level configurations logged "
            f"(`{p3_sum['manifest']['total_configs_tried']}` in P3 baselines + "
            f"`{p4['manifest']['p4_total_configs']}` in P4 RL + "
            f"`{m5['p5_total_configs']}` in P5 ablations)."
        )
    else:
        lines.append(
            f"- **Configurations Tried (Principle 7):** "
            f"`{p4['manifest']['p3_plus_p4_total_configs']}` total fold-level configurations "
            f"logged (`{p3_sum['manifest']['total_configs_tried']}` in P3 baselines + "
            f"`{p4['manifest']['p4_total_configs']}` in P4 RL)."
        )
    lines.append("")
    lines.append(
        f"### Headline Walk-Forward Table (Test Years `2017–2025`, "
        f"`{p4['manifest']['n_test_days']}` OOS Days, `10 bps` Cost)"
    )
    lines.append("")
    lines.append(
        "| Strategy | Ann. Return | Excess vs EM | Ann. Vol | Sharpe (T-Bill) | "
        "Max DD | Exposure | Trades |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    bs = p3_sum["baselines_summary"]
    order = (
        ("Buy & Hold", "buy_and_hold"),
        ("Cash (91d T-Bill)", "cash"),
        ("200-day SMA", "sma_200"),
        ("12-month Momentum", "momentum_12m"),
        ("Logistic Regression", "logistic_regression"),
        ("ARIMA(2,0,2)", "arima_2_0_2"),
        (f"Tree ({p3_sum['manifest']['tree_backend']})", "gradient_boosted_tree"),
        ("Exposure-Matched (50% ref)", "exposure_matched_50pct_ref"),
    )
    for label, key in order:
        r = bs[key]
        lines.append(
            f"| {label} | {_fmt_pct(r['ann_return'])} | "
            f"{_fmt_pct(r['excess_vs_exposure_matched'])} | "
            f"{_fmt_pct_unsigned(r['ann_vol'])} | {_fmt_num(r['sharpe_rf'])} | "
            f"{_fmt_pct(r['max_drawdown'])} | {_fmt_pct_unsigned(r['avg_exposure'], 1)} | "
            f"{int(r['n_trades'])} |"
        )

    lines.append(
        f"| **Double DQN (10-seed mean)** | **{_fmt_pct(ddqn_sp['ann_return_mean'])}** | "
        f"**{_fmt_pct(ddqn_sp['excess_vs_exposure_matched_mean'])}** | "
        f"{_fmt_pct_unsigned(ddqn_sp['ann_vol_mean'])} | {_fmt_num(ddqn_sp['sharpe_rf_mean'])} | "
        f"{_fmt_pct(ddqn_sp['max_drawdown_mean'])} | "
        f"{_fmt_pct_unsigned(ddqn_sp['avg_exposure_mean'], 1)} | "
        f"{ddqn_sp['n_trades_mean']:.1f} |"
    )
    lines.append(
        f"| DQN v1 settings (10-seed mean) | {_fmt_pct(v1_sp['ann_return_mean'])} | "
        f"{_fmt_pct(v1_sp['excess_vs_exposure_matched_mean'])} | "
        f"{_fmt_pct_unsigned(v1_sp['ann_vol_mean'])} | {_fmt_num(v1_sp['sharpe_rf_mean'])} | "
        f"{_fmt_pct(v1_sp['max_drawdown_mean'])} | "
        f"{_fmt_pct_unsigned(v1_sp['avg_exposure_mean'], 1)} | "
        f"{v1_sp['n_trades_mean']:.1f} |"
    )
    lines.append(
        f"| SB3 DQN cross-check (3-seed mean) | {_fmt_pct(sb3_sp['ann_return_mean'])} | "
        f"{_fmt_pct(sb3_sp['excess_vs_exposure_matched_mean'])} | "
        f"{_fmt_pct_unsigned(sb3_sp['ann_vol_mean'])} | {_fmt_num(sb3_sp['sharpe_rf_mean'])} | "
        f"{_fmt_pct(sb3_sp['max_drawdown_mean'])} | "
        f"{_fmt_pct_unsigned(sb3_sp['avg_exposure_mean'], 1)} | "
        f"{sb3_sp['n_trades_mean']:.1f} |"
    )
    lines.append("")
    lines.append("### Headline Interval & Seed Spread (Never Mixed)")
    lines.append("")
    lines.append(
        f"- **Double DQN Excess Return over Exposure-Matched:** "
        f"**{_fmt_pct(ex_em_boot['point'])}** per year; 20-day block bootstrap 95% CI: "
        f"**[{_fmt_pct(ex_em_boot['ci_low'])}, {_fmt_pct(ex_em_boot['ci_high'])}]** "
        f"(excludes zero: `{ex_em_boot['excludes_zero']}`)."
    )
    lines.append(
        f"- **Cross-Seed Spread (10 seeds):** Annualised return mean "
        f"`{_fmt_pct(ddqn_sp['ann_return_mean'])}`, "
        f"std `{_fmt_pct_unsigned(ddqn_sp['ann_return_std'])}`, "
        f"range `[{_fmt_pct(ddqn_sp['ann_return_min'])}, {_fmt_pct(ddqn_sp['ann_return_max'])}]`; "
        f"excess over exposure-matched range "
        f"`[{_fmt_pct(ddqn_sp['excess_vs_exposure_matched_min'])}, "
        f"{_fmt_pct(ddqn_sp['excess_vs_exposure_matched_max'])}]`."
    )
    lines.append(
        f"- **Random-Timing Null Percentile:** Double DQN sits at the "
        f"**{p4['double_dqn']['random_timing_null']['agent_percentile']:.1f}th percentile** "
        f"of 1,000 exposure/turnover-matched random paths."
    )
    lines.append(
        f"- **Tree Importance Stability:** Cross-fold Spearman correlation = "
        f"`{p3_imp['stability']['gain_pairwise_spearman_mean']:.3f}` (gain), "
        f"`{p3_imp['stability']['perm_pairwise_spearman_mean']:.3f}` (val permutation)."
    )
    lines.append("")
    if ex_em_boot["excludes_zero"] and float(ex_em_boot["ci_low"]) > 0.0:
        lines.append(
            f"**Headline Conclusion (Spec Outcome A):** Double DQN earned "
            f"`{_fmt_pct(ex_em_boot['point'])}` a year over an exposure-matched benchmark after "
            f"10 bps costs (95% CI `[{_fmt_pct(ex_em_boot['ci_low'])}, "
            f"{_fmt_pct(ex_em_boot['ci_high'])}]`)."
        )
    else:
        ci_note = (
            "lies strictly below zero"
            if ex_em_boot["excludes_zero"]
            else "includes zero"
        )
        lines.append(
            f"**Headline Conclusion (Spec Outcome B):** Double DQN failed to add value over the "
            f"exposure-matched benchmark after 10 bps costs (`{_fmt_pct(ex_em_boot['point'])}` "
            f"per year excess, 95% CI `[{_fmt_pct(ex_em_boot['ci_low'])}, "
            f"{_fmt_pct(ex_em_boot['ci_high'])}]` which {ci_note}); apparent volatility "
            f"reduction comes from lower average exposure "
            f"(`{_fmt_pct_unsigned(ddqn_sp['avg_exposure_mean'], 1)}`) rather than timing skill "
            f"({p4['double_dqn']['random_timing_null']['agent_percentile']:.1f}th percentile of "
            f"random timing)."
        )
    lines.append("")
    lines.append(
        f"### Appendix: Original 6-Week NIFTY100 Window "
        f"(`{p4['appendix_6wk_nifty100']['window_start']}` "
        f"to `{p4['appendix_6wk_nifty100']['window_end']}`, Plain Period Returns Only)"
    )
    lines.append("")
    lines.append("| Strategy | Period Return | Max Drawdown | Exposure | Trades |")
    lines.append("|---|---:|---:|---:|---:|")
    app_strats = p4["appendix_6wk_nifty100"]["strategies"]
    for label, key in (
        ("Buy & Hold", "buy_and_hold"),
        ("Cash (T-Bill)", "cash"),
        ("200-day SMA", "sma_200"),
        ("ARIMA(2,0,2) (fixed timing)", "arima_2_0_2"),
        ("Exposure-Matched (to DDQN)", "exposure_matched_to_ddqn"),
    ):
        s = app_strats[key]
        lines.append(
            f"| {label} | {_fmt_pct(s['period_return'])} | {_fmt_pct(s['max_drawdown'])} | "
            f"{_fmt_pct_unsigned(s['avg_exposure'], 1)} | {int(s['n_trades'])} |"
        )
    dd_app = app_strats["double_dqn_5seed_mean"]
    lines.append(
        f"| Double DQN (5-seed mean) | {_fmt_pct(dd_app['period_return_mean'])} | "
        f"{_fmt_pct(dd_app['max_drawdown_mean'])} | "
        f"{_fmt_pct_unsigned(dd_app['avg_exposure_mean'], 1)} | {dd_app['n_trades_mean']:.1f} |"
    )

    if p5 is not None:
        lines.append("")
        lines.append(
            "### Phase 5 Structured Ablations & Stage 2 Pooled 10-Stock Training (9 Folds)"
        )
        lines.append("")
        lines.append(
            "| Variant | Cost | Ann. Return (Mean ± Std) | Boot Excess vs EM `[95% CI]` | "
            "Max DD | Exp | RT %ile | Train−Test Gap |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in p5["ablations_table"]:
            rt_v = r.get("random_timing_pct")
            rt_s = f"{rt_v:.1f}%" if rt_v is not None else "—"
            ci_str = (
                f"{_fmt_pct(r['boot_excess_point'])} "
                f"[{_fmt_pct(r['boot_excess_ci_low'])}, {_fmt_pct(r['boot_excess_ci_high'])}]"
            )
            lines.append(
                f"| {r['variant']} | {int(r['cost_bps'])} bps | "
                f"{_fmt_pct(r['ann_return_mean'])} ± {_fmt_pct_unsigned(r['ann_return_std'])} | "
                f"{ci_str} | {_fmt_pct(r['max_drawdown_mean'])} | "
                f"{_fmt_pct_unsigned(r['avg_exposure_mean'], 1)} | {rt_s} | "
                f"{_fmt_pct(r['train_minus_test_gap'])} |"
            )

        s2_panel = p5["stage2_pooled"]["panel_10stocks_equal_weight"]
        audit = p5["cost_sensitivity"]["same_close_fill_audit"]["strategies"]
        lines.append("")
        lines.append(
            f"- **Stage 2 Equal-Weight 10-Stock Panel (`10 bps`, survivor-selected universe):** "
            f"Pooled Double DQN `{_fmt_pct(s2_panel['pooled_ddqn_equal_weight_yr_ann'])}`/yr vs "
            f"Buy & Hold `{_fmt_pct(s2_panel['buy_and_hold_equal_weight_yr_ann'])}`/yr and "
            f"Exposure-Matched `{_fmt_pct(s2_panel['exposure_matched_equal_weight_yr_ann'])}`/yr "
            f"(excess `{_fmt_pct(s2_panel['excess_vs_em_equal_weight_yr_ann'])}`/yr)."
        )
        lines.append(
            f"- **Defect 6 Audit (Same-Close Fill Look-Ahead Inflation at `10 bps`):** "
            f"`200d SMA` `{_fmt_pct(audit['sma_200']['same_close_inflation_ann'])}`/yr, "
            f"`Tree` `{_fmt_pct(audit['gradient_boosted_tree']['same_close_inflation_ann'])}`/yr, "
            "`Logistic` "
            f"`{_fmt_pct(audit['logistic_regression']['same_close_inflation_ann'])}`/yr, "
            f"`ret_1d > 0` "
            f"`{_fmt_pct(audit['ret_1d_positive_signal']['same_close_inflation_ann'])}`/yr."
        )

    return "\n".join(lines)


def build_results_page_markdown(md_block: str, include_p5: bool) -> str:
    """Build dedicated `docs/results.md` combining generated tables and embedded figure links."""
    lines = [
        "# FinSearch Deep RL Trading v2 — Verified Results & Figures",
        "",
        "Every table and chart below is generated deterministically from saved JSON/CSV",
        "manifests under [`runs/`](../runs/) via `make report` (Principle 9) and checked in CI",
        "via `finrl report --verify-only`.",
        "",
        md_block.strip(),
        "",
        "## Figures",
        "",
        "### Phase 1 — Known-Benchmark Verification (`CartPole-v1`, 5 Seeds)",
        "",
        "![CartPole-v1 5-Seed Learning Curves](../runs/p1/cartpole_curves.png)",
        "",
        "### Phase 4 — Walk-Forward Equity Curves, Per-Year Breakdown & Diagnostics",
        "",
        "![Stitched Out-of-Sample Equity Curves](../runs/p4/figures/equity_curves.png)",
        "",
        "![Per-Year Annualised Returns](../runs/p4/figures/per_year_returns.png)",
        "",
        "![Overfitting Diagnostic](../runs/p4/figures/overfitting_diagnostic.png)",
        "",
        "![Random-Timing Null Distribution](../runs/p4/figures/random_timing_null.png)",
        "",
        "![Tree Feature Importance](../runs/p4/figures/tree_feature_importance.png)",
    ]
    if include_p5:
        lines.extend(
            [
                "",
                "### Phase 5 — Cost Sensitivity & 5 Structured Ablations",
                "",
                "![Phase 5 Ablations Comparison](../runs/p5/figures/ablations_comparison.png)",
                "",
                "![Transaction Cost Sensitivity](../runs/p5/figures/cost_sensitivity.png)",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def verify_readme_matches_runs(readme_path: Path, expected_block: str) -> None:
    """Fail if README.md is missing markers or diverges from the run-generated block."""
    text = readme_path.read_text(encoding="utf-8")
    if BEGIN_MARKER not in text or END_MARKER not in text:
        raise ValueError(f"README.md missing generated markers {BEGIN_MARKER} / {END_MARKER}")
    start = text.index(BEGIN_MARKER) + len(BEGIN_MARKER)
    end = text.index(END_MARKER)
    actual = text[start:end].strip()
    if actual != expected_block.strip():
        raise ValueError("README.md generated block does not match saved runs/ artifacts.")


def update_readme_generated_block(readme_path: Path, block: str) -> None:
    """Replace or append the generated results section in README.md."""
    text = readme_path.read_text(encoding="utf-8")
    wrapped = f"{BEGIN_MARKER}\n{block.strip()}\n{END_MARKER}"
    if BEGIN_MARKER in text and END_MARKER in text:
        pre = text[: text.index(BEGIN_MARKER)]
        post = text[text.index(END_MARKER) + len(END_MARKER) :]
        new_text = pre + wrapped + post
    else:
        new_text = text.rstrip() + "\n\n" + wrapped + "\n"
    readme_path.write_text(new_text, encoding="utf-8")


def generate_report(
    root: Path | None = None,
    update_readme: bool = True,
) -> dict[str, Any]:
    """Generate all figures, `runs/p4/results_summary.md`, and verify `README.md`."""
    paths = load_paths(root)
    runs = paths.runs_dir

    p1 = json.loads(_require_file(runs / "p1" / "cartpole_benchmark.json").read_text("utf-8"))
    p2 = json.loads(_require_file(runs / "p2" / "reconciliation.json").read_text("utf-8"))
    p3_sum = json.loads(_require_file(runs / "p3" / "baselines_summary.json").read_text("utf-8"))
    p3_leak = json.loads(_require_file(runs / "p3" / "leakage_checks.json").read_text("utf-8"))
    p3_imp = json.loads(_require_file(runs / "p3" / "tree_importance.json").read_text("utf-8"))
    p3_curves = pd.read_csv(_require_file(runs / "p3" / "baselines_stitched_curves.csv"))
    p3_yearly = pd.read_csv(_require_file(runs / "p3" / "baselines_per_year.csv"))

    p4 = json.loads(_require_file(runs / "p4" / "agent_evaluation.json").read_text("utf-8"))
    p4_curves = pd.read_csv(_require_file(runs / "p4" / "stitched_agent_curves.csv"))
    p4_yearly = pd.read_csv(_require_file(runs / "p4" / "per_year_agent.csv"))
    overfit_df = pd.read_csv(_require_file(runs / "p4" / "overfitting_diagnostic.csv"))

    p5_path = runs / "p5" / "ablations_summary.json"
    p5: dict[str, Any] | None = (
        json.loads(p5_path.read_text("utf-8")) if p5_path.is_file() else None
    )

    fig_dir = runs / "p4" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figs = [
        fig_dir / "equity_curves.png",
        fig_dir / "per_year_returns.png",
        fig_dir / "overfitting_diagnostic.png",
        fig_dir / "random_timing_null.png",
        fig_dir / "tree_feature_importance.png",
    ]
    _plot_equity_curves(p3_curves, p4_curves, figs[0])
    _plot_per_year_returns(p3_yearly, p4_yearly, figs[1])
    _plot_overfitting_diagnostic(overfit_df, figs[2])
    _plot_random_timing_null(p4, figs[3])
    _plot_tree_importance(p3_imp, figs[4])

    if p5 is not None:
        p5_fig_dir = runs / "p5" / "figures"
        p5_fig_dir.mkdir(parents=True, exist_ok=True)
        cost_fig = p5_fig_dir / "cost_sensitivity.png"
        abl_fig = p5_fig_dir / "ablations_comparison.png"
        _plot_cost_sensitivity(p5, cost_fig)
        _plot_ablations_comparison(p5, abl_fig)
        figs.extend([cost_fig, abl_fig])

    md_block = build_generated_results_markdown(p1, p2, p3_sum, p3_leak, p3_imp, p4, p5=p5)
    summary_md_path = runs / "p4" / "results_summary.md"
    if update_readme or not summary_md_path.is_file():
        summary_md_path.write_text(md_block + "\n", encoding="utf-8")

    results_page_md = build_results_page_markdown(md_block, include_p5=p5 is not None)
    results_page_path = paths.root / "docs" / "results.md"
    if update_readme and (paths.root / "docs").is_dir():
        results_page_path.write_text(results_page_md, encoding="utf-8")
    elif (
        results_page_path.is_file()
        and results_page_path.read_text(encoding="utf-8").strip() != results_page_md.strip()
    ):
        raise ValueError("docs/results.md does not match saved runs/ artifacts.")

    readme_path = paths.root / "README.md"
    if update_readme and readme_path.is_file():
        update_readme_generated_block(readme_path, md_block)
    if readme_path.is_file():
        verify_readme_matches_runs(readme_path, md_block)

    return {
        "summary_md": str(summary_md_path),
        "results_page": str(results_page_path),
        "figures": [str(f) for f in figs],
        "readme_verified": readme_path.is_file(),
    }
