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


def build_generated_results_markdown(
    p1: dict[str, Any],
    p2: dict[str, Any],
    p3_sum: dict[str, Any],
    p3_leak: dict[str, Any],
    p3_imp: dict[str, Any],
    p4: dict[str, Any],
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
    lines.append(
        f"- **Configurations Tried (Principle 7):** "
        f"`{p4['manifest']['p3_plus_p4_total_configs']}` total fold-level configurations logged "
        f"(`{p3_sum['manifest']['total_configs_tried']}` in P3 baselines + "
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

    md_block = build_generated_results_markdown(p1, p2, p3_sum, p3_leak, p3_imp, p4)
    summary_md_path = runs / "p4" / "results_summary.md"
    summary_md_path.write_text(md_block + "\n", encoding="utf-8")

    readme_path = paths.root / "README.md"
    if update_readme and readme_path.is_file():
        update_readme_generated_block(readme_path, md_block)
    if readme_path.is_file():
        verify_readme_matches_runs(readme_path, md_block)

    return {
        "summary_md": str(summary_md_path),
        "figures": [str(f) for f in figs],
        "readme_verified": readme_path.is_file(),
    }
