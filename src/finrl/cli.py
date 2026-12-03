"""Command-line entry point: `finrl <command>`."""

from __future__ import annotations

import typer

from finrl import __version__

app = typer.Typer(add_completion=False, help="FinSearch Deep RL Trading v2")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command()
def probe() -> None:
    """Run the Phase 0 feasibility probe and save outputs under runs/phase0/."""
    from finrl.probe import run_probe

    report = run_probe()
    for check in report["checks"]:
        status = "OK  " if check["ok"] else "FAIL"
        typer.echo(
            f"{status} {check['check']:<26} {check['seconds']:>6}s  {check.get('error', '')}"
        )
    typer.echo(f"written to {report['written_to']}")


@app.command()
def cartpole() -> None:
    """Run Phase 1 CartPole-v1 5-seed NumPy Double DQN benchmark and SB3 cross-check."""
    from finrl.agents.cartpole_bench import run_cartpole_benchmark

    res = run_cartpole_benchmark()
    s = res["summary"]
    typer.echo(
        f"NumPy Double DQN: {s['numpy_ddqn_solved_seeds']}/{s['numpy_ddqn_total_seeds']} solved "
        f"(mean={s['numpy_ddqn_mean_across_seeds']:.1f}, "
        f"range=[{s['numpy_ddqn_min_seed']:.1f}, {s['numpy_ddqn_max_seed']:.1f}])"
    )
    typer.echo(
        f"SB3 DQN cross-check: {s['sb3_dqn_solved_seeds']}/{s['numpy_ddqn_total_seeds']} solved "
        f"(mean={s['sb3_dqn_mean_across_seeds']:.1f})"
    )
    typer.echo(f"saved: {res['written_to']} and {res['plot_path']}")


@app.command("check-d15")
def check_d15(path: str) -> None:
    """Verify a D15 closed-book hand-rebuild attempt file."""
    import json
    from pathlib import Path

    from finrl.nn.d15_verifier import verify_d15_file

    res = verify_d15_file(Path(path))
    typer.echo(json.dumps(res, indent=2))
    if not res["passed"]:
        raise typer.Exit(code=1)


@app.command("fetch-data")
def fetch_data() -> None:
    """Fetch Yahoo + NSE Bhavcopy + 91-day T-bill data, reconcile, and save audit manifest."""
    from finrl.data.fetch import fetch_and_reconcile_all

    audit = fetch_and_reconcile_all()
    rec = audit["reconciliation"]
    typer.echo(
        f"Reconciled {rec['dates_compared']} dates: "
        f"repaired={rec['repaired_rows_count']}, "
        f"mismatches_before={rec['mismatches_before_repair_count']}, "
        f"mismatches_after={rec['mismatches_after_repair_count']}, "
        f"clean_ohlc={audit['checks_after_repair']['clean_ohlc']}"
    )
    typer.echo(f"written to {audit['written_to']}")


@app.command()
def baselines() -> None:
    """Run all 9 Phase 3 walk-forward baselines + 5 leakage checks and freeze runs/p3/."""
    from finrl.baselines.runner import run_phase3_baselines

    res = run_phase3_baselines()
    manifest = res["manifest"]
    leak_ok = res["leakage_checks"]["all_passed"]
    typer.echo(
        f"Leakage checks all_passed={leak_ok} | backend={manifest['tree_backend']} "
        f"| configs_tried={manifest['total_configs_tried']}"
    )
    typer.echo(f"written to {res['written_to']}")


@app.command("eval-agents")
def eval_agents() -> None:
    """Run Phase 4 walk-forward Double DQN / DQN / SB3 evaluation and freeze runs/p4/."""
    from finrl.eval.walkforward import run_phase4_evaluation

    res = run_phase4_evaluation()
    m = res["manifest"]
    dd = res["double_dqn"]
    ss = dd["seed_spread"]
    rt_pct = dd["random_timing_null"]["agent_percentile"]
    typer.echo(
        f"Fold-1 frozen params: {m['fold1_frozen_hyperparams']} | "
        f"Double DQN (10 seeds): ann={ss['ann_return_mean'] * 100:.2f}% "
        f"(excess vs EM={ss['excess_vs_exposure_matched_mean'] * 100:+.2f}%, "
        f"random_timing_pct={rt_pct:.1f}%) | total_configs={m['p3_plus_p4_total_configs']}"
    )
    typer.echo(f"written to {res['written_to']}")


@app.command()
def report() -> None:
    """Rebuild tables and figures from saved runs/ manifests and verify README."""
    from finrl.report.generate import generate_report

    res = generate_report(update_readme=True)
    typer.echo(
        f"Generated {len(res['figures'])} figures | summary={res['summary_md']} "
        f"| readme_verified={res['readme_verified']}"
    )


if __name__ == "__main__":
    app()
