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


@app.command()
def report() -> None:
    """Rebuild tables and figures from saved runs/ manifests (implemented in P4)."""
    typer.echo("Report builder is scheduled for Phase 4 after P2-P4 runs exist.")
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
