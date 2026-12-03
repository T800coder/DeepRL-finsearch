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
def report() -> None:
    """Rebuild tables and figures from saved runs/ manifests (implemented in P4)."""
    typer.echo("Report builder is scheduled for Phase 4 after P2-P4 runs exist.")
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
