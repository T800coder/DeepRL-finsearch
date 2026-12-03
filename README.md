# FinSearch Deep RL Trading v2

Reproducible research harness testing whether a from-scratch NumPy DQN / Double DQN agent adds value over simple rules, classical time-series, and gradient-boosted/linear baselines after transaction costs on Indian large-cap equities.

**Status:** Phase 0 (scaffolding and feasibility probes) in progress. See [`DESIGN.md`](DESIGN.md) for the single-source specification and [`docs/feasibility.md`](docs/feasibility.md) for probe measurements.

v1 (the original 4-member FinSearch submission) is preserved unchanged under git tag [`v1-finsearch`](../../releases/tag/v1-finsearch) (`git checkout v1-finsearch`).

## Setup (macOS)

```bash
make setup      # creates .venv with Homebrew Python, installs pinned deps
make test       # offline test suite
make lint       # ruff checks
make typecheck  # strict mypy checks
make probe      # Phase 0 environment and data-source feasibility probe
```
