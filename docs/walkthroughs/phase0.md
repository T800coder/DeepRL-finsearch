# Phase 0 Walkthrough: What Was Built and Verified

Phase 0 answers one question before writing RL or trading logic: can the toolchain, verification cross-checks, tradable ETF history, second price source, and 91-day T-bill series run cleanly on this laptop?

---

## Files Added

| File | Role |
|---|---|
| `v1-finsearch` (git tag) | Preserves the exact v1 submission (`main.py`, `data.py`, `env.py`, `dqn_trader.py`, `arima_benchmark.py`, `lstm_benchmark.py`, `metrics.py`, `dqn_pendulum.py`) at initial commit before v2 replacement |
| `DESIGN.md` | Single-source specification, D1–D15 decisions, 9 principles, verification bars, and Phase 0 amendments |
| `pyproject.toml` | Package `finsearch-drl` (`src/finrl/`), dependency groups (`data`, `rl`, `baselines`, `tree`, `dev`), `pytest`, `ruff`, `mypy` strict config |
| `Makefile` | `make setup`, `make test`, `make test-fast`, `make lint`, `make typecheck`, `make probe`, `make report` |
| `requirements-lock.txt` | Exact package versions frozen from `.venv` |
| `.github/workflows/ci.yml` | Offline CI checks (`ruff`, `mypy`, fast `pytest`) |
| `src/finrl/config.py` | `find_repo_root()`, immutable `ProjectPaths`, `load_paths()` |
| `src/finrl/cli.py` | Typer CLI `finrl version`, `finrl probe`, `finrl report` |
| `src/finrl/probe.py` | Feasibility probe checking libraries/smoke runs, ETF candidates, NSE bhavcopy, 91-day T-bill sources, and Stage 2 stocks |
| `src/finrl/{data,env,nn,agents,baselines,eval,report}/__init__.py` | Package layout matching `DESIGN.md` |
| `tests/unit/test_config.py`, `tests/unit/test_probe.py` | Offline unit tests for path discovery, failure capture, price quality summary, and JSON probe output |
| `scripts/native/phase0_setup.command`, `scripts/native/phase0_probe.command` | Native macOS helper scripts |
| `runs/phase0/probe_python.json` | Recorded Phase 0 evidence |
| `docs/feasibility.md` | Analysis of all Phase 0 probe results |

---

## Key Phase 0 Findings

1. **`NIFTYBEES.NS` confirmed as D1 instrument — with a real Yahoo data bug caught early:** `NIFTYBEES.NS` is the only Nifty 50 ETF with full 2010–2026 coverage (`4,173` rows since `2010-01-01`). However, Yahoo Finance misapplied `NIFTYBEES`'s `2019-12-19` 10:1 split to `2019-12-19` and `2019-12-20` (showing prices ~13 instead of ~130) and shows `Open == Close, Volume == 0` across 161 days in 2012–2013. Official NSE Bhavcopy (`nsearchives.nseindia.com`, HTTP `200`) exposes and repairs both defects.
2. **91-day T-bill series confirmed:** OECD `IND.M.IR3TIB.PA` (`2011-11` to `2026-10`, `180` months) cross-checked against RBI Handbook Table 218 (`2025-07` to `2026-06`) and RBI WSS Table 5 (`2026-11-20` = `5.86%`).
3. **Tree library fallback verified:** `lightgbm 4.7.0` cannot load `libomp.dylib` on this Mac (`libomp` not installed via Homebrew), so `scikit-learn` `HistGradientBoostingClassifier` (`1.9.1`) serves as the active verified fallback.

---

## Your Hand Check for Phase 0

1. Open `runs/phase0/probe_python.json` and check `nse_bhavcopy_2019_split` vs `nse_old_bhavcopy_2024` vs `nse_udiff_bhavcopy_2026`: confirm `NIFTYBEES` on `2026-11-12` closed at **₹288.22** (matching `OpnPric=286.80, ClsPric=288.22` in the NSE UDiFF bhavcopy) and `NIFTYBEES.NS` last close on `2026-12-03` was **₹292.16**.
2. Confirm the 8 working defaults in `DESIGN.md` Section 9 (especially your preferred format and time limit for the **P1 closed-book hand-rebuild `D15`**, and **authorship**).
