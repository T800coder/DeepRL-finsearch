# FinSearch Deep RL Trading v2

[![CI](https://github.com/T800coder/finsearch-drl-v2/actions/workflows/ci.yml/badge.svg)](https://github.com/T800coder/finsearch-drl-v2/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![RL Core Pure NumPy](https://img.shields.io/badge/RL%20Core-Pure%20NumPy-orange)
![License MIT](https://img.shields.io/badge/license-MIT-green)

**Reproducible research harness testing whether a verified from-scratch NumPy DQN / Double DQN agent adds value after transaction costs over classical rules, time-series models, linear models, gradient-boosted trees, random timing, and exposure-matched counterfactuals on Indian large-cap equities (`2017–2025`, `2,223` OOS days, `1,110` logged configs).**

> **Honest Headline Finding (Spec Outcome B):**
> Although the pure-NumPy Double DQN core passes finite-difference gradient checks (`< 1e-5`, `< 1e-10` vs PyTorch autograd) and solves **5/5** seeds on `CartPole-v1` (mean `499.2` over 100 greedy episodes), walk-forward evaluation across `9` expanding yearly folds (`2017–2025`, `10` seeds) finds **no net trading edge after `10 bps` costs**: **`-5.07%/yr`** below an exposure-matched counterfactual (`54.0%` avg exposure), 20-day block bootstrap 95% CI **`[-8.90%, -1.51%]`**, placing at the **`54.6th` percentile** of 1,000 exposure/turnover-matched random timing paths.
>
> Pooling 10× more transitions across **10 Nifty 50 large caps (Stage 2)** eliminates in-sample overfitting (`train − test gap`: `+3.00% → -2.89%`) yet still trails exposure-matched on unbiased `NIFTYBEES.NS` (`-4.12%/yr`) and across the 10-stock panel (`-5.09%/yr`) — establishing that daily OHLCV technical indicators do not carry exploitable post-cost timing alpha here.

**v1 Historical Preservation:** The original 4-member FinSearch submission (Ishitva Yadav, Piyush Sharma, Diptanshu Raut, Aadit Guin) is preserved untouched under git tag [`v1-finsearch`](../../releases/tag/v1-finsearch) (`git checkout v1-finsearch`). **v2** (`v2.0.0`) is an individual architectural and scientific rebuild by Ishitva Yadav.

---

## Visual Highlights

<table>
  <tr>
    <td><img src="runs/p4/figures/equity_curves.png" alt="Stitched Out-of-Sample Equity Curves" width="100%"/></td>
    <td><img src="runs/p5/figures/ablations_comparison.png" alt="Phase 5 Structured Ablations" width="100%"/></td>
  </tr>
  <tr>
    <td><img src="runs/p5/figures/cost_sensitivity.png" alt="Transaction Cost Sensitivity" width="100%"/></td>
    <td><img src="runs/p1/cartpole_curves.png" alt="CartPole-v1 5-Seed Verification" width="100%"/></td>
  </tr>
</table>

See [`docs/results.md`](docs/results.md) for all 8 high-resolution figures and per-year / per-seed breakdowns.

---

## What v2 Fixed (15-Defect Audit of v1)

| Defect Class | v1 Issue | v2 Engineering Fix & Guard |
|---|---|---|
| **Look-ahead & Fill Bug** | ARIMA 1-day-late signal; same-bar `Close_t` fill (`+11.8%..+118.5%/yr` fake inflation) | Strict `Open_{t+1} → Open_{t+2}` execution; future-truncation invariance & oracle timing unit tests |
| **In-sample Memorisation** | 150 replays from day 0 on one path; last epoch saved | Random 252-day training windows; validation checkpoint selection; 9 expanding walk-forward folds |
| **Unverified Math Core** | Manual NumPy backprop never gradient-checked; custom Pendulum | Finite-diff (`< 1e-5`) & PyTorch parity (`< 1e-10`) checks; `5/5` seeds solve `CartPole-v1` (`499.2`) |
| **Truncation Bias** | Episode window ends treated as `terminated=True` | Gymnasium separation (`truncated=True, terminated=False`) so Q-targets bootstrap cleanly |
| **Data Corruption** | Unverified index text (`0`/`3700` vols); no corporate action check | Reconciled `NIFTYBEES.NS` vs NSE Bhavcopy (`198` Yahoo bugs repaired incl. Dec 2019 10:1 split bug; `0` post-repair mismatches) + 91d RBI/OECD T-bill rate |
| **Confounded Claims** | Lower drawdown claimed without cash baseline; single 6-week window annualised (`Sharpe 3.40`) | Exposure-matched counterfactual + 1,000-path Markov null; 6-week appendix un-annualised; 20-day block bootstrap CIs separate from 10-seed spread |
| **Reproducibility Drift** | No manifests; global RNG; numbers hand-typed into docs | Per-seed `np.random.Generator`; SHA-256 data manifests; CI-enforced `finrl report --verify-only` |

---

## Repository Architecture

```text
finsearch-drl-v2/
├── DESIGN.md                 # Single-source architectural spec & amendment log
├── Makefile                  # Reproducible setup, test, lint, typecheck, run & report targets
├── pyproject.toml            # Editable package `finrl` with pinned extras [data,rl,baselines,dev]
├── src/finrl/
│   ├── nn/                   # Pure-NumPy MLP (2x64 tanh), Adam, Huber, gradcheck & D15 verifier
│   ├── agents/               # Replay buffer, NumPy DQN / Double DQN, CartPole-v1 benchmark
│   ├── data/                 # NIFTYBEES + NSE Bhavcopy reconciler, T-bill loader, 9 causal features,
│   │                         # purged walk-forward splits, Stage 2 10-stock loader
│   ├── env/                  # Gymnasium TradingEnv (next-open fill, 10 bps costs) & unified simulator
│   ├── baselines/            # 9 baselines: B&H, Cash, EM, Random Timing, 200d SMA, 12m Mom, Logistic, ARIMA, Tree
│   ├── eval/                 # Walk-forward runner, 5 leakage checks, block bootstrap, ledger, 5 ablations
│   └── report/               # Automated figure/table generator & README/docs tamper guard
├── runs/                     # Frozen Phase P0–P5 JSON/CSV manifests & P1/P4/P5 PNG figures
├── tests/unit/               # 28 offline unit tests (gradients, accounting, lookahead, leakage, report guard)
└── docs/                     # Results page, cold-defence Q&A, feasibility audit, D15 check, p1–p5 walkthroughs
```

---

## Quickstart & CLI (macOS / Linux)

```bash
# 1. Create virtualenv with pinned dependencies
make setup

# 2. Verify code quality, strict typing, offline tests, and report integrity
make lint
make typecheck
make test
MPLCONFIGDIR=/tmp/mpl make verify-report

# 3. Run the closed-book D15 hand-rebuild verification (after filling attempt file)
.venv/bin/finrl check-d15 docs/hand_rebuild_d15_attempt.py

# 4. Full end-to-end reproduction from scratch (requires network for fetch targets)
make fetch-data fetch-stage2 baselines eval-agents ablations report
```

---

## Documentation Index

- [`DESIGN.md`](DESIGN.md) — Architectural specification, D1–D12 decisions, Principles 1–9, and Phase 0 amendments
- [`docs/results.md`](docs/results.md) — Complete auto-generated tables and all 8 verification/diagnostic figures
- [`docs/defence_notes.md`](docs/defence_notes.md) — Line-by-line answers to all 7 Spec cold-defence questions + verified resume bullets
- [`docs/feasibility.md`](docs/feasibility.md) — Phase 0 data/toolchain probe findings (`NIFTYBEES` split bug discovery, T-bill sources)
- [`docs/hand_rebuild_d15.md`](docs/hand_rebuild_d15.md) — Closed-book D15 hand-rebuild protocol (`src/finrl/nn/d15_verifier.py`)
- Walkthroughs: [`phase0.md`](docs/walkthroughs/phase0.md) · [`p1.md`](docs/walkthroughs/p1.md) · [`p2.md`](docs/walkthroughs/p2.md) · [`p3.md`](docs/walkthroughs/p3.md) · [`p4.md`](docs/walkthroughs/p4.md) · [`p5.md`](docs/walkthroughs/p5.md)

---

<!-- BEGIN GENERATED RESULTS -->
## Out-of-Sample Results (Auto-Generated from Saved Runs)

- **CartPole-v1 Verification (P1):** From-scratch NumPy Double DQN solved **5/5** seeds (`mean=499.2`, `range=[495.8, 500.0]`); SB3 DQN cross-check solved `4/5` (`mean=479.9`).
- **Data Reconciliation (P2):** `NIFTYBEES.NS` reconciled against NSE Bhavcopy (580 exchange dates compared; 198 Yahoo anomalies repaired including `2019-12-19`/`2019-12-20` 10:1 split bug; `0` post-repair mismatches).
- **Leakage Audit (P3):** All 5 leakage checks passed (`True`).
- **Configurations Tried (Principle 7):** `1110` total fold-level configurations logged (`351` in P3 baselines + `219` in P4 RL + `540` in P5 ablations).

### Headline Walk-Forward Table (Test Years `2017–2025`, `2223` OOS Days, `10 bps` Cost)

| Strategy | Ann. Return | Excess vs EM | Ann. Vol | Sharpe (T-Bill) | Max DD | Exposure | Trades |
|---|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | +15.24% | +0.00% | 49.54% | 0.18 | -40.54% | 100.0% | 9 |
| Cash (91d T-Bill) | +5.55% | +0.00% | 0.08% | 0.00 | +0.00% | 0.0% | 0 |
| 200-day SMA | +8.98% | -5.46% | 45.19% | 0.07 | -38.44% | 83.6% | 78 |
| 12-month Momentum | +10.20% | -4.34% | 46.87% | 0.09 | -31.26% | 91.4% | 41 |
| Logistic Regression | +2.97% | -8.09% | 34.33% | -0.07 | -60.47% | 59.2% | 684 |
| ARIMA(2,0,2) | +4.75% | -8.79% | 44.83% | -0.02 | -57.06% | 88.6% | 389 |
| Tree (HistGradientBoostingClassifier) | +7.86% | -3.21% | 38.58% | 0.06 | -40.54% | 59.8% | 708 |
| Exposure-Matched (50% ref) | +10.29% | +0.00% | 24.77% | 0.18 | -22.79% | 50.0% | 9 |
| **Double DQN (10-seed mean)** | **+5.56%** | **-4.96%** | 35.98% | -0.00 | -42.39% | 54.0% | 437.9 |
| DQN v1 settings (10-seed mean) | +7.13% | -3.39% | 36.24% | 0.03 | -44.65% | 54.9% | 387.8 |
| SB3 DQN cross-check (3-seed mean) | +2.63% | -7.94% | 36.66% | -0.07 | -56.80% | 54.7% | 597.3 |

### Headline Interval & Seed Spread (Never Mixed)

- **Double DQN Excess Return over Exposure-Matched:** **-5.07%** per year; 20-day block bootstrap 95% CI: **[-8.90%, -1.51%]** (excludes zero: `True`).
- **Cross-Seed Spread (10 seeds):** Annualised return mean `+5.56%`, std `5.11%`, range `[+0.19%, +15.09%]`; excess over exposure-matched range `[-10.66%, +5.77%]`.
- **Random-Timing Null Percentile:** Double DQN sits at the **54.6th percentile** of 1,000 exposure/turnover-matched random paths.
- **Tree Importance Stability:** Cross-fold Spearman correlation = `0.470` (gain), `-0.051` (val permutation).

**Headline Conclusion (Spec Outcome B):** Double DQN failed to add value over the exposure-matched benchmark after 10 bps costs (`-5.07%` per year excess, 95% CI `[-8.90%, -1.51%]` which lies strictly below zero); apparent volatility reduction comes from lower average exposure (`54.0%`) rather than timing skill (54.6th percentile of random timing).

### Appendix: Original 6-Week NIFTY100 Window (`2026-06-12` to `2026-07-24`, Plain Period Returns Only)

| Strategy | Period Return | Max Drawdown | Exposure | Trades |
|---|---:|---:|---:|---:|
| Buy & Hold | +0.24% | -3.06% | 100.0% | 1 |
| Cash (T-Bill) | +0.62% | +0.00% | 0.0% | 0 |
| 200-day SMA | +0.62% | +0.00% | 0.0% | 0 |
| ARIMA(2,0,2) (fixed timing) | -0.16% | -2.54% | 46.7% | 17 |
| Exposure-Matched (to DDQN) | +0.44% | -1.30% | 46.7% | 1 |
| Double DQN (5-seed mean) | +0.17% | -2.16% | 46.7% | 6.4 |

### Phase 5 Structured Ablations & Stage 2 Pooled 10-Stock Training (9 Folds)

| Variant | Cost | Ann. Return (Mean ± Std) | Boot Excess vs EM `[95% CI]` | Max DD | Exp | RT %ile | Train−Test Gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double DQN (Base: Random Window, 10 bps) | 10 bps | +5.56% ± 5.11% | -5.07% [-8.90%, -1.51%] | -42.39% | 54.0% | 54.6% | +3.00% |
| DQN (v1 settings, 10 bps) | 10 bps | +7.13% ± 5.72% | -3.52% [-6.68%, -0.25%] | -44.65% | 54.9% | 56.6% | -1.23% |
| Double DQN (Fixed Chronological Start) | 10 bps | +6.64% ± 4.90% | -3.97% [-8.13%, +0.13%] | -43.80% | 53.3% | 59.4% | +2.89% |
| Double DQN (0 bps cost) | 0 bps | +6.56% ± 7.03% | -3.87% [-9.21%, +0.71%] | -48.43% | 52.3% | 25.7% | +7.23% |
| Double DQN (5 bps cost) | 5 bps | +5.73% ± 9.89% | -4.89% [-9.35%, -0.70%] | -45.38% | 53.0% | 39.1% | +5.09% |
| Double DQN (20 bps cost) | 20 bps | +2.81% ± 7.59% | -8.01% [-11.49%, -4.43%] | -49.11% | 53.8% | 55.8% | +0.89% |
| Double DQN (Vol Penalty lambda=5.0) | 10 bps | +4.68% ± 5.96% | -5.92% [-9.73%, -2.25%] | -46.51% | 52.2% | 49.0% | +3.08% |
| Stage 2 Pooled (10 stocks -> NIFTYBEES) | 10 bps | +6.84% ± 5.26% | -4.12% [-8.58%, +0.67%] | -39.01% | 53.1% | 59.0% | -2.89% |

- **Stage 2 Equal-Weight 10-Stock Panel (`10 bps`, survivor-selected universe):** Pooled Double DQN `+7.41%`/yr vs Buy & Hold `+18.85%`/yr and Exposure-Matched `+12.50%`/yr (excess `-5.09%`/yr).
- **Defect 6 Audit (Same-Close Fill Look-Ahead Inflation at `10 bps`):** `200d SMA` `+11.81%`/yr, `Tree` `+24.39%`/yr, `Logistic` `+73.95%`/yr, `ret_1d > 0` `+118.50%`/yr.
<!-- END GENERATED RESULTS -->
