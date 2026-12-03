# FinSearch Deep RL Trading v2

Reproducible research harness testing whether a from-scratch NumPy DQN / Double DQN agent adds value over simple rules, classical time-series, and gradient-boosted/linear baselines after transaction costs on Indian large-cap equities.

**Status:** Phases 0–4 complete (P5 ablations & Stage 2 deferred). See [`DESIGN.md`](DESIGN.md) for the specification, [`docs/walkthroughs/`](docs/walkthroughs/) for per-phase reports, and [`docs/defence_notes.md`](docs/defence_notes.md) for cold-defence answers.

v1 (the original 4-member FinSearch submission) is preserved unchanged under git tag [`v1-finsearch`](../../releases/tag/v1-finsearch) (`git checkout v1-finsearch`).

## Setup (macOS)

```bash
make setup      # creates .venv with Homebrew Python, installs pinned deps
make test       # offline test suite
make lint       # ruff checks
make typecheck  # strict mypy checks
make probe      # Phase 0 environment and data-source feasibility probe
```

<!-- BEGIN GENERATED RESULTS -->
## Out-of-Sample Results (Auto-Generated from Saved Runs)

- **CartPole-v1 Verification (P1):** From-scratch NumPy Double DQN solved **5/5** seeds (`mean=499.2`, `range=[495.8, 500.0]`); SB3 DQN cross-check solved `4/5` (`mean=479.9`).
- **Data Reconciliation (P2):** `NIFTYBEES.NS` reconciled against NSE Bhavcopy (580 exchange dates compared; 198 Yahoo anomalies repaired including `2019-12-19`/`2019-12-20` 10:1 split bug; `0` post-repair mismatches).
- **Leakage Audit (P3):** All 5 leakage checks passed (`True`).
- **Configurations Tried (Principle 7):** `570` total fold-level configurations logged (`351` in P3 baselines + `219` in P4 RL).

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
<!-- END GENERATED RESULTS -->
