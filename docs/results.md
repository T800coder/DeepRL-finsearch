# FinSearch Deep RL Trading v2 — Verified Results & Figures

Every table and chart below is generated deterministically from saved JSON/CSV
manifests under [`runs/`](../runs/) via `make report` (Principle 9) and checked in CI
via `finrl report --verify-only`.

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

## Figures

### Phase 1 — Known-Benchmark Verification (`CartPole-v1`, 5 Seeds)

![CartPole-v1 5-Seed Learning Curves](../runs/p1/cartpole_curves.png)

### Phase 4 — Walk-Forward Equity Curves, Per-Year Breakdown & Diagnostics

![Stitched Out-of-Sample Equity Curves](../runs/p4/figures/equity_curves.png)

![Per-Year Annualised Returns](../runs/p4/figures/per_year_returns.png)

![Overfitting Diagnostic](../runs/p4/figures/overfitting_diagnostic.png)

![Random-Timing Null Distribution](../runs/p4/figures/random_timing_null.png)

![Tree Feature Importance](../runs/p4/figures/tree_feature_importance.png)

### Phase 5 — Cost Sensitivity & 5 Structured Ablations

![Phase 5 Ablations Comparison](../runs/p5/figures/ablations_comparison.png)

![Transaction Cost Sensitivity](../runs/p5/figures/cost_sensitivity.png)
