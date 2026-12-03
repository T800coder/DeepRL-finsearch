# Cold-Defence Notes — FinSearch Deep RL Trading v2

Prepared strictly from verified [`runs/`](runs/) outputs after completing Phases P0–P4 (`commit` sequence `71de4ff` → `f61878a` → `365c768` → `95466bd` → P4). Empirical conclusion matches **Spec Outcome B**: *No statistical or economic alpha after 10 bps costs on `NIFTYBEES.NS` across `2017–2025`.*

---

## Q1. Walk me through how Double DQN computes its target and updates weights without importing PyTorch.

- **Forward pass:** Input `x` (shape `(B, 10)` — 9 train-scaled close-`t` features plus current position `pos ∈ {0, 1}`) goes through two hidden `tanh` linear layers (`10 → 64 → 64`) and a linear 2-action Q-head (`64 → 2`) in [`src/finrl/nn/layers.py`](../src/finrl/nn/layers.py).
- **Double DQN target (`y_i`):** For each replay sample `(s, a, r, s', terminated)` in a batch of size `B = 64`, we pick the greedy next action using the **online network**:
  `a* = argmax_{a'} Q_online(s', a')`
  and evaluate its Q-value using the **Polyak-averaged target network** (`tau = 0.02`, updated softly at each learning step):
  `y_i = r_i + (1 - terminated_i) * gamma * Q_target(s', a*)` (`gamma = 0.99`).
  Note `terminated=False` when `truncated=True` at episode/year boundaries, so finite 252-day training windows still bootstrap next-state value instead of collapsing Q-values to zero on day 252.
- **Loss, clipping & backward pass:** We compute Huber loss (`delta = 1.0`) between `Q_online(s, a)` and stop-gradient `y`, compute analytic gradients via chain rule through `(1 - tanh(z)^2)` with global L2 gradient norm clipping at `10.0`, and apply Adam (`lr = 0.001`) in [`src/finrl/nn/adam.py`](../src/finrl/nn/adam.py).
- **Independent verification:** Finite-difference gradient checks match analytic gradients within `< 1e-5` relative error (`< 1e-10` vs PyTorch autograd), and on `CartPole-v1` the same pure-NumPy Double DQN core solves **5/5 seeds** (`mean = 499.2` over 100 greedy episodes, range `[495.8, 500.0]`, vs SB3 DQN `4/5`, `mean = 479.9`, [`runs/p1/cartpole_benchmark.json`](../runs/p1/cartpole_benchmark.json)).

---

## Q2. Why did you use 9 expanding walk-forward folds (`2017–2025`) instead of a single 6-week window, and what was wrong with Yahoo Finance data?

- **Why v1's 6-week window was invalid:** `30` trading days has near-zero statistical power (one or two volatile weeks dominate Sharpe), and annualising a 6-week return exaggerates small sample noise into triple-digit CAGRs. Expanding walk-forward folds across **`2017–2025` (`2,223` out-of-sample days)** cover bear, crash, recovery, sideways, and bull regimes (`2018`, `2020`, `2022`, `2023–2025`), and our Phase 4 appendix still evaluates the exact original 6-week `^CNX100` window (`2026-06-12..2026-07-24`) using **plain un-annualised period returns only** (Double DQN 5-seed mean `+0.17%` vs Cash `+0.62%` and Exposure-Matched `+0.44%`).
- **Yahoo Finance bugs caught against official NSE Bhavcopy (`runs/p2/reconciliation.json`):** Comparing 580 dates against downloaded NSE CM Bhavcopy archives exposed **115 mismatches** before repair and repaired **198 rows**:
  1. On **`2019-12-19` & `2019-12-20`**, Yahoo misapplied `NIFTYBEES`'s 10:1 split divisor twice (`Open=12.92, Close=13.02` vs true post-split `~129.2–134.95`), fabricating a `-229.5% / +229.9%` move.
  2. Yahoo reported **`Open == Close, Volume == 0`** on ~169 bars (heavily clustered in 2012–2013) plus large close discrepancies (`2010-10-06`: Yahoo `52.50` vs Bhavcopy `62.026`, `15.36%` error).
  After repair, post-reconciliation mismatches are **`0 / 580`**, `clean_ohlc = True`, and the only remaining single-day move `>10%` is the real COVID crash day `2020-03-23` (`-10.72%`).

---

## Q3. How did you enforce causal execution and verify zero look-ahead leakage?

- **Execution timing:** Every feature in `FEATURE_COLS` uses data available on or before day `t` close (`Entry = Open_{t+1}`, `Exit = Open_{t+2}`, holding log return `ln(Open_{t+2} / Open_{t+1})`). We do **not** assume execution at the same `Close_t` that generated the signal.
- **Split & scaler isolation:** Fold `k` trains on `2010 .. (k-2)`, validates on `(k-1)`, tests on `k` with a **1-day boundary purge** (`max(train.exit_date) <= train_cutoff < min(val.entry_date)` and likewise `val → test`), and `FeatureScaler` is fitted strictly on `train_df`.
- **5 Automated Leakage Checks (`runs/p3/leakage_checks.json`, all `passed = True`):**
  1. Future-truncation invariance across cutoffs `100, 500, 1500, 2500`: `max_abs_diff = 0.0`.
  2. Chronological boundary purge across all 9 folds: `0` violations.
  3. Train-only scaler isolation: `max_abs_diff = 0.0`.
  4. Planted-leak detector (injecting forward target into a synthetic column): test AUC = `1.0000` (`> 0.95` catches leaks cleanly).
  5. Shuffled-label control: mean 9-fold OOS AUC = `0.4832` (cleanly inside random band `[0.42, 0.58]`).

---

## Q4. Why didn't you claim risk reduction from lower volatility or drawdown alone?

- **Exposure confounding (Principle 5):** In cash `46%` of the time (`avg_exposure = 54.0%`), a strategy naturally has ~54% of equity volatility and smaller drawdowns simply by holding 91-day T-bills half the time — that is asset allocation, not timing skill!
- **Fair test = Exposure-Matched counterfactual + Random-Timing null:**
  - Double DQN earned **`+5.56%`** annualised (10-seed mean; `35.98%` vol, `-42.39%` max DD) vs Buy & Hold **`+15.24%`** (`49.54%` vol, `-40.54%` max DD).
  - Holding a constant **`54.0%` Nifty / `46.0%` T-Bill exposure** earned **`+10.52%`** (`~5.07%` per year **more** than Double DQN's `10-seed mean curve` `+5.45%`, 20-day block bootstrap 95% CI on excess **`[-8.90%, -1.51%]`**).
  - Double DQN also paid `0.438` cumulative log cost across `437.9` mean trades at 10 bps and landed at the **`54.6th` percentile** of 1,000 exposure-and-turnover-matched random Markov paths (`mean = +5.12%`). Notice even a passive constant `50%` Nifty / `50%` Cash portfolio returned `+10.29%` with half the drawdown (`-22.79%`) vs Double DQN's `-42.39%`.

---

## Q5. How did classical rules and gradient-boosted trees perform compared to Double DQN, and did any feature hold up across folds?

- **All 9 baselines were frozen in `P3` before any RL code ran on market data (`runs/p3/baselines_summary.json`):**
  - **Best passive/trend rules:** Buy & Hold `+15.24%` (Sharpe `0.18`), 50% Exposure-Matched Ref `+10.29%` (Sharpe `0.18`, MaxDD `-22.79%`), 12-Month Momentum `+10.20%` (`-4.34%` vs EM), 200-Day SMA `+8.98%` (`-5.46%` vs EM).
  - **Best ML baseline (`HistGradientBoostingClassifier` fallback for LightGBM):** `+7.86%` ann (`-3.21%` vs EM, 95% CI `[-15.87%, +10.54%]`, `76.8th` random-timing percentile, tuned on validation log loss across 27 configs/fold).
  - **Linear / time-series:** Cash (T-bill) `+5.55%`, ARIMA(2,0,2) `+4.75%` (`-8.79%` vs EM), Logistic Regression `+2.97%` (`-8.09%` vs EM).
- **Feature stability (`runs/p3/tree_importance.json`):** Although `ret_1d` had the highest mean split-gain share (`0.255`) with moderate cross-fold Spearman rank stability (`0.470`), **validation permutation importance was near zero across all 9 features** (`<= 0.0037`) with negative cross-fold Spearman rank correlation (`-0.051`). Daily return signs on a broad liquid index ETF do not carry stationary signal strong enough to overcome 10 bps one-way friction.

---

## Q6. How do you separate statistical day-to-day uncertainty from RL seed randomness, and how many configs did you try?

- **Strict separation of two distinct uncertainty intervals (`runs/p4/agent_evaluation.json`):**
  1. **Time-series / path uncertainty (20-day stationary block bootstrap, `n_boot = 2,000` on the 2,223-day stitched curve):** Double DQN 10-seed mean curve annualised return `+5.45%`, 95% CI `[-2.50%, +13.48%]`; excess vs exposure-matched `-5.07%`, 95% CI **`[-8.90%, -1.51%]`**.
  2. **Seed instability (10 training seeds):** Mean `+5.56%`, std **`5.11%`**, range **`[+0.19%, +15.09%]`**. Even the luckiest single seed only barely matched Buy & Hold (`0 / 10` seeds beat Buy & Hold's `+15.24%`), demonstrating why single-seed RL reports are misleading.
  3. **Cross-library sanity check:** Stable-Baselines3 DQN (3 seeds) averaged `+2.63%` (`-7.94%` vs EM), and DQN with v1 settings averaged `+7.13%` (`-3.39%` vs EM), confirming the negative net edge is structural rather than a NumPy implementation bug.
- **Total configurations logged (Principle 7):** **`570`** fold-level configs (`351` in P3 + `219` in P4: `12` Fold-1 grid, `90` Double DQN, `90` DQN v1, `27` SB3), with hyperparameters frozen on Fold 1 (`lr=0.001, gamma=0.99, tau=0.02`) rather than retuned on every test year.

---

## Q7. What is the honest one-line conclusion & resume framing (Outcome B)?

Because Double DQN earned **`-5.07%` per year excess over an exposure-matched counterfactual** (95% bootstrap CI `[-8.90%, -1.51%]`, 54.6th percentile of random timing, `0/10` seeds beating Buy & Hold) while proving `5/5` CartPole mastery and passing all 5 leakage checks, the project delivers **Outcome B (rigorous falsification over hype)**:

- **Short resume bullet (Outcome B):**
  > Built a reproducible deep-RL trading harness (from-scratch NumPy Double DQN, verified `< 1e-5` gradient check, `5/5` seeds solving `CartPole-v1`) across 9 expanding walk-forward folds (`2017–2025`, 10 seeds, NSE Bhavcopy-reconciled `NIFTYBEES.NS`) and showed rigorously that daily technical RL adds no net edge over an exposure-matched benchmark after `10 bps` costs (`-5.07%/yr` excess, 95% block-bootstrap CI `[-8.90%, -1.51%]`, `54.6th` random-timing percentile).
- **2-line summary:**
  > Rebuilt FinSearch from scratch in pure NumPy with NSE Bhavcopy data reconciliation (198 Yahoo anomalies fixed, `0` residual mismatches), 5 automated leakage checks (`shuffled-label AUC = 0.483`), and 9 frozen baselines (`570` logged configs). Controlled walk-forward evaluation across `2,223` OOS days showed apparent RL drawdown control came from holding ~46% T-bill cash rather than timing skill (`-5.07%/yr` vs exposure-matched, CI `[-8.90%, -1.51%]`).
