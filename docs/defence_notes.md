# Cold-Defence Notes & Verified Resume Bullets — FinSearch Deep RL Trading v2

Answers strictly backed by saved artifacts under [`runs/`](../runs/) (`v2.0.0`, Phases **P0–P6** complete). Empirical conclusion matches **Spec Outcome B**: *no risk-adjusted net edge over exposure-matched Buy & Hold after transaction costs; rigorous falsification and engineering proof are the deliverables.*

---

## Spec pp. 14–15 Resume Lines (Populated Strictly from Saved Runs)

- **Line 1 (RL Core):** Implemented DQN and Double DQN from scratch in NumPy (`2×64 tanh` + Adam + Huber loss) with manual backpropagation verified against numerical gradients (`< 1e-5` relative error, `< 1e-10` vs PyTorch autograd); solved `CartPole-v1` (mean return **`499.2`** over 100 evaluation episodes, **`5` of `5` seeds** vs SB3 `4/5`, `mean=479.9`).
- **Line 2 (Harness & Data Hygiene):** Built a walk-forward backtesting harness for Indian equities (`NIFTYBEES.NS`, NSE Bhavcopy-reconciled with `198` Yahoo anomalies fixed and `0/580` post-repair mismatches) with causal next-open execution, transaction cost modelling (`0–20 bps`), 5 automated leakage checks (`shuffled-label AUC = 0.483`), and **`28` automated tests** guarding lookahead, truncation, determinism, report tampering, and accounting errors.
- **Line 3 (Benchmarks & Statistical Protocol):** Benchmarked the agent across **`1,110` logged configurations** against `9` frozen baselines over **`9` out-of-sample years (`2017–2025`, `2,223` days)** and `10` seeds with separate 20-day stationary block bootstrap 95% confidence intervals and a 1,000-path Markov random-timing null.
- **Line 4 (Outcome B Empirical Finding + P5/Stage 2):** Showed that Double DQN's apparent risk reduction was fully explained by holding cash (`54.0%` avg equity exposure) and trailed an exposure-matched benchmark by **`-5.07%/yr`** (95% bootstrap CI **`[-8.90%, -1.51%]`**, **`54.6th`** random-timing percentile, **`0/10`** seeds beating Buy & Hold); **5 structured ablations** across `0–20 bps` costs and **Stage 2 pooled training across 10 Nifty stocks** confirmed that 10× more transitions reduced overfitting (`train − test gap`: `+3.00% → -2.89%`) without creating post-cost directional timing alpha (`-4.12%/yr` on `NIFTYBEES`, `-5.09%/yr` on the 10-stock panel).

---

## Seven Cold-Defence Questions (Spec pp. 14–15)

### Q1. Why does DQN need a target network and a replay buffer, and what breaks without each?

- **Experience Replay Buffer (`src/finrl/agents/replay.py`):** Consecutive trading transitions `(s_t, a_t, r_t, s_{t+1})` are strongly auto-correlated in time (regime persistence across weeks). Training SGD/Adam online directly on consecutive samples causes the network to overfit the most recent month's trend/volatility cluster and forget earlier market regimes ("catastrophic forgetting"). Uniform mini-batch sampling (`B = 64` out of `capacity = 20,000`) breaks temporal correlation and reuses rare transitions across updates.
- **Target Network (`Q_target` updated via soft Polyak `tau = 0.02`):** TD updates regress `Q_online(s, a)` onto `y = r + gamma * Q(s', ·)` — a moving bootstrap target computed by the **same parameters** we are updating if no target network exists. Without a slowly updated target network, every weight update shifts the target itself, creating chasing oscillations and Q-value divergence.

---

### Q2. What does Double DQN change in the target, and why does the `max` operator overestimate?

- **Maximization bias (`E[max_a X_a] >= max_a E[X_a]` by Jensen's inequality):** When Q-estimates contain approximation noise `epsilon_a`, standard DQN sets:
  `y_DQN = r + (1 - terminated) * gamma * max_{a'} Q_target(s', a')`
  Because `max` both **selects** and **evaluates** the noisy action using the same value estimates, whichever action happened to get positive estimation noise gets picked systematically, biasing Q-targets upward — a known source of unstable churn when action values (`flat` vs `long`) differ by only a few basis points per day.
- **Double DQN decoupling (`src/finrl/agents/dqn.py`):** Selects the greedy action using the online network and evaluates it using the Polyak target network:
  `a* = argmax_{a'} Q_online(s', a')`
  `y_DDQN = r + (1 - terminated) * gamma * Q_target(s', a*)`
  Combined with Huber loss (`delta = 1.0`) and global gradient norm clipping (`10.0`), Double DQN reduced cross-seed return spread from DQN-v1's `5.72%` to `5.11%` (though neither beats exposure-matched Buy & Hold because daily directional predictability is absent).

---

### Q3. How do you know your backpropagation is correct?

Three independent automated checks implemented and passing in [`tests/unit/test_nn_gradcheck.py`](../tests/unit/test_nn_gradcheck.py):
1. **Finite-difference numerical gradient check (`src/finrl/nn/gradcheck.py`):** Perturbs every weight and bias entry `w +/- 1e-6` across the `10 → 64 tanh → 64 tanh → 2` network under both MSE and Huber losses; maximum relative error vs analytic backprop is strictly `< 1e-5`.
2. **Exact PyTorch autograd & Adam parity check:** Compares forward Q-values, analytic weight gradients, and Adam updates step-for-step against `torch.nn.Linear` + `torch.tanh` + `torch.optim.Adam` (`< 1e-10` weight/gradient match, Adam parity within `rtol=1e-5, atol=1e-6`).
3. **Closed-book & benchmark proof:** The exact same NumPy Double DQN implementation solved **`5/5` seeds on `CartPole-v1`** (mean **`499.2`**, range `[495.8, 500.0]`, [`runs/p1/cartpole_benchmark.json`](../runs/p1/cartpole_benchmark.json)) vs SB3 `4/5` (`mean=479.9`), plus an automated closed-book D15 verifier (`finrl check-d15`).

---

### Q4. Why is filling at the same close a bug, and how large was its effect in your data?

- **The bug (v1 Defect 6):** If features like `ret_1d`, `RSI(14)`, or `price_to_sma20` use day `t`'s closing price `Close_t`, you only learn those numbers *at* or *after* market close on day `t`. Crediting the return from `Close_{t-1}` to `Close_t` (or filling inside the same `Close_t` bar) uses future information that did not exist when a real order could be placed.
- **Causal v2 fix (`src/finrl/env/trading_env.py`):** Signal computed after `Close_t` executes at `Open_{t+1}` and earns `ln(Open_{t+2} / Open_{t+1})`.
- **Exact measured effect on our 2017–2025 `NIFTYBEES.NS` data (`runs/p5/ablation_cost_sensitivity.json`, `same_close_fill_audit` at `10 bps`):**

| Strategy | Causal (`Open_{t+1} → Open_{t+2}`) | Buggy Same-Close (`Close_{t-1} → Close_t`) | Fake Inflation (`+%/yr`) |
|---|---:|---:|---:|
| Buy & Hold | `+15.35%/yr` | `+15.38%/yr` | `+0.04%/yr` |
| 12-Month Momentum | `+10.30%/yr` | `+14.59%/yr` | `+4.28%/yr` |
| 200-Day SMA | `+9.07%/yr` | `+20.88%/yr` | **`+11.81%/yr`** |
| Gradient Boosted Tree | `+7.90%/yr` | `+32.29%/yr` | **`+24.39%/yr`** |
| Logistic Regression | `+2.98%/yr` | `+76.93%/yr` | **`+73.95%/yr`** |
| Naive `ret_1d > 0` Sign | `+0.18%/yr` | `+118.67%/yr` | **`+118.50%/yr`** |

---

### Q5. Why is lower drawdown not evidence of skill, and what did you compare against instead?

- Sitting in T-bill cash `46%` of the time (`avg_exposure = 54.0%`) scales equity variance down linearly regardless of whether entry/exit timing has any predictive power — that is **asset allocation**, not timing skill.
- Therefore, we evaluated every active strategy against two exposure-controlled benchmarks (`src/finrl/baselines/`):
  1. **Fold-by-fold Exposure-Matched Counterfactual:** Holds a constant risky weight equal to the agent's exact average exposure in each fold (`54.0%` overall) plus `(1 - exposure)` in 91-day T-bills. Double DQN earned **`+5.56%/yr`** (`MaxDD -42.39%`) vs Exposure-Matched **`+10.52%/yr`** (`-5.07%/yr` bootstrap excess, CI `[-8.90%, -1.51%]`). Even a passive constant **`50/50` Nifty/T-bill portfolio** earned **`+10.29%/yr`** with nearly half the max drawdown (**`-22.79%`** vs Double DQN's `-42.39%`).
  2. **1,000-Path Markov Random-Timing Null:** Samples `1,000` random binary paths preserving both the agent's exact exposure (`54.0%`) and trade count (`~438` trades) net of `10 bps` costs. Double DQN landed at the **`54.6th` percentile** (null mean `+5.12%`).

---

### Q6. Why walk-forward instead of one train/test split, and why 10 seeds?

- **Why 9 expanding walk-forward folds (`2017–2025`, `2,223` OOS days):** One split tests one macro regime; v1 tested only **30 trading days** where annualising produced spurious triple-digit metrics (`LSTM Sharpe 3.40`). Expanding walk-forward folds (`train 2010..k-2`, `val k-1` with 1-day boundary purge, `test k`) test bull (`2017, 2021, 2023–2024`), sideways/volatile (`2018, 2022, 2025`), and crash (`2020`) regimes out-of-sample. Hyperparameters (`lr=0.001, gamma=0.99, tau=0.02`) were frozen on Fold 1's validation year alone so test years were never peeked at.
- **Why 10 seeds (and keeping seed spread separate from bootstrap CI):** Across `10` seeds controlling initialization, exploration, and replay sampling, Double DQN annualised returns spanned **`[+0.19%, +15.09%]`** (std **`5.11%`**, `0/10` beating Buy & Hold `+15.24%`). Reporting one lucky seed (`+15.09%`) hides RNG variance; mixing seed variance with time-series variance obscures which uncertainty dominates. We report **both** separately (`[-8.90%, -1.51%]` 20-day block bootstrap CI vs `5.11%` cross-seed std).

---

### Q7. What was wrong with v1, and how did you find it?

Reading v1's archived scripts (`git checkout v1-finsearch`) line-by-line uncovered **15 defects**, including 5 fatal ones fixed and guarded by automated tests in v2:

1. **ARIMA 1-day-late signal (`High`):** Forecast for day `i`'s already-realised return traded day `i → i+1` → *Fixed & tested via oracle timing check (`tests/unit/test_features_lookahead.py`).*
2. **In-sample DQN memorisation (`High`):** 150 replays from day 0 on a single path, no validation split, saved last episode's weights → *Fixed via random 252-day windows, validation checkpointing, walk-forward folds, & Phase 5 fixed-start ablation.*
3. **Single seed (`High`):** One global seed → *Fixed via 10 isolated `np.random.Generator` seeds & cross-seed reporting.*
4. **30-day window annualisation (`High`):** 6-week window annualised to `Sharpe 3.40` → *Fixed via `2,223`-day walk-forward + Principle 4 guard forbidding `< 1 yr` annualisation in `metrics.py` & appendix.*
5. **Unadjusted exposure claim (`High`):** `-26%` vol / `-35%` DD claimed without cash baseline → *Fixed via exposure-matched counterfactual & 1,000-path random null.*
6. **Same-close fill (`Medium`):** Filled at close generating signal (`+11.8%..+118.5%/yr` inflation) → *Fixed via `Open_{t+1} → Open_{t+2}` in `TradingEnv` + `test_env_accounting.py`.*
7. **Truncation treated as terminal (`Medium`):** Zeroed Q-target at window end → *Fixed via Gymnasium `truncated=True, terminated=False` + `test_dqn_core.py`.*
8. **Unverified backprop (`Medium`):** Manual NumPy grads unchecked → *Fixed via finite-diff `< 1e-5`, PyTorch `< 1e-10`, & D15 verifier.*
9. **Custom Pendulum without reference bar (`Medium`):** Reported `"3.7x"` ratio of negative exploration rewards → *Fixed via standard Gymnasium `CartPole-v1 >= 475` (`5/5` seeds, `mean=499.2`) & SB3 cross-check.*
10. **LSTM missing day `i` (`Medium`):** Window stopped at `i-1` → *Replaced with causal `<= Close_t` 9-feature baseline suite (`Logistic`, `Tree`, `ARIMA`) + 5 leakage checks.*
11. **Corrupted unverified data (`Medium`):** Copied index text with zero-volume days & no second source → *Fixed via `NIFTYBEES.NS` reconciled against NSE Bhavcopy (`198` Yahoo bugs fixed incl. Dec 2019 10:1 split bug, `0` post-repair mismatches).*
12. **Zero reproducibility (`Medium`):** Hand-typed numbers & lost outputs → *Fixed via JSON manifests, SHA-256 hashes, ledger (`1,110` configs), & CI `finrl report --verify-only`.*
13. **Zero risk-free rate (`Low`):** Overstated Sharpe for all strategies → *Fixed via 91-day Indian T-bill series (OECD + RBI) paid in cash & subtracted in Sharpe.*
14. **Log vs simple return mismatch (`Low`):** Text/ARIMA disagreement → *Enforced continuous log returns across code and docs.*
15. **Placeholder team/resume claims (`Medium`):** Untested future claims removed → *Clean git split (`v1-finsearch` team tag vs individual v2 `v2.0.0`) + run-backed Outcome B bullets above.*
