# FinSearch Deep RL Trading v2: Design Specification

| | |
|---|---|
| Status | Draft 1 (Phase 0 baseline, updated with Claude handoff decisions D13–D15) |
| Date | 3 December 2026 |
| Owner | Ishitva Yadav |
| Replaces | v1 (FinSearch IIT Bombay 4-member project, preserved at git tag `v1-finsearch`) |

This document is the single source of truth for the v2 rebuild. Code is written only against what is specified here. Whenever Phase 0 probes or later findings contradict an assumption, this document is amended first and recorded in the Change Log (Section 12).

---

## 1. Objective

Build a reproducible research harness that answers one question: **after transaction costs, does a DQN-family agent add anything over simple rules, linear models, ARIMA, and gradient-boosted trees when timing Indian large-cap equity exposure?**

**Judged on four things:**
1. **Correctness.** Every layer of the from-scratch NumPy network passes numerical gradient checks (`< 1e-5` relative error), solves `CartPole-v1` before touching market data, and runs through a tested accounting engine.
2. **Honest evaluation.** Strict out-of-sample expanding walk-forward evaluation across yearly test folds, 10 seeds per fold, bootstrap confidence intervals, exposure-matched benchmarks, and hard-to-beat baselines.
3. **Defensibility.** Every file can be explained from first principles (including the P1 closed-book hand-rebuild exercise `D15`), and one headline number per phase can be reproduced by hand from raw prices.
4. **Engineering.** A clean clone runs end-to-end via `Makefile` / CLI and regenerates every table and figure from saved run manifests (`runs/`).

**Non-goals.** Live order placement, claiming alpha without statistical evidence, multi-asset portfolio allocation in Stage 1, or using a deep learning framework (PyTorch/TF) for the reported from-scratch NumPy agent (PyTorch / SB3 are used only as verification cross-checks).

**Claim rule.** A number may appear in `README.md` or on a resume only if it is out-of-sample, a multi-seed mean with an interval (where stochastic), and produced by a saved run manifest in `runs/`.

---

## 2. Decisions Taken

| # | Decision | Choice | Rationale / Notes |
|---|---|---|---|
| D1 | Instrument (Stage 1) | One tradable Nifty 50 ETF (candidate `NIFTYBEES.NS`), confirmed in Phase 0 | Real instrument with real opens instead of a non-tradable price index; fallback to total-return index only for early years if ETF history is short (labelled not tradable) |
| D2 | Stage 2 (Optional after P4) | Pooled training on ~10 liquid large caps, one shared policy | Tests whether ~10x transitions reduces overfitting; deferred until after P4 |
| D3 | Core algorithm | NumPy DQN from scratch (`v1` reference) and Double DQN with Huber loss + gradient clipping + soft target updates (`tau`) | Keeps the from-scratch NumPy differentiator while fixing overestimation and instability |
| D4 | Proof of correctness | Gymnasium `CartPole-v1` (>= 475 mean return over 100 greedy episodes on >= 3 of 5 seeds; all 5 curves published) | Replaces v1's custom pendulum with a standard benchmark and published threshold |
| D5 | Library cross-check | Stable-Baselines3 DQN on identical Gymnasium environments | Verification cross-check only, never a headline number |
| D6 | Action space | Discrete 2 actions: target position `0 = flat`, `1 = long` (no shorting, no leverage) | Removes redundant `Hold` action once current position is in the state |
| D7 | Execution | Decide after close of day `t`, fill at open of day `t+1`; hold `Open_{t+1}` to `Open_{t+2}` | Eliminates v1's same-bar close look-ahead |
| D8 | Reward | Net log return `r_t = a_t * ln(O_{t+2}/O_{t+1}) + (1 - a_t) * r^f_t - c * |a_t - a_{t-1}|` | Primary reward fixed before test folds; one P5 ablation with volatility penalty |
| D9 | Benchmarks (9 baselines) | Rules (Buy & Hold, Cash, Exposure-matched, Random timing, 200-day SMA, 12-month momentum), Logistic Regression, ARIMA(2,0,2) with corrected timing, and LightGBM (with `HistGradientBoosting` fallback) | Cheap, strong baselines run through the exact same simulator before any RL agent |
| D10 | Evaluation | Expanding walk-forward: yearly test folds (target 2017–2025, ~9 folds), 10 seeds/fold, 20-day block bootstrap + seed spread reported separately | Multi-year out-of-sample power vs v1's single 30-day window |
| D11 | Repository | New repo `/Users/ishitvayadav/CODE/finsearch-drl-v2`; v1 code preserved under git tag `v1-finsearch` | Keeps v1 submission immutable in git history |
| D12 | Authorship | Individual v2 extension by Ishitva Yadav of the 4-member v1 team project (working default; user to confirm) | Clearly separates v1 team submission from v2 rebuild |
| D13 | Tree baseline tuning & checks | 27-config grid (working default) tuned per fold on validation year only by log loss with a boundary purge; gain + permutation importance + cross-fold stability; 5 leakage checks (incl. planted leak & shuffled-label AUC ~ 0.5) | Prevents silent leakage and matches supervised ML rigour |
| D14 | Configurations ledger | Every configuration tried per fold (baselines + agents) is recorded in a configurations ledger and reported alongside headline results | Enforces Principle 7 ("Every attempt is counted") |
| D15 | Hand-rebuild check | Closed-book exercise in P1: user writes DQN update for one batch and forward/backward pass of one `tanh` layer from memory, checked line-by-line & gradient-checked | Guarantees full first-principles defensibility |

---

## 3. Principles

1. **Baselines before agents.** All 9 baselines are built, verified, frozen, and committed in P3 before any trading RL agent touches market data.
2. **A test fold is touched once.** Hyperparameters, early stopping, and tree thresholds use the validation year only.
3. **Every reported number is a multi-seed mean with an interval, from a saved run.**
4. **No annualising short windows.** Windows under one year (including the 6-week NIFTY100 appendix check) are reported strictly as plain period returns.
5. **Risk reduction is credited only against an exposure-matched benchmark.**
6. **One simulator for every strategy.** Rules, ARIMA, Logistic Regression, LightGBM/HistGB, and RL agents use the identical accounting engine, next-open fills, T-bill cash yield, and cost schedule.
7. **Every attempt is counted.** Every hyperparameter configuration evaluated per fold is logged in the configurations ledger.
8. **Negative results are published as they are.**
9. **Nothing enters the report by hand.** `make report` builds all tables and figures from `runs/` and fails on unbacked numbers.

---

## 4. Data Layer & Splits

- **Primary asset:** Tradable Nifty 50 ETF via `yfinance` (`.NS`), adjusted for splits/distributions; confirmed in Phase 0.
- **Second price source:** NSE bhavcopy files (or verified secondary source confirmed in Phase 0). Closes must agree within `0.5%`; mismatches listed and explained.
- **Risk-free rate:** Indian 91-day T-bill yield series (source confirmed in Phase 0), converted to daily log risk-free return `r^f_t` for cash periods and used in every Sharpe ratio.
- **Raw data hygiene:** Raw files stay untouched under `data/raw/` with SHA-256 hashes in run manifests and are never committed to git.
- **Load checks:** No duplicate or missing trading days against the NSE calendar; `High >= Open`, `Close >= Low`, `High >= Low`, `High >= Close`, `Open > 0`, `Close > 0`; zero-volume and outlier-volume days listed; daily moves `> 10%` checked against corporate actions.
- **Features (9):** Log returns (`1, 5, 10, 20` days), rolling volatility of 1d log returns (`10, 20` days), price relative to 20-day SMA, `RSI(14)`, and `MACD` histogram (`12/26/9`, normalised by close) — computed strictly from data up to and including close of day `t`.
- **Normalisation:** Fitted on each fold's training years only.
- **Walk-forward folds:** With history from 2010, fold `k` trains on `2010 .. (k-2)`, validates on `(k-1)`, tests on `k` (target test years `2017..2025`, 9 folds). Supervised baselines apply an explicit boundary purge across split boundaries matching the longest feature/label lookback/horizon so no boundary row leaks target information across train/val/test.

---

## 5. Environment & Simulator

Gymnasium API (`reset(seed=...)`, `step(action)` returning `(obs, reward, terminated, truncated, info)`):
- **State (10-dim):** 9 normalised features as of close `t`, plus current position (`0.0` or `1.0`).
- **Action (`Discrete(2)`):** Target position `a_t in {0, 1}` chosen after close `t`.
- **Fill & holding period:** Executed at `Open_{t+1}`, held from `Open_{t+1}` to `Open_{t+2}`.
- **Reward / step log return:**
  `r_t = a_t * ln(O_{t+2} / O_{t+1}) + (1 - a_t) * r^f_t - c * |a_t - a_{t-1}|`
  with base cost `c = 10 bps` (`0.0010`), plus cost sensitivity at `0, 5, 20 bps`.
- **Training episodes:** Random 252-day window sampled from the fold's training years with a random starting position (`0` or `1`). Window end sets `truncated=True, terminated=False` so Q-targets still bootstrap!
- **Evaluation run:** Single chronological pass through the validation or test year, greedy policy, starting flat (`position=0`).

---

## 6. Baselines (9) & Agents

**9 Baselines (frozen in P3 before any agent runs):**
1. Buy & Hold (`a_t = 1`)
2. Cash (`a_t = 0`)
3. Exposure-matched (constant fraction equal to the agent's average exposure in that fold)
4. Random timing (1,000 random position paths matched to the agent's exposure and turnover)
5. 200-day SMA (`Close_t > SMA200_t`)
6. 12-month momentum (`252d log return > 0`)
7. Logistic Regression (9 features -> next-day direction, tuned on validation year by log loss with boundary purge)
8. ARIMA(2,0,2) (walk-forward forecast of next holding-period log return, corrected timing)
9. LightGBM classifier (with `scikit-learn` `HistGradientBoostingClassifier` fallback; tuned on validation year only using a 27-setting grid by log loss with boundary purge; reporting gain & permutation importance + cross-fold stability + 5 leakage checks)

**RL Agents:**
- `DQN (v1 settings)`: Squared TD loss, hard target updates (fair-evaluation reference point).
- `Double DQN`: Huber loss, gradient clipping, soft Polyak target updates (primary reported agent).
- `Stable-Baselines3 DQN`: Library cross-check on identical Gymnasium environments (verification only).

---

## 7. Automated Verification & Leakage Checks

- **Core RL checks:** Analytic vs numerical gradient relative error `< 1e-5` on every layer (`nn/gradcheck.py`); `CartPole-v1` `>= 475` over 100 greedy episodes on `>= 3/5` seeds; truncation bootstrap test; seed determinism test.
- **Simulator & data checks:** Accounting invariant (`prod(exp(r_t)) == equity_T`); Buy & Hold equity matches `(O_T / O_1) * exp(-c)` (plus exact boundary terms); signal-timing oracle check; future-truncation lookahead invariance test; baseline sanity tests (`Cash == T-bill`, `100% exposure-matched == Buy & Hold`).
- **5 Supervised / Tree Leakage Checks:**
  1. Future truncation invariance on all 9 features.
  2. Strict chronological index ordering + boundary purge verification (`max(train_label_end) < min(val_feat_start)` etc.).
  3. Scaler / normaliser isolation (fit on train slice only).
  4. Planted-leak detector (injecting forward target into features must trigger immediate detection/high AUC failure in test harness).
  5. Shuffled-label control (permuted training labels yield out-of-sample AUC `~ 0.50`).

---

## 8. Committed Scope & Build Phases

**Committed now:** **P0 → P1 → P2 → P3 → P4**.
**Optional after P4 (P5/P6):** 5 structured ablations, Stage 2 pooled training (~10 stocks), and full release packaging.

| Phase | Scope | Done When |
|---|---|---|
| **P0 Feasibility** | Repo scaffold, `v1-finsearch` git tag, venv, library checks, ETF / bhavcopy / T-bill / Stage-2 probes | Probe results recorded in `runs/phase0/` & `docs/feasibility.md`; versions pinned in `requirements-lock.txt`; `DESIGN.md` amended; smoke tests pass |
| **P1 Verified DQN Core** | Pure-NumPy MLP (`2x64 tanh`), Adam, replay buffer, DQN & Double DQN (Huber, grad clip, Polyak) | Gradient check `< 1e-5` passes; `CartPole-v1` `>= 475` on `>= 3/5` seeds; SB3 cross-check curves recorded; D15 hand-rebuild verified |
| **P2 Data & Simulator** | Loaders, NSE calendar/corporate-action checks, bhavcopy reconciliation, T-bill loader, 9 features, Gymnasium env, walk-forward splits | Reconciliation clean (`<= 0.5%` or explained); accounting, signal timing, lookahead, truncation, determinism tests pass |
| **P3 Baselines** | All 9 baselines through walk-forward + 27-grid tree tuning + importance/stability + 5 leakage checks + configurations ledger | Baseline table + ledger frozen and committed before any RL agent touches market data |
| **P4 Agent Evaluation** | Double DQN + v1-settings DQN across all folds × 10 seeds, validation model selection, 12-setting fold-1 grid, stitched curves, block bootstrap, overfitting plot, 6-week appendix | Headline excess return over exposure-matched benchmark + 95% interval produced by `make report` |
| **P5 Ablations & Stage 2 (Optional)** | 5 one-at-a-time ablations + Stage 2 pooled 10-stock training | Ablation table published from saved runs |
| **P6 Release (Optional)** | Full `README.md`, defence notes, CI workflow, clean-clone verification | Clean clone reproduces headline table |

---

## 9. Phase 0 Working Defaults (Pending User Confirmation)

1. **Tree tuning grid size per fold:** `27` settings (3 × 3 × 3).
2. **Tree library:** `lightgbm` if Phase 0 confirms clean install & import on macOS arm64 Python 3.14; otherwise `sklearn.ensemble.HistGradientBoostingClassifier` fallback.
3. **P1 Hand-rebuild (`D15`) format & time limit:** Typed Python solution file checked by an automated gradient-check/line-by-line script, 30–45 minute closed-book limit (user may override to paper + photo).
4. **P5 Ablations / Stage 2:** Decided after P4 completes (P0–P4 committed first).
5. **Authorship:** Individual v2 extension by Ishitva Yadav of the 4-member v1 project (Piyush Sharma, Diptanshu Raut, Aadit Guin credited for v1 under tag `v1-finsearch`).
6. **v1 code availability:** Found and preserved (`nifty100_pipeline.zip` + `dqn_pendulum.py` committed and tagged `v1-finsearch`).
7. **Timeline:** Continuous execution through P0 → P1 → P2 → P3 → P4 across immediate iterations (unless user sets a multi-week pacing schedule).
8. **Folder location:** `/Users/ishitvayadav/CODE/finsearch-drl-v2` (following `/Users/ishitvayadav/CODE/researchdesk-ai` conventions).

---

## 10. Change Log

- **Draft 1 (3 Dec 2026):** Initial specification transcribed from `FinSearch Deep RL Trading v2 Design Specification.pdf` and Claude handoff context (9 baselines incl. LightGBM/HistGB, 27-grid tree tuning, boundary purge, importance/stability, 5 leakage checks, configurations ledger, D15 hand-rebuild).
- **Draft 1.1 — Phase 0 Amendments (3 Dec 2026):** Recorded from `runs/phase0/probe_python.json` (`docs/feasibility.md`):
  1. **D1 ETF Confirmed:** `NIFTYBEES.NS` (`2009-01-02` to `2026-12-03`, `4,173` rows since 2010). Other ETFs lack history (`SETFNIF50.NS` 81 rows, `NIFTYIETF.NS` 21 rows, `UTINIFTETF.NS`/`HDFCNIFETF.NS` 404).
  2. **NIFTYBEES Yahoo Split & 2012–2013 Data Repairs Required in P2:** Yahoo Finance misapplied `NIFTYBEES`'s 10:1 split (`2019-12-19`) to `2019-12-19` and `2019-12-20` (10x too low) and reports `Open == Close, Volume == 0` on 161 days in 2012–2013 despite active NSE trading. P2 will reconcile and repair these bars directly from NSE Bhavcopy (`nsearchives.nseindia.com`, verified HTTP 200 for both legacy and UDiFF ZIPs).
  3. **Risk-Free Rate Confirmed:** Primary 91-day T-bill yield series via **OECD `DSD_STES@DF_FINMARK` `IND.M.IR3TIB.PA`** (`2011-11` to `2026-10`, `180` months), verified and extended into `2026-11` via **RBI Handbook Table 218** and **RBI WSS Table 5**. (Early `2010-01..2011-10` training tail documented explicitly in P2).
  4. **Tree Library Fallback Active:** `lightgbm 4.7.0` failed `dlopen` due to missing `/opt/homebrew/opt/libomp/lib/libomp.dylib`. `scikit-learn` `HistGradientBoostingClassifier` fallback is verified and active by default unless `libomp` is installed.
