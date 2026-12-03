# Phase 0 Feasibility Report

All findings below come from real probe runs executed on **3 Dec 2026** (`runs/phase0/probe_python.json`, `run_at_utc: 2026-12-03T07:39:20+00:00`).

---

## 1. Python Toolchain & Libraries

| Component | Measured Result | Verdict |
|---|---|---|
| Python / Platform | `3.14.6` (Homebrew) on `Darwin 27.3.0 arm64` | Project `.venv` pinned in `requirements-lock.txt` |
| Core & Data | `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `matplotlib 3.11.2`, `yfinance 1.8.0`, `openpyxl 3.1.5`, `lxml 6.2.1` | All import and run cleanly |
| RL & Verification | `gymnasium 1.4.0` (`CartPole-v1` step OK), `torch 2.15.0` (autograd OK), `stable-baselines3 2.9.2` (`DQN` import OK) | Verified for P1 benchmark and SB3 cross-check |
| Baselines | `statsmodels 0.15.0` (`ARIMA(2,0,2)` fit/forecast OK), `scikit-learn 1.9.1` (`LogisticRegression` + `HistGradientBoostingClassifier` fit/predict OK) | Verified for P3 |
| LightGBM | `lightgbm 4.7.0` wheel installs, but import fails with `OSError: Library not loaded: @rpath/libomp.dylib` (Homebrew `libomp` absent) | **`HistGradientBoostingClassifier` fallback active** (Working Default #2); `lightgbm` can be enabled anytime via `brew install libomp` |
| Dev Quality | `pytest 9.2.0`, `ruff 0.17.6`, `mypy 2.4.1` | Offline checks and strict type checking pass |

---

## 2. Stage 1 Instrument (`D1`): Tradable Nifty 50 ETF

| Ticker | Rows (Total / >= 2010) | Span | Last Close (INR) | Verdict |
|---|---|---|---|---|
| `NIFTYBEES.NS` | `4,415` / `4,173` | `2009-01-02` to `2026-12-03` | `292.16` | **Selected primary ETF** (only Nifty 50 ETF with full 2010–2026 history) |
| `SETFNIF50.NS` | `81` / `81` | `2026-07-17` to `2026-12-01` | `280.55` | Too short |
| `NIFTYIETF.NS` | `21` / `21` | `2026-11-02` to `2026-12-03` | `290.80` | Too short |
| `UTINIFTETF.NS` | — | HTTP 404 / empty | — | Unavailable on yfinance |
| `HDFCNIFETF.NS` | — | HTTP 404 / empty | — | Unavailable on yfinance |
| `^NSEI` (Index) | `4,713` / `4,155` | `2007-09-17` to `2026-12-03` | `25,567.95` | Reference index only (not tradable) |

### Critical `NIFTYBEES.NS` Data Traps Caught in Phase 0

1. **Yahoo 10:1 Split Off-by-Two-Days Bug (`2019-12-19` & `2019-12-20`):**
   `NIFTYBEES` underwent a 10:1 unit split on `2019-12-19`. Yahoo Finance (`auto_adjust=False` and `auto_adjust=True`) correctly divided pre-split history (`<= 2019-12-18`) by 10, **but erroneously divided `2019-12-19` (`O=12.92, C=13.02`) and `2019-12-20` (`O=13.495, C=13.034`) by 10 as well**, creating a spurious `-229.5%` log crash and `+229.9%` bounce on `2019-12-23` (`max_abs_daily_log_ret = 2.299434`). Official NSE Bhavcopy confirms the true post-split NSE prices on `2019-12-19` (`Open=129.20, Close=130.20, Vol=271,593`) and `2019-12-20` (`Open=134.95, Close=130.34, Vol=246,690`).
2. **2012–2013 Zero-Volume / Flat-OHLC Yahoo Bars:**
   Yahoo reports `zero_volume_since_2010 = 169` and `open_eq_close_since_2010 = 182` on `NIFTYBEES.NS`, concentrated in **2012** (`42` days) and **2013** (`119` days), plus `2010` (`3` zero-vol, `10` flat-open) and `2009-07-07` (`Open=0.0`). Cross-check on `2013-06-10` against NSE Bhavcopy proves real trading occurred (`O=593.01, C=590.59, Vol=42,210` vs Yahoo flat `59.1521, Vol=0`). From **2014 onward**, Yahoo has clean `Open != Close` and zero zero-volume days across `2017–2023` (all 9 test years except 1 day in 2024 and 2 in 2025).
3. **Design Consequence for P2:**
   Phase 2's data loader **must reconcile against NSE Bhavcopy archives** and repair/verify the `2019-12-19`/`2019-12-20` Yahoo split bug and 2010–2013 Yahoo flat bars from NSE Bhavcopy before any simulation runs.

---

## 3. Second Price Source: NSE Bhavcopy (`nsearchives.nseindia.com`)

| Endpoint | HTTP Status | Result |
|---|---|---|
| `https://www.nseindia.com/` | `403` | Homepage blocks direct script requests |
| `nsearchives.nseindia.com/.../cm19DEC2019bhav.csv.zip` (Legacy CM) | `200` (`67,902` B) | Extracted `NIFTYBEES`: `Open=129.20, Close=130.20, Vol=271,593` |
| `nsearchives.nseindia.com/.../cm05JUL2024bhav.csv.zip` (Legacy CM) | `200` (`109,203` B) | Extracted `NIFTYBEES`: `Open=271.99, Close=270.53, Vol=3,971,873` (matches Yahoo to 4 decimals) |
| `nsearchives.nseindia.com/.../BhavCopy_NSE_CM_0_0_0_20261112_F_0000.csv.zip` (UDiFF CM) | `200` (`208,828` B) | Extracted `NIFTYBEES`: `Open=286.80, Close=288.22, Vol=9,873,872` (matches Yahoo to 4 decimals) |

Both legacy and post-July-2024 UDiFF NSE CM bhavcopy archives are directly downloadable and parseable.

---

## 4. Risk-Free Rate (`91-Day Indian T-Bill`)

| Source | Coverage | Latest Value | Notes |
|---|---|---|---|
| **OECD `DSD_STES@DF_FINMARK` (`IND.M.IR3TIB.PA`)** | `2011-11` to `2026-10` (`180` months) | `5.61%` (`2026-10`) | HTTP `200` JSON/CSV; identical values to FRED `INDIR3TIB01STM` (which timed out in Python `requests` over HTTP/2) |
| **RBI Handbook `Table 218` XLSX** | `2025-07` to `2026-06` (`49` weekly auctions) | `5.2476%` (`2026-06-24`) | Primary official RBI 91-day T-bill auction cut-off yield (`2026-06` weekly average `5.34%` matches OECD `5.34%`) |
| **RBI WSS `Table 5` (`5T_*.XLSX`)** | Latest weekly/fortnightly snapshots | `5.86%` (`2026-11-20`) | Extends series past `2026-10` into `2026-11` |

**2010-01 to 2011-10 gap:** OECD `IND.M.IR3TIB.PA` begins `2011-11` (`8.87%`). All validation and test years (`2016–2025`) have 100% direct monthly coverage; for the initial 22 months of the first training fold (`2010-01` to `2011-10`), Phase 2 will either pull historical RBI 2010–2011 auction releases or clamp to the `2011-11` / RBI Table 59 floor with explicit provenance labelling.

---

## 5. Optional Stage 2 Universe

All 12 probed liquid large caps (`RELIANCE.NS`, `TCS.NS`, `HDFCBANK.NS`, `INFY.NS`, `ICICIBANK.NS`, `ITC.NS`, `LT.NS`, `SBIN.NS`, `HINDUNILVR.NS`, `KOTAKBANK.NS`, `BHARTIARTL.NS`, `AXISBANK.NS`) have continuous history since at least `2002` with `4,175–4,176` rows since `2010-01-01` and `0` missing closes.
