"""Phase 0 feasibility probe.

Verifies the local Python toolchain and probes every external dependency from this machine:
  1. Installed RL / ML / data packages and functional smoke checks (NumPy, PyTorch,
     Gymnasium CartPole-v1, Stable-Baselines3, statsmodels, scikit-learn, LightGBM).
  2. Tradable Nifty 50 ETF candidates via yfinance (history span, Open price quality,
     zero-volume days, splits, dividends, max daily log move).
  3. Second price source candidates (NSE bhavcopy archive URLs, NiftyIndices, local files).
  4. Indian 91-day T-bill risk-free rate sources (FRED, RBI, FBIL, CCIL).
  5. Optional Stage 2 liquid large-cap universe history coverage from 2010.

Outputs are saved to `runs/phase0/probe_python.json` for `docs/feasibility.md` and
DESIGN.md amendments.
"""

from __future__ import annotations

import importlib
import io
import json
import platform
import sys
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from finrl import __version__
from finrl.config import load_paths

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
TIMEOUT = 20

ETF_CANDIDATES = (
    "NIFTYBEES.NS",
    "SETFNIF50.NS",
    "UTINIFTETF.NS",
    "HDFCNIFETF.NS",
    "NIFTYIETF.NS",
    "^NSEI",
)

STAGE2_CANDIDATES = (
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "ICICIBANK.NS",
    "ITC.NS",
    "LT.NS",
    "SBIN.NS",
    "HINDUNILVR.NS",
    "KOTAKBANK.NS",
    "BHARTIARTL.NS",
    "AXISBANK.NS",
)


def _run(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    try:
        result: dict[str, Any] = {"ok": True, **fn()}
    except Exception as exc:  # noqa: BLE001 - every failure is recorded, never raised
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "trace": traceback.format_exc(limit=3),
        }
    result["check"] = name
    result["seconds"] = round((datetime.now(timezone.utc) - started).total_seconds(), 2)
    return result


def _package_version(mod_name: str) -> str | None:
    try:
        mod = importlib.import_module(mod_name)
    except Exception:  # noqa: BLE001
        return None
    return str(getattr(mod, "__version__", "installed"))


def check_libraries() -> dict[str, Any]:
    """Check installed packages and execute minimal functional smoke checks."""
    versions: dict[str, str | None] = {
        pkg: _package_version(pkg)
        for pkg in (
            "numpy",
            "pandas",
            "scipy",
            "matplotlib",
            "sklearn",
            "statsmodels",
            "torch",
            "gymnasium",
            "stable_baselines3",
            "yfinance",
            "requests",
            "openpyxl",
            "lxml",
            "pydantic",
            "typer",
            "pytest",
            "ruff",
            "mypy",
        )
    }

    smoke: dict[str, Any] = {}

    # Gymnasium CartPole-v1 check
    try:
        import gymnasium as gym

        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=42)
        next_obs, reward, terminated, truncated, _ = env.step(1)
        env.close()
        smoke["gymnasium_cartpole"] = {
            "ok": True,
            "obs_shape": list(np.asarray(obs).shape),
            "next_shape": list(np.asarray(next_obs).shape),
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        }
    except Exception as exc:  # noqa: BLE001
        smoke["gymnasium_cartpole"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # PyTorch backward smoke check
    try:
        import torch

        x = torch.tensor([[1.0, -0.5]], dtype=torch.float64)
        w = torch.tensor([[0.3], [0.7]], dtype=torch.float64, requires_grad=True)
        y = torch.tanh(x @ w).sum()
        y.backward()  # type: ignore[no-untyped-call]
        smoke["torch"] = {"ok": True, "grad_norm": float(w.grad.norm().item())}  # type: ignore[union-attr]
    except Exception as exc:  # noqa: BLE001
        smoke["torch"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # Stable-Baselines3 DQN import check
    try:
        from stable_baselines3 import DQN as SB3_DQN

        smoke["stable_baselines3_dqn"] = {"ok": True, "class": SB3_DQN.__name__}
    except Exception as exc:  # noqa: BLE001
        smoke["stable_baselines3_dqn"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # scikit-learn LogisticRegression + HistGradientBoostingClassifier fallback
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression

        rng = np.random.default_rng(0)
        xs = rng.normal(size=(80, 9))
        ys = (xs[:, 0] > 0).astype(int)
        lr = LogisticRegression().fit(xs, ys)
        hgb = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(xs, ys)
        smoke["sklearn_models"] = {
            "ok": True,
            "lr_proba_shape": list(lr.predict_proba(xs[:4]).shape),
            "histgb_proba_shape": list(hgb.predict_proba(xs[:4]).shape),
        }
    except Exception as exc:  # noqa: BLE001
        smoke["sklearn_models"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # LightGBM check (explicitly probes whether libomp/wheel works on this Mac)
    try:
        import lightgbm as lgb

        versions["lightgbm"] = str(getattr(lgb, "__version__", "installed"))
        rng = np.random.default_rng(0)
        xs = rng.normal(size=(80, 9))
        ys = (xs[:, 0] > 0).astype(int)
        clf = lgb.LGBMClassifier(n_estimators=10, random_state=0, verbose=-1)
        clf.fit(xs, ys)
        probs = np.asarray(clf.predict_proba(xs[:4]))
        smoke["lightgbm"] = {"ok": True, "proba_shape": list(probs.shape)}
    except Exception as exc:  # noqa: BLE001
        versions["lightgbm"] = None
        smoke["lightgbm"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # statsmodels ARIMA check
    try:
        from statsmodels.tsa.arima.model import ARIMA

        rng = np.random.default_rng(1)
        series = rng.normal(0.0, 0.01, size=60)
        fit = ARIMA(series, order=(2, 0, 2)).fit()
        fc = float(fit.get_forecast(steps=1).predicted_mean[0])
        smoke["statsmodels_arima"] = {"ok": True, "forecast_1": round(fc, 8)}
    except Exception as exc:  # noqa: BLE001
        smoke["statsmodels_arima"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return {"versions": versions, "smoke": smoke}


def summarize_price_frame(hist: pd.DataFrame, ticker: str) -> dict[str, Any]:
    """Compute Phase 0 quality summary for a yfinance OHLCV history DataFrame."""
    if hist.empty:
        return {"ticker": ticker, "ok": False, "error": "empty price history"}

    df = hist.copy()
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx
    df = df.sort_index()

    open_s = pd.to_numeric(df["Open"], errors="coerce")
    close_s = pd.to_numeric(df["Close"], errors="coerce")
    vol_s = pd.to_numeric(df["Volume"], errors="coerce") if "Volume" in df.columns else None

    valid_open = open_s.notna() & (open_s > 0)
    first_valid_open = str(open_s[valid_open].index[0].date()) if valid_open.any() else None

    since_2010 = df[df.index >= pd.Timestamp("2010-01-01")]
    since_2015 = df[df.index >= pd.Timestamp("2015-01-01")]

    valid_close = close_s[close_s > 0]
    log_rets = np.log(valid_close / valid_close.shift(1)).dropna()
    max_abs_ret = float(log_rets.abs().max()) if not log_rets.empty else 0.0

    splits_dict: dict[str, float] = {}
    if "Stock Splits" in df.columns:
        splits = df[df["Stock Splits"] > 0]["Stock Splits"]
        splits_dict = {str(k.date()): float(v) for k, v in splits.items()}

    div_count = int((df["Dividends"] > 0).sum()) if "Dividends" in df.columns else 0

    open_eq_close_since_2010 = 0
    if not since_2010.empty:
        o10 = pd.to_numeric(since_2010["Open"], errors="coerce")
        c10 = pd.to_numeric(since_2010["Close"], errors="coerce")
        open_eq_close_since_2010 = int(((o10 - c10).abs() < 1e-9).sum())

    return {
        "ticker": ticker,
        "ok": True,
        "rows": int(len(df)),
        "rows_since_2010": int(len(since_2010)),
        "rows_since_2015": int(len(since_2015)),
        "first_date": str(df.index[0].date()),
        "last_date": str(df.index[-1].date()),
        "first_valid_open_date": first_valid_open,
        "nan_open_count": int(open_s.isna().sum()),
        "zero_or_neg_open_count": int((open_s <= 0).sum()),
        "zero_volume_count": int((vol_s == 0).sum()) if vol_s is not None else None,
        "zero_volume_since_2010": (
            int((pd.to_numeric(since_2010["Volume"], errors="coerce") == 0).sum())
            if vol_s is not None and not since_2010.empty
            else None
        ),
        "open_eq_close_since_2010": open_eq_close_since_2010,
        "last_close": float(close_s.iloc[-1]),
        "max_abs_daily_log_ret": round(max_abs_ret, 6),
        "splits": splits_dict,
        "dividends_count": div_count,
    }


def check_etf_candidates() -> dict[str, Any]:
    """Probe Nifty 50 ETF candidate tickers and ^NSEI reference on yfinance."""
    import yfinance as yf

    results: list[dict[str, Any]] = []
    for ticker in ETF_CANDIDATES:
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period="max", auto_adjust=False, actions=True)
            summary = summarize_price_frame(hist, ticker)
            info = t.info or {}
            summary["currency"] = info.get("currency")
            summary["quoteType"] = info.get("quoteType")
            summary["shortName"] = info.get("shortName")
            results.append(summary)
        except Exception as exc:  # noqa: BLE001
            results.append({"ticker": ticker, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"candidates": results}


def check_bhavcopy_sources() -> dict[str, Any]:
    """Probe NSE bhavcopy archive URLs and verify NIFTYBEES row extraction."""
    import zipfile

    urls = {
        "nse_home": "https://www.nseindia.com/",
        "nse_bhavcopy_2019_split": (
            "https://nsearchives.nseindia.com/content/historical/EQUITIES/2019/DEC/"
            "cm19DEC2019bhav.csv.zip"
        ),
        "nse_old_bhavcopy_2024": (
            "https://nsearchives.nseindia.com/content/historical/EQUITIES/2024/JUL/"
            "cm05JUL2024bhav.csv.zip"
        ),
        "nse_udiff_bhavcopy_2026": (
            "https://nsearchives.nseindia.com/content/cm/"
            "BhavCopy_NSE_CM_0_0_0_20261112_F_0000.csv.zip"
        ),
    }
    probes: dict[str, Any] = {}
    session = requests.Session()
    session.headers.update(UA)
    for label, url in urls.items():
        try:
            resp = session.get(url, timeout=10)
            entry: dict[str, Any] = {
                "url": url,
                "status_code": resp.status_code,
                "content_type": resp.headers.get("Content-Type"),
                "bytes": len(resp.content),
                "ok": resp.status_code == 200 and len(resp.content) > 200,
            }
            if entry["ok"] and url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    bdf = pd.read_csv(zf.open(zf.namelist()[0]))
                sym_col = "SYMBOL" if "SYMBOL" in bdf.columns else "TckrSymb"
                hit = bdf[bdf[sym_col] == "NIFTYBEES"]
                if not hit.empty:
                    row = hit.iloc[0]
                    open_col = "OPEN" if "OPEN" in bdf.columns else "OpnPric"
                    close_col = "CLOSE" if "CLOSE" in bdf.columns else "ClsPric"
                    vol_col = "TOTTRDQTY" if "TOTTRDQTY" in bdf.columns else "TtlTradgVol"
                    entry["niftybees"] = {
                        "open": float(row[open_col]),
                        "close": float(row[close_col]),
                        "volume": int(row[vol_col]),
                    }
            probes[label] = entry
        except Exception as exc:  # noqa: BLE001
            probes[label] = {"url": url, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"endpoints": probes}


def check_tbill_sources() -> dict[str, Any]:
    """Probe Indian 91-day T-bill yield sources (OECD SDMX + RBI Handbook + RBI WSS)."""
    import re

    results: dict[str, Any] = {}

    oecd_url = (
        "https://sdmx.oecd.org/public/rest/data/"
        "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/IND.M.IR3TIB.PA.....?startPeriod=2010-01"
    )
    try:
        resp = requests.get(oecd_url, headers={**UA, "Accept": "application/json"}, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        obs = next(iter(payload["dataSets"][0]["series"].values()))["observations"]
        times = payload["structure"]["dimensions"]["observation"][0]["values"]
        pairs = sorted((times[int(k)]["id"], float(v[0])) for k, v in obs.items())
        results["oecd_IND_IR3TIB"] = {
            "ok": len(pairs) > 0,
            "months": len(pairs),
            "first_period": pairs[0][0],
            "first_pct": pairs[0][1],
            "last_period": pairs[-1][0],
            "last_pct": pairs[-1][1],
        }
    except Exception as exc:  # noqa: BLE001
        results["oecd_IND_IR3TIB"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        hb_url = (
            "https://rbi.org.in/Scripts/AnnualPublications.aspx"
            "?head=Handbook%20of%20Statistics%20on%20Indian%20Economy"
        )
        hb_html = requests.get(hb_url, headers=UA, timeout=12).text
        m218 = re.search(
            r"https://rbidocs\.rbi\.org\.in/rdocs/Publications/DOCs/218T_HBIE[^'\"]+\.XLSX",
            hb_html,
            re.I,
        )
        if m218 is None:
            raise ValueError("Table 218 XLSX link not found")
        xlsx_bytes = requests.get(m218.group(0), headers=UA, timeout=12).content
        df218 = pd.read_excel(io.BytesIO(xlsx_bytes), sheet_name=0)
        yields = pd.to_numeric(df218.iloc[7:, 12], errors="coerce").dropna()
        results["rbi_handbook_table218"] = {
            "ok": not yields.empty,
            "url": m218.group(0),
            "auction_rows": int(len(yields)),
            "latest_yield_pct": float(yields.iloc[-1]) if not yields.empty else None,
        }
    except Exception as exc:  # noqa: BLE001
        results["rbi_handbook_table218"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    try:
        nsdp_html = requests.get(
            "https://rbi.org.in/Scripts/BS_NSDPDisplay.aspx?param=4", headers=UA, timeout=12
        ).text
        m5t = re.search(
            r"https://rbidocs\.rbi\.org\.in/rdocs/Wss/DOCs/5T_[^'\"]+\.XLSX", nsdp_html, re.I
        )
        if m5t is None:
            raise ValueError("WSS 5T XLSX link not found")
        wss_bytes = requests.get(m5t.group(0), headers=UA, timeout=12).content
        df5 = pd.read_excel(io.BytesIO(wss_bytes), sheet_name=0)
        row_91 = df5[df5.iloc[:, 1].astype(str).str.contains("91-Day Treasury Bill", na=False)]
        latest_val = (
            float(pd.to_numeric(row_91.iloc[0, 2:], errors="coerce").dropna().iloc[-1])
            if not row_91.empty
            else None
        )
        results["rbi_wss_table5"] = {
            "ok": latest_val is not None,
            "url": m5t.group(0),
            "latest_yield_pct": latest_val,
        }
    except Exception as exc:  # noqa: BLE001
        results["rbi_wss_table5"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    return {"sources": results}


def check_stage2_universe() -> dict[str, Any]:
    """Probe ~12 liquid Indian large caps for Stage 2 pooled training coverage from 2010."""
    import yfinance as yf

    rows: list[dict[str, Any]] = []
    for ticker in STAGE2_CANDIDATES:
        try:
            hist = yf.Ticker(ticker).history(period="max", auto_adjust=True, actions=False)
            if hist.empty:
                rows.append({"ticker": ticker, "ok": False, "error": "empty"})
                continue
            idx = pd.to_datetime(hist.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            hist.index = idx
            since_2010 = hist[hist.index >= pd.Timestamp("2010-01-01")]
            rows.append(
                {
                    "ticker": ticker,
                    "ok": True,
                    "first_date": str(hist.index[0].date()),
                    "last_date": str(hist.index[-1].date()),
                    "rows_since_2010": int(len(since_2010)),
                    "nan_close_since_2010": int(since_2010["Close"].isna().sum()),
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append({"ticker": ticker, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"stocks": rows}


def run_probe(out_dir: Path | None = None, include_network: bool = True) -> dict[str, Any]:
    """Run all Phase 0 checks and persist JSON output under `runs/phase0/`."""
    paths = load_paths()
    checks: list[dict[str, Any]] = [_run("libraries", check_libraries)]
    if include_network:
        checks.extend(
            [
                _run("etf_candidates", check_etf_candidates),
                _run("bhavcopy_sources", check_bhavcopy_sources),
                _run("tbill_sources", check_tbill_sources),
                _run("stage2_universe", check_stage2_universe),
            ]
        )

    report: dict[str, Any] = {
        "probe_version": __version__,
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": f"{platform.system()} {platform.release()} {platform.machine()}",
        "checks": checks,
    }
    target = out_dir or (paths.runs_dir / "phase0")
    target.mkdir(parents=True, exist_ok=True)
    path = target / "probe_python.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    report["written_to"] = str(path)
    return report


if __name__ == "__main__":
    out = run_probe()
    for c in out["checks"]:
        status = "OK  " if c["ok"] else "FAIL"
        print(f"{status} {c['check']:<22} {c['seconds']:>6}s  {c.get('error', '')}")
    print(f"written to {out['written_to']}")
