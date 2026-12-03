"""Stage 2 pooled 10-stock Nifty large-cap universe fetcher and offline loader (Phase 5).

Selection rule (frozen prior to running any Stage 2 agent, per Spec Section 6):
  Top 10 liquid Nifty 50 stalwarts continuously listed since 2010-01-01 across diversified
  sectors (Energy, IT, Banking/Financials, FMCG, Engineering/Infrastructure).
Survivorship bias disclosure:
  Conditioning on continuous 2010-2026 listing and index stature introduces survivorship
  bias on the 10-stock panel itself. Evaluation therefore reports BOTH (a) transfer to the
  unbiased single ETF `NIFTYBEES.NS` and (b) mean across the 10-stock panel.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finrl.config import load_paths
from finrl.data.checks import run_ohlcv_checks
from finrl.data.features import build_trading_dataset
from finrl.data.fetch import sha256_file

STAGE2_TICKERS: tuple[str, ...] = (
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
)

STAGE2_SELECTION_RULE = (
    "10 diversified liquid Nifty 50 large caps continuously listed since 2010-01-01; "
    "fixed a priori before any Stage 2 results. Note: survivor selection creates upward "
    "survivorship bias on the 10-stock panel, so Stage 2 policies are evaluated both on "
    "the 10-stock panel and transferred to NIFTYBEES.NS."
)


def _normalize_yahoo_ohlcv(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    out = df.reset_index().rename(columns={"index": "Date"})
    if "Date" not in out.columns and "Datetime" in out.columns:
        out = out.rename(columns={"Datetime": "Date"})
    out["Date"] = pd.to_datetime(out["Date"]).dt.tz_localize(None)
    out = out[out["Date"] >= pd.Timestamp("2010-01-01")].sort_values("Date")
    out = out.drop_duplicates(subset=["Date"]).reset_index(drop=True)

    # Guard rare adjusted-OHLC rounding drift (`High < Open/Close` or `Low > Open/Close`)
    o = pd.to_numeric(out["Open"], errors="coerce")
    h = pd.to_numeric(out["High"], errors="coerce")
    lo = pd.to_numeric(out["Low"], errors="coerce")
    c = pd.to_numeric(out["Close"], errors="coerce")
    out["Open"] = o
    out["Close"] = c
    out["High"] = np.maximum(h, np.maximum(o, c))
    out["Low"] = np.minimum(lo, np.minimum(o, c))
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0)
    keep = ["Date", "Open", "High", "Low", "Close", "Volume"]
    return out[keep].dropna(subset=["Open", "High", "Low", "Close"]).reset_index(drop=True)


def fetch_stage2_universe(
    tickers: tuple[str, ...] = STAGE2_TICKERS,
) -> dict[str, Any]:
    """Download split/dividend-adjusted daily OHLCV for the 10-stock Stage 2 universe."""
    import yfinance as yf

    paths = load_paths()
    s2_dir = paths.data_raw / "stage2"
    p5_dir = paths.runs_dir / "p5"
    s2_dir.mkdir(parents=True, exist_ok=True)
    p5_dir.mkdir(parents=True, exist_ok=True)

    nsei_path = paths.data_raw / "nsei_yahoo.csv"
    cal_idx: pd.DatetimeIndex | None = None
    if nsei_path.is_file():
        nsei_df = pd.read_csv(nsei_path, parse_dates=["Date"])
        cal_idx = pd.DatetimeIndex(nsei_df["Date"])

    records: dict[str, dict[str, Any]] = {}
    all_clean = True
    for ticker in tickers:
        hist = yf.Ticker(ticker).history(start="2010-01-01", auto_adjust=True, actions=False)
        clean_df = _normalize_yahoo_ohlcv(hist)
        checks = run_ohlcv_checks(clean_df, calendar_dates=cal_idx)
        if not checks["clean_ohlc"] or int(checks["rows"]) < 3_500:
            all_clean = False

        csv_path = s2_dir / f"{ticker}.csv"
        clean_df.to_csv(csv_path, index=False)
        records[ticker] = {
            "csv_name": csv_path.name,
            "sha256": sha256_file(csv_path),
            "checks": checks,
        }

    manifest: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "selection_rule": STAGE2_SELECTION_RULE,
        "tickers": list(tickers),
        "all_clean_ohlc": all_clean,
        "stocks": records,
    }
    out_path = p5_dir / "stage2_data_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["written_to"] = str(out_path)
    return manifest


def load_stage2_datasets(
    rf_daily: pd.Series,
    raw_dir: Path | None = None,
    tickers: tuple[str, ...] = STAGE2_TICKERS,
) -> dict[str, pd.DataFrame]:
    """Load offline Stage 2 stock CSVs and build causal 9-feature datasets."""
    paths = load_paths()
    s2_dir = (raw_dir or paths.data_raw) / "stage2"
    datasets: dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        csv_path = s2_dir / f"{ticker}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Stage 2 stock CSV missing: {csv_path}. Run `finrl fetch-stage2` first."
            )
        raw_df = pd.read_csv(csv_path, parse_dates=["Date"])
        datasets[ticker] = build_trading_dataset(raw_df, rf_daily)
    return datasets
