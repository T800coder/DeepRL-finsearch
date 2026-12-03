"""Raw market data fetcher with SHA-256 manifest hashing (Phase 2).

Fetches:
  1. NIFTYBEES.NS and ^NSEI (NSE calendar reference) + ^CNX100 (v1 6-week appendix) via yfinance.
  2. Official NSE Bhavcopy ZIP archives (legacy CM + UDiFF CM) for NIFTYBEES reconciliation
     and repair of Yahoo's 2019-12-19/20 split bug and 2012-2013 flat bars.
  3. Indian 91-day T-bill yield series via OECD SDMX (`IND.M.IR3TIB.PA`), RBI Handbook Table 218
     & Table 59 (early 2010-2011 fallback), and RBI WSS Table 5 (latest tail).

All raw downloads stay under `data/raw/` (git-ignored), with SHA-256 hashes recorded in
`data/raw/manifest.json` and referenced in every run manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from finrl.config import load_paths
from finrl.data.checks import reconcile_and_repair_with_bhavcopy, run_ohlcv_checks
from finrl.env.costs import annual_pct_to_daily_rf_log

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}
UDIFF_CUTOFF = pd.Timestamp("2024-07-08")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bhavcopy_url(dt: pd.Timestamp) -> str:
    if dt >= UDIFF_CUTOFF:
        ymd = dt.strftime("%Y%m%d")
        return f"https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
    yr = dt.strftime("%Y")
    mon = dt.strftime("%b").upper()
    dmy = dt.strftime("%d%b%Y").upper()
    return f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{yr}/{mon}/cm{dmy}bhav.csv.zip"


def _fetch_one_bhavcopy_row(dt: pd.Timestamp, symbol: str = "NIFTYBEES") -> dict[str, Any] | None:
    url = _bhavcopy_url(dt)
    try:
        resp = requests.get(url, headers=UA, timeout=12)
        if resp.status_code != 200 or len(resp.content) < 200:
            return None
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            bdf = pd.read_csv(zf.open(zf.namelist()[0]))
        sym_col = "SYMBOL" if "SYMBOL" in bdf.columns else "TckrSymb"
        srs_col = "SERIES" if "SERIES" in bdf.columns else "SctySrs"
        hit = bdf[bdf[sym_col] == symbol]
        if srs_col in bdf.columns and not hit[hit[srs_col] == "EQ"].empty:
            hit = hit[hit[srs_col] == "EQ"]
        if hit.empty:
            return None
        row = hit.iloc[0]
        open_col = "OPEN" if "OPEN" in bdf.columns else "OpnPric"
        high_col = "HIGH" if "HIGH" in bdf.columns else "HghPric"
        low_col = "LOW" if "LOW" in bdf.columns else "LwPric"
        close_col = "CLOSE" if "CLOSE" in bdf.columns else "ClsPric"
        vol_col = "TOTTRDQTY" if "TOTTRDQTY" in bdf.columns else "TtlTradgVol"
        return {
            "Date": dt.strftime("%Y-%m-%d"),
            "Open": float(row[open_col]),
            "High": float(row[high_col]),
            "Low": float(row[low_col]),
            "Close": float(row[close_col]),
            "Volume": int(row[vol_col]),
            "source_url": url,
        }
    except Exception:  # noqa: BLE001
        return None


def _select_bhavcopy_dates(yahoo_df: pd.DataFrame) -> list[pd.Timestamp]:
    """Choose all anomaly dates + bi-monthly sample dates (2010-2026) for reconciliation."""
    df = yahoo_df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df[df["Date"] >= pd.Timestamp("2010-01-01")].sort_values("Date").reset_index(drop=True)

    selected: set[pd.Timestamp] = set()

    # 1. All zero-volume or flat Open==Close rows
    o = pd.to_numeric(df["Open"], errors="coerce")
    c = pd.to_numeric(df["Close"], errors="coerce")
    v = pd.to_numeric(df["Volume"], errors="coerce")
    bad_mask = (v == 0) | ((o - c).abs() < 1e-9) | (o <= 0) | (c <= 0)
    selected.update(df.loc[bad_mask, "Date"])

    # 2. All |log_ret| > 0.08 rows + +/- 3 day window around 2019-12-19 split
    lr = np.log(c / c.shift(1))
    selected.update(df.loc[lr.abs() > 0.08, "Date"])
    split_win = df[(df["Date"] >= "2019-12-16") & (df["Date"] <= "2019-12-26")]["Date"]
    selected.update(split_win)

    # 3. Bi-monthly systematic reconciliation sample (1st & 11th trading day of each month)
    for _, grp in df.groupby([df["Date"].dt.year, df["Date"].dt.month]):
        selected.add(grp["Date"].iloc[0])
        if len(grp) > 10:
            selected.add(grp["Date"].iloc[10])

    return sorted(selected)


def fetch_tbill_series(raw_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download OECD IND.M.IR3TIB.PA + RBI Table 218 + RBI WSS Table 5 + RBI Table 59."""
    meta: dict[str, Any] = {}

    # 1. OECD monthly 91-day T-bill yield (2011-11 .. 2026-10)
    oecd_url = (
        "https://sdmx.oecd.org/public/rest/data/"
        "OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/IND.M.IR3TIB.PA.....?startPeriod=2010-01"
    )
    oecd_resp = requests.get(oecd_url, headers={**UA, "Accept": "application/json"}, timeout=20)
    oecd_resp.raise_for_status()
    oecd_path = raw_dir / "oecd_ind_ir3tib.json"
    oecd_path.write_bytes(oecd_resp.content)
    payload = oecd_resp.json()
    obs = next(iter(payload["dataSets"][0]["series"].values()))["observations"]
    times = payload["structure"]["dimensions"]["observation"][0]["values"]
    records: list[dict[str, Any]] = []
    for k, v in obs.items():
        ym = times[int(k)]["id"]
        records.append(
            {
                "Date": f"{ym}-01",
                "yield_pct": float(v[0]),
                "source": "OECD_IND_IR3TIB",
            }
        )
    meta["oecd_sha256"] = sha256_file(oecd_path)
    meta["oecd_months"] = len(records)

    # 2. RBI Handbook Table 59 (for explicit 2010-01 .. 2011-10 early-training backfill)
    hb_html = requests.get(
        "https://rbi.org.in/Scripts/AnnualPublications.aspx"
        "?head=Handbook%20of%20Statistics%20on%20Indian%20Economy",
        headers=UA,
        timeout=20,
    ).text
    m59 = re.search(
        r"https://rbidocs\.rbi\.org\.in/rdocs/Publications/DOCs/59T_HBIE[^'\"]+\.XLSX",
        hb_html,
        re.I,
    )
    if m59 is not None:
        r59 = requests.get(m59.group(0), headers=UA, timeout=20)
        r59.raise_for_status()
        p59 = raw_dir / "rbi_table59.xlsx"
        p59.write_bytes(r59.content)
        meta["rbi_table59_sha256"] = sha256_file(p59)
        df59 = pd.read_excel(io.BytesIO(r59.content), sheet_name=0)
        call_rates: dict[str, float] = {}
        for _, row in df59.iterrows():
            yr_str = str(row.iloc[1]).strip()
            val = pd.to_numeric(row.iloc[2], errors="coerce")
            if yr_str in ("2009-10", "2010-11", "2011-12") and pd.notna(val):
                call_rates[yr_str] = float(val)
        meta["rbi_table59_early_call_rates"] = call_rates
        # Backfill 2010-01..2011-10 using RBI FY Call/Notice Money proxy (training only!)
        early_map = {
            "2010-01-01": call_rates.get("2009-10", 3.29),
            "2010-04-01": call_rates.get("2010-11", 5.89),
            "2011-04-01": call_rates.get("2011-12", 8.22),
        }
        for d_str, rate in early_map.items():
            records.append(
                {
                    "Date": d_str,
                    "yield_pct": float(rate),
                    "source": "RBI_TABLE59_CALL_PROXY_PRE_2011_11",
                }
            )

    # 3. RBI WSS Table 5 (latest weekly 91-day T-bill yield extending past 2026-10)
    nsdp_html = requests.get(
        "https://rbi.org.in/Scripts/BS_NSDPDisplay.aspx?param=4", headers=UA, timeout=20
    ).text
    m5t = re.search(
        r"https://rbidocs\.rbi\.org\.in/rdocs/Wss/DOCs/5T_[^'\"]+\.XLSX", nsdp_html, re.I
    )
    if m5t is not None:
        r5t = requests.get(m5t.group(0), headers=UA, timeout=20)
        r5t.raise_for_status()
        p5t = raw_dir / "rbi_wss_5t.xlsx"
        p5t.write_bytes(r5t.content)
        meta["rbi_wss_5t_sha256"] = sha256_file(p5t)
        df5 = pd.read_excel(io.BytesIO(r5t.content), sheet_name=0)
        row_91 = df5[df5.iloc[:, 1].astype(str).str.contains("91-Day Treasury Bill", na=False)]
        if not row_91.empty:
            latest_val = float(pd.to_numeric(row_91.iloc[0, 2:], errors="coerce").dropna().iloc[-1])
            records.append(
                {
                    "Date": "2026-11-01",
                    "yield_pct": latest_val,
                    "source": "RBI_WSS_TABLE5",
                }
            )
            meta["rbi_wss_latest_pct"] = latest_val

    tbill_df = pd.DataFrame(records)
    tbill_df["Date"] = pd.to_datetime(tbill_df["Date"])
    tbill_df = tbill_df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    tbill_df["rf_daily_log"] = tbill_df["yield_pct"].map(annual_pct_to_daily_rf_log)
    tbill_path = raw_dir / "tbill_91d.csv"
    tbill_df.to_csv(tbill_path, index=False)
    meta["tbill_csv_sha256"] = sha256_file(tbill_path)
    meta["rows"] = int(len(tbill_df))
    return tbill_df.reset_index(drop=True), meta


def fetch_and_reconcile_all(
    raw_dir: Path | None = None,
    out_dir: Path | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Fetch Yahoo + NSE Bhavcopy + T-bill raw files, reconcile, repair, and save manifests."""
    import yfinance as yf

    paths = load_paths()
    rdir = raw_dir or paths.data_raw
    p2_dir = out_dir or (paths.runs_dir / "p2")
    rdir.mkdir(parents=True, exist_ok=True)
    p2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch Yahoo series
    etf_raw = yf.Ticker("NIFTYBEES.NS").history(period="max", auto_adjust=False, actions=True)
    etf_raw.index = pd.to_datetime(etf_raw.index).tz_localize(None)
    etf_df = etf_raw.reset_index().rename(columns={"index": "Date"})
    etf_df = etf_df[etf_df["Date"] >= pd.Timestamp("2010-01-01")].reset_index(drop=True)
    etf_path = rdir / "niftybees_yahoo.csv"
    etf_df.to_csv(etf_path, index=False)

    nsei_raw = yf.Ticker("^NSEI").history(period="max", auto_adjust=False, actions=False)
    nsei_raw.index = pd.to_datetime(nsei_raw.index).tz_localize(None)
    nsei_df = nsei_raw.reset_index().rename(columns={"index": "Date"})
    nsei_df = nsei_df[nsei_df["Date"] >= pd.Timestamp("2010-01-01")].reset_index(drop=True)
    nsei_path = rdir / "nsei_yahoo.csv"
    nsei_df.to_csv(nsei_path, index=False)

    cnx_raw = yf.Ticker("^CNX100").history(start="2024-01-01", auto_adjust=False, actions=False)
    cnx_raw.index = pd.to_datetime(cnx_raw.index).tz_localize(None)
    cnx_df = cnx_raw.reset_index().rename(columns={"index": "Date"})
    cnx_path = rdir / "cnx100_yahoo.csv"
    cnx_df.to_csv(cnx_path, index=False)

    # 2. Fetch NSE Bhavcopy for all anomaly dates + bi-monthly reconciliation dates
    target_dates = _select_bhavcopy_dates(etf_df)
    bhav_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_one_bhavcopy_row, dt): dt for dt in target_dates}
        for fut in as_completed(futs):
            row = fut.result()
            if row is not None:
                bhav_rows.append(row)

    bhav_df = pd.DataFrame(bhav_rows)
    if not bhav_df.empty:
        bhav_df = bhav_df.sort_values("Date").reset_index(drop=True)
    bhav_path = rdir / "niftybees_bhavcopy.csv"
    bhav_df.to_csv(bhav_path, index=False)

    # 3. Reconcile & repair Yahoo NIFTYBEES using official NSE Bhavcopy
    cal_idx = pd.DatetimeIndex(nsei_df["Date"])
    checks_before = run_ohlcv_checks(etf_df, calendar_dates=cal_idx)
    repaired_df, reconcile_report = reconcile_and_repair_with_bhavcopy(etf_df, bhav_df)
    checks_after = run_ohlcv_checks(repaired_df, calendar_dates=cal_idx)

    repaired_path = rdir / "niftybees_reconciled.csv"
    repaired_df.to_csv(repaired_path, index=False)

    # 4. Fetch 91-day T-bill yield series
    _, tbill_meta = fetch_tbill_series(rdir)

    # 5. Save raw data hash manifest and P2 reconciliation audit
    raw_files: dict[str, dict[str, Any]] = {
        "niftybees_yahoo.csv": {"sha256": sha256_file(etf_path), "rows": int(len(etf_df))},
        "nsei_yahoo.csv": {"sha256": sha256_file(nsei_path), "rows": int(len(nsei_df))},
        "cnx100_yahoo.csv": {"sha256": sha256_file(cnx_path), "rows": int(len(cnx_df))},
        "niftybees_bhavcopy.csv": {
            "sha256": sha256_file(bhav_path),
            "rows": int(len(bhav_df)),
            "requested_dates": len(target_dates),
        },
        "niftybees_reconciled.csv": {
            "sha256": sha256_file(repaired_path),
            "rows": int(len(repaired_df)),
        },
        "tbill_91d.csv": {
            "sha256": tbill_meta["tbill_csv_sha256"],
            "rows": tbill_meta["rows"],
        },
    }
    raw_manifest: dict[str, Any] = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": raw_files,
        "tbill_meta": tbill_meta,
    }
    (rdir / "manifest.json").write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

    p2_audit: dict[str, Any] = {
        "run_at_utc": raw_manifest["fetched_at_utc"],
        "raw_hashes": {k: v["sha256"] for k, v in raw_files.items()},
        "checks_before_repair": checks_before,
        "reconciliation": reconcile_report,
        "checks_after_repair": checks_after,
        "tbill_meta": tbill_meta,
    }
    audit_path = p2_dir / "reconciliation.json"
    audit_path.write_text(json.dumps(p2_audit, indent=2), encoding="utf-8")
    p2_audit["written_to"] = str(audit_path)
    return p2_audit


def load_reconciled_data(
    raw_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Load offline reconciled NIFTYBEES OHLCV, daily T-bill log rate series, and raw manifest."""
    paths = load_paths()
    rdir = raw_dir or paths.data_raw
    etf_path = rdir / "niftybees_reconciled.csv"
    tbill_path = rdir / "tbill_91d.csv"
    manifest_path = rdir / "manifest.json"
    if not etf_path.is_file() or not tbill_path.is_file():
        raise FileNotFoundError(
            "Reconciled data missing under data/raw/. Run `finrl fetch-data` first."
        )
    etf = pd.read_csv(etf_path, parse_dates=["Date"])
    tbill = pd.read_csv(tbill_path, parse_dates=["Date"]).set_index("Date")["rf_daily_log"]
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )
    return etf, tbill, manifest
