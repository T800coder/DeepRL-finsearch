"""Data integrity checks and cross-source reconciliation against NSE Bhavcopy.

Guards v1 defect 11 (unverified prices, zero-volume/corrupted bars, missing second source).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

RECONCILE_TOL_PCT = 0.5
SPLIT_DATE_NIFTYBEES = pd.Timestamp("2019-12-19")
SPLIT_RATIO_NIFTYBEES = 10.0


def run_ohlcv_checks(
    df: pd.DataFrame,
    calendar_dates: pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """Run Spec Section 4 load checks on an OHLCV DataFrame."""
    work = df.copy()
    work["Date"] = pd.to_datetime(work["Date"]).dt.tz_localize(None)
    work = work.sort_values("Date").reset_index(drop=True)

    dup_dates = work[work["Date"].duplicated()]["Date"].dt.strftime("%Y-%m-%d").tolist()

    o = pd.to_numeric(work["Open"], errors="coerce")
    h = pd.to_numeric(work["High"], errors="coerce")
    lo = pd.to_numeric(work["Low"], errors="coerce")
    c = pd.to_numeric(work["Close"], errors="coerce")
    v = pd.to_numeric(work["Volume"], errors="coerce")

    non_pos = work[(o <= 0) | (c <= 0) | (h <= 0) | (lo <= 0) | o.isna() | c.isna()]
    bad_ohlc = work[(h < o) | (h < c) | (h < lo) | (c < lo) | (o < lo)]

    zero_vol_dates = work[v == 0]["Date"].dt.strftime("%Y-%m-%d").tolist()
    pos_v = v[v > 0]
    med_v = float(pos_v.median()) if not pos_v.empty else 0.0
    outlier_vol = work[v > 15.0 * med_v] if med_v > 0 else work.iloc[0:0]

    log_ret = np.log(c / c.shift(1))
    big_moves = work[log_ret.abs() > 0.10]
    big_move_list = [
        {
            "date": str(work.loc[i, "Date"].date()),
            "open": round(float(o.loc[i]), 4),
            "close": round(float(c.loc[i]), 4),
            "log_ret": round(float(log_ret.loc[i]), 6),
        }
        for i in big_moves.index
    ]

    missing_vs_cal: list[str] = []
    extra_vs_cal: list[str] = []
    if calendar_dates is not None and len(work) > 0:
        cal = pd.DatetimeIndex(calendar_dates).tz_localize(None)
        lo_d, hi_d = work["Date"].iloc[0], work["Date"].iloc[-1]
        cal_in_span = cal[(cal >= lo_d) & (cal <= hi_d)]
        have = set(work["Date"])
        cal_set = set(cal_in_span)
        missing_vs_cal = sorted(d.strftime("%Y-%m-%d") for d in (cal_set - have))
        extra_vs_cal = sorted(d.strftime("%Y-%m-%d") for d in (have - cal_set))

    return {
        "rows": int(len(work)),
        "first_date": str(work["Date"].iloc[0].date()) if len(work) else None,
        "last_date": str(work["Date"].iloc[-1].date()) if len(work) else None,
        "duplicate_dates": dup_dates,
        "non_positive_price_rows": int(len(non_pos)),
        "ohlc_invariant_violations": int(len(bad_ohlc)),
        "zero_volume_count": len(zero_vol_dates),
        "zero_volume_sample": zero_vol_dates[:15],
        "outlier_volume_count": int(len(outlier_vol)),
        "big_moves_gt_10pct": big_move_list,
        "missing_vs_calendar_count": len(missing_vs_cal),
        "missing_vs_calendar_sample": missing_vs_cal[:15],
        "extra_vs_calendar_count": len(extra_vs_cal),
        "clean_ohlc": bool(len(dup_dates) == 0 and len(non_pos) == 0 and len(bad_ohlc) == 0),
    }


def reconcile_and_repair_with_bhavcopy(
    yahoo_df: pd.DataFrame,
    bhavcopy_df: pd.DataFrame,
    split_date: pd.Timestamp = SPLIT_DATE_NIFTYBEES,
    split_ratio: float = SPLIT_RATIO_NIFTYBEES,
    tol_pct: float = RECONCILE_TOL_PCT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare Yahoo NIFTYBEES prices against NSE Bhavcopy and repair verified Yahoo bugs.

    Repairs applied strictly from official NSE exchange bhavcopy:
      1. Split-adjusted NSE Bhavcopy prices replace Yahoo rows when Close differs > tol_pct
         (fixes Yahoo's Dec 19-20, 2019 10x split misapplication).
      2. Split-adjusted NSE Bhavcopy OHLCV replaces Yahoo rows where Yahoo reports Volume==0
         or Open==Close while NSE Bhavcopy recorded active trading (Volume > 0, Open != Close).
      3. Any OHLC bound violation (e.g., High < Open due to Yahoo rounding) is snapped cleanly
         to NSE Bhavcopy if available or clipped consistently.
    """
    ydf = yahoo_df.copy()
    ydf["Date"] = pd.to_datetime(ydf["Date"]).dt.tz_localize(None)
    ydf = ydf.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    bdf = bhavcopy_df.copy()
    bdf["Date"] = pd.to_datetime(bdf["Date"]).dt.tz_localize(None)
    bdf = bdf.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    # Convert pre-split NSE Bhavcopy prices to post-split basis
    pre_split = bdf["Date"] < split_date
    for col in ("Open", "High", "Low", "Close"):
        bdf[f"Adj_{col}"] = np.where(pre_split, bdf[col] / split_ratio, bdf[col])
    bdf["Adj_Volume"] = np.where(pre_split, bdf["Volume"] * split_ratio, bdf["Volume"])

    bhav_by_date = bdf.set_index("Date")
    mismatches_before: list[dict[str, Any]] = []
    repaired_rows: list[dict[str, Any]] = []
    compared = 0
    matched_before = 0

    for idx in range(len(ydf)):
        dt = ydf.loc[idx, "Date"]
        if dt not in bhav_by_date.index:
            continue
        compared += 1
        brow = bhav_by_date.loc[dt]
        y_close = float(ydf.loc[idx, "Close"])
        y_open = float(ydf.loc[idx, "Open"])
        y_vol = float(ydf.loc[idx, "Volume"])
        b_close = float(brow["Adj_Close"])
        b_open = float(brow["Adj_Open"])
        b_high = float(brow["Adj_High"])
        b_low = float(brow["Adj_Low"])
        b_vol = float(brow["Adj_Volume"])

        diff_close_pct = abs(y_close - b_close) / max(abs(b_close), 1e-12) * 100.0
        diff_open_pct = abs(y_open - b_open) / max(abs(b_open), 1e-12) * 100.0

        reason: str | None = None
        if diff_close_pct > tol_pct:
            mismatches_before.append(
                {
                    "date": str(dt.date()),
                    "yahoo_close": round(y_close, 4),
                    "bhavcopy_adj_close": round(b_close, 4),
                    "diff_close_pct": round(diff_close_pct, 4),
                    "yahoo_open": round(y_open, 4),
                    "bhavcopy_adj_open": round(b_open, 4),
                }
            )
            reason = f"close_mismatch_{diff_close_pct:.2f}pct"
        else:
            matched_before += 1
            if (y_vol == 0.0 or abs(y_open - y_close) < 1e-9) and b_vol > 0.0:
                reason = "yahoo_zero_vol_or_flat_bar"
            elif diff_open_pct > tol_pct:
                reason = f"open_mismatch_{diff_open_pct:.2f}pct"

        if reason is not None:
            ydf.loc[idx, "Open"] = b_open
            ydf.loc[idx, "High"] = b_high
            ydf.loc[idx, "Low"] = b_low
            ydf.loc[idx, "Close"] = b_close
            ydf.loc[idx, "Volume"] = b_vol
            repaired_rows.append(
                {
                    "date": str(dt.date()),
                    "reason": reason,
                    "old_open": round(y_open, 4),
                    "new_open": round(b_open, 4),
                    "old_close": round(y_close, 4),
                    "new_close": round(b_close, 4),
                }
            )

    # Enforce strict OHLC envelope on any minor rounding artifacts (e.g. High < max(O, C))
    ydf["High"] = ydf[["Open", "High", "Low", "Close"]].max(axis=1)
    ydf["Low"] = ydf[["Open", "High", "Low", "Close"]].min(axis=1)

    # Re-verify after repair
    mismatches_after = 0
    for idx in range(len(ydf)):
        dt = ydf.loc[idx, "Date"]
        if dt not in bhav_by_date.index:
            continue
        b_close = float(bhav_by_date.loc[dt, "Adj_Close"])
        y_close = float(ydf.loc[idx, "Close"])
        if abs(y_close - b_close) / max(abs(b_close), 1e-12) * 100.0 > tol_pct:
            mismatches_after += 1

    report: dict[str, Any] = {
        "tolerance_pct": tol_pct,
        "dates_compared": compared,
        "matched_before_repair": matched_before,
        "mismatches_before_repair_count": len(mismatches_before),
        "mismatches_before_repair": mismatches_before,
        "repaired_rows_count": len(repaired_rows),
        "repaired_rows_sample": repaired_rows[:25],
        "mismatches_after_repair_count": mismatches_after,
    }
    return ydf, report
