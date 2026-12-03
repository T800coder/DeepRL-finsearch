"""Unit tests for OHLCV data quality checks and NSE Bhavcopy reconciliation/repair."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.data.checks import reconcile_and_repair_with_bhavcopy, run_ohlcv_checks


def test_reconcile_repairs_split_bug_and_zero_volume_flat_bar() -> None:
    dates = pd.to_datetime(
        ["2013-06-10", "2019-12-18", "2019-12-19", "2019-12-20", "2019-12-23"]
    )
    # Mirror real Phase 0 Yahoo defects: flat bar in 2013 and 10x error on 2019-12-19/20
    yahoo = pd.DataFrame(
        {
            "Date": dates,
            "Open": [59.15, 128.995, 12.92, 13.495, 131.20],
            "High": [59.15, 129.432, 13.033, 13.495, 131.25],
            "Low": [59.15, 128.210, 12.905, 12.978, 129.28],
            "Close": [59.15, 129.254, 13.02, 13.034, 129.93],
            "Volume": [0, 219_460, 2_715_930, 2_466_900, 318_322],
        }
    )
    # True NSE Bhavcopy (unsplit pre-2019-12-19, post-split from 2019-12-19)
    bhav = pd.DataFrame(
        {
            "Date": dates,
            "Open": [593.01, 1289.95, 129.20, 134.95, 131.20],
            "High": [595.77, 1294.32, 130.33, 134.95, 131.25],
            "Low": [588.30, 1282.10, 129.05, 129.78, 129.28],
            "Close": [590.59, 1292.54, 130.20, 130.34, 129.93],
            "Volume": [42_210, 21_946, 271_593, 246_690, 318_322],
        }
    )

    before = run_ohlcv_checks(yahoo)
    assert before["zero_volume_count"] == 1
    assert len(before["big_moves_gt_10pct"]) >= 2

    repaired, report = reconcile_and_repair_with_bhavcopy(yahoo, bhav)
    assert report["mismatches_before_repair_count"] == 2
    assert report["repaired_rows_count"] == 3
    assert report["mismatches_after_repair_count"] == 0

    after = run_ohlcv_checks(repaired)
    assert after["clean_ohlc"] is True
    assert after["zero_volume_count"] == 0
    assert np.isclose(repaired.loc[2, "Close"], 130.20)
    assert np.isclose(repaired.loc[0, "Open"], 59.301)
