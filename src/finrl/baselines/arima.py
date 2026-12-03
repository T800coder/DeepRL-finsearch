"""ARIMA(2,0,2) walk-forward baseline with corrected timing (guards v1 defects 1, 14).

Timing guarantee:
  At close of day t, daily close-to-close log returns r_0..r_t have been observed.
  We append r_t to the Kalman filter state (refit=False) BEFORE requesting the
  1-step-ahead forecast E[r_{t+1} | F_t]. Thus the forecast strictly predicts the
  unseen return after Close_t, fixing v1's one-day-late signal bug.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from statsmodels.tsa.arima.model import ARIMA

from finrl.data.splits import WalkForwardFold
from finrl.eval.ledger import ConfigLedger

FloatArray = NDArray[np.float64]


def fit_predict_arima_fold(
    fold: WalkForwardFold,
    full_dataset: pd.DataFrame,
    order: tuple[int, int, int] = (2, 0, 2),
    ledger: ConfigLedger | None = None,
    phase: str = "P3",
) -> tuple[FloatArray, dict[str, Any]]:
    """Fit ARIMA on fold's training daily log returns and walk forward into test year."""
    train_rets = fold.train_df["ret_1d"].to_numpy(dtype=np.float64)
    train_end_date = fold.train_df["Date"].iloc[-1]
    test_start_date = fold.test_df["Date"].iloc[0]
    test_end_date = fold.test_df["Date"].iloc[-1]

    # Intermediate returns strictly between train_end and test_start (val + purged gap)
    bridge_df = full_dataset[
        (full_dataset["Date"] > train_end_date) & (full_dataset["Date"] < test_start_date)
    ]
    bridge_rets = bridge_df["ret_1d"].to_numpy(dtype=np.float64)
    test_rets = fold.test_df["ret_1d"].to_numpy(dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(train_rets, order=order).fit()
        current = fit
        if len(bridge_rets) > 0:
            current = current.append(bridge_rets, refit=False)

        forecasts = np.empty(len(test_rets), dtype=np.float64)
        for i in range(len(test_rets)):
            # Day t's ret_1d is known at Close_t BEFORE choosing action a_t
            current = current.append([test_rets[i]], refit=False)
            fc = current.get_forecast(steps=1).predicted_mean
            forecasts[i] = float(fc.iloc[0] if hasattr(fc, "iloc") else fc[0])

    positions = (forecasts > 0.0).astype(np.float64)

    if ledger is not None:
        ledger.record(
            phase=phase,
            strategy="arima_2_0_2",
            fold_id=fold.fold_id,
            test_year=fold.test_year,
            config_id=f"arima_{order[0]}_{order[1]}_{order[2]}",
            params={"order": list(order)},
            val_metric_name="fixed_order",
            val_metric_value=0.0,
            selected=True,
        )

    info: dict[str, Any] = {
        "order": list(order),
        "test_start": str(test_start_date.date()),
        "test_end": str(test_end_date.date()),
        "mean_forecast": float(np.mean(forecasts)),
        "frac_positive": float(np.mean(positions)),
    }
    return positions, info
