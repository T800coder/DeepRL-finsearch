"""Strictly causal 9-feature engineering using log returns everywhere (guards v1 defects 6, 14)."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: tuple[str, ...] = (
    "ret_1d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_10d",
    "vol_20d",
    "price_to_sma20",
    "rsi_14",
    "macd_hist",
)


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute the 9 technical features using data strictly up to and including Close_t.

    All returns are log returns. Input DataFrame must contain a positive `Close` column
    sorted in ascending chronological order.
    """
    if "Close" not in ohlcv.columns:
        raise ValueError("Input DataFrame must contain a 'Close' column")
    close = pd.to_numeric(ohlcv["Close"], errors="raise").astype(np.float64)
    if (close <= 0.0).any():
        raise ValueError("Close prices must be strictly positive")

    out = pd.DataFrame(index=ohlcv.index)
    log_c = np.log(close)

    # 1-4: trailing log returns over 1, 5, 10, 20 trading days
    out["ret_1d"] = log_c - log_c.shift(1)
    out["ret_5d"] = log_c - log_c.shift(5)
    out["ret_10d"] = log_c - log_c.shift(10)
    out["ret_20d"] = log_c - log_c.shift(20)

    # 5-6: rolling realised volatility of daily log returns
    out["vol_10d"] = out["ret_1d"].rolling(10, min_periods=10).std(ddof=1)
    out["vol_20d"] = out["ret_1d"].rolling(20, min_periods=20).std(ddof=1)

    # 7: relative distance from 20-day simple moving average
    sma_20 = close.rolling(20, min_periods=20).mean()
    out["price_to_sma20"] = close / sma_20 - 1.0

    # 8: RSI(14), rescaled to [-1, 1]
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14, min_periods=14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14, min_periods=14).mean()
    rs = gain / (loss + 1e-9)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    out["rsi_14"] = (rsi - 50.0) / 50.0

    # 9: scale-free MACD histogram (12/26/9 recursive EMA)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd - signal) / close

    return out[list(FEATURE_COLS)]


def build_trading_dataset(
    ohlcv: pd.DataFrame,
    rf_daily_log: pd.Series,
) -> pd.DataFrame:
    """Combine causal features with next-open execution prices and holding-period targets.

    Decision at close of row `t`:
      - observes features computed strictly from <= Close_t
      - executes at `open_entry = Open_{t+1}` (date `entry_date = Date_{t+1}`)
      - holds until `open_exit = Open_{t+2}` (date `exit_date = Date_{t+2}`)
      - earns `holding_log_ret = ln(Open_{t+2} / Open_{t+1})` when long, or `rf_daily_log` when flat
    """
    df = ohlcv.copy()
    if "Date" not in df.columns:
        df = df.reset_index().rename(columns={df.index.name or "index": "Date"})
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    df = df.sort_values("Date").reset_index(drop=True)

    feats = compute_features(df)
    for col in FEATURE_COLS:
        df[col] = feats[col].to_numpy()

    # Align daily risk-free log return by decision date (forward-filled up to decision date)
    rf_series = rf_daily_log.copy()
    rf_series.index = pd.to_datetime(rf_series.index).tz_localize(None)
    rf_aligned = rf_series.reindex(df["Date"], method="ffill")
    if rf_aligned.isna().any():
        raise ValueError("Missing risk-free rate values for some trading dates")
    df["rf_daily_log"] = rf_aligned.to_numpy(dtype=np.float64)

    # Next-open execution columns (strictly shifted forward by 1 and 2 bars)
    df["entry_date"] = df["Date"].shift(-1)
    df["exit_date"] = df["Date"].shift(-2)
    df["open_entry"] = pd.to_numeric(df["Open"], errors="raise").shift(-1)
    df["open_exit"] = pd.to_numeric(df["Open"], errors="raise").shift(-2)
    df["holding_log_ret"] = np.log(df["open_exit"] / df["open_entry"])
    df["target_up"] = (df["holding_log_ret"] > 0.0).astype(np.int64)

    # Also compute causal 200d SMA & 252d trailing log return for rule baselines
    close = pd.to_numeric(df["Close"], errors="raise").astype(np.float64)
    df["sma_200"] = close.rolling(200, min_periods=200).mean()
    df["ret_252d"] = np.log(close / close.shift(252))

    # Drop rows without valid 9 features or without open_entry/open_exit
    req_cols = [*FEATURE_COLS, "open_entry", "open_exit", "holding_log_ret", "rf_daily_log"]
    clean = df.dropna(subset=req_cols).reset_index(drop=True)
    return clean
