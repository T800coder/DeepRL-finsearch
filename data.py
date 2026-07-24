"""
data.py -- Data loading and feature engineering for the NIFTY100 RL trading project
(End-Term brief: evaluate on the past 6 weeks of NIFTY100 data).
"""

import numpy as np
import pandas as pd
import os

FEATURE_COLS = ["ret_1d", "ret_5d", "ret_10d", "ret_20d",
                "vol_10d", "vol_20d", "price_to_sma20", "rsi_14", "macd_hist"]


def load_price_series(csv_path="/home/claude/trading_project/nifty100_real.csv"):
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    print(f"[data] Loaded {len(df)} rows, {df['Date'].iloc[0].date()} to {df['Date'].iloc[-1].date()}")
    return df


def add_technical_features(df):
    out = df.copy()
    close = out["Close"]

    out["ret_1d"] = close.pct_change(1)
    out["ret_5d"] = close.pct_change(5)
    out["ret_10d"] = close.pct_change(10)
    out["ret_20d"] = close.pct_change(20)

    out["vol_10d"] = out["ret_1d"].rolling(10).std()
    out["vol_20d"] = out["ret_1d"].rolling(20).std()

    sma_20 = close.rolling(20).mean()
    out["price_to_sma20"] = close / sma_20 - 1.0

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    out["rsi_14"] = 100 - (100 / (1 + rs))
    out["rsi_14"] = (out["rsi_14"] - 50) / 50.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = (macd - signal) / close

    out = out.dropna().reset_index(drop=True)
    return out


def split_last_n_weeks(df, n_weeks=6):
    """Held-out evaluation window = the most recent n_weeks (per the brief);
    everything before it is available for training."""
    n_days = n_weeks * 5  # trading days
    test = df.iloc[-n_days:].reset_index(drop=True)
    train = df.iloc[:-n_days].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    df = load_price_series()
    feat = add_technical_features(df)
    train, test = split_last_n_weeks(feat, n_weeks=6)
    print("Total rows after feature engineering:", len(feat))
    print("Train:", len(train), train["Date"].iloc[0].date(), "->", train["Date"].iloc[-1].date())
    print("Test (past 6 weeks):", len(test), test["Date"].iloc[0].date(), "->", test["Date"].iloc[-1].date())
