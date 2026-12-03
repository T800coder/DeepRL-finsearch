"""Lookahead invariance and walk-forward boundary purge tests (guards v1 defect 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finrl.data.features import FEATURE_COLS, build_trading_dataset, compute_features
from finrl.data.splits import make_walk_forward_folds
from finrl.env.costs import annual_pct_to_daily_rf_log


def _multi_year_ohlcv(seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    n = len(dates)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, size=n)))
    open_ = close * np.exp(rng.normal(0.0, 0.002, size=n))
    high = np.maximum(open_, close) * 1.003
    low = np.minimum(open_, close) * 0.997
    vol = rng.integers(50_000, 150_000, size=n)
    df = pd.DataFrame(
        {"Date": dates, "Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}
    )
    rf = pd.Series(annual_pct_to_daily_rf_log(6.0), index=dates)
    return df, rf


def test_features_for_day_t_unchanged_when_future_is_truncated() -> None:
    """Truncating all rows after day t must not change any of the 9 features at day t."""
    ohlcv, _ = _multi_year_ohlcv(seed=101)
    full_feats = compute_features(ohlcv)

    for cutoff in (40, 150, 500, 900):
        truncated = ohlcv.iloc[: cutoff + 1].copy()
        trunc_feats = compute_features(truncated)
        for col in FEATURE_COLS:
            val_full = float(full_feats.loc[cutoff, col])
            val_trunc = float(trunc_feats.loc[cutoff, col])
            assert np.isclose(val_full, val_trunc, rtol=1e-12, atol=1e-15), (
                f"Lookahead detected in {col} at index {cutoff}: {val_full} vs {val_trunc}"
            )


def test_walk_forward_folds_enforce_boundary_purge_and_train_only_scaler() -> None:
    ohlcv, rf = _multi_year_ohlcv(seed=102)
    ds = build_trading_dataset(ohlcv, rf)
    folds = make_walk_forward_folds(ds, test_years=(2018, 2019, 2020))
    assert len(folds) == 3

    for fold in folds:
        # Strict chronological non-overlap including holding-period exit_date
        assert fold.train_df["exit_date"].max() < fold.val_df["Date"].min()
        assert fold.val_df["exit_date"].max() < fold.test_df["Date"].min()
        assert fold.purged_train_rows >= 1
        assert fold.purged_val_rows >= 1

        # Scaler is fitted strictly on train_df
        x_train = fold.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64)
        assert np.allclose(fold.scaler.mean, np.mean(x_train, axis=0), rtol=1e-12)
