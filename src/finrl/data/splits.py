"""Expanding walk-forward folds, boundary purge, and train-only feature normalisation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from finrl.data.features import FEATURE_COLS

DEFAULT_TEST_YEARS: tuple[int, ...] = (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025)
FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class FeatureScaler:
    """Standardisation (z-score) fitted strictly on a fold's training split."""

    mean: FloatArray
    std: FloatArray

    @classmethod
    def fit(cls, x_train: FloatArray) -> FeatureScaler:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"x_train must be 2D with >= 2 rows, got shape {arr.shape}")
        mean = np.mean(arr, axis=0)
        std = np.std(arr, axis=0, ddof=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean, std=std)

    def transform(self, x: FloatArray) -> FloatArray:
        out: FloatArray = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return out


@dataclass(frozen=True)
class WalkForwardFold:
    """One expanding walk-forward fold with purged train/val boundaries."""

    fold_id: int
    test_year: int
    val_year: int
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    scaler: FeatureScaler
    purged_train_rows: int
    purged_val_rows: int


def make_walk_forward_folds(
    dataset: pd.DataFrame,
    test_years: tuple[int, ...] = DEFAULT_TEST_YEARS,
    min_train_rows: int = 252,
    extra_purge_days: int = 0,
) -> list[WalkForwardFold]:
    """Construct expanding walk-forward folds with strict boundary purge.

    For test year `k`:
      - raw train = rows with `Date.dt.year <= k - 2`
      - raw val   = rows with `Date.dt.year == k - 1`
      - test      = rows with `Date.dt.year == k` (never purged so stitched OOS has zero gaps)

    Boundary purge rule:
      - Drop tail rows of `train` whose `exit_date >= min(val.Date)` (plus optional extra buffer)
        so no training holding-period target overlaps any validation decision date.
      - Drop tail rows of `val` whose `exit_date >= min(test.Date)` (plus optional extra buffer)
        so no validation target overlaps any test decision date.
    """
    df = dataset.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df["exit_date"] = pd.to_datetime(df["exit_date"])
    df = df.sort_values("Date").reset_index(drop=True)
    years = df["Date"].dt.year

    folds: list[WalkForwardFold] = []
    for idx, test_year in enumerate(test_years, start=1):
        val_year = test_year - 1
        raw_train = df[years <= test_year - 2].reset_index(drop=True)
        raw_val = df[years == val_year].reset_index(drop=True)
        test_df = df[years == test_year].reset_index(drop=True)

        if raw_train.empty or raw_val.empty or test_df.empty:
            raise ValueError(
                f"Insufficient data for fold test_year={test_year}: "
                f"train={len(raw_train)}, val={len(raw_val)}, test={len(test_df)}"
            )

        val_start = raw_val["Date"].iloc[0]
        test_start = test_df["Date"].iloc[0]

        train_mask = raw_train["exit_date"] < val_start
        train_df = raw_train[train_mask].reset_index(drop=True)
        if extra_purge_days > 0 and len(train_df) > extra_purge_days:
            train_df = train_df.iloc[:-extra_purge_days].reset_index(drop=True)

        val_mask = raw_val["exit_date"] < test_start
        val_df = raw_val[val_mask].reset_index(drop=True)
        if extra_purge_days > 0 and len(val_df) > extra_purge_days:
            val_df = val_df.iloc[:-extra_purge_days].reset_index(drop=True)

        if len(train_df) < min_train_rows:
            raise ValueError(
                f"Fold {test_year} has only {len(train_df)} purged train rows (< {min_train_rows})"
            )

        scaler = FeatureScaler.fit(train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
        folds.append(
            WalkForwardFold(
                fold_id=idx,
                test_year=test_year,
                val_year=val_year,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                scaler=scaler,
                purged_train_rows=len(raw_train) - len(train_df),
                purged_val_rows=len(raw_val) - len(val_df),
            )
        )
    return folds
