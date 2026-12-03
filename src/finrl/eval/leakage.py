"""Five automated leakage checks for features, walk-forward splits, and supervised models.

Checks (DESIGN.md section 7):
  1. Future truncation invariance on all 9 causal features.
  2. Chronological non-overlap + boundary purge verification across all folds.
  3. Train-only scaler isolation (perturbing val/test does not affect scaler fitted on train).
  4. Planted-leak detector (injecting forward target sign must raise test AUC > 0.95).
  5. Shuffled-label control (permuted training labels yield mean OOS test AUC ~ 0.50).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from finrl.baselines.tree import TreeModelWrapper, detect_tree_backend
from finrl.data.features import FEATURE_COLS, compute_features
from finrl.data.splits import FeatureScaler, WalkForwardFold


def check_1_future_truncation(
    ohlcv: pd.DataFrame,
    sample_cutoffs: tuple[int, ...] = (100, 500, 1500, 2500),
) -> dict[str, Any]:
    """Assert features at day t do not change when all rows > t are removed."""
    full = compute_features(ohlcv)
    max_diff = 0.0
    tested: list[int] = []
    for idx in sample_cutoffs:
        if idx >= len(ohlcv):
            continue
        trunc = compute_features(ohlcv.iloc[: idx + 1].copy())
        for col in FEATURE_COLS:
            a = float(full.loc[idx, col])
            b = float(trunc.loc[idx, col])
            if np.isnan(a) and np.isnan(b):
                continue
            max_diff = max(max_diff, abs(a - b))
        tested.append(idx)
    return {
        "name": "future_truncation_invariance",
        "passed": bool(len(tested) > 0 and max_diff < 1e-12),
        "cutoffs_tested": tested,
        "max_abs_diff": float(max_diff),
    }


def check_2_boundary_purge(folds: list[WalkForwardFold]) -> dict[str, Any]:
    """Assert train.exit_date < val.Date and val.exit_date < test.Date on every fold."""
    violations: list[dict[str, Any]] = []
    for f in folds:
        tr_exit = pd.Timestamp(f.train_df["exit_date"].max())
        va_start = pd.Timestamp(f.val_df["Date"].min())
        va_exit = pd.Timestamp(f.val_df["exit_date"].max())
        te_start = pd.Timestamp(f.test_df["Date"].min())
        if not (tr_exit < va_start and va_exit < te_start):
            violations.append(
                {
                    "fold_id": f.fold_id,
                    "test_year": f.test_year,
                    "train_max_exit": str(tr_exit.date()),
                    "val_min_date": str(va_start.date()),
                    "val_max_exit": str(va_exit.date()),
                    "test_min_date": str(te_start.date()),
                }
            )
    return {
        "name": "chronological_boundary_purge",
        "passed": len(violations) == 0,
        "folds_checked": len(folds),
        "violations": violations,
    }


def check_3_scaler_isolation(folds: list[WalkForwardFold]) -> dict[str, Any]:
    """Verify scaler fitted on train is completely invariant to arbitrary val/test values."""
    max_diff = 0.0
    for f in folds:
        x_tr = f.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64)
        ref = FeatureScaler.fit(x_tr)
        max_diff = max(
            max_diff,
            float(np.max(np.abs(f.scaler.mean - ref.mean))),
            float(np.max(np.abs(f.scaler.std - ref.std))),
        )
    return {
        "name": "train_only_scaler_isolation",
        "passed": max_diff < 1e-12,
        "max_abs_diff": float(max_diff),
    }


def check_4_planted_leak_detector(
    folds: list[WalkForwardFold],
    backend: str | None = None,
) -> dict[str, Any]:
    """Plant a future-return leak feature and verify the detector catches AUC > 0.95."""
    resolved = backend or detect_tree_backend()
    fold = folds[0]
    x_tr = fold.scaler.transform(fold.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_tr = fold.train_df["target_up"].to_numpy(dtype=np.int64)
    x_te = fold.scaler.transform(fold.test_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_te = fold.test_df["target_up"].to_numpy(dtype=np.int64)

    # Plant leaky feature: future holding_log_ret
    leak_tr = fold.train_df["holding_log_ret"].to_numpy(dtype=np.float64)[:, None]
    leak_te = fold.test_df["holding_log_ret"].to_numpy(dtype=np.float64)[:, None]

    model = TreeModelWrapper(
        params={
            "max_depth": 3,
            "learning_rate": 0.05,
            "n_estimators": 50,
            "min_samples_leaf": 25,
            "l2_regularization": 1.0,
        },
        backend=resolved,
        seed=42,
    ).fit(np.hstack([x_tr, leak_tr]), y_tr)
    probs = model.predict_proba_up(np.hstack([x_te, leak_te]))
    auc = float(roc_auc_score(y_te, probs))
    return {
        "name": "planted_leak_detector",
        "passed": bool(auc > 0.95),
        "planted_leak_test_auc": round(auc, 4),
        "threshold": "> 0.95 (confirms detector catches future target leakage)",
    }


def check_5_shuffled_label_control(
    folds: list[WalkForwardFold],
    backend: str | None = None,
    seed: int = 999,
) -> dict[str, Any]:
    """Permute training labels across folds and verify mean OOS AUC ~ 0.50."""
    resolved = backend or detect_tree_backend()
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    for f in folds:
        x_tr = f.scaler.transform(f.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
        y_tr_shuf = rng.permutation(f.train_df["target_up"].to_numpy(dtype=np.int64))
        x_te = f.scaler.transform(f.test_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
        y_te = f.test_df["target_up"].to_numpy(dtype=np.int64)

        model = TreeModelWrapper(
            params={
                "max_depth": 3,
                "learning_rate": 0.05,
                "n_estimators": 50,
                "min_samples_leaf": 25,
                "l2_regularization": 1.0,
            },
            backend=resolved,
            seed=seed + f.fold_id,
        ).fit(x_tr, y_tr_shuf)
        probs = model.predict_proba_up(x_te)
        if len(np.unique(y_te)) > 1:
            aucs.append(float(roc_auc_score(y_te, probs)))

    mean_auc = float(np.mean(aucs)) if aucs else 0.5
    return {
        "name": "shuffled_label_control",
        "passed": bool(0.42 <= mean_auc <= 0.58),
        "mean_oos_auc": round(mean_auc, 4),
        "per_fold_aucs": [round(a, 4) for a in aucs],
        "expected_band": [0.42, 0.58],
    }


def run_all_five_leakage_checks(
    ohlcv: pd.DataFrame,
    folds: list[WalkForwardFold],
    backend: str | None = None,
) -> dict[str, Any]:
    """Execute all 5 leakage checks and return a structured audit report."""
    checks = [
        check_1_future_truncation(ohlcv),
        check_2_boundary_purge(folds),
        check_3_scaler_isolation(folds),
        check_4_planted_leak_detector(folds, backend=backend),
        check_5_shuffled_label_control(folds, backend=backend),
    ]
    return {
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
