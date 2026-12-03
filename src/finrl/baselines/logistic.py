"""L2-regularized Logistic Regression baseline on the 9 scaled features."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from finrl.data.features import FEATURE_COLS
from finrl.data.splits import WalkForwardFold
from finrl.eval.ledger import ConfigLedger

C_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)
FloatArray = NDArray[np.float64]


def fit_predict_logistic_fold(
    fold: WalkForwardFold,
    ledger: ConfigLedger | None = None,
    phase: str = "P3",
    c_grid: tuple[float, ...] = C_GRID,
) -> tuple[FloatArray, dict[str, Any]]:
    """Tune L2 penalty C on fold's validation year only by log loss; return test positions."""
    x_train = fold.scaler.transform(fold.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_train = fold.train_df["target_up"].to_numpy(dtype=np.int64)
    x_val = fold.scaler.transform(fold.val_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_val = fold.val_df["target_up"].to_numpy(dtype=np.int64)
    x_test = fold.scaler.transform(fold.test_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_test = fold.test_df["target_up"].to_numpy(dtype=np.int64)

    scored: list[tuple[float, float, LogisticRegression]] = []
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42)
        clf.fit(x_train, y_train)
        val_prob = clf.predict_proba(x_val)[:, 1]
        v_loss = float(log_loss(y_val, val_prob, labels=[0, 1]))
        scored.append((v_loss, c_val, clf))

    best_idx = int(np.argmin([s[0] for s in scored]))
    best_loss, best_c, best_clf = scored[best_idx]

    if ledger is not None:
        for i, (v_loss, c_val, _) in enumerate(scored):
            ledger.record(
                phase=phase,
                strategy="logistic_regression",
                fold_id=fold.fold_id,
                test_year=fold.test_year,
                config_id=f"lr_C_{c_val}",
                params={"C": c_val},
                val_metric_name="val_log_loss",
                val_metric_value=v_loss,
                selected=(i == best_idx),
            )

    test_prob = best_clf.predict_proba(x_test)[:, 1]
    val_prob_best = best_clf.predict_proba(x_val)[:, 1]
    test_positions = (test_prob > 0.5).astype(np.float64)

    info: dict[str, Any] = {
        "best_C": best_c,
        "val_log_loss": best_loss,
        "val_auc": float(roc_auc_score(y_val, val_prob_best)) if len(np.unique(y_val)) > 1 else 0.5,
        "test_log_loss": float(log_loss(y_test, test_prob, labels=[0, 1])),
        "test_auc": float(roc_auc_score(y_test, test_prob)) if len(np.unique(y_test)) > 1 else 0.5,
        "configs_evaluated": len(c_grid),
    }
    return test_positions, info
