"""Gradient-boosted tree baseline: LightGBM with HistGradientBoostingClassifier fallback.

Design (D9, D13, D14):
  - Same 9 features, same next-open direction label, same walk-forward folds & simulator.
  - Tuned per fold on validation year ONLY by log loss with boundary purge across a
    27-configuration grid (3 x 3 x 3: max_depth x learning_rate x n_estimators).
  - Every configuration evaluated is logged in the configurations ledger.
  - Reports both gain importance (native split gain) and validation permutation importance
    plus cross-fold Spearman rank stability.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score

from finrl.data.features import FEATURE_COLS
from finrl.data.splits import WalkForwardFold
from finrl.eval.ledger import ConfigLedger

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Confirmed working default #1: 27 settings (3 x 3 x 3) per fold
DEFAULT_TREE_GRID: tuple[dict[str, Any], ...] = tuple(
    {
        "max_depth": d,
        "learning_rate": lr,
        "n_estimators": n_est,
        "min_samples_leaf": 25,
        "l2_regularization": 1.0,
    }
    for d, lr, n_est in product((2, 3, 5), (0.02, 0.05, 0.10), (50, 100, 200))
)


def detect_tree_backend() -> str:
    """Return 'lightgbm' if importable and runnable, otherwise 'HistGradientBoostingClassifier'."""
    try:
        import lightgbm as lgb

        _ = lgb.__version__
        return "lightgbm"
    except Exception:  # noqa: BLE001
        return "HistGradientBoostingClassifier"


@dataclass
class TreeModelWrapper:
    """Unified interface for LightGBM or scikit-learn HistGradientBoostingClassifier."""

    params: dict[str, Any]
    backend: str
    seed: int = 42
    model: Any = None

    def fit(self, x: FloatArray, y: IntArray) -> TreeModelWrapper:
        if self.backend == "lightgbm":
            import lightgbm as lgb

            max_depth = int(self.params["max_depth"])
            num_leaves = min(31, max(3, 2**max_depth - 1))
            clf = lgb.LGBMClassifier(
                max_depth=max_depth,
                num_leaves=num_leaves,
                learning_rate=float(self.params["learning_rate"]),
                n_estimators=int(self.params["n_estimators"]),
                min_child_samples=int(self.params.get("min_samples_leaf", 25)),
                reg_lambda=float(self.params.get("l2_regularization", 1.0)),
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
            )
            clf.fit(x, y)
            self.model = clf
        else:
            clf = HistGradientBoostingClassifier(
                max_depth=int(self.params["max_depth"]),
                learning_rate=float(self.params["learning_rate"]),
                max_iter=int(self.params["n_estimators"]),
                min_samples_leaf=int(self.params.get("min_samples_leaf", 25)),
                l2_regularization=float(self.params.get("l2_regularization", 1.0)),
                early_stopping=False,
                random_state=self.seed,
            )
            clf.fit(x, y)
            self.model = clf
        return self

    def predict_proba_up(self, x: FloatArray) -> FloatArray:
        probs = np.asarray(self.model.predict_proba(x), dtype=np.float64)
        out: FloatArray = probs[:, 1]
        return out

    def gain_importance(self, n_features: int) -> FloatArray:
        """Extract split gain importance per feature for either LightGBM or HistGB."""
        if self.backend == "lightgbm":
            gains = np.asarray(
                self.model.booster_.feature_importance(importance_type="gain"), dtype=np.float64
            )
            return gains
        gains = np.zeros(n_features, dtype=np.float64)
        for iter_predictors in self.model._predictors:
            for tree in iter_predictors:
                nodes = tree.nodes
                internal = nodes["is_leaf"] == 0
                f_idx = nodes["feature_idx"][internal]
                g_val = nodes["gain"][internal]
                for fi, gv in zip(f_idx, g_val, strict=True):
                    if 0 <= int(fi) < n_features:
                        gains[int(fi)] += float(gv)
        return gains


def fit_predict_tree_fold(
    fold: WalkForwardFold,
    ledger: ConfigLedger | None = None,
    phase: str = "P3",
    grid: tuple[dict[str, Any], ...] = DEFAULT_TREE_GRID,
    seed: int = 42,
    backend: str | None = None,
) -> tuple[FloatArray, dict[str, Any]]:
    """Tune gradient-boosted trees on validation year ONLY by log loss across `grid`."""
    resolved_backend = backend or detect_tree_backend()

    # Tree splits are monotone-invariant to scaling, but using train-fitted scaled features
    # guarantees exact feature-matrix parity with logistic regression and DQN.
    x_train = fold.scaler.transform(fold.train_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_train = fold.train_df["target_up"].to_numpy(dtype=np.int64)
    x_val = fold.scaler.transform(fold.val_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_val = fold.val_df["target_up"].to_numpy(dtype=np.int64)
    x_test = fold.scaler.transform(fold.test_df[list(FEATURE_COLS)].to_numpy(dtype=np.float64))
    y_test = fold.test_df["target_up"].to_numpy(dtype=np.int64)

    scored: list[tuple[float, dict[str, Any], TreeModelWrapper]] = []
    for params in grid:
        wrapper = TreeModelWrapper(params=params, backend=resolved_backend, seed=seed)
        wrapper.fit(x_train, y_train)
        val_prob = wrapper.predict_proba_up(x_val)
        v_loss = float(log_loss(y_val, val_prob, labels=[0, 1]))
        scored.append((v_loss, params, wrapper))

    best_idx = int(np.argmin([s[0] for s in scored]))
    best_loss, best_params, best_wrapper = scored[best_idx]

    if ledger is not None:
        for i, (v_loss, params, _) in enumerate(scored):
            cfg_id = (
                f"tree_d{params['max_depth']}_lr{params['learning_rate']}_n{params['n_estimators']}"
            )
            ledger.record(
                phase=phase,
                strategy="gradient_boosted_tree",
                fold_id=fold.fold_id,
                test_year=fold.test_year,
                config_id=cfg_id,
                params={**params, "backend": resolved_backend},
                val_metric_name="val_log_loss",
                val_metric_value=v_loss,
                selected=(i == best_idx),
            )

    val_prob_best = best_wrapper.predict_proba_up(x_val)
    test_prob = best_wrapper.predict_proba_up(x_test)
    test_positions = (test_prob > 0.5).astype(np.float64)

    # Gain importance & validation permutation importance (neg_log_loss)
    raw_gain = best_wrapper.gain_importance(len(FEATURE_COLS))
    gain_total = float(np.sum(raw_gain))
    gain_norm = raw_gain / gain_total if gain_total > 0.0 else raw_gain

    perm = permutation_importance(
        best_wrapper.model,
        x_val,
        y_val,
        scoring="neg_log_loss",
        n_repeats=10,
        random_state=seed + fold.fold_id,
    )
    perm_mean = np.asarray(perm.importances_mean, dtype=np.float64)

    info: dict[str, Any] = {
        "backend": resolved_backend,
        "best_params": best_params,
        "configs_evaluated": len(grid),
        "val_log_loss": best_loss,
        "val_auc": float(roc_auc_score(y_val, val_prob_best)) if len(np.unique(y_val)) > 1 else 0.5,
        "test_log_loss": float(log_loss(y_test, test_prob, labels=[0, 1])),
        "test_auc": float(roc_auc_score(y_test, test_prob)) if len(np.unique(y_test)) > 1 else 0.5,
        "gain_importance": {col: float(gain_norm[i]) for i, col in enumerate(FEATURE_COLS)},
        "perm_importance_val": {col: float(perm_mean[i]) for i, col in enumerate(FEATURE_COLS)},
    }
    return test_positions, info


def summarize_importance_stability(
    per_fold_infos: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute cross-fold mean importance and pairwise Spearman rank stability."""
    n_folds = len(per_fold_infos)
    cols = list(FEATURE_COLS)
    gain_mat = np.array(
        [[info["gain_importance"][c] for c in cols] for info in per_fold_infos], dtype=np.float64
    )
    perm_mat = np.array(
        [[info["perm_importance_val"][c] for c in cols] for info in per_fold_infos],
        dtype=np.float64,
    )

    def _mean_pairwise_spearman(mat: FloatArray) -> float:
        corrs: list[float] = []
        for i in range(n_folds):
            for j in range(i + 1, n_folds):
                rho = spearmanr(mat[i], mat[j]).statistic
                if np.isfinite(rho):
                    corrs.append(float(rho))
        return float(np.mean(corrs)) if corrs else 0.0

    per_feature: list[dict[str, Any]] = []
    for k, col in enumerate(cols):
        per_feature.append(
            {
                "feature": col,
                "gain_mean": float(np.mean(gain_mat[:, k])),
                "gain_std": float(np.std(gain_mat[:, k], ddof=1)) if n_folds > 1 else 0.0,
                "perm_mean": float(np.mean(perm_mat[:, k])),
                "perm_std": float(np.std(perm_mat[:, k], ddof=1)) if n_folds > 1 else 0.0,
            }
        )
    per_feature.sort(key=lambda r: r["gain_mean"], reverse=True)

    return {
        "n_folds": n_folds,
        "gain_pairwise_spearman_mean": _mean_pairwise_spearman(gain_mat),
        "perm_pairwise_spearman_mean": _mean_pairwise_spearman(perm_mat),
        "per_feature": per_feature,
    }
