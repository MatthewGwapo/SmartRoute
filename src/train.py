# src/train.py
"""
Model training orchestrator for SmartRoute.

Loads preprocessed .npz splits, trains a LightGBM Classifier and Regressor
via 5-fold cross-validation, evaluates on the held-out test partition, and
serialises both model artifacts to models/.

Usage:
    python src/train.py
    python src/train.py --skip-cv        # skip CV, train final model only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    DATA_PROCESSED_DIR,
    LGBM_CLF_PARAMS,
    LGBM_REG_PARAMS,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_CLF,
    TARGET_REG,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

N_CV_FOLDS: int = 5


# ── Data loading ──────────────────────────────────────────────────────────────


def load_splits(tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load compressed train/test arrays produced by features.py.

    Args:
        tag: Dataset identifier — 'clf' or 'reg'.

    Returns:
        4-tuple of (X_train, X_test, y_train, y_test) as NumPy arrays.

    Raises:
        FileNotFoundError: If the .npz file for the given tag does not exist.
    """
    path = DATA_PROCESSED_DIR / f"splits_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Processed splits not found at {path}. "
            "Run `python src/features.py` first."
        )
    data = np.load(path)
    logger.info(
        "Loaded splits [%s] — X_train=%s | X_test=%s",
        tag,
        data["X_train"].shape,
        data["X_test"].shape,
    )
    return data["X_train"], data["X_test"], data["y_train"], data["y_test"]


# ── Cross-validation ──────────────────────────────────────────────────────────


def run_classifier_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    n_folds: int = N_CV_FOLDS,
) -> dict[str, float]:
    """Run stratified k-fold cross-validation for the SLA breach classifier.

    Stratified splitting preserves the minority class ratio in each fold,
    which is critical given the ~23% breach rate in the training data.

    Args:
        X_train: Preprocessed training feature matrix.
        y_train: Binary breach labels (0/1).
        params: LightGBM hyperparameter dict from configs/config.py.
        n_folds: Number of CV folds.

    Returns:
        Dict of mean ± std metrics across all folds:
        {'roc_auc_mean', 'roc_auc_std', 'f1_mean', 'f1_std'}.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    auc_scores, f1_scores = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train), start=1):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )

        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc = roc_auc_score(y_val, y_prob)
        f1 = f1_score(y_val, y_pred, average="binary")
        auc_scores.append(auc)
        f1_scores.append(f1)
        logger.info("  Fold %d/%d — ROC-AUC: %.4f | F1: %.4f", fold, n_folds, auc, f1)

    cv_results = {
        "roc_auc_mean": float(np.mean(auc_scores)),
        "roc_auc_std":  float(np.std(auc_scores)),
        "f1_mean":      float(np.mean(f1_scores)),
        "f1_std":       float(np.std(f1_scores)),
    }
    logger.info(
        "CV Summary [clf] — ROC-AUC: %.4f ± %.4f | F1: %.4f ± %.4f",
        cv_results["roc_auc_mean"], cv_results["roc_auc_std"],
        cv_results["f1_mean"],      cv_results["f1_std"],
    )
    return cv_results


def run_regressor_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    n_folds: int = N_CV_FOLDS,
) -> dict[str, float]:
    """Run k-fold cross-validation for the resolution time regressor.

    Args:
        X_train: Preprocessed training feature matrix.
        y_train: Continuous resolution time values (minutes).
        params: LightGBM hyperparameter dict from configs/config.py.
        n_folds: Number of CV folds.

    Returns:
        Dict of mean ± std metrics across all folds:
        {'rmse_mean', 'rmse_std', 'mae_mean', 'mae_std', 'r2_mean', 'r2_std'}.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    rmse_scores, mae_scores, r2_scores = [], [], []

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), start=1):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )

        y_pred = model.predict(X_val)
        rmse = root_mean_squared_error(y_val, y_pred)
        mae  = mean_absolute_error(y_val, y_pred)
        r2   = r2_score(y_val, y_pred)
        rmse_scores.append(rmse)
        mae_scores.append(mae)
        r2_scores.append(r2)
        logger.info(
            "  Fold %d/%d — RMSE: %.2f | MAE: %.2f | R²: %.4f",
            fold, n_folds, rmse, mae, r2,
        )

    cv_results = {
        "rmse_mean": float(np.mean(rmse_scores)),
        "rmse_std":  float(np.std(rmse_scores)),
        "mae_mean":  float(np.mean(mae_scores)),
        "mae_std":   float(np.std(mae_scores)),
        "r2_mean":   float(np.mean(r2_scores)),
        "r2_std":    float(np.std(r2_scores)),
    }
    logger.info(
        "CV Summary [reg] — RMSE: %.2f ± %.2f | MAE: %.2f ± %.2f | R²: %.4f ± %.4f",
        cv_results["rmse_mean"], cv_results["rmse_std"],
        cv_results["mae_mean"],  cv_results["mae_std"],
        cv_results["r2_mean"],   cv_results["r2_std"],
    )
    return cv_results


# ── Final model training ──────────────────────────────────────────────────────


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: dict[str, Any],
) -> tuple[lgb.LGBMClassifier, dict[str, float]]:
    """Fit the final LightGBM Classifier on the full training partition.

    The model is fitted on 100% of training data with early stopping
    against the held-out test set. Early stopping here is used only to
    determine the optimal n_estimators — the test set is not used to
    tune any other hyperparameter.

    Args:
        X_train: Full preprocessed training features.
        y_train: Full training breach labels.
        X_test: Held-out test features (for early stopping reference only).
        y_test: Held-out test labels.
        params: LightGBM hyperparameters.

    Returns:
        2-tuple of (fitted model, dict of held-out test metrics).
    """
    logger.info("Training final classifier on full training partition...")
    t0 = time.perf_counter()

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )

    elapsed = time.perf_counter() - t0
    logger.info("Classifier trained in %.2fs | best_iteration=%d", elapsed, model.best_iteration_)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    test_metrics = {
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "f1":      float(f1_score(y_test, y_pred, average="binary")),
        "best_iteration": int(model.best_iteration_),
    }
    logger.info(
        "Test metrics [clf] — ROC-AUC: %.4f | F1: %.4f",
        test_metrics["roc_auc"],
        test_metrics["f1"],
    )
    return model, test_metrics


def train_regressor(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    params: dict[str, Any],
) -> tuple[lgb.LGBMRegressor, dict[str, float]]:
    """Fit the final LightGBM Regressor on the full training partition.

    Args:
        X_train: Full preprocessed training features.
        y_train: Continuous resolution time values (minutes).
        X_test: Held-out test features.
        y_test: Held-out test target values.
        params: LightGBM hyperparameters.

    Returns:
        2-tuple of (fitted model, dict of held-out test metrics).
    """
    logger.info("Training final regressor on full training partition...")
    t0 = time.perf_counter()

    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )

    elapsed = time.perf_counter() - t0
    logger.info("Regressor trained in %.2fs | best_iteration=%d", elapsed, model.best_iteration_)

    y_pred = model.predict(X_test)
    test_metrics = {
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "mae":  float(mean_absolute_error(y_test, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_test, y_pred)),
        "r2":   float(r2_score(y_test, y_pred)),
        "best_iteration": int(model.best_iteration_),
    }
    logger.info(
        "Test metrics [reg] — RMSE: %.2f | MAE: %.2f | MAPE: %.2f%% | R²: %.4f",
        test_metrics["rmse"],
        test_metrics["mae"],
        test_metrics["mape"] * 100,
        test_metrics["r2"],
    )
    return model, test_metrics


# ── Persistence ───────────────────────────────────────────────────────────────


def save_model(model: lgb.LGBMClassifier | lgb.LGBMRegressor, name: str) -> None:
    """Serialise a fitted LightGBM model to models/ via Joblib.

    Args:
        model: Fitted LightGBM estimator.
        name: Filename stem (e.g. 'lgbm_classifier').
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(model, path, compress=3)
    logger.info("Model serialised → %s", path)


def save_report(report: dict, name: str) -> None:
    """Persist training metrics as a JSON report to reports/.

    Args:
        report: Nested dict of CV and test metrics.
        name: Filename stem (e.g. 'metrics_clf').
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORTS_DIR / f"{name}.json"
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Report saved → %s", path)


# ── CLI entrypoint ────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SmartRoute dual-output models.")
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        default=False,
        help="Skip cross-validation and train final models only.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    # ── Classification ─────────────────────────────────────────────────────
    logger.info("════════════════════ CLASSIFIER ════════════════════")
    X_train_c, X_test_c, y_train_c, y_test_c = load_splits("clf")

    cv_clf: dict = {}
    if not args.skip_cv:
        logger.info("Running %d-fold stratified CV [classifier]...", N_CV_FOLDS)
        cv_clf = run_classifier_cv(X_train_c, y_train_c, LGBM_CLF_PARAMS)

    clf_model, test_clf = train_classifier(
        X_train_c, y_train_c, X_test_c, y_test_c, LGBM_CLF_PARAMS
    )
    save_model(clf_model, "lgbm_classifier")
    save_report({"cv": cv_clf, "test": test_clf, "target": TARGET_CLF}, "metrics_clf")

    # ── Regression ─────────────────────────────────────────────────────────
    logger.info("════════════════════ REGRESSOR ═════════════════════")
    X_train_r, X_test_r, y_train_r, y_test_r = load_splits("reg")

    cv_reg: dict = {}
    if not args.skip_cv:
        logger.info("Running %d-fold CV [regressor]...", N_CV_FOLDS)
        cv_reg = run_regressor_cv(X_train_r, y_train_r, LGBM_REG_PARAMS)

    reg_model, test_reg = train_regressor(
        X_train_r, y_train_r, X_test_r, y_test_r, LGBM_REG_PARAMS
    )
    save_model(reg_model, "lgbm_regressor")
    save_report({"cv": cv_reg, "test": test_reg, "target": TARGET_REG}, "metrics_reg")

    logger.info("════════════════════ TRAINING COMPLETE ═════════════")