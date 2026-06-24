# src/features.py
"""
Feature engineering and preprocessing pipeline for SmartRoute.

Builds a reusable Scikit-Learn Pipeline that handles:
  - Categorical encoding via OneHotEncoder (handle_unknown='ignore')
  - Numerical scaling via StandardScaler
  - Median imputation for any missing values

The pipeline is returned as a fitted ColumnTransformer so it can be
serialised alongside the model for consistent inference-time transforms.

Usage:
    python src/features.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    CATEGORICAL_FEATURES,
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_CLF,
    TARGET_REG,
    TEST_SIZE,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Pipeline construction ─────────────────────────────────────────────────────


def build_preprocessor() -> ColumnTransformer:
    """Construct the feature preprocessing ColumnTransformer.

    Two sub-pipelines are assembled and combined via ColumnTransformer:

    - ``numerical_pipe``: Median imputation → StandardScaler.
      Median is preferred over mean to be robust to the right-skewed
      resolution time distribution that bleeds into body_length_chars.

    - ``categorical_pipe``: Constant imputation ('missing') → OneHotEncoder.
      ``handle_unknown='ignore'`` ensures inference on unseen categories
      silently produces an all-zero vector rather than raising.

    Returns:
        An unfitted ColumnTransformer that can be embedded in a downstream
        Pipeline or fitted directly via ``preprocessor.fit(X_train)``.
    """
    numerical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ],
        memory=None,
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ],
        memory=None,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipe, NUMERICAL_FEATURES),
            ("categorical", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",       # drop ticket_id, created_at, targets
        n_jobs=-1,
        verbose_feature_names_out=True,
    )

    return preprocessor


# ── Data loading & validation ─────────────────────────────────────────────────


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw ticket CSV and enforce expected dtypes.

    Args:
        path: Path to the raw CSV produced by generate_data.py.

    Returns:
        DataFrame with parsed timestamps and correct column types.

    Raises:
        FileNotFoundError: If the CSV does not exist at the given path.
        ValueError: If required columns are absent from the file.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. "
            "Run `python src/generate_data.py` first."
        )

    df = pd.read_csv(path, parse_dates=["created_at"])

    required_cols = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET_CLF, TARGET_REG]
    )
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")

    logger.info("Loaded raw data — shape=%s", df.shape)
    return df


# ── Feature matrix construction ───────────────────────────────────────────────


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select and return the feature columns used as model inputs.

    Separates the modelling features from metadata and target columns,
    keeping only NUMERICAL_FEATURES and CATEGORICAL_FEATURES defined in
    configs/config.py.

    Args:
        df: Raw ticket DataFrame.

    Returns:
        DataFrame containing only the feature columns.
    """
    feature_cols = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    return df[feature_cols].copy()


# ── Main preprocessing entrypoint ─────────────────────────────────────────────


def build_splits(
    df: pd.DataFrame,
    target: str,
    test_size: float = TEST_SIZE,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer]:
    """Fit the preprocessing pipeline and return train/test splits.

    Fits the ColumnTransformer on the training partition only, then
    transforms both partitions. This is the canonical pattern to prevent
    any information leakage from the test set into the scaler/encoder.

    Args:
        df: Full raw ticket DataFrame.
        target: Name of the target column (TARGET_CLF or TARGET_REG).
        test_size: Fraction of data reserved for evaluation.
        seed: Random seed for reproducible stratified splitting.

    Returns:
        A 5-tuple of:
            X_train (np.ndarray): Transformed training features.
            X_test  (np.ndarray): Transformed evaluation features.
            y_train (np.ndarray): Training target values.
            y_test  (np.ndarray): Evaluation target values.
            preprocessor (ColumnTransformer): Fitted transformer (for serialisation).
    """
    X_raw = build_feature_matrix(df)
    y = df[target].to_numpy()

    # Stratify classification splits on the binary target to preserve class balance.
    stratify = y if target == TARGET_CLF else None

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    logger.info(
        "Split sizes — train=%d | test=%d | target='%s'",
        len(y_train),
        len(y_test),
        target,
    )

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    logger.info(
        "Preprocessing complete — X_train=%s | X_test=%s",
        X_train.shape,
        X_test.shape,
    )
    return X_train, X_test, y_train, y_test, preprocessor


# ── Persistence helpers ───────────────────────────────────────────────────────


def save_splits(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    tag: str,
    output_dir: Path = DATA_PROCESSED_DIR,
) -> None:
    """Persist train/test arrays to disk as compressed NumPy archives.

    Args:
        X_train: Transformed training features.
        X_test: Transformed evaluation features.
        y_train: Training target values.
        y_test: Evaluation target values.
        tag: Short label appended to filenames (e.g. 'clf' or 'reg').
        output_dir: Destination directory for the .npz files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"splits_{tag}.npz"
    np.savez_compressed(
        path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
    )
    logger.info("Splits saved → %s", path)


def save_preprocessor(
    preprocessor: ColumnTransformer,
    tag: str,
    output_dir: Path = MODELS_DIR,
) -> None:
    """Serialise the fitted preprocessor to disk via Joblib.

    Args:
        preprocessor: Fitted ColumnTransformer.
        tag: Short label for the filename (e.g. 'clf' or 'reg').
        output_dir: Destination directory for the .joblib file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"preprocessor_{tag}.joblib"
    joblib.dump(preprocessor, path, compress=3)
    logger.info("Preprocessor serialised → %s", path)


# ── CLI entrypoint ────────────────────────────────────────────────────────────


if __name__ == "__main__":
    df = load_raw_data()

    for tag, target in [("clf", TARGET_CLF), ("reg", TARGET_REG)]:
        logger.info("=== Building pipeline for target: '%s' ===", target)
        X_train, X_test, y_train, y_test, preprocessor = build_splits(df, target)
        save_splits(X_train, X_test, y_train, y_test, tag)
        save_preprocessor(preprocessor, tag)

    logger.info("All preprocessing complete.")