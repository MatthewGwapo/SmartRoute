# src/predict.py
"""
Inference engine for SmartRoute.

Loads serialised preprocessor and model artifacts, transforms a raw ticket
payload, and returns a structured prediction containing:
  - sla_breach_probability         (float)
  - sla_breach_prediction          (bool)
  - predicted_resolution_time_mins (float)

Designed to be imported as a module in an API layer (e.g. FastAPI) or run
directly from the CLI with a sample payload for smoke-testing.

Usage:
    python src/predict.py
    python src/predict.py --payload '{"priority":"Urgent","category":"Auth","customer_tier":"Enterprise","body_length_chars":320,"hour_of_day":14,"day_of_week":0}'
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    CATEGORICAL_FEATURES,
    MODELS_DIR,
    NUMERICAL_FEATURES,
    SLA_BREACH_THRESHOLD,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Feature columns expected in every incoming payload, in canonical order.
_FEATURE_COLS: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


# ── Result dataclass ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PredictionResult:
    """Structured output from the SmartRoute inference pipeline.

    Attributes:
        predicted_resolution_time_mins: Regressor point estimate of how long
            the ticket will take to resolve, in minutes.
        sla_breach_probability: Classifier's calibrated probability that the
            ticket will breach its SLA (range [0.0, 1.0]).
        sla_breach_prediction: Hard binary label derived by thresholding
            sla_breach_probability at SLA_BREACH_THRESHOLD.
    """

    predicted_resolution_time_mins: float
    sla_breach_probability: float
    sla_breach_prediction: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialise result to a plain Python dict for JSON responses."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialise result to a formatted JSON string.

        Args:
            indent: JSON indentation level.

        Returns:
            Formatted JSON string.
        """
        return json.dumps(self.to_dict(), indent=indent)


# ── Artifact loading ──────────────────────────────────────────────────────────


def _load_artifact(path: Path) -> Any:
    """Load a Joblib artifact with existence validation.

    Args:
        path: Absolute path to the .joblib file.

    Returns:
        Deserialised Python object.

    Raises:
        FileNotFoundError: If the artifact does not exist at the given path.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found: {path}. "
            "Run `python src/train.py` to generate model artifacts."
        )
    artifact = joblib.load(path)
    logger.debug("Loaded artifact: %s", path.name)
    return artifact


# ── SmartRoutePredictor ───────────────────────────────────────────────────────


class SmartRoutePredictor:
    """Stateful inference pipeline for the SmartRoute dual-output engine.

    Loads and caches all artifacts on instantiation so that repeated
    calls to `predict()` incur zero I/O overhead — suitable for use in
    a long-running API server.

    Attributes:
        clf_preprocessor: Fitted ColumnTransformer for the classifier branch.
        reg_preprocessor: Fitted ColumnTransformer for the regressor branch.
        classifier: Fitted LightGBM binary classifier.
        regressor: Fitted LightGBM regressor.
        breach_threshold: Decision threshold for the hard breach label.

    Example:
        >>> predictor = SmartRoutePredictor()
        >>> result = predictor.predict({
        ...     "priority": "Urgent",
        ...     "category": "Auth",
        ...     "customer_tier": "Enterprise",
        ...     "body_length_chars": 320,
        ...     "hour_of_day": 14,
        ...     "day_of_week": 0,
        ... })
        >>> print(result.to_json())
    """

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        breach_threshold: float = SLA_BREACH_THRESHOLD,
    ) -> None:
        """Initialise the predictor by loading all serialised artifacts.

        Args:
            models_dir: Directory containing .joblib artifacts.
            breach_threshold: Probability cutoff for the hard breach label.
        """
        logger.info("Initialising SmartRoutePredictor — loading artifacts...")
        self.clf_preprocessor: ColumnTransformer = _load_artifact(
            models_dir / "preprocessor_clf.joblib"
        )
        self.reg_preprocessor: ColumnTransformer = _load_artifact(
            models_dir / "preprocessor_reg.joblib"
        )
        self.classifier: lgb.LGBMClassifier = _load_artifact(
            models_dir / "lgbm_classifier.joblib"
        )
        self.regressor: lgb.LGBMRegressor = _load_artifact(
            models_dir / "lgbm_regressor.joblib"
        )
        self.breach_threshold: float = breach_threshold
        logger.info("SmartRoutePredictor ready.")

    def _validate_payload(self, payload: dict[str, Any]) -> None:
        """Assert that all required feature keys are present in the payload.

        Args:
            payload: Raw ticket dictionary from the caller.

        Raises:
            ValueError: If any required feature key is absent.
        """
        missing = [col for col in _FEATURE_COLS if col not in payload]
        if missing:
            raise ValueError(
                f"Payload is missing required fields: {missing}. "
                f"Expected all of: {_FEATURE_COLS}"
            )

    def _payload_to_dataframe(self, payload: dict[str, Any]) -> pd.DataFrame:
        """Convert a raw ticket dict to a single-row DataFrame.

        Using a DataFrame (rather than a bare ndarray) preserves column names
        through the ColumnTransformer, eliminating LightGBM feature-name
        mismatch warnings at inference time.

        Args:
            payload: Validated raw ticket dictionary.

        Returns:
            Single-row DataFrame with columns in canonical feature order.
        """
        return pd.DataFrame([{col: payload[col] for col in _FEATURE_COLS}])

    def _transform(
        self,
        raw_df: pd.DataFrame,
        preprocessor: ColumnTransformer,
    ) -> pd.DataFrame:
        """Apply a fitted preprocessor and return a named-column DataFrame.

        Wrapping the transformed ndarray in a DataFrame with the preprocessor's
        feature names ensures LightGBM receives consistent named input at
        inference time, matching what it saw during training.

        Args:
            raw_df: Single-row raw feature DataFrame.
            preprocessor: Fitted ColumnTransformer (clf or reg branch).

        Returns:
            Single-row transformed DataFrame with named feature columns.
        """
        X_transformed: np.ndarray = preprocessor.transform(raw_df)
        feature_names: list[str] = list(preprocessor.get_feature_names_out())
        return pd.DataFrame(X_transformed, columns=feature_names)

    def predict(self, payload: dict[str, Any]) -> PredictionResult:
        """Run the full dual-output inference pipeline on a single ticket.

        Executes the following steps:
          1. Validate the payload schema.
          2. Convert to a single-row DataFrame.
          3. Apply the classifier-branch preprocessor; run classifier.
          4. Apply the regressor-branch preprocessor; run regressor.
          5. Package results into a frozen PredictionResult.

        Args:
            payload: Dict containing raw ticket features. Required keys:
                priority (str), category (str), customer_tier (str),
                body_length_chars (int), hour_of_day (int), day_of_week (int).

        Returns:
            PredictionResult with breach probability, hard label, and
            predicted resolution time in minutes.

        Raises:
            ValueError: If any required payload key is missing.
        """
        self._validate_payload(payload)
        raw_df = self._payload_to_dataframe(payload)

        # ── Classification branch ──────────────────────────────────────────
        X_clf = self._transform(raw_df, self.clf_preprocessor)
        breach_prob: float = float(self.classifier.predict_proba(X_clf)[0, 1])
        breach_flag: bool = breach_prob >= self.breach_threshold

        # ── Regression branch ──────────────────────────────────────────────
        X_reg = self._transform(raw_df, self.reg_preprocessor)
        resolution_mins: float = float(
            np.clip(self.regressor.predict(X_reg)[0], a_min=1.0, a_max=None)
        )

        return PredictionResult(
            predicted_resolution_time_mins=round(resolution_mins, 2),
            sla_breach_probability=round(breach_prob, 4),
            sla_breach_prediction=breach_flag,
        )

    def predict_batch(
        self, payloads: list[dict[str, Any]]
    ) -> list[PredictionResult]:
        """Run inference on a batch of ticket payloads.

        Validates and predicts each payload independently, preserving the
        per-row result ordering. For high-throughput batch inference, this
        should be refactored to vectorise the transform and predict calls.

        Args:
            payloads: List of raw ticket dicts.

        Returns:
            List of PredictionResult objects, one per input payload.
        """
        return [self.predict(p) for p in payloads]


# ── CLI entrypoint ────────────────────────────────────────────────────────────

_SAMPLE_PAYLOAD: dict[str, Any] = {
    "priority": "Urgent",
    "category": "Auth",
    "customer_tier": "Enterprise",
    "body_length_chars": 320,
    "hour_of_day": 14,
    "day_of_week": 0,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SmartRoute inference on a ticket payload."
    )
    parser.add_argument(
        "--payload",
        type=str,
        default=None,
        help=(
            "JSON string of ticket features. "
            "Defaults to a built-in sample Urgent/Enterprise payload."
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    payload: dict[str, Any] = (
        json.loads(args.payload) if args.payload else _SAMPLE_PAYLOAD
    )
    logger.info("Input payload: %s", json.dumps(payload))

    predictor = SmartRoutePredictor()
    result = predictor.predict(payload)

    print("\n" + "═" * 48)
    print("  SmartRoute Prediction Output")
    print("═" * 48)
    print(result.to_json())
    print("═" * 48 + "\n")