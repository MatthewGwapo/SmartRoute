# configs/config.py
"""
Central configuration registry for SmartRoute.

All magic numbers, paths, and model hyperparameters are declared here.
Downstream modules import from this file — never hardcode values elsewhere.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR: Path = ROOT_DIR / "data" / "processed"
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = ROOT_DIR / "reports"

RAW_DATA_PATH: Path = DATA_RAW_DIR / "tickets.csv"

# ── Data Generation ────────────────────────────────────────────────────────────
N_SAMPLES: int = 10_000
RANDOM_SEED: int = 42

PRIORITY_LEVELS: list[str] = ["Low", "Medium", "High", "Urgent"]
CATEGORIES: list[str] = ["Billing", "Bug", "Feature", "Auth"]
CUSTOMER_TIERS: list[str] = ["Free", "Pro", "Enterprise"]

# Base resolution time (minutes) by priority — drawn from log-normal distribution
# (mean, std) in log-space to produce realistic right-skewed resolution times
PRIORITY_RESOLUTION_PARAMS: dict[str, tuple[float, float]] = {
    "Low":    (6.5, 0.6),   # median ~665 mins
    "Medium": (5.8, 0.5),   # median ~330 mins
    "High":   (4.9, 0.45),  # median ~134 mins
    "Urgent": (4.0, 0.4),   # median ~55  mins
}

# Tier multipliers applied to base resolution time
TIER_RESOLUTION_MULTIPLIERS: dict[str, float] = {
    "Free":       1.40,
    "Pro":        1.00,
    "Enterprise": 0.65,
}

# SLA thresholds (minutes) by customer tier — breach if resolution_time > threshold
SLA_THRESHOLDS_MINS: dict[str, float] = {
    "Free":       1440.0,   # 24 hours
    "Pro":        480.0,    #  8 hours
    "Enterprise": 240.0,    #  4 hours
}

# ── Feature Engineering ────────────────────────────────────────────────────────
CATEGORICAL_FEATURES: list[str] = ["priority", "category", "customer_tier"]
NUMERICAL_FEATURES: list[str] = ["body_length_chars", "hour_of_day", "day_of_week"]
TARGET_CLF: str = "sla_breached"
TARGET_REG: str = "resolution_time_mins"
TEST_SIZE: float = 0.20

# ── Inference ─────────────────────────────────────────────────────────────────
# Probability threshold for the hard SLA breach label at inference time.
# Tune this toward recall if the cost of missing a breach outweighs false alarms.
SLA_BREACH_THRESHOLD: float = 0.50

# ── Model Hyperparameters ──────────────────────────────────────────────────────
LGBM_CLF_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}

LGBM_REG_PARAMS: dict = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "verbose": -1,
}