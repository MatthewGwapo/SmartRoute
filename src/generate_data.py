# src/generate_data.py
"""
Synthetic ticket data generator for SmartRoute.

Generates a realistic 10,000-row dataset of B2B support tickets with
resolution times and SLA breach labels derived from configurable business
rules. Outputs a CSV to data/raw/tickets.csv.

Usage:
    python src/generate_data.py
    python src/generate_data.py --n-samples 50000 --seed 7
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running from repo root or from src/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    CATEGORIES,
    CUSTOMER_TIERS,
    DATA_RAW_DIR,
    N_SAMPLES,
    PRIORITY_LEVELS,
    PRIORITY_RESOLUTION_PARAMS,
    RAW_DATA_PATH,
    RANDOM_SEED,
    SLA_THRESHOLDS_MINS,
    TIER_RESOLUTION_MULTIPLIERS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Sampling helpers ──────────────────────────────────────────────────────────


def _sample_priorities(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw priority labels with a realistic skew toward lower-severity tickets.

    Args:
        n: Number of samples to draw.
        rng: Seeded NumPy random Generator.

    Returns:
        Array of priority label strings of shape (n,).
    """
    weights = [0.40, 0.30, 0.20, 0.10]  # Low, Medium, High, Urgent
    return rng.choice(PRIORITY_LEVELS, size=n, p=weights)


def _sample_tiers(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw customer tier labels with a realistic freemium distribution.

    Args:
        n: Number of samples to draw.
        rng: Seeded NumPy random Generator.

    Returns:
        Array of tier label strings of shape (n,).
    """
    weights = [0.55, 0.30, 0.15]  # Free, Pro, Enterprise
    return rng.choice(CUSTOMER_TIERS, size=n, p=weights)


def _generate_resolution_times(
    priorities: np.ndarray,
    tiers: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compute resolution times (in minutes) correlated with priority and tier.

    Resolution time is sampled from a log-normal distribution whose parameters
    are keyed to ticket priority, then scaled by a tier multiplier. This
    produces a realistic right-skewed distribution with Enterprise tickets
    resolving faster than Free-tier equivalents.

    Args:
        priorities: Array of priority label strings, shape (n,).
        tiers: Array of customer tier label strings, shape (n,).
        rng: Seeded NumPy random Generator.

    Returns:
        Float array of resolution times in minutes, shape (n,).
    """
    n = len(priorities)
    times = np.empty(n, dtype=np.float64)

    for i in range(n):
        mu, sigma = PRIORITY_RESOLUTION_PARAMS[priorities[i]]
        base_time = rng.lognormal(mean=mu, sigma=sigma)
        multiplier = TIER_RESOLUTION_MULTIPLIERS[tiers[i]]
        times[i] = base_time * multiplier

    return np.round(times, 2)


def _derive_sla_breached(
    resolution_times: np.ndarray,
    tiers: np.ndarray,
) -> np.ndarray:
    """Derive SLA breach labels from resolution times and tier-specific thresholds.

    A ticket is marked as breached when its resolution_time_mins exceeds
    the SLA threshold defined for its customer tier in configs/config.py.

    Args:
        resolution_times: Float array of resolution times in minutes, shape (n,).
        tiers: Array of customer tier label strings, shape (n,).

    Returns:
        Boolean array of SLA breach flags, shape (n,).
    """
    thresholds = np.array(
        [SLA_THRESHOLDS_MINS[tier] for tier in tiers], dtype=np.float64
    )
    return resolution_times > thresholds


# ── Main generator ────────────────────────────────────────────────────────────


def generate_ticket_data(
    n_samples: int = N_SAMPLES,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a synthetic B2B support ticket dataset.

    Produces a DataFrame with realistic feature distributions and target
    variables (resolution_time_mins, sla_breached) derived from configurable
    business rules. All randomness is controlled via the seed parameter for
    full reproducibility.

    Args:
        n_samples: Number of ticket records to generate.
        seed: Integer seed for reproducibility.

    Returns:
        DataFrame of shape (n_samples, 10) with columns:
            ticket_id, created_at, priority, category, customer_tier,
            body_length_chars, hour_of_day, day_of_week,
            resolution_time_mins, sla_breached.
    """
    logger.info("Initialising RNG with seed=%d", seed)
    rng = np.random.default_rng(seed)

    logger.info("Sampling categorical features...")
    priorities = _sample_priorities(n_samples, rng)
    tiers = _sample_tiers(n_samples, rng)
    categories = rng.choice(CATEGORIES, size=n_samples)

    logger.info("Generating temporal features...")
    base_ts = pd.Timestamp("2023-01-01")
    offsets_seconds = rng.integers(0, 365 * 24 * 3600, size=n_samples)
    created_at = [base_ts + pd.Timedelta(seconds=int(s)) for s in offsets_seconds]
    created_at_series = pd.DatetimeIndex(created_at)

    logger.info("Sampling body lengths (log-normal)...")
    body_lengths = np.round(
        rng.lognormal(mean=5.5, sigma=0.9, size=n_samples)
    ).astype(int)
    body_lengths = np.clip(body_lengths, 20, 5000)

    logger.info("Computing resolution times...")
    resolution_times = _generate_resolution_times(priorities, tiers, rng)

    logger.info("Deriving SLA breach labels...")
    sla_breached = _derive_sla_breached(resolution_times, tiers)

    df = pd.DataFrame(
        {
            "ticket_id": [f"TKT-{i:06d}" for i in range(1, n_samples + 1)],
            "created_at": created_at_series,
            "priority": priorities,
            "category": categories,
            "customer_tier": tiers,
            "body_length_chars": body_lengths,
            "hour_of_day": created_at_series.hour,
            "day_of_week": created_at_series.dayofweek,  # 0=Mon … 6=Sun
            "resolution_time_mins": resolution_times,
            "sla_breached": sla_breached.astype(int),    # 0/1 for ML compatibility
        }
    )

    breach_rate = df["sla_breached"].mean()
    logger.info(
        "Dataset generated — shape=%s | SLA breach rate=%.2f%%",
        df.shape,
        breach_rate * 100,
    )
    return df


def save_dataset(df: pd.DataFrame, output_path: Path = RAW_DATA_PATH) -> None:
    """Persist the generated dataset to disk as a CSV file.

    Args:
        df: The generated ticket DataFrame.
        output_path: Destination path for the CSV file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Dataset saved → %s", output_path)


# ── CLI entrypoint ────────────────────────────────────────────────────────────


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic SmartRoute ticket data."
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=N_SAMPLES,
        help=f"Number of records to generate (default: {N_SAMPLES})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    ticket_df = generate_ticket_data(n_samples=args.n_samples, seed=args.seed)
    save_dataset(ticket_df)