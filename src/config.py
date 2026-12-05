"""Central configuration, constants, seeds, and financial parameters."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Reproducibility
DEFAULT_SEED: int = 42

# Conformal prediction target miscoverage (1 - alpha = 90% coverage)
DEFAULT_ALPHA: float = 0.10
CALIBRATION_ALPHAS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)

# Base quantile levels for Conformalized Quantile Regression (CQR)
CQR_LOWER_QUANTILE: float = 0.05
CQR_UPPER_QUANTILE: float = 0.95

# Bond pricing conventions
FACE_VALUE: float = 100.0
COUPON_FREQUENCY: int = 2  # Semi-annual compounding
MIN_PRICE: float = 1.0     # Strict positive floor for predicted prices / lower bounds
MAX_YIELD_PCT: float = 45.0
MIN_YIELD_PCT: float = 0.05

# Drift / coverage monitor threshold
DRIFT_COVERAGE_TOLERANCE: float = 0.05

# Categorical taxonomies
RATINGS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B")
RATING_TO_ORDINAL: dict[str, int] = {r: i for i, r in enumerate(RATINGS)}

SECTORS: tuple[str, ...] = (
    "Financials",
    "Industrials",
    "Utilities",
    "Technology",
    "Energy",
    "Healthcare",
    "Consumer",
    "Sovereign_Agency",
)
HELD_OUT_SECTOR: str = "Healthcare"

SENIORITIES: tuple[str, ...] = ("Secured", "Senior Unsecured", "Subordinated")
CURRENCIES: tuple[str, ...] = ("USD", "EUR", "GBP")

LIQUIDITY_BUCKETS: tuple[str, ...] = ("Liquid", "Semi-Liquid", "Illiquid")
MATURITY_BUCKETS: tuple[str, ...] = ("Short (<=3y)", "Medium (3-10y)", "Long (>10y)")

# Observable columns only (never include latent or target columns)
OBSERVABLE_NUMERIC_COLS: tuple[str, ...] = (
    "coupon",
    "maturity_years",
    "issue_size_mm",
    "callable",
    "days_since_last_trade",
    "trades_last_90d",
    "bid_ask_spread_bps",
    "dealer_quote_count",
    "comparable_price",
    "comparable_days_stale",
    "risk_free_2y",
    "risk_free_5y",
    "risk_free_10y",
    "risk_free_30y",
)

OBSERVABLE_CATEGORICAL_COLS: tuple[str, ...] = (
    "rating",
    "sector",
    "seniority",
    "currency",
)

TARGET_COL: str = "true_price"

# Strictly forbidden columns in any feature matrix (leakage guard)
FORBIDDEN_LATENT_COLS: frozenset[str] = frozenset(
    {
        "true_price",
        "latent_yield_pct",
        "latent_rf_pct",
        "latent_credit_spread_bps",
        "latent_liquidity_score",
        "latent_liq_premium_bps",
        "latent_noise_std_bps",
        "is_outlier",
    }
)


@dataclass(frozen=True)
class DatasetSizes:
    """Dataset sizes for standard and fast/small execution modes."""

    n_train: int
    n_cal: int
    n_test: int
    n_stress: int


def get_dataset_sizes(small: bool | None = None) -> DatasetSizes:
    """Return dataset sizes based on explicit flag or SMALL env variable."""
    if small is None:
        env_val = os.environ.get("SMALL", os.environ.get("YUBI_SMALL", "0")).strip().lower()
        small = env_val in {"1", "true", "yes", "on"}
    if small:
        return DatasetSizes(n_train=1200, n_cal=500, n_test=500, n_stress=400)
    return DatasetSizes(n_train=4000, n_cal=1500, n_test=1500, n_stress=1000)
