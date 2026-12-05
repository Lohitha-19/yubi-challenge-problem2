"""Schema definitions, validation, and deterministic fixed-income PV helpers."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.config import (
    COUPON_FREQUENCY,
    CURRENCIES,
    FACE_VALUE,
    MAX_YIELD_PCT,
    MIN_PRICE,
    MIN_YIELD_PCT,
    OBSERVABLE_CATEGORICAL_COLS,
    OBSERVABLE_NUMERIC_COLS,
    RATINGS,
    SENIORITIES,
    TARGET_COL,
)

REQUIRED_NON_NULL_NUMERIC: tuple[str, ...] = (
    "coupon",
    "maturity_years",
    "issue_size_mm",
    "callable",
    "trades_last_90d",
    "dealer_quote_count",
    "risk_free_2y",
    "risk_free_5y",
    "risk_free_10y",
    "risk_free_30y",
)

NULLABLE_NUMERIC_COLS: tuple[str, ...] = (
    "days_since_last_trade",
    "bid_ask_spread_bps",
    "comparable_price",
    "comparable_days_stale",
)


class BondInput(BaseModel):
    """Schema for a single observable illiquid-bond valuation request."""

    model_config = ConfigDict(extra="ignore")

    bond_id: str = Field(..., min_length=1)
    issuer_id: str = Field(..., min_length=1)
    coupon: float = Field(..., ge=0.0, le=25.0)
    maturity_years: float = Field(..., gt=0.0, le=60.0)
    rating: Literal["AAA", "AA", "A", "BBB", "BB", "B"]
    sector: str = Field(..., min_length=1)
    issue_size_mm: float = Field(..., gt=0.0)
    seniority: Literal["Secured", "Senior Unsecured", "Subordinated"]
    callable: int = Field(..., ge=0, le=1)
    currency: Literal["USD", "EUR", "GBP"]

    days_since_last_trade: float | None = Field(default=None, ge=0.0)
    trades_last_90d: float = Field(..., ge=0.0)
    bid_ask_spread_bps: float | None = Field(default=None, ge=0.0)
    dealer_quote_count: float = Field(..., ge=0.0)
    comparable_price: float | None = Field(default=None, gt=0.0)
    comparable_days_stale: float | None = Field(default=None, ge=0.0)

    risk_free_2y: float = Field(..., ge=-5.0, le=30.0)
    risk_free_5y: float = Field(..., ge=-5.0, le=30.0)
    risk_free_10y: float = Field(..., ge=-5.0, le=30.0)
    risk_free_30y: float = Field(..., ge=-5.0, le=30.0)


def validate_bond_dataframe(df: pd.DataFrame, require_target: bool = False) -> None:
    """Validate an observable bond DataFrame for schema, bounds, and NaN/Inf invariants.

    Raises:
        ValueError: With a clear description if validation fails.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame is empty; at least one bond row is required.")

    required_cols = list(OBSERVABLE_NUMERIC_COLS) + list(OBSERVABLE_CATEGORICAL_COLS)
    if require_target:
        required_cols.append(TARGET_COL)

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Check finite values in all numeric columns (reject +/-inf everywhere)
    numeric_cols_to_check = list(OBSERVABLE_NUMERIC_COLS) + ([TARGET_COL] if require_target else [])
    for col in numeric_cols_to_check:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().sum() > df[col].isna().sum():
            raise ValueError(f"Non-numeric value encountered in numeric column '{col}'.")
        arr = vals.to_numpy(dtype=float)
        if np.isinf(arr).any():
            raise ValueError(f"Infinite (+/-inf) value encountered in column '{col}'.")

    # Reject NaN in mandatory non-nullable columns
    for col in REQUIRED_NON_NULL_NUMERIC:
        if df[col].isna().any():
            raise ValueError(f"NaN/null value not allowed in required column '{col}'.")

    for col in OBSERVABLE_CATEGORICAL_COLS:
        if df[col].isna().any():
            raise ValueError(f"NaN/null value not allowed in categorical column '{col}'.")

    if require_target and df[TARGET_COL].isna().any():
        raise ValueError(f"NaN/null value not allowed in target column '{TARGET_COL}'.")

    # Domain range checks
    if ((df["coupon"] < 0.0) | (df["coupon"] > 25.0)).any():
        raise ValueError("Out-of-range 'coupon': must be in [0.0, 25.0].")
    if ((df["maturity_years"] <= 0.0) | (df["maturity_years"] > 60.0)).any():
        raise ValueError("Out-of-range 'maturity_years': must be in (0.0, 60.0].")
    if (df["issue_size_mm"] <= 0.0).any():
        raise ValueError("Out-of-range 'issue_size_mm': must be > 0.")
    if (~df["callable"].isin([0, 1])).any():
        raise ValueError("Out-of-range 'callable': must be 0 or 1.")
    if (df["trades_last_90d"] < 0.0).any():
        raise ValueError("Out-of-range 'trades_last_90d': must be >= 0.")
    if (df["dealer_quote_count"] < 0.0).any():
        raise ValueError("Out-of-range 'dealer_quote_count': must be >= 0.")

    for rf_col in ("risk_free_2y", "risk_free_5y", "risk_free_10y", "risk_free_30y"):
        if ((df[rf_col] < -5.0) | (df[rf_col] > 30.0)).any():
            raise ValueError(f"Out-of-range '{rf_col}': must be in [-5.0, 30.0].")

    # Nullable bounds
    non_null_days = df["days_since_last_trade"].dropna()
    if (non_null_days < 0.0).any():
        raise ValueError("Out-of-range 'days_since_last_trade': must be >= 0.")

    non_null_ba = df["bid_ask_spread_bps"].dropna()
    if (non_null_ba < 0.0).any():
        raise ValueError("Out-of-range 'bid_ask_spread_bps': must be >= 0.")

    non_null_comp = df["comparable_price"].dropna()
    if (non_null_comp <= 0.0).any():
        raise ValueError("Out-of-range 'comparable_price': must be > 0.")

    non_null_stale = df["comparable_days_stale"].dropna()
    if (non_null_stale < 0.0).any():
        raise ValueError("Out-of-range 'comparable_days_stale': must be >= 0.")

    # Categorical domain checks
    bad_ratings = set(df["rating"].unique()) - set(RATINGS)
    if bad_ratings:
        raise ValueError(f"Invalid 'rating' values: {sorted(bad_ratings)}. Expected {RATINGS}.")

    bad_seniorities = set(df["seniority"].unique()) - set(SENIORITIES)
    if bad_seniorities:
        raise ValueError(
            f"Invalid 'seniority' values: {sorted(bad_seniorities)}. Expected {SENIORITIES}."
        )

    bad_currencies = set(df["currency"].unique()) - set(CURRENCIES)
    if bad_currencies:
        raise ValueError(
            f"Invalid 'currency' values: {sorted(bad_currencies)}. Expected {CURRENCIES}."
        )

    if require_target and (df[TARGET_COL] <= 0.0).any():
        raise ValueError(f"Out-of-range '{TARGET_COL}': prices must be strictly positive.")


def interpolate_risk_free_rate(df: pd.DataFrame) -> np.ndarray:
    """Piecewise-linearly interpolate observable risk-free yield at each bond's maturity."""
    maturities = df["maturity_years"].to_numpy(dtype=float)
    tenors = np.array([2.0, 5.0, 10.0, 30.0], dtype=float)
    curve_matrix = df[["risk_free_2y", "risk_free_5y", "risk_free_10y", "risk_free_30y"]].to_numpy(
        dtype=float
    )
    out = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        # Flat-extrapolate cleanly at ends via np.interp
        out[i] = float(np.interp(maturities[i], tenors, curve_matrix[i]))
    return out


def bond_pv_single(
    coupon_pct: float,
    maturity_years: float,
    yield_pct: float,
    face: float = FACE_VALUE,
    freq: int = COUPON_FREQUENCY,
) -> float:
    """Present value of a fixed-rate bond with semi-annual compounding and stub handling.

    Cash flows are scheduled backwards from maturity in increments of 1/freq years.
    """
    period = 1.0 / freq
    # Clip yield above -190% so compounding base remains strictly positive
    r_period = max(yield_pct, -190.0) / (100.0 * freq)
    base = 1.0 + r_period

    n_periods = int(np.ceil(maturity_years * freq - 1e-12))
    n_periods = max(n_periods, 1)

    pv = 0.0
    coupon_full = face * (coupon_pct / 100.0) * period
    for k in range(n_periods):
        t_years = maturity_years - k * period
        if t_years <= 0.0:
            break
        # Stub adjustment for the earliest partial period if any
        if k == n_periods - 1 and t_years < period - 1e-9:
            cf = coupon_full * (t_years / period)
        else:
            cf = coupon_full
        if k == 0:
            cf += face
        pv += cf * (base ** (-t_years * freq))

    return float(max(pv, MIN_PRICE * 0.01))


def bond_pv_batch(
    coupons: np.ndarray,
    maturities: np.ndarray,
    yields: np.ndarray,
    face: float = FACE_VALUE,
    freq: int = COUPON_FREQUENCY,
) -> np.ndarray:
    """Vectorized batch calculation of bond present values."""
    c_arr = np.asarray(coupons, dtype=float)
    t_arr = np.asarray(maturities, dtype=float)
    y_arr = np.asarray(yields, dtype=float)
    if len(c_arr) == 0:
        return np.empty(0, dtype=float)

    period = 1.0 / freq
    r_period = np.maximum(y_arr, -190.0) / (100.0 * freq)
    base = 1.0 + r_period

    max_periods = max(int(np.ceil(float(np.max(t_arr)) * freq - 1e-12)), 1)
    k = np.arange(max_periods, dtype=float)[:, None]
    t_years = t_arr[None, :] - k * period
    valid = t_years > 0.0

    coupon_full = (face * (c_arr / 100.0) * period)[None, :]
    is_stub = valid & (t_years < period - 1e-9) & ((t_arr[None, :] - (k + 1.0) * period) <= 0.0)

    cf = np.where(valid, coupon_full, 0.0)
    cf = np.where(is_stub, cf * (t_years / period), cf)
    cf[0, :] += np.where(valid[0, :], face, 0.0)

    discount = base[None, :] ** (-np.maximum(t_years, 0.0) * freq)
    pv = np.sum(cf * discount, axis=0)
    return np.maximum(pv, MIN_PRICE * 0.01)


def implied_yield_batch(
    coupons: np.ndarray,
    maturities: np.ndarray,
    prices: np.ndarray,
    low_yield: float = MIN_YIELD_PCT,
    high_yield: float = MAX_YIELD_PCT,
    n_iter: int = 36,
) -> np.ndarray:
    """Vectorized bisection to recover implied yield (%) from bond prices."""
    c_arr = np.asarray(coupons, dtype=float)
    t_arr = np.asarray(maturities, dtype=float)
    p_arr = np.asarray(prices, dtype=float)
    if len(c_arr) == 0:
        return np.empty(0, dtype=float)

    lo = np.full(len(c_arr), float(low_yield), dtype=float)
    hi = np.full(len(c_arr), float(high_yield), dtype=float)
    pv_lo = bond_pv_batch(c_arr, t_arr, lo)
    pv_hi = bond_pv_batch(c_arr, t_arr, hi)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pv_mid = bond_pv_batch(c_arr, t_arr, mid)
        above = pv_mid > p_arr
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)

    implied = 0.5 * (lo + hi)
    implied = np.where(p_arr >= pv_lo, low_yield, implied)
    implied = np.where(p_arr <= pv_hi, high_yield, implied)
    return implied


def assign_liquidity_bucket(df: pd.DataFrame) -> np.ndarray:
    """Deterministically assign observable liquidity buckets without latent info."""
    trades = df["trades_last_90d"].to_numpy(dtype=float)
    quotes = df["dealer_quote_count"].to_numpy(dtype=float)
    days = df["days_since_last_trade"].fillna(180.0).to_numpy(dtype=float)
    ba_missing = df["bid_ask_spread_bps"].isna().to_numpy(dtype=bool)

    # Observable composite liquidity score in [0, 1]
    score = (
        0.40 * np.clip(np.log1p(trades) / np.log1p(45.0), 0.0, 1.0)
        + 0.35 * np.clip(quotes / 8.0, 0.0, 1.0)
        + 0.25 * np.clip(1.0 - days / 120.0, 0.0, 1.0)
    )
    score = np.where(ba_missing, np.minimum(score, 0.30), score)

    buckets = np.where(
        score >= 0.62,
        "Liquid",
        np.where(score >= 0.32, "Semi-Liquid", "Illiquid"),
    )
    return buckets


def assign_maturity_bucket(maturities: np.ndarray) -> np.ndarray:
    """Assign maturity buckets deterministically."""
    m = np.asarray(maturities, dtype=float)
    return np.where(
        m <= 3.0,
        "Short (<=3y)",
        np.where(m <= 10.0, "Medium (3-10y)", "Long (>10y)"),
    )
