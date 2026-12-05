"""Leakage-free feature engineering for illiquid fixed-income valuation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    FORBIDDEN_LATENT_COLS,
    OBSERVABLE_CATEGORICAL_COLS,
    OBSERVABLE_NUMERIC_COLS,
    RATING_TO_ORDINAL,
    TARGET_COL,
)
from src.data.schema import (
    assign_liquidity_bucket,
    bond_pv_batch,
    interpolate_risk_free_rate,
    validate_bond_dataframe,
)

ENGINEERED_NUMERIC_COLS: tuple[str, ...] = (
    "rf_rate_interp",
    "rf_pv",
    "dv01_proxy",
    "curve_slope_10_2",
    "curve_slope_30_10",
    "rating_ordinal",
    "is_high_yield",
    "log_issue_size",
    "log_maturity",
    "coupon_minus_rf",
    "is_zero_coupon",
    "bid_ask_missing",
    "comparable_missing",
    "never_traded",
    "log_days_since_trade",
    "log_trades_90d",
    "comparable_diff_rf_pv",
    "comparable_staleness_decay",
    "liquidity_score_obs",
)

ALL_FEATURE_NUMERIC_COLS: tuple[str, ...] = OBSERVABLE_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS
ALL_FEATURE_COLS: tuple[str, ...] = ALL_FEATURE_NUMERIC_COLS + OBSERVABLE_CATEGORICAL_COLS


def assert_no_leakage(df: pd.DataFrame) -> None:
    """Raise AssertionError if any forbidden latent or target column appears in df."""
    leaked = FORBIDDEN_LATENT_COLS.intersection(df.columns)
    if leaked:
        raise AssertionError(f"Target/latent leakage detected in feature matrix: {sorted(leaked)}")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly observable feature matrix from validated bond records."""
    validate_bond_dataframe(df, require_target=False)

    # Copy only explicitly whitelisted observable columns
    obs = df[list(OBSERVABLE_NUMERIC_COLS) + list(OBSERVABLE_CATEGORICAL_COLS)].copy()
    for col in OBSERVABLE_NUMERIC_COLS:
        obs[col] = pd.to_numeric(obs[col], errors="raise").astype(float)
    for col in OBSERVABLE_CATEGORICAL_COLS:
        obs[col] = obs[col].astype(str)

    coupons = obs["coupon"].to_numpy(dtype=float)
    maturities = obs["maturity_years"].to_numpy(dtype=float)

    rf_interp = interpolate_risk_free_rate(obs)
    rf_pv = bond_pv_batch(coupons, maturities, rf_interp)
    pv_up = bond_pv_batch(coupons, maturities, rf_interp + 0.01)
    pv_dn = bond_pv_batch(coupons, maturities, rf_interp - 0.01)
    dv01_proxy = np.maximum(0.0, (pv_dn - pv_up) / 2.0)

    rating_ord = obs["rating"].map(RATING_TO_ORDINAL).to_numpy(dtype=float)
    days = obs["days_since_last_trade"].to_numpy(dtype=float)
    trades = obs["trades_last_90d"].to_numpy(dtype=float)
    quotes = obs["dealer_quote_count"].to_numpy(dtype=float)
    ba_missing = obs["bid_ask_spread_bps"].isna().to_numpy(dtype=bool)
    comp_price = obs["comparable_price"].to_numpy(dtype=float)
    comp_stale = obs["comparable_days_stale"].to_numpy(dtype=float)

    liq_days = np.where(np.isnan(days), 180.0, days)
    liq_score = (
        0.40 * np.clip(np.log1p(trades) / np.log1p(45.0), 0.0, 1.0)
        + 0.35 * np.clip(quotes / 8.0, 0.0, 1.0)
        + 0.25 * np.clip(1.0 - liq_days / 120.0, 0.0, 1.0)
    )
    liq_score = np.where(ba_missing, np.minimum(liq_score, 0.30), liq_score)

    obs["rf_rate_interp"] = rf_interp
    obs["rf_pv"] = rf_pv
    obs["dv01_proxy"] = dv01_proxy
    obs["curve_slope_10_2"] = obs["risk_free_10y"] - obs["risk_free_2y"]
    obs["curve_slope_30_10"] = obs["risk_free_30y"] - obs["risk_free_10y"]
    obs["rating_ordinal"] = rating_ord
    obs["is_high_yield"] = (rating_ord >= 3.0).astype(float)
    obs["log_issue_size"] = np.log1p(obs["issue_size_mm"].to_numpy(dtype=float))
    obs["log_maturity"] = np.log1p(maturities)
    obs["coupon_minus_rf"] = coupons - rf_interp
    obs["is_zero_coupon"] = (coupons == 0.0).astype(float)
    obs["bid_ask_missing"] = ba_missing.astype(float)
    obs["comparable_missing"] = np.isnan(comp_price).astype(float)
    obs["never_traded"] = (np.isnan(days) | (trades == 0.0)).astype(float)
    obs["log_days_since_trade"] = np.where(np.isnan(days), np.nan, np.log1p(np.maximum(days, 0.0)))
    obs["log_trades_90d"] = np.log1p(np.maximum(trades, 0.0))
    obs["comparable_diff_rf_pv"] = np.where(np.isnan(comp_price), np.nan, comp_price - rf_pv)
    obs["comparable_staleness_decay"] = np.where(
        np.isnan(comp_stale), np.nan, np.exp(-np.maximum(comp_stale, 0.0) / 30.0)
    )
    obs["liquidity_score_obs"] = liq_score

    # Preserve exact column ordering and check zero leakage
    features = obs[list(ALL_FEATURE_COLS)].copy()
    assert_no_leakage(features)
    return features


def extract_target(df: pd.DataFrame) -> np.ndarray:
    """Validate and extract target prices."""
    validate_bond_dataframe(df, require_target=True)
    return df[TARGET_COL].to_numpy(dtype=float)


def get_liquidity_buckets(df: pd.DataFrame) -> np.ndarray:
    """Return observable liquidity bucket labels for Mondrian calibration/evaluation."""
    validate_bond_dataframe(df, require_target=False)
    return assign_liquidity_bucket(df)


def make_linear_preprocessor() -> ColumnTransformer:
    """Preprocessing pipeline for linear/ridge models (median imputation + scaling + OHE)."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(ALL_FEATURE_NUMERIC_COLS)),
            ("cat", cat_pipe, list(OBSERVABLE_CATEGORICAL_COLS)),
        ],
        remainder="drop",
    )


def make_tree_preprocessor() -> ColumnTransformer:
    """Preprocessing pipeline for LightGBM (preserves NaNs for native tree handling)."""
    cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(ALL_FEATURE_NUMERIC_COLS)),
            ("cat", cat_pipe, list(OBSERVABLE_CATEGORICAL_COLS)),
        ],
        remainder="drop",
    )
