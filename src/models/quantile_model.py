"""Quantile gradient-boosting models for Conformalized Quantile Regression (CQR)."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import (
    CQR_LOWER_QUANTILE,
    CQR_UPPER_QUANTILE,
    DEFAULT_SEED,
    MAX_YIELD_PCT,
    MIN_PRICE,
    MIN_YIELD_PCT,
)
from src.data.schema import bond_pv_batch, implied_yield_batch
from src.features import build_features, extract_target, make_tree_preprocessor


class QuantileEstimator:
    """Dual-quantile LightGBM spread model mapped to price quantiles via cash-flow PV."""

    def __init__(
        self,
        lower_quantile: float = CQR_LOWER_QUANTILE,
        upper_quantile: float = CQR_UPPER_QUANTILE,
        seed: int = DEFAULT_SEED,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
    ) -> None:
        if not (0.0 < lower_quantile < upper_quantile < 1.0):
            raise ValueError("Quantiles must satisfy 0 < lower_quantile < upper_quantile < 1.")
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves

        self._preprocessor = make_tree_preprocessor()
        self._low_model = self._build_lgb(lower_quantile)
        self._high_model = self._build_lgb(upper_quantile)
        self._is_fitted = False

    def _build_lgb(self, alpha_q: float) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha_q,
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=25,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=self.seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbosity=-1,
        )

    def fit(self, df: pd.DataFrame) -> QuantileEstimator:
        """Fit lower and upper spread-quantile models on training bond records."""
        x_feat = build_features(df)
        y_price = extract_target(df)
        x_mat = self._preprocessor.fit_transform(x_feat)

        coupons = x_feat["coupon"].to_numpy(dtype=float)
        maturities = x_feat["maturity_years"].to_numpy(dtype=float)
        rf_interp = x_feat["rf_rate_interp"].to_numpy(dtype=float)
        implied_y = implied_yield_batch(coupons, maturities, y_price)
        target_spread_bps = (implied_y - rf_interp) * 100.0

        self._low_model.fit(x_mat, target_spread_bps)
        self._high_model.fit(x_mat, target_spread_bps)
        self._is_fitted = True
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict uncalibrated (q_low_price, q_high_price) with crossing repaired."""
        if not self._is_fitted:
            raise RuntimeError("QuantileEstimator must be fitted before calling predict_quantiles.")
        x_feat = build_features(df)
        x_mat = self._preprocessor.transform(x_feat)

        spread_lo = self._low_model.predict(x_mat)
        spread_hi = self._high_model.predict(x_mat)
        # Ensure spread_lo <= spread_hi (higher spread => lower price)
        spread_min = np.minimum(spread_lo, spread_hi)
        spread_max = np.maximum(spread_lo, spread_hi)

        coupons = x_feat["coupon"].to_numpy(dtype=float)
        maturities = x_feat["maturity_years"].to_numpy(dtype=float)
        rf_interp = x_feat["rf_rate_interp"].to_numpy(dtype=float)

        yield_for_high_price = np.clip(rf_interp + spread_min / 100.0, MIN_YIELD_PCT, MAX_YIELD_PCT)
        yield_for_low_price = np.clip(rf_interp + spread_max / 100.0, MIN_YIELD_PCT, MAX_YIELD_PCT)

        q_low_price = np.maximum(bond_pv_batch(coupons, maturities, yield_for_low_price), MIN_PRICE)
        q_high_price = np.maximum(
            bond_pv_batch(coupons, maturities, yield_for_high_price), MIN_PRICE
        )

        # Final crossing guard in price space
        low_clean = np.minimum(q_low_price, q_high_price)
        high_clean = np.maximum(q_low_price, q_high_price)
        return low_clean, high_clean
