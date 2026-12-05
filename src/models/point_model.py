"""Gradient-boosting point estimators (direct price vs spread-to-PV comparison)."""

from __future__ import annotations

from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import DEFAULT_SEED, MAX_YIELD_PCT, MIN_PRICE, MIN_YIELD_PCT
from src.data.schema import bond_pv_batch, implied_yield_batch
from src.features import build_features, extract_target, make_tree_preprocessor

PredictionMode = Literal["direct", "spread_pv"]


class PointEstimator:
    """LightGBM point estimator supporting direct price or spread-then-PV prediction."""

    def __init__(
        self,
        mode: PredictionMode = "spread_pv",
        seed: int = DEFAULT_SEED,
        n_estimators: int = 350,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
    ) -> None:
        if mode not in ("direct", "spread_pv"):
            raise ValueError(f"Unsupported mode '{mode}'. Expected 'direct' or 'spread_pv'.")
        self.mode = mode
        self.seed = seed
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves

        self._preprocessor = make_tree_preprocessor()
        self._model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=20,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=self.seed,
            deterministic=True,
            force_col_wise=True,
            n_jobs=1,
            verbosity=-1,
        )
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> PointEstimator:
        """Fit the point estimator on training bond records."""
        x_feat = build_features(df)
        y_price = extract_target(df)
        x_mat = self._preprocessor.fit_transform(x_feat)

        if self.mode == "direct":
            target = y_price
        else:
            coupons = x_feat["coupon"].to_numpy(dtype=float)
            maturities = x_feat["maturity_years"].to_numpy(dtype=float)
            rf_interp = x_feat["rf_rate_interp"].to_numpy(dtype=float)
            implied_y = implied_yield_batch(coupons, maturities, y_price)
            # Spread over interpolated observable risk-free rate in basis points
            target = (implied_y - rf_interp) * 100.0

        self._model.fit(x_mat, target)
        self._is_fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive bond prices."""
        if not self._is_fitted:
            raise RuntimeError("PointEstimator must be fitted before calling predict.")
        x_feat = build_features(df)
        x_mat = self._preprocessor.transform(x_feat)
        raw_pred = self._model.predict(x_mat)

        if self.mode == "direct":
            return np.maximum(raw_pred, MIN_PRICE)

        coupons = x_feat["coupon"].to_numpy(dtype=float)
        maturities = x_feat["maturity_years"].to_numpy(dtype=float)
        rf_interp = x_feat["rf_rate_interp"].to_numpy(dtype=float)
        pred_yield = np.clip(rf_interp + raw_pred / 100.0, MIN_YIELD_PCT, MAX_YIELD_PCT)
        pv = bond_pv_batch(coupons, maturities, pred_yield)
        return np.maximum(pv, MIN_PRICE)
