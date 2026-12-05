"""Matrix-pricing / Ridge regression baseline for bond valuation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.config import DEFAULT_SEED, MIN_PRICE
from src.features import build_features, extract_target, make_linear_preprocessor


class MatrixPricingBaseline:
    """Ridge regression matrix-pricing baseline on curve, rating, and liquidity features."""

    def __init__(self, alpha: float = 10.0, seed: int = DEFAULT_SEED) -> None:
        self.alpha = alpha
        self.seed = seed
        self._pipeline = Pipeline(
            steps=[
                ("preprocessor", make_linear_preprocessor()),
                ("ridge", Ridge(alpha=self.alpha, random_state=self.seed)),
            ]
        )
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> MatrixPricingBaseline:
        """Fit baseline Ridge model on observable features and true prices."""
        x_feat = build_features(df)
        y = extract_target(df)
        self._pipeline.fit(x_feat, y)
        self._is_fitted = True
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive point prices from observable bond records."""
        if not self._is_fitted:
            raise RuntimeError("MatrixPricingBaseline must be fitted before calling predict.")
        x_feat = build_features(df)
        preds = self._pipeline.predict(x_feat)
        return np.maximum(preds, MIN_PRICE)
