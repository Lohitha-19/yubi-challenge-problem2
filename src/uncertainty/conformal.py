"""From-scratch conformal prediction methods: Split, CQR, Mondrian CQR, and ACI."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.config import DEFAULT_ALPHA, MIN_PRICE


def finite_sample_quantile_level(n: int, alpha: float) -> float:
    """Compute the finite-sample corrected conformal quantile level ceil((n+1)(1-alpha))/n."""
    if n <= 0:
        raise ValueError("Calibration set size n must be positive.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    return float(np.ceil((n + 1) * (1.0 - alpha)) / n)


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the exact finite-sample (1 - alpha) conformal quantile of 1D scores."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("scores must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("scores must contain only finite numbers.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    n = len(arr)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float(np.inf)
    sorted_scores = np.sort(arr)
    if k <= 1:
        return float(sorted_scores[0])
    return float(sorted_scores[k - 1])


def enforce_interval_invariants(
    point: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    min_price: float = MIN_PRICE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce strictly positive bounds and lower <= point <= upper without shrinking coverage."""
    p = np.maximum(np.asarray(point, dtype=float), min_price)
    lo = np.maximum(np.asarray(lower, dtype=float), min_price)
    hi = np.maximum(np.asarray(upper, dtype=float), min_price)

    lo = np.minimum(lo, p)
    hi = np.maximum(hi, p)
    return lo, p, hi


class SplitConformalCalibrator:
    """Split conformal prediction using absolute residual conformity scores."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, min_price: float = MIN_PRICE) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        self.alpha = alpha
        self.min_price = min_price
        self.scores_: np.ndarray | None = None
        self.q_hat_: float | None = None

    def calibrate(self, y_cal: np.ndarray, y_pred_cal: np.ndarray) -> SplitConformalCalibrator:
        """Fit conformity scores on held-out calibration residuals."""
        y_true = np.asarray(y_cal, dtype=float)
        y_hat = np.asarray(y_pred_cal, dtype=float)
        if len(y_true) == 0 or len(y_true) != len(y_hat):
            raise ValueError("Calibration arrays must be non-empty and equal length.")
        self.scores_ = np.abs(y_true - y_hat)
        self.q_hat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def quantile_for_alpha(self, alpha: float | None = None) -> float:
        """Return conformal radius for target miscoverage alpha."""
        if self.scores_ is None:
            raise RuntimeError("Calibrator must be calibrated before prediction.")
        target_alpha = self.alpha if alpha is None else alpha
        return conformal_quantile(self.scores_, target_alpha)

    def predict(
        self,
        y_pred: np.ndarray,
        alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce (lower, point, upper) intervals satisfying invariants."""
        q_hat = self.quantile_for_alpha(alpha)
        point = np.asarray(y_pred, dtype=float)
        lower = point - q_hat
        upper = point + q_hat
        return enforce_interval_invariants(point, lower, upper, min_price=self.min_price)


class CQRCalibrator:
    """Conformalized Quantile Regression (Romano et al., 2019) from scratch."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, min_price: float = MIN_PRICE) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        self.alpha = alpha
        self.min_price = min_price
        self.scores_: np.ndarray | None = None
        self.q_hat_: float | None = None

    def calibrate(
        self,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
    ) -> CQRCalibrator:
        """Compute signed CQR conformity scores s_i = max(q_lo - y, y - q_hi)."""
        y_true = np.asarray(y_cal, dtype=float)
        q_lo = np.asarray(q_low_cal, dtype=float)
        q_hi = np.asarray(q_high_cal, dtype=float)
        if len(y_true) == 0 or not (len(y_true) == len(q_lo) == len(q_hi)):
            raise ValueError("Calibration arrays must be non-empty and equal length.")

        q_lo_clean = np.minimum(q_lo, q_hi)
        q_hi_clean = np.maximum(q_lo, q_hi)
        self.scores_ = np.maximum(q_lo_clean - y_true, y_true - q_hi_clean)
        self.q_hat_ = conformal_quantile(self.scores_, self.alpha)
        return self

    def quantile_for_alpha(self, alpha: float | None = None) -> float:
        """Return CQR conformal shift for target miscoverage alpha."""
        if self.scores_ is None:
            raise RuntimeError("CQRCalibrator must be calibrated before prediction.")
        target_alpha = self.alpha if alpha is None else alpha
        return conformal_quantile(self.scores_, target_alpha)

    def predict(
        self,
        y_pred: np.ndarray,
        q_low: np.ndarray,
        q_high: np.ndarray,
        alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce heteroscedastic CQR (lower, point, upper) intervals."""
        q_hat = self.quantile_for_alpha(alpha)
        q_lo = np.minimum(np.asarray(q_low, dtype=float), np.asarray(q_high, dtype=float))
        q_hi = np.maximum(np.asarray(q_low, dtype=float), np.asarray(q_high, dtype=float))
        lower = q_lo - q_hat
        upper = q_hi + q_hat
        return enforce_interval_invariants(y_pred, lower, upper, min_price=self.min_price)


class MondrianCQRCalibrator:
    """Group-conditional (Mondrian) CQR calibrated separately per liquidity bucket."""

    def __init__(self, alpha: float = DEFAULT_ALPHA, min_price: float = MIN_PRICE) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
        self.alpha = alpha
        self.min_price = min_price
        self.global_scores_: np.ndarray | None = None
        self.group_scores_: dict[str, np.ndarray] = {}
        self.group_q_hat_: dict[str, float] = {}
        self.global_q_hat_: float | None = None

    def calibrate(
        self,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
        groups_cal: Sequence[str] | np.ndarray,
    ) -> MondrianCQRCalibrator:
        """Fit global and group-specific CQR conformity score quantiles."""
        y_true = np.asarray(y_cal, dtype=float)
        q_lo = np.minimum(np.asarray(q_low_cal, dtype=float), np.asarray(q_high_cal, dtype=float))
        q_hi = np.maximum(np.asarray(q_low_cal, dtype=float), np.asarray(q_high_cal, dtype=float))
        groups = np.asarray(groups_cal, dtype=str)

        if len(y_true) == 0 or not (len(y_true) == len(q_lo) == len(q_hi) == len(groups)):
            raise ValueError("Calibration arrays and groups must be non-empty and equal length.")

        scores = np.maximum(q_lo - y_true, y_true - q_hi)
        self.global_scores_ = scores
        self.global_q_hat_ = conformal_quantile(scores, self.alpha)

        self.group_scores_ = {}
        self.group_q_hat_ = {}
        for grp in np.unique(groups):
            grp_str = str(grp)
            grp_scores = scores[groups == grp]
            self.group_scores_[grp_str] = grp_scores
            q_g = conformal_quantile(grp_scores, self.alpha)
            self.group_q_hat_[grp_str] = q_g if np.isfinite(q_g) else self.global_q_hat_
        return self

    def quantile_for_group_alpha(self, group: str, alpha: float | None = None) -> float:
        """Return group-specific conformal shift (with global fallback if group too small)."""
        if self.global_scores_ is None:
            raise RuntimeError("MondrianCQRCalibrator must be calibrated before prediction.")
        target_alpha = self.alpha if alpha is None else alpha
        global_q = conformal_quantile(self.global_scores_, target_alpha)
        grp_scores = self.group_scores_.get(str(group))
        if grp_scores is None or len(grp_scores) == 0:
            return global_q
        q_g = conformal_quantile(grp_scores, target_alpha)
        return q_g if np.isfinite(q_g) else global_q

    def predict(
        self,
        y_pred: np.ndarray,
        q_low: np.ndarray,
        q_high: np.ndarray,
        groups: Sequence[str] | np.ndarray,
        alpha: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce group-calibrated CQR (lower, point, upper) intervals."""
        if self.global_scores_ is None:
            raise RuntimeError("MondrianCQRCalibrator must be calibrated before prediction.")

        q_lo = np.minimum(np.asarray(q_low, dtype=float), np.asarray(q_high, dtype=float))
        q_hi = np.maximum(np.asarray(q_low, dtype=float), np.asarray(q_high, dtype=float))
        grp_arr = np.asarray(groups, dtype=str)

        if not (len(y_pred) == len(q_lo) == len(q_hi) == len(grp_arr)):
            raise ValueError("Prediction arrays and groups must have equal length.")

        q_shifts = np.empty(len(grp_arr), dtype=float)
        cache: dict[str, float] = {}
        for i, g in enumerate(grp_arr):
            g_str = str(g)
            if g_str not in cache:
                cache[g_str] = self.quantile_for_group_alpha(g_str, alpha=alpha)
            q_shifts[i] = cache[g_str]

        lower = q_lo - q_shifts
        upper = q_hi + q_shifts
        return enforce_interval_invariants(y_pred, lower, upper, min_price=self.min_price)


def adaptive_conformal_cqr(
    y_stream: np.ndarray,
    y_pred_stream: np.ndarray,
    q_low_stream: np.ndarray,
    q_high_stream: np.ndarray,
    base_calibrator: CQRCalibrator,
    alpha: float = DEFAULT_ALPHA,
    gamma: float = 0.05,
    min_price: float = MIN_PRICE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) over a shifted stream.

    When distribution shift increases errors, alpha_t decreases dynamically, widening
    intervals (and smoothly scaling beyond max calibration score if alpha_t drops below
    the finite-sample floor 1/(n_cal + 1)) to restore empirical coverage.
    """
    if base_calibrator.scores_ is None:
        raise RuntimeError("base_calibrator must be calibrated before running adaptive inference.")

    y_arr = np.asarray(y_stream, dtype=float)
    p_arr = np.asarray(y_pred_stream, dtype=float)
    q_lo = np.minimum(
        np.asarray(q_low_stream, dtype=float), np.asarray(q_high_stream, dtype=float)
    )
    q_hi = np.maximum(
        np.asarray(q_low_stream, dtype=float), np.asarray(q_high_stream, dtype=float)
    )

    n_stream = len(y_arr)
    n_cal = len(base_calibrator.scores_)
    alpha_floor = 1.0 / (n_cal + 1) + 1e-6
    max_cal_score = float(np.max(base_calibrator.scores_))
    base_q = max(float(conformal_quantile(base_calibrator.scores_, alpha)), 0.25)

    lowers = np.empty(n_stream, dtype=float)
    points = np.empty(n_stream, dtype=float)
    uppers = np.empty(n_stream, dtype=float)
    alpha_trace = np.empty(n_stream, dtype=float)

    alpha_t = float(alpha)
    for t in range(n_stream):
        alpha_trace[t] = alpha_t
        if alpha_t >= alpha_floor:
            q_shift = conformal_quantile(base_calibrator.scores_, min(alpha_t, 0.995))
        else:
            # Smooth widening beyond calibration support under severe regime shift
            extra_steps = (alpha_floor - alpha_t) / max(alpha, 1e-4)
            q_shift = max_cal_score + extra_steps * max(base_q, 1.0)

        lo_t, pt_t, hi_t = enforce_interval_invariants(
            np.array([p_arr[t]]),
            np.array([q_lo[t] - q_shift]),
            np.array([q_hi[t] + q_shift]),
            min_price=min_price,
        )
        lowers[t] = lo_t[0]
        points[t] = pt_t[0]
        uppers[t] = hi_t[0]

        err_t = 1.0 if (y_arr[t] < lowers[t] or y_arr[t] > uppers[t]) else 0.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), -0.5, 0.95))

    return lowers, points, uppers, alpha_trace
