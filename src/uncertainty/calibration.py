"""Calibration metrics, subgroup diagnostics, calibration curves, and drift monitoring."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from src.config import CALIBRATION_ALPHAS, DRIFT_COVERAGE_TOLERANCE

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CoverageDriftResult:
    """Output from monitoring empirical coverage against nominal target."""

    is_drifted: bool
    empirical_coverage: float
    target_coverage: float
    deficit: float
    message: str


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of true targets falling within [lower, upper]."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if len(y) == 0:
        raise ValueError("Cannot compute coverage on empty arrays.")
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_interval_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Average prediction interval width (upper - lower)."""
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if len(lo) == 0:
        raise ValueError("Cannot compute width on empty arrays.")
    return float(np.mean(hi - lo))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> float:
    """Mean interval (Winkler) score: width + (2/alpha) * miscoverage penalty."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    below = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    above = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return float(np.mean(width + below + above))


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE (%), Median AE, and R^2."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = p - y
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape = float(np.mean(abs_err / np.maximum(np.abs(y), 1e-6)) * 100.0)
    medae = float(np.median(abs_err))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mape_pct": round(mape, 4),
        "median_ae": round(medae, 4),
        "r2": round(r2, 4),
    }


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
) -> dict[str, float]:
    """Compute empirical coverage, mean width, median width, and Winkler score."""
    width = np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)
    return {
        "coverage": round(empirical_coverage(y_true, lower, upper), 4),
        "mean_width": round(float(np.mean(width)), 4),
        "median_width": round(float(np.median(width)), 4),
        "winkler_score": round(winkler_score(y_true, lower, upper, alpha), 4),
    }


def subgroup_calibration_table(
    groups: Sequence[str] | np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    ordered_groups: Sequence[str] | None = None,
) -> list[dict[str, float | int | str]]:
    """Compute point and interval calibration metrics broken down by subgroup."""
    grp_arr = np.asarray(groups, dtype=str)
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    keys = list(ordered_groups) if ordered_groups is not None else sorted(set(grp_arr.tolist()))
    rows: list[dict[str, float | int | str]] = []
    for key in keys:
        mask = grp_arr == str(key)
        if not np.any(mask):
            continue
        pm = point_metrics(y[mask], p[mask])
        im = interval_metrics(y[mask], lo[mask], hi[mask], alpha=alpha)
        rows.append(
            {
                "group": str(key),
                "count": int(np.sum(mask)),
                "mae": pm["mae"],
                "rmse": pm["rmse"],
                "coverage": im["coverage"],
                "mean_width": im["mean_width"],
                "winkler_score": im["winkler_score"],
            }
        )
    return rows


def compute_calibration_curve(
    y_true: np.ndarray,
    predict_fn: Callable[[float], tuple[np.ndarray, np.ndarray, np.ndarray]],
    alphas: Sequence[float] = CALIBRATION_ALPHAS,
) -> list[dict[str, float]]:
    """Evaluate nominal (1 - alpha) vs empirical coverage and mean width across alpha levels."""
    curve: list[dict[str, float]] = []
    for alpha in sorted(alphas):
        lo, _, hi = predict_fn(float(alpha))
        curve.append(
            {
                "alpha": round(float(alpha), 4),
                "nominal_coverage": round(1.0 - float(alpha), 4),
                "empirical_coverage": round(empirical_coverage(y_true, lo, hi), 4),
                "mean_width": round(mean_interval_width(lo, hi), 4),
            }
        )
    return curve


def check_coverage_drift(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float,
    tolerance: float = DRIFT_COVERAGE_TOLERANCE,
    split_name: str = "evaluation",
) -> CoverageDriftResult:
    """Emit a warning and return drift status when empirical coverage falls below target - tol."""
    emp = empirical_coverage(y_true, lower, upper)
    target = 1.0 - alpha
    deficit = target - emp
    is_drifted = emp < (target - tolerance)
    if is_drifted:
        msg = (
            f"COVERAGE DRIFT ALERT [{split_name}]: empirical coverage {emp:.4f} "
            f"fell below target {target:.4f} - {tolerance:.4f} (deficit={deficit:.4f})."
        )
        logger.warning(msg)
    else:
        msg = (
            f"Coverage OK [{split_name}]: empirical={emp:.4f} vs target={target:.4f} "
            f"(tolerance={tolerance:.4f})."
        )
        logger.info(msg)
    return CoverageDriftResult(
        is_drifted=is_drifted,
        empirical_coverage=round(emp, 4),
        target_coverage=round(target, 4),
        deficit=round(deficit, 4),
        message=msg,
    )
