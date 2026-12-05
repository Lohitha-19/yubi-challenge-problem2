"""Unit tests for conformal quantile math, CQR, Mondrian CQR, monotonicity, and ACI."""

from __future__ import annotations

import numpy as np
import pytest

from src.uncertainty.conformal import (
    CQRCalibrator,
    MondrianCQRCalibrator,
    SplitConformalCalibrator,
    adaptive_conformal_cqr,
    conformal_quantile,
    finite_sample_quantile_level,
)


def test_conformal_quantile_hand_computed_examples() -> None:
    # n=9, alpha=0.1 -> ceil(10 * 0.9) = 9 -> 9th order statistic (max = 9.0)
    scores_9 = np.array([5.0, 1.0, 9.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0])
    assert np.isclose(finite_sample_quantile_level(9, 0.10), 1.0)
    assert conformal_quantile(scores_9, alpha=0.10) == pytest.approx(9.0)

    # n=19, alpha=0.1 -> ceil(20 * 0.9) = 18 -> 18th order statistic (18.0 out of 1..19)
    scores_19 = np.arange(1.0, 20.0)
    assert conformal_quantile(scores_19, alpha=0.10) == pytest.approx(18.0)

    # n=19, alpha=0.2 -> ceil(20 * 0.8) = 16 -> 16th order statistic (16.0)
    assert conformal_quantile(scores_19, alpha=0.20) == pytest.approx(16.0)

    # n=5, alpha=0.1 -> ceil(6 * 0.9) = 6 > 5 -> +inf
    assert np.isinf(conformal_quantile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), alpha=0.10))


def test_monotonicity_across_alpha_levels() -> None:
    rng = np.random.default_rng(42)
    n_cal, n_test = 300, 120
    y_cal = 100.0 + rng.normal(0.0, 3.0, size=n_cal)
    y_pred_cal = 100.0 + rng.normal(0.0, 1.0, size=n_cal)
    q_lo_cal = y_pred_cal - 2.0
    q_hi_cal = y_pred_cal + 2.0
    groups_cal = rng.choice(["Liquid", "Semi-Liquid", "Illiquid"], size=n_cal)

    y_pred_test = 98.0 + rng.normal(0.0, 2.0, size=n_test)
    q_lo_test = y_pred_test - 2.2
    q_hi_test = y_pred_test + 2.2
    groups_test = rng.choice(["Liquid", "Semi-Liquid", "Illiquid"], size=n_test)

    split = SplitConformalCalibrator(alpha=0.10).calibrate(y_cal, y_pred_cal)
    cqr = CQRCalibrator(alpha=0.10).calibrate(y_cal, q_lo_cal, q_hi_cal)
    mondrian = MondrianCQRCalibrator(alpha=0.10).calibrate(
        y_cal, q_lo_cal, q_hi_cal, groups_cal=groups_cal
    )

    alphas = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
    for cal_obj, kind in ((split, "split"), (cqr, "cqr"), (mondrian, "mondrian")):
        prev_lo = None
        prev_hi = None
        prev_width = None
        for a in alphas:
            if kind == "split":
                lo, _, hi = cal_obj.predict(y_pred_test, alpha=a)
            elif kind == "cqr":
                lo, _, hi = cal_obj.predict(y_pred_test, q_lo_test, q_hi_test, alpha=a)
            else:
                lo, _, hi = cal_obj.predict(
                    y_pred_test, q_lo_test, q_hi_test, groups=groups_test, alpha=a
                )
            width = hi - lo
            if prev_lo is not None:
                # Increasing alpha never widens intervals (nested intervals)
                assert np.all(lo >= prev_lo - 1e-12)
                assert np.all(hi <= prev_hi + 1e-12)
                assert np.all(width <= prev_width + 1e-12)
            prev_lo, prev_hi, prev_width = lo, hi, width


def test_adaptive_conformal_recovers_coverage_under_shift() -> None:
    rng = np.random.default_rng(99)
    y_cal = 100.0 + rng.normal(0.0, 1.5, size=200)
    pred_cal = np.full(200, 100.0)
    cqr = CQRCalibrator(alpha=0.10).calibrate(y_cal, pred_cal - 2.0, pred_cal + 2.0)

    # Shifted stream with much larger dispersion (std=6.0)
    y_stream = 100.0 + rng.normal(0.0, 6.0, size=400)
    pred_stream = np.full(400, 100.0)
    q_lo_s = pred_stream - 2.0
    q_hi_s = pred_stream + 2.0

    st_lo, _, st_hi = cqr.predict(pred_stream, q_lo_s, q_hi_s)
    static_cov = float(np.mean((y_stream >= st_lo) & (y_stream <= st_hi)))

    aci_lo, _, aci_hi, _ = adaptive_conformal_cqr(
        y_stream, pred_stream, q_lo_s, q_hi_s, base_calibrator=cqr, alpha=0.10, gamma=0.08
    )
    aci_cov = float(np.mean((y_stream >= aci_lo) & (y_stream <= aci_hi)))

    assert static_cov < 0.70
    assert aci_cov > static_cov + 0.15
    assert 0.82 <= aci_cov <= 0.96
