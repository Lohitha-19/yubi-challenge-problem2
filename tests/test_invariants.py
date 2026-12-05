"""End-to-end invariant tests: interval ordering, positivity, coverage stability, determinism, and stress drift."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from src.config import DEFAULT_ALPHA, MIN_PRICE, DatasetSizes
from src.data.generator import generate_datasets
from src.data.schema import assign_liquidity_bucket
from src.features import extract_target
from src.models.point_model import PointEstimator
from src.models.quantile_model import QuantileEstimator
from src.uncertainty.calibration import check_coverage_drift, empirical_coverage
from src.uncertainty.conformal import (
    CQRCalibrator,
    MondrianCQRCalibrator,
    SplitConformalCalibrator,
)


@pytest.mark.parametrize("seed", [7, 42, 99])
def test_end_to_end_invariants_and_coverage_multi_seed(seed: int) -> None:
    sizes = DatasetSizes(n_train=900, n_cal=450, n_test=450, n_stress=250)
    ds = generate_datasets(seed=seed, sizes=sizes)

    y_cal = extract_target(ds.cal)
    y_test = extract_target(ds.test)
    liq_cal = assign_liquidity_bucket(ds.cal)
    liq_test = assign_liquidity_bucket(ds.test)

    pt_model = PointEstimator(mode="spread_pv", seed=seed, n_estimators=180).fit(ds.train)
    q_model = QuantileEstimator(seed=seed, n_estimators=180).fit(ds.train)

    cal_pt = pt_model.predict(ds.cal)
    cal_q_lo, cal_q_hi = q_model.predict_quantiles(ds.cal)

    test_pt = pt_model.predict(ds.test)
    test_q_lo, test_q_hi = q_model.predict_quantiles(ds.test)

    split = SplitConformalCalibrator(alpha=DEFAULT_ALPHA).calibrate(y_cal, cal_pt)
    cqr = CQRCalibrator(alpha=DEFAULT_ALPHA).calibrate(y_cal, cal_q_lo, cal_q_hi)
    mondrian = MondrianCQRCalibrator(alpha=DEFAULT_ALPHA).calibrate(
        y_cal, cal_q_lo, cal_q_hi, groups_cal=liq_cal
    )

    for lo, pt, hi in (
        split.predict(test_pt),
        cqr.predict(test_pt, test_q_lo, test_q_hi),
        mondrian.predict(test_pt, test_q_lo, test_q_hi, groups=liq_test),
    ):
        assert np.all(lo >= MIN_PRICE)
        assert np.all(lo > 0.0)
        assert np.all(lo <= pt)
        assert np.all(pt <= hi)
        assert np.all((hi - lo) >= 0.0)

        cov = empirical_coverage(y_test, lo, hi)
        assert 0.85 <= cov <= 0.95, f"Seed {seed}: coverage {cov:.4f} outside [0.85, 0.95]"


def test_determinism_identical_predictions() -> None:
    sizes = DatasetSizes(n_train=400, n_cal=200, n_test=150, n_stress=100)

    def _run_once() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ds = generate_datasets(seed=42, sizes=sizes)
        pt_model = PointEstimator(mode="spread_pv", seed=42, n_estimators=120).fit(ds.train)
        q_model = QuantileEstimator(seed=42, n_estimators=120).fit(ds.train)
        cal_q_lo, cal_q_hi = q_model.predict_quantiles(ds.cal)
        mondrian = MondrianCQRCalibrator(alpha=DEFAULT_ALPHA).calibrate(
            extract_target(ds.cal), cal_q_lo, cal_q_hi, assign_liquidity_bucket(ds.cal)
        )
        t_pt = pt_model.predict(ds.test)
        t_q_lo, t_q_hi = q_model.predict_quantiles(ds.test)
        return mondrian.predict(t_pt, t_q_lo, t_q_hi, assign_liquidity_bucket(ds.test))

    lo1, pt1, hi1 = _run_once()
    lo2, pt2, hi2 = _run_once()

    assert np.array_equal(lo1, lo2)
    assert np.array_equal(pt1, pt2)
    assert np.array_equal(hi1, hi2)


def test_stress_drift_monitor_emits_warning_without_crashing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sizes = DatasetSizes(n_train=600, n_cal=300, n_test=200, n_stress=300)
    ds = generate_datasets(seed=42, sizes=sizes)

    pt_model = PointEstimator(mode="spread_pv", seed=42, n_estimators=150).fit(ds.train)
    q_model = QuantileEstimator(seed=42, n_estimators=150).fit(ds.train)

    cal_q_lo, cal_q_hi = q_model.predict_quantiles(ds.cal)
    mondrian = MondrianCQRCalibrator(alpha=DEFAULT_ALPHA).calibrate(
        extract_target(ds.cal), cal_q_lo, cal_q_hi, assign_liquidity_bucket(ds.cal)
    )

    st_pt = pt_model.predict(ds.stress)
    st_q_lo, st_q_hi = q_model.predict_quantiles(ds.stress)
    st_lo, st_pt_clean, st_hi = mondrian.predict(
        st_pt, st_q_lo, st_q_hi, assign_liquidity_bucket(ds.stress)
    )
    assert np.all(st_lo <= st_pt_clean)
    assert np.all(st_pt_clean <= st_hi)
    assert np.all(st_lo >= MIN_PRICE)

    with caplog.at_level(logging.WARNING):
        drift = check_coverage_drift(
            extract_target(ds.stress),
            st_lo,
            st_hi,
            alpha=DEFAULT_ALPHA,
            tolerance=0.05,
            split_name="stress_test",
        )
    assert drift.is_drifted is True
    assert "COVERAGE DRIFT ALERT" in caplog.text
