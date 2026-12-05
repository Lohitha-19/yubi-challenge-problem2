"""Edge-case and adversarial input validation tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import MIN_PRICE, DatasetSizes
from src.data.generator import generate_datasets
from src.data.schema import assign_liquidity_bucket, validate_bond_dataframe
from src.features import extract_target
from src.models.baseline import MatrixPricingBaseline
from src.models.point_model import PointEstimator
from src.models.quantile_model import QuantileEstimator
from src.uncertainty.conformal import MondrianCQRCalibrator


def _make_valid_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "bond_id": "EDGE_001",
        "issuer_id": "ISS_EDGE_01",
        "coupon": 5.25,
        "maturity_years": 7.5,
        "rating": "BBB",
        "sector": "Industrials",
        "issue_size_mm": 350.0,
        "seniority": "Senior Unsecured",
        "callable": 0,
        "currency": "USD",
        "days_since_last_trade": 14.0,
        "trades_last_90d": 12.0,
        "bid_ask_spread_bps": 42.0,
        "dealer_quote_count": 4.0,
        "comparable_price": 99.5,
        "comparable_days_stale": 10.0,
        "risk_free_2y": 4.1,
        "risk_free_5y": 4.3,
        "risk_free_10y": 4.5,
        "risk_free_30y": 4.8,
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="module")
def fitted_components() -> tuple[
    MatrixPricingBaseline, PointEstimator, QuantileEstimator, MondrianCQRCalibrator
]:
    sizes = DatasetSizes(n_train=350, n_cal=180, n_test=50, n_stress=50)
    ds = generate_datasets(seed=42, sizes=sizes)
    base = MatrixPricingBaseline(seed=42).fit(ds.train)
    pt = PointEstimator(mode="spread_pv", seed=42, n_estimators=100).fit(ds.train)
    qt = QuantileEstimator(seed=42, n_estimators=100).fit(ds.train)
    q_lo, q_hi = qt.predict_quantiles(ds.cal)
    mon = MondrianCQRCalibrator(alpha=0.10).calibrate(
        extract_target(ds.cal), q_lo, q_hi, assign_liquidity_bucket(ds.cal)
    )
    return base, pt, qt, mon


def test_edge_cases_inference_succeeds(
    fitted_components: tuple[
        MatrixPricingBaseline, PointEstimator, QuantileEstimator, MondrianCQRCalibrator
    ],
) -> None:
    base, pt, qt, mon = fitted_components

    edge_rows = [
        # Brand-new bond with zero trade history & missing optional signals
        _make_valid_row(
            bond_id="NEW_ISSUE",
            days_since_last_trade=np.nan,
            trades_last_90d=0.0,
            bid_ask_spread_bps=np.nan,
            dealer_quote_count=0.0,
            comparable_price=np.nan,
            comparable_days_stale=np.nan,
        ),
        # Ultra-short maturity (0.1y) + AAA
        _make_valid_row(bond_id="SHORT_AAA", maturity_years=0.1, rating="AAA"),
        # Ultra-long maturity (50y) + B + zero-coupon
        _make_valid_row(
            bond_id="LONG_ZERO_B",
            maturity_years=50.0,
            coupon=0.0,
            rating="B",
            seniority="Subordinated",
            callable=1,
            sector="UnseenNovelSector",
        ),
    ]
    edge_df = pd.DataFrame(edge_rows)

    base_p = base.predict(edge_df)
    pt_p = pt.predict(edge_df)
    q_lo, q_hi = qt.predict_quantiles(edge_df)
    lo, pt_clean, hi = mon.predict(pt_p, q_lo, q_hi, assign_liquidity_bucket(edge_df))

    assert len(base_p) == 3
    assert np.all(np.isfinite(lo))
    assert np.all(np.isfinite(hi))
    assert np.all(lo >= MIN_PRICE)
    assert np.all(lo <= pt_clean)
    assert np.all(pt_clean <= hi)

    # Single-row input
    single_df = edge_df.iloc[[0]].copy()
    s_pt = pt.predict(single_df)
    s_q_lo, s_q_hi = qt.predict_quantiles(single_df)
    s_lo, s_pt_c, s_hi = mon.predict(s_pt, s_q_lo, s_q_hi, assign_liquidity_bucket(single_df))
    assert s_lo.shape == (1,)
    assert s_lo[0] <= s_pt_c[0] <= s_hi[0]

    # Duplicate rows produce identical intervals
    dup_df = pd.concat([edge_df.iloc[[1]], edge_df.iloc[[1]]], ignore_index=True)
    d_pt = pt.predict(dup_df)
    d_q_lo, d_q_hi = qt.predict_quantiles(dup_df)
    d_lo, d_pt_c, d_hi = mon.predict(d_pt, d_q_lo, d_q_hi, assign_liquidity_bucket(dup_df))
    assert d_lo[0] == pytest.approx(d_lo[1])
    assert d_pt_c[0] == pytest.approx(d_pt_c[1])
    assert d_hi[0] == pytest.approx(d_hi[1])


def test_invalid_inputs_rejected_clearly(
    fitted_components: tuple[
        MatrixPricingBaseline, PointEstimator, QuantileEstimator, MondrianCQRCalibrator
    ],
) -> None:
    _, pt, _, _ = fitted_components

    # Empty DataFrame
    with pytest.raises(ValueError, match="empty"):
        pt.predict(pd.DataFrame(columns=list(_make_valid_row().keys())))

    # Inf value rejected
    inf_df = pd.DataFrame([_make_valid_row(coupon=np.inf)])
    with pytest.raises(ValueError, match="Infinite"):
        validate_bond_dataframe(inf_df)

    # NaN in mandatory column rejected
    nan_df = pd.DataFrame([_make_valid_row(maturity_years=np.nan)])
    with pytest.raises(ValueError, match="NaN/null"):
        validate_bond_dataframe(nan_df)

    # Out-of-range maturity
    bad_mat_df = pd.DataFrame([_make_valid_row(maturity_years=-2.0)])
    with pytest.raises(ValueError, match="maturity_years"):
        validate_bond_dataframe(bad_mat_df)

    # Out-of-range coupon
    bad_cpn_df = pd.DataFrame([_make_valid_row(coupon=40.0)])
    with pytest.raises(ValueError, match="coupon"):
        validate_bond_dataframe(bad_cpn_df)

    # Invalid rating
    bad_rat_df = pd.DataFrame([_make_valid_row(rating="CCC+")])
    with pytest.raises(ValueError, match="rating"):
        validate_bond_dataframe(bad_rat_df)

    # Non-DataFrame input raises TypeError
    with pytest.raises(TypeError, match="DataFrame"):
        validate_bond_dataframe({"coupon": [5.0]})  # type: ignore[arg-type]


def test_cli_predict_from_csv(tmp_path: object) -> None:
    from pathlib import Path

    from src.pipeline import predict_from_csv, run_pipeline

    out_dir = Path(str(tmp_path)) / "run_out"
    run_pipeline(output_dir=out_dir, seed=42, small=True)

    sample_in = Path(str(tmp_path)) / "new_bonds.csv"
    sample_out = Path(str(tmp_path)) / "priced_bonds.csv"
    pd.DataFrame(
        [
            _make_valid_row(bond_id="CLI_1", coupon=0.0, maturity_years=0.1),
            _make_valid_row(
                bond_id="CLI_2",
                trades_last_90d=0.0,
                days_since_last_trade=np.nan,
                bid_ask_spread_bps=np.nan,
            ),
        ]
    ).to_csv(sample_in, index=False)

    priced = predict_from_csv(
        input_csv=sample_in,
        output_csv=sample_out,
        bundle_path=out_dir / "artifacts" / "model_bundle.joblib",
    )
    assert sample_out.exists()
    assert len(priced) == 2
    assert (priced["interval_lower"] <= priced["predicted_price"]).all()
    assert (priced["predicted_price"] <= priced["interval_upper"]).all()
    assert (priced["interval_lower"] >= MIN_PRICE).all()
