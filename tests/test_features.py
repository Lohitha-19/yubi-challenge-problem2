"""Tests for leakage-free feature engineering and bond discounting math."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FORBIDDEN_LATENT_COLS, LIQUIDITY_BUCKETS, DatasetSizes
from src.data.generator import generate_datasets
from src.data.schema import assign_liquidity_bucket, bond_pv_batch, implied_yield_batch
from src.features import assert_no_leakage, build_features


def test_no_target_or_latent_leakage_in_features() -> None:
    sizes = DatasetSizes(n_train=200, n_cal=100, n_test=100, n_stress=50)
    ds = generate_datasets(seed=7, sizes=sizes)
    x_feat = build_features(ds.train)

    assert_no_leakage(x_feat)
    for col in FORBIDDEN_LATENT_COLS:
        assert col not in x_feat.columns
    assert "bond_id" not in x_feat.columns
    assert "issuer_id" not in x_feat.columns

    # Even if assert_no_leakage receives a leaked column, it must raise
    leaked_df = x_feat.copy()
    leaked_df["true_price"] = 100.0
    with pytest.raises(AssertionError):
        assert_no_leakage(leaked_df)


def test_bond_pv_and_implied_yield_roundtrip() -> None:
    coupons = np.array([0.0, 4.5, 6.0, 8.25, 2.0])
    maturities = np.array([0.1, 2.0, 5.5, 10.0, 50.0])
    yields = np.array([4.0, 5.2, 6.5, 7.8, 5.0])

    prices = bond_pv_batch(coupons, maturities, yields)
    assert np.all(prices > 0.0)
    recovered_yields = implied_yield_batch(coupons, maturities, prices)
    np.testing.assert_allclose(recovered_yields, yields, atol=1e-4)


def test_par_bond_sanity_and_liquidity_buckets() -> None:
    # A bond with coupon == yield (semi-annual) on integer half-year maturity prices at 100.0
    pv = bond_pv_batch(np.array([5.0, 6.5]), np.array([5.0, 10.0]), np.array([5.0, 6.5]))
    np.testing.assert_allclose(pv, np.array([100.0, 100.0]), atol=1e-6)

    sizes = DatasetSizes(n_train=200, n_cal=100, n_test=100, n_stress=50)
    ds = generate_datasets(seed=11, sizes=sizes)
    buckets = assign_liquidity_bucket(ds.test)
    assert set(buckets).issubset(set(LIQUIDITY_BUCKETS))
