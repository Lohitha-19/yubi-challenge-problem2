"""Tests for synthetic illiquid-bond dataset generation and split isolation."""

from __future__ import annotations

import numpy as np

from src.config import HELD_OUT_SECTOR, MIN_PRICE, DatasetSizes
from src.data.generator import generate_datasets
from src.data.schema import validate_bond_dataframe


def test_disjoint_issuers_and_heldout_sector() -> None:
    sizes = DatasetSizes(n_train=400, n_cal=200, n_test=200, n_stress=150)
    ds = generate_datasets(seed=42, sizes=sizes)

    train_iss = set(ds.train["issuer_id"])
    cal_iss = set(ds.cal["issuer_id"])
    test_iss = set(ds.test["issuer_id"])
    stress_iss = set(ds.stress["issuer_id"])

    assert train_iss.isdisjoint(cal_iss)
    assert train_iss.isdisjoint(test_iss)
    assert cal_iss.isdisjoint(test_iss)
    assert stress_iss.isdisjoint(train_iss | cal_iss | test_iss)

    assert HELD_OUT_SECTOR not in set(ds.train["sector"])
    assert HELD_OUT_SECTOR in set(ds.cal["sector"])
    assert HELD_OUT_SECTOR in set(ds.test["sector"])

    for df in (ds.train, ds.cal, ds.test, ds.stress):
        validate_bond_dataframe(df, require_target=True)
        assert (df["true_price"] >= MIN_PRICE).all()


def test_generator_determinism() -> None:
    sizes = DatasetSizes(n_train=300, n_cal=150, n_test=150, n_stress=100)
    ds1 = generate_datasets(seed=123, sizes=sizes)
    ds2 = generate_datasets(seed=123, sizes=sizes)

    for a, b in (
        (ds1.train, ds2.train),
        (ds1.cal, ds2.cal),
        (ds1.test, ds2.test),
        (ds1.stress, ds2.stress),
    ):
        assert a.equals(b)


def test_realistic_missingness_and_stress_shift() -> None:
    sizes = DatasetSizes(n_train=800, n_cal=400, n_test=400, n_stress=300)
    ds = generate_datasets(seed=42, sizes=sizes)

    # Untraded bonds must have NaN days_since_last_trade
    untraded = ds.train["trades_last_90d"] == 0
    assert untraded.any()
    assert ds.train.loc[untraded, "days_since_last_trade"].isna().all()

    # Most illiquid bonds have missing bid-ask spreads and some comparables are missing
    assert ds.train["bid_ask_spread_bps"].isna().any()
    assert ds.train["comparable_price"].isna().any()

    # Zero-coupon bonds exist
    assert (ds.train["coupon"] == 0.0).any()

    # Stress regime must exhibit higher risk-free rates & wider spreads than normal test set
    assert ds.stress["risk_free_10y"].mean() > ds.test["risk_free_10y"].mean() + 1.0
    assert ds.stress["latent_yield_pct"].mean() > ds.test["latent_yield_pct"].mean() + 1.5
    assert ds.stress["true_price"].mean() < ds.test["true_price"].mean()
    assert np.isfinite(ds.stress["true_price"]).all()
