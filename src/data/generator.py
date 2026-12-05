"""Synthetic illiquid fixed-income dataset generator.

Modeling Assumptions (documented for reproducibility and auditability):
1. Risk-Free Curve (Nelson-Siegel):
   r(tau) = beta0 + beta1 * ((1 - exp(-tau/lam)) / (tau/lam))
            + beta2 * (((1 - exp(-tau/lam)) / (tau/lam)) - exp(-tau/lam))
   Normal regime: beta0=4.65% (std=0.12%), beta1=-0.85% (std=0.08%),
   beta2=0.65% (std=0.08%), lam=2.5y, reflected in observable benchmarks
   (2y, 5y, 10y, 30y).
   Stress regime: non-parallel rate shock with beta0=6.40% (std=0.18%),
   beta1=-0.35% (std=0.12%), beta2=0.90% (std=0.12%) (about +193 bps at 10y on
   seed 42), credit spread shock `latent_credit_spread_bps * 1.45 + 85.0 +
   25.0 * rating_idxs` (AAA=0 .. B=5), liquidity premium shock
   `latent_liq_premium_bps * 1.50 + 30.0`, and 1.6x yield noise volatility.
2. Credit Spread Model:
   Additive spreads (in bps) by rating (AAA=35 .. B=580), sector, seniority,
   callability, currency, log-maturity term premium, and latent issuer quality.
3. Liquidity Premium & Heteroscedasticity:
   Latent liquidity L in (0.03, 0.98) rises with issue size and rating and falls
   with maturity. Liquidity premium = 12 + 195 * (1 - L)^2 bps. Yield noise std
   grows with illiquidity (1 - L), sqrt(maturity), and rating severity; 1.5% of
   observations carry 3.2x outlier shocks.
4. Cash-Flow Pricing:
   true_price = PV(coupon, maturity, face=100, freq=2) at latent total yield,
   plus small microstructure noise, floored at MIN_PRICE=1.0.
5. Observable Signals & Realistic Messiness:
   - days_since_last_trade is NaN when trades_last_90d == 0 (untraded/new issue).
   - bid_ask_spread_bps is NaN for the most illiquid bonds (L < 0.28 or quotes <= 1).
   - comparable_price carries independent staleness/basis noise (never copies
     true_price) and is NaN for ~15% of observations.
6. Disjoint Splits:
   train, cal, and test have strictly disjoint issuer_id sets. All bonds in
   HELD_OUT_SECTOR ("Healthcare") are excluded from train and split evenly across
   cal and test to evaluate out-of-sector and out-of-issuer generalization while
   preserving exchangeability between cal and test. Stress bonds come from a
   separate pool of 60 issuers across ALL 8 sectors including Healthcare.
7. Observability of the Stress Shift:
   The risk-free rate shock is directly observable via the risk_free_2y/5y/10y/30y
   features. By design, the credit-spread and liquidity-premium shocks are NOT
   observable through any input feature, testing robustness to hidden regime change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import (
    CURRENCIES,
    DEFAULT_SEED,
    HELD_OUT_SECTOR,
    MIN_PRICE,
    RATINGS,
    SECTORS,
    SENIORITIES,
    DatasetSizes,
    get_dataset_sizes,
)
from src.data.schema import bond_pv_batch

RATING_BASE_SPREAD_BPS: dict[str, float] = {
    "AAA": 35.0,
    "AA": 60.0,
    "A": 105.0,
    "BBB": 185.0,
    "BB": 360.0,
    "B": 580.0,
}

SECTOR_SPREAD_BPS: dict[str, float] = {
    "Sovereign_Agency": -25.0,
    "Utilities": -10.0,
    "Technology": 5.0,
    "Industrials": 10.0,
    "Financials": 15.0,
    "Consumer": 15.0,
    "Healthcare": 20.0,
    "Energy": 45.0,
}

SENIORITY_SPREAD_BPS: dict[str, float] = {
    "Secured": -25.0,
    "Senior Unsecured": 0.0,
    "Subordinated": 65.0,
}

CURRENCY_SPREAD_BPS: dict[str, float] = {
    "USD": 0.0,
    "EUR": -35.0,
    "GBP": 10.0,
}

RATING_PROBS: np.ndarray = np.array([0.08, 0.14, 0.24, 0.28, 0.16, 0.10], dtype=float)
SENIORITY_PROBS: np.ndarray = np.array([0.22, 0.60, 0.18], dtype=float)
CURRENCY_PROBS: np.ndarray = np.array([0.65, 0.23, 0.12], dtype=float)


@dataclass(frozen=True)
class GeneratedDatasets:
    """Container for disjoint train, calibration, test, and stress splits."""

    train: pd.DataFrame
    cal: pd.DataFrame
    test: pd.DataFrame
    stress: pd.DataFrame


@dataclass(frozen=True)
class _IssuerProfile:
    issuer_id: str
    sector: str
    base_rating_idx: int
    idiosyncratic_spread_bps: float
    liquidity_bias: float


def nelson_siegel_rate(
    tau: np.ndarray,
    beta0: np.ndarray,
    beta1: np.ndarray,
    beta2: np.ndarray,
    lam: float = 2.5,
) -> np.ndarray:
    """Evaluate the Nelson-Siegel yield curve (in %) at maturity tau (years)."""
    tau_safe = np.maximum(np.asarray(tau, dtype=float), 1e-4)
    x = tau_safe / lam
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return beta0 + beta1 * factor1 + beta2 * factor2


def _build_issuer_pool(
    rng: np.random.Generator,
    n_issuers: int,
    prefix: str,
    sectors: tuple[str, ...],
) -> list[_IssuerProfile]:
    issuers: list[_IssuerProfile] = []
    for idx in range(n_issuers):
        sector = str(sectors[idx % len(sectors)])
        base_rating_idx = int(rng.choice(len(RATINGS), p=RATING_PROBS))
        idio_spread = float(rng.normal(0.0, 18.0))
        liq_bias = float(rng.normal(0.0, 0.12))
        issuers.append(
            _IssuerProfile(
                issuer_id=f"{prefix}_{idx:04d}",
                sector=sector,
                base_rating_idx=base_rating_idx,
                idiosyncratic_spread_bps=idio_spread,
                liquidity_bias=liq_bias,
            )
        )
    return issuers


def _generate_split(
    rng: np.random.Generator,
    issuers: list[_IssuerProfile],
    n_rows: int,
    split_name: str,
    stress: bool = False,
) -> pd.DataFrame:
    """Sample n_rows synthetic bonds from the provided issuer pool."""
    chosen_idx = rng.integers(0, len(issuers), size=n_rows)
    chosen_issuers = [issuers[int(i)] for i in chosen_idx]

    bond_ids = [f"{split_name.upper()}_{i:06d}" for i in range(n_rows)]
    issuer_ids = [iss.issuer_id for iss in chosen_issuers]
    sectors = np.array([iss.sector for iss in chosen_issuers], dtype=object)

    # Bond rating can drift +/- 1 notch from issuer base rating
    rating_offsets = rng.choice([-1, 0, 1], size=n_rows, p=[0.12, 0.76, 0.12])
    rating_idxs = np.clip(
        np.array([iss.base_rating_idx for iss in chosen_issuers]) + rating_offsets,
        0,
        len(RATINGS) - 1,
    )
    ratings = np.array([RATINGS[int(i)] for i in rating_idxs], dtype=object)

    seniorities = rng.choice(SENIORITIES, size=n_rows, p=SENIORITY_PROBS)
    currencies = rng.choice(CURRENCIES, size=n_rows, p=CURRENCY_PROBS)

    # Maturities spanning 0.25y to 35y (plus occasional very short / long bonds)
    maturities = np.round(
        np.clip(rng.gamma(shape=2.3, scale=3.6, size=n_rows), 0.25, 35.0),
        2,
    )
    issue_sizes_mm = np.round(
        np.clip(np.exp(rng.normal(np.log(450.0), 0.85, size=n_rows)), 25.0, 5000.0),
        1,
    )
    # Callable more common in HY / medium-long maturities
    call_prob = np.where(rating_idxs >= 3, 0.45, 0.20)
    callable_flag = (rng.random(n_rows) < call_prob).astype(int)

    # Risk-free curve parameters per observation
    if stress:
        beta0 = 6.40 + rng.normal(0.0, 0.18, size=n_rows)
        beta1 = -0.35 + rng.normal(0.0, 0.12, size=n_rows)
        beta2 = 0.90 + rng.normal(0.0, 0.12, size=n_rows)
    else:
        beta0 = 4.65 + rng.normal(0.0, 0.12, size=n_rows)
        beta1 = -0.85 + rng.normal(0.0, 0.08, size=n_rows)
        beta2 = 0.65 + rng.normal(0.0, 0.08, size=n_rows)

    rf_2y = np.round(nelson_siegel_rate(np.full(n_rows, 2.0), beta0, beta1, beta2), 4)
    rf_5y = np.round(nelson_siegel_rate(np.full(n_rows, 5.0), beta0, beta1, beta2), 4)
    rf_10y = np.round(nelson_siegel_rate(np.full(n_rows, 10.0), beta0, beta1, beta2), 4)
    rf_30y = np.round(nelson_siegel_rate(np.full(n_rows, 30.0), beta0, beta1, beta2), 4)
    latent_rf_pct = nelson_siegel_rate(maturities, beta0, beta1, beta2)

    # Credit spread components (in bps)
    base_spread = np.array([RATING_BASE_SPREAD_BPS[r] for r in ratings], dtype=float)
    sector_spread = np.array([SECTOR_SPREAD_BPS[s] for s in sectors], dtype=float)
    sen_spread = np.array([SENIORITY_SPREAD_BPS[s] for s in seniorities], dtype=float)
    curr_spread = np.array([CURRENCY_SPREAD_BPS[c] for c in currencies], dtype=float)
    call_spread = callable_flag * (28.0 + 1.5 * maturities)
    term_spread = 10.0 * np.log1p(maturities)
    idio_spread = np.array([iss.idiosyncratic_spread_bps for iss in chosen_issuers], dtype=float)

    latent_credit_spread_bps = (
        base_spread
        + sector_spread
        + sen_spread
        + curr_spread
        + call_spread
        + term_spread
        + idio_spread
    )

    # Latent liquidity score L in [0.03, 0.98]
    liq_bias = np.array([iss.liquidity_bias for iss in chosen_issuers], dtype=float)
    raw_liq = (
        0.52
        + 0.14 * (np.log(issue_sizes_mm / 450.0))
        - 0.045 * rating_idxs
        - 0.008 * np.maximum(maturities - 7.0, 0.0)
        + liq_bias
        + rng.normal(0.0, 0.14, size=n_rows)
    )
    latent_liq = np.clip(raw_liq, 0.03, 0.98)

    # Liquidity premium (bps) rises sharply as L falls
    latent_liq_premium_bps = 12.0 + 195.0 * ((1.0 - latent_liq) ** 2)

    if stress:
        # Credit spread widening + liquidity premium expansion in stress regime
        latent_credit_spread_bps = (
            latent_credit_spread_bps * 1.45 + 85.0 + 25.0 * rating_idxs
        )
        latent_liq_premium_bps = latent_liq_premium_bps * 1.50 + 30.0

    # Coupons typically issued near par yield at issuance (with some seasoned dispersion)
    par_proxy_yield = latent_rf_pct + (base_spread + sector_spread) / 100.0
    coupons = np.round(np.clip(par_proxy_yield + rng.normal(0.0, 1.15, size=n_rows), 0.0, 15.0), 3)
    # ~4% zero-coupon bonds for realism
    zero_mask = rng.random(n_rows) < 0.04
    coupons = np.where(zero_mask, 0.0, coupons)

    # Heteroscedastic yield noise + 1.5% outlier shocks
    noise_std_bps = (
        10.0
        + 38.0 * (1.0 - latent_liq)
        + 1.4 * np.sqrt(maturities)
        + 7.0 * rating_idxs
    )
    if stress:
        noise_std_bps = noise_std_bps * 1.60

    is_outlier = rng.random(n_rows) < 0.015
    effective_std_bps = np.where(is_outlier, noise_std_bps * 3.2, noise_std_bps)
    yield_noise_bps = rng.normal(0.0, effective_std_bps)

    latent_yield_pct = np.maximum(
        0.10,
        latent_rf_pct
        + (latent_credit_spread_bps + latent_liq_premium_bps + yield_noise_bps) / 100.0,
    )

    pv_clean = bond_pv_batch(coupons, maturities, latent_yield_pct)
    micro_noise = rng.normal(0.0, 0.06 + 0.30 * (1.0 - latent_liq))
    true_price = np.round(np.maximum(MIN_PRICE, pv_clean + micro_noise), 4)

    # Observable market / liquidity signals (noisy projections of L; never true_price)
    trade_rate = 0.30 + 48.0 * (latent_liq ** 2.2)
    trades_last_90d = rng.poisson(lam=trade_rate).astype(float)

    mean_days = 2.0 + 78.0 * ((1.0 - latent_liq) ** 1.8)
    days_since_last_trade = np.round(
        np.clip(rng.gamma(shape=1.6, scale=mean_days / 1.6), 0.0, 365.0),
        1,
    )
    days_since_last_trade = np.where(trades_last_90d == 0, np.nan, days_since_last_trade)

    quote_rate = 0.40 + 8.5 * latent_liq
    dealer_quote_count = np.clip(rng.poisson(lam=quote_rate), 0, 15).astype(float)

    ba_base = 6.0 + 145.0 * ((1.0 - latent_liq) ** 1.7)
    bid_ask_spread_bps = np.round(
        np.maximum(1.5, ba_base + rng.normal(0.0, 0.15 * ba_base)),
        2,
    )
    # Missing bid-ask for the most illiquid bonds
    missing_ba_mask = (latent_liq < 0.28) | (dealer_quote_count <= 1.0)
    bid_ask_spread_bps = np.where(missing_ba_mask, np.nan, bid_ask_spread_bps)

    # Comparable bond stale price: built from observable-tier curve + peer spread + staleness drift
    comparable_days_stale = np.round(rng.uniform(1.0, 120.0, size=n_rows), 1)
    peer_yield_pct = np.maximum(
        0.10,
        latent_rf_pct
        + (base_spread + sector_spread + sen_spread + curr_spread + term_spread) / 100.0
        + rng.normal(0.0, 0.40 + 0.05 * np.sqrt(comparable_days_stale)),
    )
    comp_raw_pv = bond_pv_batch(coupons, maturities, peer_yield_pct)
    comp_price = np.round(
        np.maximum(MIN_PRICE, comp_raw_pv + rng.normal(0.0, 0.65, size=n_rows)),
        4,
    )
    comp_missing_mask = (rng.random(n_rows) < 0.15) | (latent_liq < 0.12)
    comparable_price = np.where(comp_missing_mask, np.nan, comp_price)
    comparable_days_stale = np.where(comp_missing_mask, np.nan, comparable_days_stale)

    return pd.DataFrame(
        {
            "bond_id": bond_ids,
            "issuer_id": issuer_ids,
            "coupon": coupons,
            "maturity_years": maturities,
            "rating": ratings,
            "sector": sectors,
            "issue_size_mm": issue_sizes_mm,
            "seniority": seniorities,
            "callable": callable_flag,
            "currency": currencies,
            "days_since_last_trade": days_since_last_trade,
            "trades_last_90d": trades_last_90d,
            "bid_ask_spread_bps": bid_ask_spread_bps,
            "dealer_quote_count": dealer_quote_count,
            "comparable_price": comparable_price,
            "comparable_days_stale": comparable_days_stale,
            "risk_free_2y": rf_2y,
            "risk_free_5y": rf_5y,
            "risk_free_10y": rf_10y,
            "risk_free_30y": rf_30y,
            # Target & latent columns (never exposed as features)
            "true_price": true_price,
            "latent_yield_pct": np.round(latent_yield_pct, 4),
            "latent_rf_pct": np.round(latent_rf_pct, 4),
            "latent_credit_spread_bps": np.round(latent_credit_spread_bps, 2),
            "latent_liquidity_score": np.round(latent_liq, 4),
            "latent_liq_premium_bps": np.round(latent_liq_premium_bps, 2),
            "latent_noise_std_bps": np.round(noise_std_bps, 2),
            "is_outlier": is_outlier.astype(int),
        }
    )


def generate_datasets(
    seed: int = DEFAULT_SEED,
    sizes: DatasetSizes | None = None,
) -> GeneratedDatasets:
    """Generate deterministic, issuer-disjoint train/cal/test/stress datasets."""
    if sizes is None:
        sizes = get_dataset_sizes()

    rng = np.random.default_rng(seed)

    # In-sample sectors exclude HELD_OUT_SECTOR so train never sees it
    train_sectors = tuple(s for s in SECTORS if s != HELD_OUT_SECTOR)
    main_issuers = _build_issuer_pool(rng, n_issuers=175, prefix="ISS_MAIN", sectors=train_sectors)
    heldout_sector_issuers = _build_issuer_pool(
        rng, n_issuers=26, prefix="ISS_HOSEC", sectors=(HELD_OUT_SECTOR,)
    )
    stress_issuers = _build_issuer_pool(rng, n_issuers=60, prefix="ISS_STRESS", sectors=SECTORS)

    # Shuffle issuers deterministically and partition disjointly
    perm_main = rng.permutation(len(main_issuers))
    n_train_iss = int(0.60 * len(main_issuers))
    n_cal_iss = int(0.20 * len(main_issuers))

    train_issuers = [main_issuers[int(i)] for i in perm_main[:n_train_iss]]
    cal_main_issuers = [main_issuers[int(i)] for i in perm_main[n_train_iss : n_train_iss + n_cal_iss]]
    test_main_issuers = [main_issuers[int(i)] for i in perm_main[n_train_iss + n_cal_iss :]]

    perm_ho = rng.permutation(len(heldout_sector_issuers))
    half_ho = len(heldout_sector_issuers) // 2
    cal_issuers = cal_main_issuers + [heldout_sector_issuers[int(i)] for i in perm_ho[:half_ho]]
    test_issuers = test_main_issuers + [heldout_sector_issuers[int(i)] for i in perm_ho[half_ho:]]

    train_df = _generate_split(rng, train_issuers, sizes.n_train, split_name="train", stress=False)
    cal_df = _generate_split(rng, cal_issuers, sizes.n_cal, split_name="cal", stress=False)
    test_df = _generate_split(rng, test_issuers, sizes.n_test, split_name="test", stress=False)
    stress_df = _generate_split(
        rng, stress_issuers, sizes.n_stress, split_name="stress", stress=True
    )

    return GeneratedDatasets(train=train_df, cal=cal_df, test=test_df, stress=stress_df)
