"""Tests for stress bias diagnostics, shift decomposition, and leakage isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.pipeline import run_pipeline


@pytest.mark.parametrize("seed", [7, 42, 99])
def test_stress_diagnostics_and_decomposition_across_seeds(tmp_path: Path, seed: int) -> None:
    # Use small=True for fast multi-seed verification while exercising full pipeline reporting
    out_dir = tmp_path / f"run_seed_{seed}"
    metrics = run_pipeline(output_dir=out_dir, seed=seed, small=True)

    bias = metrics["bias_diagnostics"]
    assert "test" in bias and "stress" in bias
    for split_key in ("test", "stress"):
        assert np.isfinite(bias[split_key]["mean_signed_error"])
        assert np.isfinite(bias[split_key]["median_signed_error"])
        assert bias[split_key]["n"] > 0

    # Under hidden credit/liquidity widening, model overprices stress bonds (more negative error)
    assert bias["stress"]["mean_signed_error"] < bias["test"]["mean_signed_error"]

    decomp = metrics["stress_shift_decomposition"]
    assert decomp["stress"]["latent_credit_spread_bps"] > decomp["test"]["latent_credit_spread_bps"]
    assert decomp["stress"]["latent_liq_premium_bps"] > decomp["test"]["latent_liq_premium_bps"]

    rf_diff_bps = (decomp["stress"]["risk_free_10y"] - decomp["test"]["risk_free_10y"]) * 100.0
    assert 150.0 <= rf_diff_bps <= 230.0
