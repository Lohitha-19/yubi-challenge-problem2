"""End-to-end training, calibration, evaluation, and inference orchestration."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CALIBRATION_ALPHAS,
    DEFAULT_ALPHA,
    DEFAULT_SEED,
    DRIFT_COVERAGE_TOLERANCE,
    HELD_OUT_SECTOR,
    LIQUIDITY_BUCKETS,
    MATURITY_BUCKETS,
    RATINGS,
    DatasetSizes,
    get_dataset_sizes,
)
from src.data.generator import generate_datasets
from src.data.schema import (
    assign_liquidity_bucket,
    assign_maturity_bucket,
    validate_bond_dataframe,
)
from src.evaluation import format_console_summary, save_plots, write_reports
from src.features import extract_target
from src.models.baseline import MatrixPricingBaseline
from src.models.point_model import PointEstimator
from src.models.quantile_model import QuantileEstimator
from src.uncertainty.calibration import (
    check_coverage_drift,
    compute_calibration_curve,
    interval_metrics,
    point_metrics,
    subgroup_calibration_table,
)
from src.uncertainty.conformal import (
    CQRCalibrator,
    MondrianCQRCalibrator,
    SplitConformalCalibrator,
    adaptive_conformal_cqr,
)

logger = logging.getLogger(__name__)


def run_pipeline(
    output_dir: str | Path = "outputs",
    seed: int = DEFAULT_SEED,
    alpha: float = DEFAULT_ALPHA,
    small: bool | None = None,
) -> dict[str, Any]:
    """Run data generation, training, conformal calibration, evaluation, and reporting."""
    t_start = time.perf_counter()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sizes: DatasetSizes = get_dataset_sizes(small=small)
    logger.info("Generating synthetic datasets (seed=%d, sizes=%s)...", seed, sizes)
    datasets = generate_datasets(seed=seed, sizes=sizes)

    extract_target(datasets.train)
    y_cal = extract_target(datasets.cal)
    y_test = extract_target(datasets.test)
    y_stress = extract_target(datasets.stress)

    liq_cal = assign_liquidity_bucket(datasets.cal)
    liq_test = assign_liquidity_bucket(datasets.test)
    liq_stress = assign_liquidity_bucket(datasets.stress)
    mat_test = assign_maturity_bucket(datasets.test["maturity_years"].to_numpy(dtype=float))

    logger.info("Training baseline and point models (direct vs spread_pv)...")
    baseline = MatrixPricingBaseline(seed=seed).fit(datasets.train)
    point_direct = PointEstimator(mode="direct", seed=seed).fit(datasets.train)
    point_spread = PointEstimator(mode="spread_pv", seed=seed).fit(datasets.train)

    # Select point mode using calibration set RMSE (never peeking at test!)
    cal_pred_direct = point_direct.predict(datasets.cal)
    cal_pred_spread = point_spread.predict(datasets.cal)
    cal_metrics_direct = point_metrics(y_cal, cal_pred_direct)
    cal_metrics_spread = point_metrics(y_cal, cal_pred_spread)

    if cal_metrics_spread["rmse"] <= cal_metrics_direct["rmse"]:
        selected_mode = "spread_pv"
        point_model = point_spread
        cal_point_pred = cal_pred_spread
    else:
        selected_mode = "direct"
        point_model = point_direct
        cal_point_pred = cal_pred_direct

    logger.info(
        "Selected point mode: %s (cal RMSE spread_pv=%.4f vs direct=%.4f)",
        selected_mode,
        cal_metrics_spread["rmse"],
        cal_metrics_direct["rmse"],
    )

    logger.info("Training quantile GBDT models and calibrating conformal predictors...")
    quantile_model = QuantileEstimator(seed=seed).fit(datasets.train)
    cal_q_lo, cal_q_hi = quantile_model.predict_quantiles(datasets.cal)

    split_cal = SplitConformalCalibrator(alpha=alpha).calibrate(y_cal, cal_point_pred)
    cqr_cal = CQRCalibrator(alpha=alpha).calibrate(y_cal, cal_q_lo, cal_q_hi)
    mondrian_cal = MondrianCQRCalibrator(alpha=alpha).calibrate(
        y_cal, cal_q_lo, cal_q_hi, groups_cal=liq_cal
    )

    # Measure inference latency & throughput on held-out test set
    t_inf_start = time.perf_counter()
    test_point_pred = point_model.predict(datasets.test)
    test_q_lo, test_q_hi = quantile_model.predict_quantiles(datasets.test)
    m_lo, m_pt, m_hi = mondrian_cal.predict(test_point_pred, test_q_lo, test_q_hi, groups=liq_test)
    t_inf_elapsed = max(time.perf_counter() - t_inf_start, 1e-6)
    n_test = len(datasets.test)
    bonds_per_sec = n_test / t_inf_elapsed
    ms_per_bond = (t_inf_elapsed / n_test) * 1000.0

    # Predictions from baseline, direct, spread_pv, split, and CQR for full comparison
    test_base_pred = baseline.predict(datasets.test)
    test_direct_pred = point_direct.predict(datasets.test)
    test_spread_pred = point_spread.predict(datasets.test)

    s_lo, _, s_hi = split_cal.predict(test_point_pred)
    c_lo, _, c_hi = cqr_cal.predict(test_point_pred, test_q_lo, test_q_hi)

    # Calibration curves across alpha levels
    cal_curves = {
        "Split Conformal": compute_calibration_curve(
            y_test, lambda a: split_cal.predict(test_point_pred, alpha=a), CALIBRATION_ALPHAS
        ),
        "CQR": compute_calibration_curve(
            y_test,
            lambda a: cqr_cal.predict(test_point_pred, test_q_lo, test_q_hi, alpha=a),
            CALIBRATION_ALPHAS,
        ),
        "Mondrian CQR": compute_calibration_curve(
            y_test,
            lambda a: mondrian_cal.predict(
                test_point_pred, test_q_lo, test_q_hi, groups=liq_test, alpha=a
            ),
            CALIBRATION_ALPHAS,
        ),
    }

    # Subgroup tables across methods for plot & report
    subgroup_liq_comparison = {
        "Split Conformal": subgroup_calibration_table(
            liq_test, y_test, test_point_pred, s_lo, s_hi, alpha, LIQUIDITY_BUCKETS
        ),
        "CQR": subgroup_calibration_table(
            liq_test, y_test, test_point_pred, c_lo, c_hi, alpha, LIQUIDITY_BUCKETS
        ),
        "Mondrian CQR": subgroup_calibration_table(
            liq_test, y_test, m_pt, m_lo, m_hi, alpha, LIQUIDITY_BUCKETS
        ),
    }

    subgroups_mondrian = {
        "by_liquidity": subgroup_liq_comparison["Mondrian CQR"],
        "by_rating": subgroup_calibration_table(
            datasets.test["rating"].to_numpy(),
            y_test,
            m_pt,
            m_lo,
            m_hi,
            alpha,
            RATINGS,
        ),
        "by_maturity": subgroup_calibration_table(
            mat_test, y_test, m_pt, m_lo, m_hi, alpha, MATURITY_BUCKETS
        ),
    }

    # Held-out sector slice metrics
    ho_mask = (datasets.test["sector"] == HELD_OUT_SECTOR).to_numpy()
    ho_point = point_metrics(y_test[ho_mask], m_pt[ho_mask])
    ho_int = interval_metrics(y_test[ho_mask], m_lo[ho_mask], m_hi[ho_mask], alpha)

    # Drift monitor on test (should be OK) and stress (expected drift alert)
    test_drift = check_coverage_drift(
        y_test, m_lo, m_hi, alpha=alpha, tolerance=DRIFT_COVERAGE_TOLERANCE, split_name="test"
    )

    stress_direct_pred = point_direct.predict(datasets.stress)
    stress_spread_pred = point_spread.predict(datasets.stress)
    stress_point_pred = point_model.predict(datasets.stress)
    stress_q_lo, stress_q_hi = quantile_model.predict_quantiles(datasets.stress)
    st_lo, _st_pt, st_hi = mondrian_cal.predict(
        stress_point_pred, stress_q_lo, stress_q_hi, groups=liq_stress
    )
    stress_drift = check_coverage_drift(
        y_stress,
        st_lo,
        st_hi,
        alpha=alpha,
        tolerance=DRIFT_COVERAGE_TOLERANCE,
        split_name="stress_static",
    )

    aci_lo, _aci_pt, aci_hi, aci_alpha_trace = adaptive_conformal_cqr(
        y_stream=y_stress,
        y_pred_stream=stress_point_pred,
        q_low_stream=stress_q_lo,
        q_high_stream=stress_q_hi,
        base_calibrator=cqr_cal,
        alpha=alpha,
        gamma=0.05,
    )

    stress_comparison = {
        "In-Dist Test (Mondrian CQR)": interval_metrics(y_test, m_lo, m_hi, alpha),
        "Stress Static (Mondrian CQR)": interval_metrics(y_stress, st_lo, st_hi, alpha),
        "Stress Adaptive (ACI-CQR)": interval_metrics(y_stress, aci_lo, aci_hi, alpha),
    }

    # Signed-error bias diagnostics (true_price - predicted_price)
    test_signed_err = y_test - test_point_pred
    stress_signed_err = y_stress - stress_point_pred
    bias_diagnostics = {
        "test": {
            "mean_signed_error": round(float(np.mean(test_signed_err)), 4),
            "median_signed_error": round(float(np.median(test_signed_err)), 4),
            "n": len(test_signed_err),
        },
        "stress": {
            "mean_signed_error": round(float(np.mean(stress_signed_err)), 4),
            "median_signed_error": round(float(np.median(stress_signed_err)), 4),
            "n": len(stress_signed_err),
        },
    }

    # Latent stress shift decomposition (REPORTING ONLY; never exposed as features)
    decomp_cols = (
        "risk_free_10y",
        "latent_credit_spread_bps",
        "latent_liq_premium_bps",
        "latent_yield_pct",
        "true_price",
    )
    stress_shift_decomposition = {
        "test": {col: round(float(datasets.test[col].mean()), 4) for col in decomp_cols},
        "stress": {col: round(float(datasets.stress[col].mean()), 4) for col in decomp_cols},
        "delta": {
            col: round(float(datasets.stress[col].mean() - datasets.test[col].mean()), 4)
            for col in decomp_cols
        },
    }

    # Save predictions CSV
    pred_df = pd.DataFrame(
        {
            "bond_id": datasets.test["bond_id"].to_numpy(),
            "issuer_id": datasets.test["issuer_id"].to_numpy(),
            "rating": datasets.test["rating"].to_numpy(),
            "sector": datasets.test["sector"].to_numpy(),
            "maturity_years": datasets.test["maturity_years"].to_numpy(),
            "liquidity_bucket": liq_test,
            "true_price": y_test,
            "baseline_pred": np.round(test_base_pred, 4),
            "point_pred": np.round(m_pt, 4),
            "split_lower": np.round(s_lo, 4),
            "split_upper": np.round(s_hi, 4),
            "cqr_lower": np.round(c_lo, 4),
            "cqr_upper": np.round(c_hi, 4),
            "mondrian_lower": np.round(m_lo, 4),
            "mondrian_upper": np.round(m_hi, 4),
            "mondrian_width": np.round(m_hi - m_lo, 4),
            "covered_mondrian": ((y_test >= m_lo) & (y_test <= m_hi)).astype(int),
        }
    )
    pred_df.to_csv(out_path / "predictions.csv", index=False)

    # Save trained bundle for CLI `predict`
    artifacts_dir = out_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "point_model": point_model,
        "quantile_model": quantile_model,
        "mondrian_calibrator": mondrian_cal,
        "alpha": alpha,
        "seed": seed,
        "selected_point_mode": selected_mode,
    }
    joblib.dump(bundle, artifacts_dir / "model_bundle.joblib")

    # Plots
    plot_files = save_plots(
        plots_dir=out_path / "plots",
        calibration_curves=cal_curves,
        subgroup_by_liquidity=subgroup_liq_comparison,
        test_df=datasets.test,
        y_test=y_test,
        mondrian_preds=(m_lo, m_pt, m_hi),
        stress_comparison=stress_comparison,
        alpha=alpha,
    )

    total_runtime = time.perf_counter() - t_start

    metrics: dict[str, Any] = {
        "run_info": {
            "seed": seed,
            "alpha": alpha,
            "selected_point_mode": selected_mode,
            "sizes": {
                "n_train": sizes.n_train,
                "n_cal": sizes.n_cal,
                "n_test": sizes.n_test,
                "n_stress": sizes.n_stress,
            },
            "total_runtime_sec": round(total_runtime, 3),
            "inference_time_sec": round(t_inf_elapsed, 4),
            "inference_bonds_per_sec": round(bonds_per_sec, 1),
            "inference_ms_per_bond": round(ms_per_bond, 4),
        },
        "cal_mode_selection": {
            "direct": cal_metrics_direct,
            "spread_pv": cal_metrics_spread,
        },
        "point_models_test": {
            "Ridge Baseline": point_metrics(y_test, test_base_pred),
            "LightGBM Direct": point_metrics(y_test, test_direct_pred),
            "LightGBM Spread->PV": point_metrics(y_test, test_spread_pred),
        },
        "point_models_stress": {
            "LightGBM Direct": point_metrics(y_stress, stress_direct_pred),
            "LightGBM Spread->PV": point_metrics(y_stress, stress_spread_pred),
        },
        "conformal_test": {
            "Split Conformal": interval_metrics(y_test, s_lo, s_hi, alpha),
            "CQR": interval_metrics(y_test, c_lo, c_hi, alpha),
            "Mondrian CQR": interval_metrics(y_test, m_lo, m_hi, alpha),
        },
        "calibration_curves_test": cal_curves,
        "subgroups_mondrian_test": subgroups_mondrian,
        "held_out_sector_test": {
            "sector": HELD_OUT_SECTOR,
            "count": int(np.sum(ho_mask)),
            **ho_point,
            **ho_int,
        },
        "test_drift_check": {
            "is_drifted": test_drift.is_drifted,
            "message": test_drift.message,
        },
        "stress_drift_alert": {
            "is_drifted": stress_drift.is_drifted,
            "empirical_coverage": stress_drift.empirical_coverage,
            "target_coverage": stress_drift.target_coverage,
            "deficit": stress_drift.deficit,
            "message": stress_drift.message,
        },
        "stress_comparison": stress_comparison,
        "bias_diagnostics": bias_diagnostics,
        "stress_shift_decomposition": stress_shift_decomposition,
        "aci_final_alpha": round(float(aci_alpha_trace[-1]), 4),
    }

    write_reports(out_path, metrics, plot_files)
    summary = format_console_summary(metrics)
    print(summary)
    return metrics


def predict_from_csv(
    input_csv: str | Path,
    output_csv: str | Path = "outputs/cli_predictions.csv",
    bundle_path: str | Path = "outputs/artifacts/model_bundle.joblib",
) -> pd.DataFrame:
    """Load trained artifacts and price/calibrate new bonds from a CSV file."""
    df = pd.read_csv(input_csv)
    validate_bond_dataframe(df, require_target=False)

    bundle = joblib.load(bundle_path)
    point_model: PointEstimator = bundle["point_model"]
    quantile_model: QuantileEstimator = bundle["quantile_model"]
    mondrian_cal: MondrianCQRCalibrator = bundle["mondrian_calibrator"]

    liq_buckets = assign_liquidity_bucket(df)
    pt = point_model.predict(df)
    q_lo, q_hi = quantile_model.predict_quantiles(df)
    lo, pt_clean, hi = mondrian_cal.predict(pt, q_lo, q_hi, groups=liq_buckets)

    out_df = df.copy()
    out_df["liquidity_bucket"] = liq_buckets
    out_df["predicted_price"] = np.round(pt_clean, 4)
    out_df["interval_lower"] = np.round(lo, 4)
    out_df["interval_upper"] = np.round(hi, 4)
    out_df["interval_width"] = np.round(hi - lo, 4)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return out_df
