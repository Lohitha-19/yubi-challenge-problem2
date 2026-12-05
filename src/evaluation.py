"""Evaluation reporting, plot generation, markdown/HTML reports, and console summary."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import HELD_OUT_SECTOR, LIQUIDITY_BUCKETS


def save_plots(
    plots_dir: Path,
    calibration_curves: dict[str, list[dict[str, float]]],
    subgroup_by_liquidity: dict[str, list[dict[str, Any]]],
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    mondrian_preds: tuple[np.ndarray, np.ndarray, np.ndarray],
    stress_comparison: dict[str, dict[str, float]],
    alpha: float,
) -> list[str]:
    """Generate diagnostic PNG plots in outputs/plots/ and return filenames."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Calibration Curve (Nominal vs Empirical Coverage)
    fig, ax = plt.subplots(figsize=(7, 5), dpi=140)
    ax.plot([0.45, 0.98], [0.45, 0.98], linestyle="--", color="black", linewidth=1.3, label="Ideal")
    for method_name, curve in calibration_curves.items():
        nom = [pt["nominal_coverage"] for pt in curve]
        emp = [pt["empirical_coverage"] for pt in curve]
        ax.plot(nom, emp, marker="o", linewidth=2, label=method_name)
    ax.set_title("Conformal Calibration Curve (Held-Out Test)")
    ax.set_xlabel("Nominal Coverage (1 - alpha)")
    ax.set_ylabel("Empirical Coverage")
    ax.set_xlim(0.45, 0.98)
    ax.set_ylim(0.45, 1.00)
    ax.grid(alpha=0.25)
    ax.legend()
    p1 = plots_dir / "calibration_curve.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Coverage & Width by Liquidity Bucket
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=140)
    methods = list(subgroup_by_liquidity.keys())
    x = np.arange(len(LIQUIDITY_BUCKETS))
    bar_w = 0.25
    for idx, method_name in enumerate(methods):
        rows = {r["group"]: r for r in subgroup_by_liquidity[method_name]}
        covs = [rows.get(b, {}).get("coverage", 0.0) for b in LIQUIDITY_BUCKETS]
        widths = [rows.get(b, {}).get("mean_width", 0.0) for b in LIQUIDITY_BUCKETS]
        axes[0].bar(x + (idx - 1) * bar_w, covs, width=bar_w, label=method_name)
        axes[1].bar(x + (idx - 1) * bar_w, widths, width=bar_w, label=method_name)

    axes[0].axhline(1.0 - alpha, color="black", linestyle="--", linewidth=1.2, label="Target")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(LIQUIDITY_BUCKETS)
    axes[0].set_ylim(0.5, 1.02)
    axes[0].set_title("Empirical Coverage by Liquidity Bucket")
    axes[0].set_ylabel("Coverage")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(LIQUIDITY_BUCKETS)
    axes[1].set_title("Mean Interval Width by Liquidity Bucket")
    axes[1].set_ylabel("Mean Width ($ Price)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)

    p2 = plots_dir / "coverage_by_liquidity.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Prediction Intervals Sample Plot (Sorted by Point Estimate)
    lo, pt, hi = mondrian_preds
    sample_n = min(120, len(y_test))
    rng = np.random.default_rng(0)
    idx_sub = rng.choice(len(y_test), size=sample_n, replace=False)
    order = idx_sub[np.argsort(pt[idx_sub])]

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)
    x_axis = np.arange(sample_n)
    ax.fill_between(x_axis, lo[order], hi[order], alpha=0.28, color="#2563eb", label="90% Mondrian CQR")
    ax.plot(x_axis, pt[order], color="#1e40af", linewidth=1.4, label="Point Estimate")
    inside = (y_test[order] >= lo[order]) & (y_test[order] <= hi[order])
    ax.scatter(x_axis[inside], y_test[order][inside], s=14, color="#16a34a", label="Actual (Covered)")
    ax.scatter(x_axis[~inside], y_test[order][~inside], s=24, marker="x", color="#dc2626", label="Actual (Miss)")
    ax.set_title("Sorted Test Bond Valuations with 90% Prediction Intervals (n=120 sample)")
    ax.set_xlabel("Sampled Test Bonds (sorted by predicted price)")
    ax.set_ylabel("Bond Price (Face = 100)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    p3 = plots_dir / "prediction_intervals.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    saved.append(p3.name)

    # 4. Stress Shift & Adaptive Conformal Recovery
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    labels = list(stress_comparison.keys())
    cov_vals = [stress_comparison[k]["coverage"] for k in labels]
    width_vals = [stress_comparison[k]["mean_width"] for k in labels]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, cov_vals, color=["#2563eb", "#dc2626", "#16a34a"], width=0.5)
    ax.axhline(1.0 - alpha, color="black", linestyle="--", linewidth=1.3, label=f"Target ({1.0-alpha:.0%})")
    for bar, cov, wid in zip(bars, cov_vals, width_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cov + 0.015,
            f"{cov:.1%}\n(w={wid:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Coverage Under Distribution Shift (Non-Parallel Rate & Spread Shock)")
    ax.set_ylabel("Empirical Coverage")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    p4 = plots_dir / "stress_shift_and_aci.png"
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)
    saved.append(p4.name)

    return saved


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def write_reports(
    output_dir: Path,
    metrics: dict[str, Any],
    plot_files: list[str],
) -> None:
    """Write outputs/metrics.json, outputs/report.md, and outputs/report.html."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Markdown report
    point_rows = []
    for name, m in metrics["point_models_test"].items():
        point_rows.append([name, m["mae"], m["rmse"], m["mape_pct"], m["median_ae"], m["r2"]])

    conf_rows = []
    for name, m in metrics["conformal_test"].items():
        conf_rows.append([name, m["coverage"], m["mean_width"], m["median_width"], m["winkler_score"]])

    liq_rows = []
    for r in metrics["subgroups_mondrian_test"]["by_liquidity"]:
        liq_rows.append([r["group"], r["count"], r["mae"], r["coverage"], r["mean_width"], r["winkler_score"]])

    rating_rows = []
    for r in metrics["subgroups_mondrian_test"]["by_rating"]:
        rating_rows.append([r["group"], r["count"], r["mae"], r["coverage"], r["mean_width"], r["winkler_score"]])

    mat_rows = []
    for r in metrics["subgroups_mondrian_test"]["by_maturity"]:
        mat_rows.append([r["group"], r["count"], r["mae"], r["coverage"], r["mean_width"], r["winkler_score"]])

    stress_rows = []
    for name, m in metrics["stress_comparison"].items():
        stress_rows.append([name, m["coverage"], m["mean_width"], m["winkler_score"]])

    bias_rows = [
        [
            split_name,
            b["n"],
            b["mean_signed_error"],
            b["median_signed_error"],
        ]
        for split_name, b in metrics["bias_diagnostics"].items()
    ]

    decomp = metrics["stress_shift_decomposition"]
    decomp_rows = [
        [col, decomp["test"][col], decomp["stress"][col], decomp["delta"][col]]
        for col in (
            "risk_free_10y",
            "latent_credit_spread_bps",
            "latent_liq_premium_bps",
            "latent_yield_pct",
            "true_price",
        )
    ]

    md_parts = [
        "# Illiquid Bond Valuation & Uncertainty Calibration Report",
        "",
        f"- **Seed**: `{metrics['run_info']['seed']}` | **Target Coverage**: `{1 - metrics['run_info']['alpha']:.0%}` (`alpha={metrics['run_info']['alpha']}`)",
        f"- **Selected Point Estimator**: `{metrics['run_info']['selected_point_mode']}`",
        f"- **Dataset Sizes**: train={metrics['run_info']['sizes']['n_train']}, cal={metrics['run_info']['sizes']['n_cal']}, test={metrics['run_info']['sizes']['n_test']}, stress={metrics['run_info']['sizes']['n_stress']}",
        f"- **Held-Out Sector (`{HELD_OUT_SECTOR}`) Test MAE / Coverage**: MAE={metrics['held_out_sector_test']['mae']}, Coverage={metrics['held_out_sector_test']['coverage']}",
        f"- **Total Runtime**: `{metrics['run_info']['total_runtime_sec']:.2f}s` | **Inference Throughput**: `{metrics['run_info']['inference_bonds_per_sec']:.0f} bonds/sec` (`{metrics['run_info']['inference_ms_per_bond']:.3f} ms/bond`)",
        "",
        "## Point Price Accuracy (Held-Out Test)",
        _md_table(["Model", "MAE", "RMSE", "MAPE (%)", "Median AE", "R2"], point_rows),
        "",
        "## Uncertainty Calibration Methods (Held-Out Test)",
        _md_table(["Method", "Empirical Coverage", "Mean Width", "Median Width", "Winkler Score"], conf_rows),
        "",
        "## Mondrian CQR Breakdown by Liquidity Bucket (Test)",
        _md_table(["Liquidity", "Count", "MAE", "Coverage", "Mean Width", "Winkler Score"], liq_rows),
        "",
        "## Mondrian CQR Breakdown by Rating (Test)",
        _md_table(["Rating", "Count", "MAE", "Coverage", "Mean Width", "Winkler Score"], rating_rows),
        "",
        "## Mondrian CQR Breakdown by Maturity Bucket (Test)",
        _md_table(["Maturity", "Count", "MAE", "Coverage", "Mean Width", "Winkler Score"], mat_rows),
        "",
        "## Distribution Shift & Drift Monitor (Stress Set)",
        f"- **Drift Monitor**: `{metrics['stress_drift_alert']['message']}`",
        "",
        _md_table(["Regime / Method", "Coverage", "Mean Width", "Winkler Score"], stress_rows),
        "",
        "## Bias Diagnostics (true - predicted)",
        _md_table(["Split", "N", "Mean Signed Error", "Median Signed Error"], bias_rows),
        "",
        "## Stress Shift Decomposition (Reporting Only)",
        _md_table(["Metric", "Test Mean", "Stress Mean", "Delta (Stress - Test)"], decomp_rows),
        "",
        "## Diagnostic Plots",
        *[f"- ![{pf}](plots/{pf})" for pf in plot_files],
        "",
    ]
    report_md = "\n".join(md_parts)
    (output_dir / "report.md").write_text(report_md, encoding="utf-8")

    # Minimal self-contained static HTML dashboard for UI inspection
    html_tables = ""
    for title, headers, rows in [
        ("Point Valuation Accuracy (Test)", ["Model", "MAE", "RMSE", "MAPE (%)", "R2"], [r[:4] + r[5:] for r in point_rows]),
        ("Conformal Methods (Test)", ["Method", "Coverage", "Mean Width", "Winkler Score"], [[r[0], r[1], r[2], r[4]] for r in conf_rows]),
        ("Mondrian CQR by Liquidity Bucket", ["Bucket", "N", "MAE", "Coverage", "Width", "Winkler"], liq_rows),
        ("Stress Shift & Adaptive Conformal Recovery", ["Regime", "Coverage", "Mean Width", "Winkler"], stress_rows),
        ("Bias Diagnostics (true - predicted)", ["Split", "N", "Mean Signed Error", "Median Signed Error"], bias_rows),
        ("Stress Shift Decomposition (Reporting Only)", ["Metric", "Test Mean", "Stress Mean", "Delta"], decomp_rows),
    ]:
        ths = "".join(f"<th>{h}</th>" for h in headers)
        trs = "".join(
            "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        html_tables += f"<h2>{title}</h2><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table>"

    imgs_html = "".join(
        f'<div class="card"><h3>{pf}</h3><img src="plots/{pf}" alt="{pf}"></div>'
        for pf in plot_files
    )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Illiquid Bond Valuation &amp; Uncertainty Calibration</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem auto; max-width: 1120px; color: #0f172a; background: #f8fafc; padding: 0 1rem; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .meta {{ color: #475569; margin-bottom: 1.5rem; font-size: 0.95rem; }}
  .alert {{ background: #fef2f2; border-left: 4px solid #dc2626; padding: 0.75rem 1rem; margin: 1rem 0; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 0.75rem 0 1.75rem; background: #fff; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  th, td {{ padding: 0.6rem 0.75rem; border-bottom: 1px solid #e2e8f0; text-align: left; font-size: 0.9rem; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 1rem; }}
  .card {{ background: #fff; padding: 1rem; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }}
  .card img {{ width: 100%; height: auto; }}
</style>
</head>
<body>
  <h1>Illiquid Bond Valuation &amp; Uncertainty Calibration</h1>
  <div class="meta">
    Seed: <b>{metrics['run_info']['seed']}</b> |
    Target Coverage: <b>{1 - metrics['run_info']['alpha']:.0%}</b> |
    Selected Point Model: <b>{metrics['run_info']['selected_point_mode']}</b> |
    Runtime: <b>{metrics['run_info']['total_runtime_sec']:.2f}s</b> |
    Throughput: <b>{metrics['run_info']['inference_bonds_per_sec']:.0f} bonds/sec</b>
  </div>
  <div class="alert"><b>Stress Drift Monitor:</b> {metrics['stress_drift_alert']['message']}<br><span>Expected under a hidden credit/liquidity shock: the model cannot observe the spread widening, so it overprices bonds. The adaptive method restores coverage by widening intervals.</span></div>
  {html_tables}
  <h2>Diagnostic Visualizations</h2>
  <div class="grid">{imgs_html}</div>
</body>
</html>
"""
    (output_dir / "report.html").write_text(html, encoding="utf-8")


def format_console_summary(metrics: dict[str, Any]) -> str:
    """Format a concise summary table for terminal output."""
    lines = [
        "",
        "=== Illiquid Bond Valuation & Uncertainty Calibration Summary ===",
        f"Mode: {metrics['run_info']['selected_point_mode']} | Seed: {metrics['run_info']['seed']} | Target Coverage: {1 - metrics['run_info']['alpha']:.0%} | Runtime: {metrics['run_info']['total_runtime_sec']:.2f}s",
        "",
        "Point Models (Test):",
        f"{'Model':<24} {'MAE':>8} {'RMSE':>8} {'MAPE%':>8} {'R2':>8}",
    ]
    for name, m in metrics["point_models_test"].items():
        lines.append(f"{name:<24} {m['mae']:>8.3f} {m['rmse']:>8.3f} {m['mape_pct']:>8.3f} {m['r2']:>8.4f}")

    lines.extend([
        "",
        "Conformal Intervals (Test):",
        f"{'Method':<24} {'Coverage':>10} {'Width':>8} {'Winkler':>10}",
    ])
    for name, m in metrics["conformal_test"].items():
        lines.append(f"{name:<24} {m['coverage']:>10.4f} {m['mean_width']:>8.3f} {m['winkler_score']:>10.3f}")

    lines.extend([
        "",
        "Mondrian CQR by Liquidity (Test):",
        f"{'Bucket':<16} {'N':>6} {'MAE':>8} {'Coverage':>10} {'Width':>8}",
    ])
    for r in metrics["subgroups_mondrian_test"]["by_liquidity"]:
        lines.append(f"{r['group']:<16} {r['count']:>6} {r['mae']:>8.3f} {r['coverage']:>10.4f} {r['mean_width']:>8.3f}")

    lines.extend([
        "",
        "Stress Regime & Recovery:",
        f"{'Regime':<28} {'Coverage':>10} {'Width':>8} {'Winkler':>10}",
    ])
    for name, m in metrics["stress_comparison"].items():
        lines.append(f"{name:<28} {m['coverage']:>10.4f} {m['mean_width']:>8.3f} {m['winkler_score']:>10.3f}")
    lines.append(f"Drift Monitor: {metrics['stress_drift_alert']['message']}")
    lines.extend([
        "",
        "Bias Diagnostics (true - predicted):",
        f"{'Split':<12} {'N':>6} {'Mean Error':>12} {'Median Error':>14}",
    ])
    for split_name, b in metrics["bias_diagnostics"].items():
        lines.append(
            f"{split_name:<12} {b['n']:>6} {b['mean_signed_error']:>12.4f} {b['median_signed_error']:>14.4f}"
        )
    lines.append("=================================================================")
    return "\n".join(lines)
