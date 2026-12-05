# Illiquid Asset Valuation & Uncertainty Calibration

Given a bond that rarely trades, the system outputs an estimated price and a 90% range, and checks that the range is honest.

This repository is an inference and uncertainty calibration engine for pricing non-actively-traded fixed-income instruments (illiquid corporate and agency bonds). It outputs strictly positive point estimates alongside split-conformal prediction intervals (Split Conformal, Conformalized Quantile Regression, and liquidity-conditioned Mondrian CQR) that guarantee finite-sample marginal coverage when test bonds are exchangeable with the calibration set.

## Requirements & Timing

- **Python**: `3.12` (verified locally on Python `3.12.10`; Docker image pinned to `python:3.12.16-slim-bookworm`)
- **Docker**: Optional (recommended for reproducible Linux container execution)
- **Measured CPU Runtime** (`seed=42`, full dataset `4000/1500/1500/1000`):
  - Full pipeline: **5.46s** on Windows host (`5.15s` inside Docker container)
  - Test suite (`20` tests): **21.26s** on Windows host (`17.37s` inside Docker container)

## Architecture Flow

```mermaid
flowchart LR
    A["Observable Bond Attributes & Signals<br/>(Coupon, Maturity, Curve, Liquidity, Comparables)"] --> B["Schema & Invariant Validator<br/>(Pydantic + NaN/Inf/Range Checks)"]
    B --> C["Leakage-Free Feature Engine<br/>(Interpolated RF, RF-PV, DV01, Staleness)"]
    C --> D["Point Models<br/>(Ridge Baseline | LGBM Direct | LGBM Spread->PV)"]
    C --> E["Quantile GBDT<br/>(5th & 95th Spread Quantiles -> PV)"]
    D --> F["Conformal Calibrator<br/>(Split | CQR | Mondrian by Liquidity)"]
    E --> F
    F --> G["Outputs & Drift Monitor<br/>(metrics.json, report.md/html, plots/, predictions.csv)"]
```

## Synthetic Data

Because real illiquid corporate bond clearing prices are not public, all datasets in `src/data/generator.py` are **synthetic**:
- **Yield & Pricing Model**: Nelson-Siegel risk-free curve + additive credit spreads (rating `AAA..B`, sector, seniority, callability, currency, maturity term, latent issuer quality) + nonlinear liquidity premium (`12 + 195*(1-L)^2` bps) + heteroscedastic yield noise and 1.5% outlier shocks, converted to price via exact semi-annual cash-flow PV (face `100`).
- **Realistic Messiness**: Untraded bonds (`trades_last_90d == 0`) have missing `days_since_last_trade`; the most illiquid bonds omit `bid_ask_spread_bps`; ~15% omit `comparable_price`, and available comparables include independent staleness noise.
- **Disjoint Splits & Stress Regime**: `train`, `cal`, `test`, and `stress` have strictly disjoint `issuer_id`s, with `"Healthcare"` held out from `train`. The `stress` split applies a non-parallel rate shock (+193 bps at 10y, observable via `risk_free_*`) plus unobservable credit-spread widening (`* 1.45 + 85 + 25*rating_idx`), liquidity-premium expansion (`* 1.50 + 30`), and 1.6x noise volatility.

## Sample Results (Seed 42, $\alpha = 0.10$)

| Category | Metric / Method | Result |
| --- | --- | --- |
| **Best Point Model** | LightGBM `Spread->PV` (Test) | MAE `2.518`, RMSE `3.610`, $R^2$ `0.9093` (vs. Ridge MAE `3.475`, Direct MAE `2.801`) |
| **Conformal Intervals (Test)** | Mondrian CQR (by liquidity) | Coverage `0.9093`, Mean Width `11.220`, Winkler `14.729` |
| **Per-Liquidity Coverage** | Liquid / Semi-Liquid / Illiquid | `0.8983` / `0.9134` / `0.9187` |
| **Stress Regime** | Static Mondrian vs. Adaptive ACI-CQR | Static Coverage `0.1230` (Drift Alert) -> ACI Coverage `0.8980` |
| **Bias (`true - pred`)** | Test vs. Stress Mean Signed Error | Test `-0.3725` vs. Stress `-15.0474` |

## Known Limitation: Hidden Regime Shift

Conformal coverage guarantees assume that test bonds are exchangeable with the calibration set. Under a hidden regime shift where credit spreads and liquidity premia widen without appearing in observable features, static Mondrian CQR coverage drops to `0.1230`, the drift monitor emits `COVERAGE DRIFT ALERT`, and online Adaptive Conformal Inference (`ACI-CQR`) restores empirical coverage to `0.8980` at the cost of much wider intervals (mean width `47.845` vs. `11.220`).

**Proposed remediation (described, not implemented):** add an observable market-wide credit index spread (e.g., CDX/OAS) as an input feature, recalibrate conformal quantiles on a small recent rolling batch, and train point/quantile models on mixed normal and stressed market periods.

## Quickstart (Single Run Command)

On Linux/macOS (or Windows with GNU Make):
```bash
make run
```

Fallback when `make` is not installed (common on Windows):
```bash
python -m src.cli run
```
*(Use `SMALL=1` or `--small` for fast mode, and `python -m src.cli predict --input path/to/bonds.csv --output outputs/cli_predictions.csv` to score new bonds using the trained bundle.)*

## Running Tests & Lints

```bash
make test    # fallback: python -m pytest -v
make lint    # fallback: python -m ruff check src tests
```

## Running in Docker

Via `Makefile` (Linux/macOS):
```bash
make build
make docker-run
```

Explicit Docker commands across shells:
- **Bash (Linux/macOS)**:
  ```bash
  docker build -t yubi-illiquid-bond-valuation:latest .
  docker run --rm -v "$(pwd)/outputs:/app/outputs" yubi-illiquid-bond-valuation:latest
  docker run --rm yubi-illiquid-bond-valuation:latest python -m pytest -v
  ```
- **Windows Command Prompt (`cmd.exe`)**:
  ```cmd
  docker build -t yubi-illiquid-bond-valuation:latest .
  docker run --rm -v "%CD%\outputs:/app/outputs" yubi-illiquid-bond-valuation:latest
  docker run --rm yubi-illiquid-bond-valuation:latest python -m pytest -v
  ```
- **Windows PowerShell**:
  ```powershell
  docker build -t yubi-illiquid-bond-valuation:latest .
  docker run --rm -v "${PWD}\outputs:/app/outputs" yubi-illiquid-bond-valuation:latest
  docker run --rm yubi-illiquid-bond-valuation:latest python -m pytest -v
  ```

## Repository Layout

```text
yubi-challenge-problem2/
├── README.md
├── SUBMISSION.md
├── AI_NOTES.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.txt
├── src/
├── tests/
└── outputs/
```

## Generated Outputs (`outputs/`)

- `outputs/metrics.json`: Point accuracy, conformal coverage, Winkler score, subgroup breakdowns, calibration curves, bias diagnostics, and stress shift decomposition.
- `outputs/predictions.csv`: Bond-level test predictions with Split, CQR, and Mondrian CQR intervals and empirical coverage indicators.
- `outputs/report.md` & `outputs/report.html`: Human-readable summary report and self-contained static HTML dashboard.
- `outputs/plots/`: Diagnostic PNG plots (`calibration_curve.png`, `coverage_by_liquidity.png`, `prediction_intervals.png`, `stress_shift_and_aci.png`).
- `outputs/artifacts/model_bundle.joblib`: Serialized point estimator, quantile estimator, and Mondrian CQR calibrator for batch CLI inference.
