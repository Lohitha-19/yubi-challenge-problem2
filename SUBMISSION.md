Submission Header: Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Kanneganti Lohitha
Institution & Roll Identifier: Vellore Institute Of Technology, Andhra Pradesh | 23BCE7297 
GitHub Repository Link: https://github.com/Lohitha-19/yubi-challenge-problem2
Target Commit Hash: e499f825b6901a4817607a51213ba70e66133a84

## 1. Problem Definition
Illiquid bonds trade infrequently, leaving desks without live prices, with sparse dealer quotes or stale comparables. This engine takes observable bond attributes, curve benchmarks, and liquidity signals and outputs a positive point price with a calibrated 90% prediction interval ($1 - \alpha$).

## 2. Solution Approach with Usecase
A risk analyst runs `make run` (or `python -m src.cli run`), inspects `outputs/report.html`, and prices new portfolios via `python -m src.cli predict --input bonds.csv`. Internally: (1) inputs are schema-validated; (2) observable curve features (`rf_pv`, `dv01_proxy`) are built without target leakage; (3) Ridge baseline and LightGBM (`direct` vs. `spread_pv`) are compared on the calibration split—selecting `spread_pv` (cal RMSE `3.7809` vs. `4.1550`) because rate shocks map analytically through discounting; (4) quantile GBDTs + Mondrian CQR calibrate per-liquidity intervals. Data is synthetic because real illiquid bond prices are non-public.

## 3. User Interface Design
A CLI (`run`, `predict`) prints a terminal summary, plus a static dashboard (`outputs/report.html`, `report.md`) with accuracy, conformal, bias and shift-decomposition tables, a drift alert banner, and four diagnostic PNGs in `outputs/plots/`.

## 4. System Architecture & Technical Approach
Bonds are priced via semi-annual cash-flow discounting $PV(c, T, y)$ with $y = r_{\text{rf}}(T) + \text{spread}$. The point and quantile GBDTs predict spread over the interpolated risk-free curve and invert to price via `bond_pv_batch`. With calibration conformity scores $\{s_i\}_{i=1}^n$ and finite-sample quantile $\hat{q} = \text{Quantile}(\{s_i\}, \lceil (n+1)(1-\alpha)\rceil / n)$, Split Conformal uses $s_i = |y_i - \hat{\mu}(x_i)|$ and CQR uses $s_i = \max(\hat{q}_{\text{lo}}(x_i) - y_i, y_i - \hat{q}_{\text{hi}}(x_i))$. Mondrian CQR computes $\hat{q}_b$ per observable liquidity bucket $b \in \{\text{Liquid}, \text{Semi-Liquid}, \text{Illiquid}\}$ (global fallback if small). Under shift, Adaptive Conformal Inference (ACI) updates $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ online.

## 5. Invariants, Concurrency & Edge Conditions
Every prediction enforces a price floor (lower bound ≥ 1.0), $l \le \hat{y} \le u$ (via widening hull), nested monotonicity across $\alpha$, determinism (fixed seeds, `n_jobs=1`), and zero latent-column leakage. Edge tests cover missing bid-ask/comparables, untraded bonds (`trades_last_90d=0`), `0.1y`–`50y` maturities, zero-coupon bonds, unseen sectors, single rows, duplicates, and rejection of empty/Inf/mandatory-NaN/out-of-range inputs. Inference via `predict_from_csv` is stateless (read-only models loaded from `model_bundle.joblib`), so concurrent use across worker processes should be safe; this was not load-tested.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated deterministically (`seed=42`, `alpha=0.10`; synthetic Nelson-Siegel data, issuer-disjoint splits `train=4000`, `cal=1500`, `test=1500`, `stress=1000`, `"Healthcare"` held out). Hardware: Intel Core i7-10750H @ 2.60 GHz (6 cores / 12 threads), 8 GB DDR4 (7.8 GB usable), Windows 11 Home 26H2; Python 3.12.10 on host, 3.12.16 in Docker Desktop on the same machine.
- **Point Accuracy (Test)**: Ridge Baseline MAE `3.475` (RMSE `4.720`, R² `0.8450`); LightGBM Direct `2.801` (`3.961`, `0.8908`); LightGBM `Spread->PV` `2.518` (`3.610`, `0.9093`).
- **Conformal Intervals (Test)**: Split coverage `0.9087` (width `11.965`); CQR `0.9053` (`11.048`); Mondrian CQR `0.9093` (`11.220`; Liquid `0.8983`, Semi-Liquid `0.9134`, Illiquid `0.9187`).
- **Stress & Bias**: Static stress coverage `0.1230` (drift alert) -> ACI-CQR `0.8980` (width `47.845`). Bias (`true - pred`): test mean `-0.3725`, stress mean `-15.0474`.
- **Speed** (single runs, same laptop, varies run to run): pipeline 8.92 s on host vs 5.15 s in Docker Desktop; inference ~4,179 bonds/sec on host (0.239 ms/bond) vs ~9,909 bonds/sec in Docker.

## 7. Trade-Off Analysis & Scalability Limits
`spread_pv` improves test and stress RMSE over `direct` (`16.591` vs. `18.578` stress RMSE) at the cost of a 36-step bisection during training. Under hidden shift (`+193.4 bps` visible 10y rate, `+267.4 bps` hidden credit spread, `+93.1 bps` hidden liquidity premium), static coverage breaks and ACI widens intervals (~4.3x). At 10x data (`40k+` bonds), expected bottlenecks are single-threaded LightGBM (`n_jobs=1`), dense `OneHotEncoder` matrices, and sequential `aci` Python loops (not measured). Remediation: chunked Parquet/Arrow features, parallel worker replicas, observable market OAS features, sliding-window recalibration.

## 8. AI Assistance Audit Log
Tools used: Antigravity IDE (Gemini 4 Hydrogen), `pytest`, `ruff`, Docker. Claude (planning, code review).

Flawed AI output: Antigravity's generator docstring claimed a "+175 bps parallel rate shock" and "1.45x + 100 bps" spread widening. The code actually shifts three Nelson-Siegel parameters (non-parallel) and uses `*1.45 + 85 + 25*rating_idx`. I diagnosed it by comparing mean test vs. stress inputs: the 10y rate rose about 193 bps, not 175. I rewrote the docstring from the code and added a test that the stress 10y rate exceeds the test rate by 150-230 bps.