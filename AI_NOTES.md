# AI Assistance Audit Log — Engineering & Audit Notes

Real issues encountered and fixed during development, plus genuine limitations/risks to be ready to defend.

## Real Bugs, Wrong Assumptions, and Docstring Fixes

1. **Inaccurate stress-regime docstring in `src/data/generator.py` (fixed in Part A)**:
   - *What was wrong*: The initial docstring claimed `"+175 bps parallel rate shock (beta0+=1.75, beta1+=0.50)"` and `"1.45x + 100 bps credit spread widening"`, whereas the code actually set stress Nelson-Siegel parameters `(beta0=6.40, beta1=-0.35, beta2=0.90)` vs. normal `(4.65, -0.85, 0.65)` (non-parallel, +193.4 bps at 10y on seed 42) and widened credit spreads via `latent_credit_spread_bps * 1.45 + 85.0 + 25.0 * rating_idxs` (+85 to +210 bps). It also omitted the liquidity premium shock (`* 1.50 + 30.0`), 1.6x noise multiplier, and observability distinction.
   - *How detected*: Auditing the docstring side-by-side against `_generate_split` and measuring test-vs-stress summary statistics.
   - *How fixed*: Rewrote the `src/data/generator.py` docstring to match the exact formulas, issuer-pool design (60 stress issuers across all 8 sectors), and observability split.

2. **Windows-to-Docker file permission lint failure (`EXE002` in Linux container)**:
   - *What was wrong*: `ruff check src tests` passed on Windows, but running `python -m ruff check src tests` inside the Linux Docker container failed with 22 `EXE002` errors (`The file is executable but no shebang is present`) because NTFS permissions gave copied `.py` files executable bits inside Linux.
   - *How detected*: Running `ruff check` inside the `python:3.12.16-slim-bookworm` container.
   - *How fixed*: Added `RUN chmod -R a-x,+X src tests` in `Dockerfile` and added `pyproject.toml` with explicit `[tool.ruff.lint]` rules copied into `/app`.

3. **Matplotlib cache directory permission error (`evaluation.py`)**:
   - *What was wrong*: Importing `matplotlib.pyplot` attempted to create `~/.config/matplotlib` (`C:\Users\...\AppData\Local\matplotlib`), triggering `[WinError 5] Access is denied` in restricted environments.
   - *How detected*: Warning observed during the first `python -m src.cli run` execution.
   - *How fixed*: Set `os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())` before importing `matplotlib`.

4. **Type vs. value exception mismatch (`schema.py`) and stub-period discounting**:
   - *What was wrong*: `validate_bond_dataframe` initially raised `ValueError` instead of `TypeError` for non-DataFrame input (`TRY004` in `ruff`); also naive half-year coupon loops drop cash flows when `maturity_years < 0.5`.
   - *How detected*: Static linting (`ruff`) and designing edge tests for `0.1y` maturities.
   - *How fixed*: Switched type check to `TypeError` and scheduled cash flows backward from maturity with proportional earliest-stub scaling.

## Genuine Weaknesses & Risks to Defend

- **Synthetic data validation gap**: All accuracy and calibration results rest on a synthetic Nelson-Siegel + additive spread generator rather than historical TRACE/dealer quotes, so real-world microstructure jump risk and call-option negative convexity are simplified.
- **Hidden regime-shift fragility**: Conformal coverage guarantees assume exchangeability between calibration and test data; because credit-spread and liquidity shocks in `stress` have no observable market-index feature, static coverage collapses to `0.1230` (mitigated only reactively by ACI at ~4.3x interval width).
- **Fixed base quantile models (`0.05` / `0.95`)**: `QuantileEstimator` trains once at `(0.05, 0.95)` and adjusts only the additive conformal shift $\hat{q}(\alpha)$ for other $\alpha$ levels, which preserves nested monotonicity but can be slightly conservative at $\alpha = 0.50$.
- **Hull widening for `lower <= point <= upper`**: Enforcing `lower = min(lower, point)` and `upper = max(upper, point)` guarantees point-in-interval ordering without losing coverage, but could slightly widen intervals when mean and quantile models disagree.
- **Non-root Docker user skipped**: The container runs as `root` because bind-mounting host `./outputs:/app/outputs` across Windows/Linux UIDs can trigger host-volume write `PermissionError` under an arbitrary non-root UID.
- **Single-threaded training (`n_jobs=1`) & in-memory `OneHotEncoder`**: Chosen for bit-for-bit LightGBM determinism, which caps multi-core scaling on 10x+ datasets.
