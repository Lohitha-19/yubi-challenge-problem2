"""Command-line interface for the illiquid bond valuation & calibration engine."""

from __future__ import annotations

import argparse
import logging
import sys

from src.config import DEFAULT_ALPHA, DEFAULT_SEED
from src.pipeline import predict_from_csv, run_pipeline


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Illiquid Asset Valuation & Uncertainty Calibration Engine",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command")

    run_p = subparsers.add_parser("run", help="Run full synthetic pipeline, train, calibrate, evaluate.")
    run_p.add_argument("--output-dir", default="outputs", help="Output directory path.")
    run_p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    run_p.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Miscoverage level (e.g. 0.1).")
    run_p.add_argument("--small", action="store_true", help="Run fast small dataset mode.")

    pred_p = subparsers.add_parser("predict", help="Price new bonds from CSV using trained bundle.")
    pred_p.add_argument("--input", required=True, help="Input CSV of observable bond rows.")
    pred_p.add_argument("--output", default="outputs/cli_predictions.csv", help="Output CSV path.")
    pred_p.add_argument(
        "--bundle",
        default="outputs/artifacts/model_bundle.joblib",
        help="Path to trained model_bundle.joblib.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=getattr(args, "verbose", False))

    if args.command == "predict":
        df_out = predict_from_csv(
            input_csv=args.input,
            output_csv=args.output,
            bundle_path=args.bundle,
        )
        print(f"Priced {len(df_out)} bonds -> {args.output}")
        return 0

    # Default or `run` subcommand
    run_pipeline(
        output_dir=getattr(args, "output_dir", "outputs"),
        seed=getattr(args, "seed", DEFAULT_SEED),
        alpha=getattr(args, "alpha", DEFAULT_ALPHA),
        small=True if getattr(args, "small", False) else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
