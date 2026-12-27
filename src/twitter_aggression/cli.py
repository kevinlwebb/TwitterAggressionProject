"""Command-line interface for running the full Twitter Aggression ML pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from twitter_aggression.modeling import run_full_pipeline
from twitter_aggression.viz import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Twitter Aggression Data Science pipeline and generate figures."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Path to the repository root (default: current working directory).",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Only regenerate figures from existing experiment_results.json.",
    )
    args = parser.parse_args()
    root = args.root.resolve()

    if not args.figures_only:
        run_full_pipeline(root)
    generate_all_figures(root)


if __name__ == "__main__":
    main()
