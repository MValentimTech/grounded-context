"""Aggregate two or more finalized runs into one cross-seed campaign summary."""

from __future__ import annotations

import argparse

from grounded_context.analysis.campaign import run_campaign_analysis


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate two or more finalized run directories into one "
            "cross-seed campaign summary."
        )
    )
    parser.add_argument(
        "--run-dir",
        action="append",
        required=True,
        help="Path to one finalized experiment_results/<run_id> directory. Repeat for each run.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional destination directory for the campaign artifacts.",
    )
    args = parser.parse_args()

    if len(args.run_dir) < 2:
        raise SystemExit("Pass at least two --run-dir values for campaign analysis.")

    output_dir = run_campaign_analysis(
        tuple(args.run_dir),
        output_dir=args.output_dir,
    )
    print(f"Campaign analysis dir: {output_dir}")


if __name__ == "__main__":
    main()
