"""Finalize one run after human audit and produce post-audit statistics."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.analysis.statistical_analysis import run_statistical_analysis
from grounded_context.artifacts.io import load_jsonl, load_run_master_seed, write_json
from grounded_context.artifacts.outputs import summarize_experiment_directory
from grounded_context.config.experiment import (
    load_experiment_config,
    resolve_analysis_bootstrap_seed,
)
from grounded_context.evaluation.human_audit.metrics import summarize_human_audit_rows
from grounded_context.evaluation.human_audit.workbook import (
    import_human_audit_workbook,
    reviewed_human_audit_row_count,
)


def _resolve_run_dir(filled_path: Path) -> Path:
    if filled_path.parent.name == "human_audit" and filled_path.parent.parent.name == "evaluation":
        return filled_path.parent.parent.parent
    return filled_path.parent


def main() -> None:
    experiment_config = load_experiment_config()
    parser = argparse.ArgumentParser(
        description=(
            "Import a filled human-audit workbook or JSONL, refresh the final "
            "audit summaries, and generate post-audit statistical analysis artifacts."
        )
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to the filled human-audit workbook (.xlsx) or filled JSONL file.",
    )
    parser.add_argument(
        "--source-jsonl",
        default=None,
        help="Optional override for the original human_audit_sample.jsonl source.",
    )
    parser.add_argument(
        "--filled-output-file",
        default=None,
        help="Optional output path for the rebuilt filled JSONL file.",
    )
    parser.add_argument(
        "--audit-summary-file",
        default=None,
        help="Optional output path for human_audit_vs_judges_summary.json.",
    )
    parser.add_argument(
        "--experiment-summary-file",
        default=None,
        help="Optional output path for experiment_summary.json.",
    )
    parser.add_argument(
        "--analysis-output-dir",
        default=None,
        help="Optional output directory for statistical analysis artifacts.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Number of bootstrap resamples for confidence intervals.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        "--seed",
        dest="bootstrap_seed",
        type=int,
        default=None,
        help="Explicit seed override for deterministic bootstrap resampling.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    source_jsonl = Path(args.source_jsonl) if args.source_jsonl else None
    filled_output_path = Path(args.filled_output_file) if args.filled_output_file else None

    if input_path.suffix.lower() == ".jsonl":
        audit_rows = load_jsonl(input_path)
        resolved_filled_jsonl = input_path
    else:
        rebuilt_rows, resolved_filled_jsonl = import_human_audit_workbook(
            input_path,
            source_jsonl=source_jsonl,
            output_path=filled_output_path,
        )
        audit_rows = rebuilt_rows

    audit_summary_path = (
        Path(args.audit_summary_file)
        if args.audit_summary_file
        else resolved_filled_jsonl.with_name("human_audit_vs_judges_summary.json")
    )
    audit_summary = summarize_human_audit_rows(audit_rows)
    write_json(audit_summary, audit_summary_path)

    run_dir = _resolve_run_dir(resolved_filled_jsonl)
    master_seed = load_run_master_seed(run_dir)
    if master_seed is None:
        master_seed = experiment_config.experiment_random_seed
    analysis_bootstrap_seed = resolve_analysis_bootstrap_seed(
        experiment_config,
        master_seed=master_seed,
        override_seed=args.bootstrap_seed,
    )
    analysis_output_dir = run_statistical_analysis(
        run_dir,
        output_dir=args.analysis_output_dir,
        bootstrap_samples=args.bootstrap_samples,
        master_seed=master_seed,
        bootstrap_seed=analysis_bootstrap_seed,
    )
    experiment_summary_path = summarize_experiment_directory(
        run_dir,
        output_path=args.experiment_summary_file,
    )

    print(f"Reviewed rows with human annotation: {reviewed_human_audit_row_count(audit_rows)}")
    print(f"Filled human audit JSONL: {resolved_filled_jsonl}")
    print(f"Human audit summary: {audit_summary_path}")
    print(f"Master seed: {master_seed}")
    print(f"Analysis bootstrap seed: {analysis_bootstrap_seed}")
    print(f"Experiment summary: {experiment_summary_path}")
    print(f"Statistical analysis dir: {analysis_output_dir}")


if __name__ == "__main__":
    main()
