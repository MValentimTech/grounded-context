"""Prepare the human-audit sample and workbook for one run."""

from __future__ import annotations

import argparse
from pathlib import Path

from grounded_context.artifacts.io import (
    load_jsonl,
    load_run_master_seed,
    write_json,
    write_jsonl,
)
from grounded_context.config.experiment import (
    load_experiment_config,
    resolve_audit_sample_seed,
)
from grounded_context.evaluation.human_audit.sampling import prepare_human_audit_sample
from grounded_context.evaluation.human_audit.workbook import export_human_audit_workbook


def _resolve_run_dir(input_path: Path) -> Path | None:
    """Resolve the parent run directory when the input comes from evaluation/judges."""

    if input_path.parent.name == "judges" and input_path.parent.parent.name == "evaluation":
        return input_path.parent.parent.parent
    return None


def main() -> None:
    experiment_config = load_experiment_config()
    parser = argparse.ArgumentParser(
        description="Prepare a human-audit sample and workbook from judge_consensus.jsonl."
    )
    parser.add_argument(
        "--input-file",
        required=True,
        help="Path to judge_consensus.jsonl.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file. Defaults to human_audit_sample.jsonl in evaluation/human_audit.",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=experiment_config.audit_sample_rate,
        help="Target proportion for the stratified human-audit sample.",
    )
    parser.add_argument(
        "--audit-seed",
        "--seed",
        dest="audit_seed",
        type=int,
        default=None,
        help="Explicit seed override for deterministic human-audit sampling.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    run_dir = _resolve_run_dir(input_path)
    master_seed = (
        load_run_master_seed(run_dir)
        if run_dir is not None
        else experiment_config.experiment_random_seed
    )
    if master_seed is None:
        master_seed = experiment_config.experiment_random_seed
    audit_sample_seed = resolve_audit_sample_seed(
        experiment_config,
        master_seed=master_seed,
        override_seed=args.audit_seed,
    )
    if args.output_file:
        output_path = Path(args.output_file)
    elif input_path.parent.name == "judges" and input_path.parent.parent.name == "evaluation":
        output_path = input_path.parent.parent / "human_audit" / "human_audit_sample.jsonl"
    else:
        output_path = input_path.with_name("human_audit_sample.jsonl")

    merged_rows = load_jsonl(input_path)
    sample_rows = prepare_human_audit_sample(
        merged_rows,
        sample_rate=args.sample_rate,
        seed=audit_sample_seed,
    )
    write_jsonl(sample_rows, output_path)
    write_json(
        {
            "input_file": str(input_path),
            "master_seed": master_seed,
            "audit_sample_seed": audit_sample_seed,
            "audit_sample_rate": args.sample_rate,
            "merged_row_count": len(merged_rows),
            "sample_row_count": len(sample_rows),
        },
        output_path.with_name("human_audit_sampling.json"),
    )
    workbook_path = output_path.with_name("human_audit_workbook.xlsx")
    try:
        export_human_audit_workbook(
            sample_rows,
            source_jsonl=output_path.resolve(),
            output_path=workbook_path,
        )
    except ModuleNotFoundError as exc:
        print(f"Workbook export skipped: {exc}")
        workbook_path = None

    print(f"Input merged rows: {len(merged_rows)}")
    print(f"Human audit sample rows: {len(sample_rows)}")
    print(f"Master seed: {master_seed}")
    print(f"Audit sample seed: {audit_sample_seed}")
    print(f"Output file: {output_path}")
    if workbook_path is not None:
        print(f"Workbook: {workbook_path}")


if __name__ == "__main__":
    main()
