"""Run a small local comparison across prompt variants."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from grounded_context.prompt_variants import list_prompt_variants
from grounded_context.runner import (
    load_prompt_cases,
    run_prompt_suite,
    write_results_jsonl,
)


DEFAULT_CASES_PATH = Path("data") / "ready" / "examples" / "smoke_prompt_cases.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a local prompt comparison experiment through Ollama."
    )
    parser.add_argument(
        "--input-file",
        default=str(DEFAULT_CASES_PATH),
        help="JSONL file with prompt cases.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination JSONL file for experiment results.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        choices=list_prompt_variants(),
        help="Prompt variant to run. Repeat the flag to select more than one.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of cases to load from the input file.",
    )
    args = parser.parse_args()

    cases = load_prompt_cases(args.input_file)
    if args.limit is not None:
        cases = cases[: args.limit]

    if not cases:
        raise SystemExit("No prompt cases were loaded.")

    if args.output_file:
        output_path = Path(args.output_file)
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = Path("results") / f"prompt-ablation-{timestamp}.jsonl"
    results = run_prompt_suite(cases, prompt_names=args.variant)
    write_results_jsonl(results, output_path)

    print(f"Cases: {len(cases)}")
    print(
        f"Variants: {len(args.variant) if args.variant else len(list_prompt_variants())}"
    )
    print(f"Results written to: {output_path}")


if __name__ == "__main__":
    main()
