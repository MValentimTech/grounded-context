"""Run a small local comparison across prompt variants."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from grounded_context.prompt_variants import list_prompt_variants
from grounded_context.runner import (
    load_prompt_cases,
    run_prompt_suite,
    write_results_jsonl,
)


DEFAULT_CASES_PATH = Path("data") / "ready" / "examples" / "smoke_prompt_cases.jsonl"
DEFAULT_RESULTS_DIR = Path("results") / "prompt_ablation"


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
        "--output-dir",
        default=None,
        help="Destination directory for organized experiment output.",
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

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.output_file:
        output_path = Path(args.output_file)
        run_dir = output_path.parent
    elif args.output_dir:
        run_dir = Path(args.output_dir)
        output_path = run_dir / "responses.jsonl"
    else:
        run_dir = DEFAULT_RESULTS_DIR / timestamp
        output_path = run_dir / "responses.jsonl"
    suite_start = perf_counter()
    results = run_prompt_suite(cases, prompt_names=args.variant)
    suite_elapsed_s = perf_counter() - suite_start
    write_results_jsonl(results, output_path)

    run_manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": args.input_file,
        "results_file": str(output_path),
        "case_count": len(cases),
        "variant_names": args.variant or list(list_prompt_variants()),
        "row_count": len(results),
        "elapsed_s": suite_elapsed_s,
        "build_latency_s": _summarize_metric([result.build_latency_s for result in results]),
        "model_latency_s": _summarize_metric([result.latency_s for result in results]),
        "total_case_latency_s": _summarize_metric(
            [result.total_latency_s for result in results]
        ),
        "runtime_snapshot": results[0].runtime_snapshot if results else {},
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(run_manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    print(f"Cases: {len(cases)}")
    print(
        f"Variants: {len(args.variant) if args.variant else len(list_prompt_variants())}"
    )
    print(f"Elapsed (s): {suite_elapsed_s:.2f}")
    print(f"Results written to: {output_path}")
    print(f"Run directory: {run_dir}")


def _summarize_metric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}

    return {"min": min(values), "mean": mean(values), "max": max(values)}


if __name__ == "__main__":
    main()
