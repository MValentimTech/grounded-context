"""Run the RAG refinement stages over the reserved calibration subset."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from grounded_context.artifacts.io import load_cases
from grounded_context.retrieval_refinement import (
    run_graph_tuning,
    run_parser_comparison,
)


def _default_output_dir(run_type: str) -> Path:
    """Build the default output directory for one refinement stage."""

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path("experiment_results") / f"rag_{run_type}-{timestamp}"


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Register arguments shared by all refinement stages."""

    parser.add_argument(
        "--input-file",
        required=True,
        help="JSONL file with the reserved RAG refinement subset.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory where refinement artifacts will be written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of refinement cases to evaluate.",
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build the CLI for the independent refinement stages."""

    parser = argparse.ArgumentParser(
        description="Run one independent RAG refinement stage."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    parser_comparison = subparsers.add_parser(
        "parser-comparison",
        help="Compare parser backends on sentence-window retrieval scenarios.",
    )
    _add_common_arguments(parser_comparison)
    parser_comparison.add_argument(
        "--parser-backend",
        action="append",
        choices=("spacyparser", "stanzaparser"),
        help="Parser backend(s) to compare. Defaults to both supported backends.",
    )

    graph_tuning = subparsers.add_parser(
        "graph-tuning",
        help="Tune graph-retrieval hyperparameters for one selected parser backend.",
    )
    _add_common_arguments(graph_tuning)
    graph_tuning.add_argument(
        "--selected-parser-backend",
        required=True,
        choices=("spacyparser", "stanzaparser"),
        help="Fixed parser backend used during graph tuning.",
    )
    graph_tuning.add_argument(
        "--retrieval-top-k",
        type=int,
        nargs="+",
        default=(4, 6),
        help="Graph-tuning values for retrieval_top_k.",
    )
    graph_tuning.add_argument(
        "--graph-seed-limit",
        type=int,
        nargs="+",
        default=(4, 6),
        help="Graph-tuning values for graph_seed_limit.",
    )
    graph_tuning.add_argument(
        "--graph-max-hops",
        type=int,
        nargs="+",
        default=(1, 2, 3),
        help="Graph-tuning values for graph_max_hops.",
    )
    graph_tuning.add_argument(
        "--graph-strong-edge-threshold",
        type=float,
        nargs="+",
        default=(0.72, 0.78),
        help="Graph-tuning values for graph_strong_edge_threshold.",
    )
    graph_tuning.add_argument(
        "--graph-strong-path-threshold",
        type=float,
        nargs="+",
        default=(0.60, 0.68),
        help="Graph-tuning values for graph_strong_path_threshold.",
    )

    return parser


def _load_refinement_cases(
    input_file: str,
    *,
    limit: int | None,
) -> list:
    """Load the calibration subset and apply one optional limit."""

    cases = load_cases(input_file)
    if limit is not None:
        cases = cases[:limit]
    if not cases:
        raise SystemExit("No refinement cases were loaded.")
    return cases


def _resolve_output_dir(command: str, output_dir: str | None) -> str:
    """Resolve the output directory for one independent stage."""

    if output_dir:
        return output_dir
    return str(_default_output_dir(command.replace("-", "_")))


def _run_parser_comparison_command(args: argparse.Namespace) -> None:
    """Execute the independent parser-comparison stage."""

    cases = _load_refinement_cases(args.input_file, limit=args.limit)
    parser_backends = tuple(args.parser_backend or ("spacyparser", "stanzaparser"))
    output_dir = _resolve_output_dir(args.command, args.output_dir)
    summary = run_parser_comparison(
        cases=cases,
        output_dir=output_dir,
        parser_backends=parser_backends,
    )
    phase_summary = summary.get("parser_comparison") or {}
    parser_backend_summary = phase_summary.get("by_parser_backend") or {}

    print(f"Refinement cases: {len(cases)}")
    print(f"Output directory: {output_dir}")
    print(f"Parser backends compared: {', '.join(parser_backends)}")
    print(f"Successful parser groups: {len(parser_backend_summary)}")
    print(f"Selected parser backend: {summary.get('selected_parser_backend')}")


def _run_graph_tuning_command(args: argparse.Namespace) -> None:
    """Execute the independent graph-tuning stage."""

    cases = _load_refinement_cases(args.input_file, limit=args.limit)
    output_dir = _resolve_output_dir(args.command, args.output_dir)
    summary = run_graph_tuning(
        cases=cases,
        output_dir=output_dir,
        selected_parser_backend=args.selected_parser_backend,
        retrieval_top_k_values=tuple(args.retrieval_top_k),
        graph_seed_limit_values=tuple(args.graph_seed_limit),
        graph_max_hops_values=tuple(args.graph_max_hops),
        graph_strong_edge_threshold_values=tuple(args.graph_strong_edge_threshold),
        graph_strong_path_threshold_values=tuple(args.graph_strong_path_threshold),
    )
    graph_phase = summary.get("graph_tuning") or {}
    best_candidate = (graph_phase.get("candidate_ranking") or [None])[0]

    print(f"Refinement cases: {len(cases)}")
    print(f"Output directory: {output_dir}")
    print(f"Selected parser backend: {args.selected_parser_backend}")
    print(
        "Best graph candidate: "
        f"{best_candidate['candidate_id']}" if best_candidate else "Best graph candidate: none"
    )


def main() -> None:
    """Parse CLI arguments and run one independent refinement stage."""

    parser = _build_argument_parser()
    args = parser.parse_args()

    if args.command == "parser-comparison":
        _run_parser_comparison_command(args)
        return

    if args.command == "graph-tuning":
        _run_graph_tuning_command(args)
        return

    raise SystemExit(f"Unknown refinement command: {args.command}")


if __name__ == "__main__":
    main()
