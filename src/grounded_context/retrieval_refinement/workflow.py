"""Stage runners for parser comparison and graph tuning in retrieval refinement."""

from __future__ import annotations

from pathlib import Path

from grounded_context.config.retrieval import RetrievalConfig, load_retrieval_config
from grounded_context.execution.records import Case

from .candidates import (
    RefinementCandidate,
    build_graph_tuning_candidates,
    build_parser_comparison_candidates,
)
from .evaluator import evaluate_candidate
from .persistence import (
    load_phase_checkpoint,
    reset_partial_candidate_checkpoint,
    write_candidate_checkpoint,
    write_phase_checkpoint,
)
from .resources import ResourceCacheSummary
from .summaries import (
    build_candidate_summary,
    choose_best_parser_backend,
    write_root_summary,
)

__all__ = ["run_graph_tuning", "run_parser_comparison"]


def _format_metric(value: object) -> str:
    """Format one optional numeric metric for progress logging."""

    if value is None:
        return "n/a"
    return f"{float(value):.4f}"


def _log_progress(message: str) -> None:
    """Emit one refinement progress line with a stable prefix."""

    print(f"[rag_refinement] {message}", flush=True)


def _run_refinement_phase(
    *,
    phase_dir: Path,
    cases: list[Case],
    candidates: tuple[RefinementCandidate, ...],
    base_retrieval_config: RetrievalConfig,
    prepared_resource_keys: set[tuple[object, ...]],
    resource_cache_summary: ResourceCacheSummary,
) -> dict[str, object]:
    """Run one refinement phase over its full candidate catalog."""

    phase_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_state = load_phase_checkpoint(
        phase_dir=phase_dir,
        candidates=candidates,
    )
    phase_name = phase_dir.name
    _log_progress(
        f"phase={phase_name} completed={len(checkpoint_state.summaries_by_candidate)}/{len(candidates)}"
    )

    for index, candidate in enumerate(candidates, start=1):
        if candidate.candidate_id in checkpoint_state.summaries_by_candidate:
            checkpoint_state.failures_by_candidate.pop(candidate.candidate_id, None)
            _log_progress(
                f"phase={phase_name} skip {index}/{len(candidates)} candidate={candidate.candidate_id}"
            )
            continue

        _log_progress(
            f"phase={phase_name} start {index}/{len(candidates)} candidate={candidate.candidate_id}"
        )
        reset_partial_candidate_checkpoint(
            phase_dir=phase_dir,
            candidate_id=candidate.candidate_id,
        )

        try:
            rows, preparation_metrics = evaluate_candidate(
                phase_dir=phase_dir,
                cases=cases,
                candidate=candidate,
                base_retrieval_config=base_retrieval_config,
                prepared_resource_keys=prepared_resource_keys,
                resource_cache_summary=resource_cache_summary,
                progress_logger=_log_progress,
            )
        except Exception as error:
            checkpoint_state.failures_by_candidate[candidate.candidate_id] = {
                "candidate_id": candidate.candidate_id,
                "phase": candidate.phase,
                "scenario_names": list(candidate.scenario_names),
                "retrieval_overrides": dict(candidate.retrieval_overrides),
                "error": f"{type(error).__name__}: {error}",
            }
            write_phase_checkpoint(
                phase_dir=phase_dir,
                candidates=candidates,
                checkpoint_state=checkpoint_state,
            )
            _log_progress(
                f"phase={phase_name} failed candidate={candidate.candidate_id} error={type(error).__name__}: {error}"
            )
            continue

        candidate_summary = build_candidate_summary(
            candidate=candidate,
            rows=rows,
            preparation_metrics=preparation_metrics,
        )
        checkpoint_state.rows_by_candidate[candidate.candidate_id] = rows
        checkpoint_state.summaries_by_candidate[candidate.candidate_id] = candidate_summary
        checkpoint_state.failures_by_candidate.pop(candidate.candidate_id, None)

        write_candidate_checkpoint(
            phase_dir=phase_dir,
            candidate=candidate,
            rows=rows,
            candidate_summary=candidate_summary,
        )
        phase_summary = write_phase_checkpoint(
            phase_dir=phase_dir,
            candidates=candidates,
            checkpoint_state=checkpoint_state,
        )
        _log_progress(
            "phase="
            f"{phase_name} done candidate={candidate.candidate_id} "
            f"f1={_format_metric(candidate_summary.get('avg_context_token_f1'))} "
            f"foreign={_format_metric(candidate_summary.get('avg_foreign_case_share'))} "
            f"completed={phase_summary['completed_candidate_count']}/{phase_summary['total_candidate_count']}"
        )

    phase_summary = write_phase_checkpoint(
        phase_dir=phase_dir,
        candidates=candidates,
        checkpoint_state=checkpoint_state,
    )
    _log_progress(
        f"phase={phase_name} finished completed={phase_summary['completed_candidate_count']}/{phase_summary['total_candidate_count']}"
    )
    return phase_summary


def run_parser_comparison(
    *,
    cases: list[Case],
    output_dir: str | Path,
    parser_backends: tuple[str, ...],
) -> dict[str, object]:
    """Run the parser-comparison stage and persist its artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _log_progress(f"output_dir={output_dir}")

    base_retrieval_config = load_retrieval_config()
    prepared_resource_keys: set[tuple[object, ...]] = set()
    resource_cache_summary = ResourceCacheSummary()
    parser_phase_summary = _run_refinement_phase(
        phase_dir=output_dir / "parser_comparison",
        cases=cases,
        candidates=build_parser_comparison_candidates(parser_backends),
        base_retrieval_config=base_retrieval_config,
        prepared_resource_keys=prepared_resource_keys,
        resource_cache_summary=resource_cache_summary,
    )
    chosen_parser_backend = choose_best_parser_backend(parser_phase_summary)
    return write_root_summary(
        output_dir=output_dir,
        cases=cases,
        run_type="parser_comparison",
        phase_summary=parser_phase_summary,
        selected_parser_backend=chosen_parser_backend,
        resource_cache_summary=resource_cache_summary,
    )


def run_graph_tuning(
    *,
    cases: list[Case],
    output_dir: str | Path,
    selected_parser_backend: str,
    retrieval_top_k_values: tuple[int, ...],
    graph_seed_limit_values: tuple[int, ...],
    graph_max_hops_values: tuple[int, ...],
    graph_strong_edge_threshold_values: tuple[float, ...],
    graph_strong_path_threshold_values: tuple[float, ...],
) -> dict[str, object]:
    """Run the graph-tuning stage and persist its artifacts."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _log_progress(f"output_dir={output_dir}")

    base_retrieval_config = load_retrieval_config()
    prepared_resource_keys: set[tuple[object, ...]] = set()
    resource_cache_summary = ResourceCacheSummary()
    graph_phase_summary = _run_refinement_phase(
        phase_dir=output_dir / "graph_tuning",
        cases=cases,
        candidates=build_graph_tuning_candidates(
            parser_backend=selected_parser_backend,
            retrieval_top_k_values=retrieval_top_k_values,
            graph_seed_limit_values=graph_seed_limit_values,
            graph_max_hops_values=graph_max_hops_values,
            graph_strong_edge_threshold_values=graph_strong_edge_threshold_values,
            graph_strong_path_threshold_values=graph_strong_path_threshold_values,
        ),
        base_retrieval_config=base_retrieval_config,
        prepared_resource_keys=prepared_resource_keys,
        resource_cache_summary=resource_cache_summary,
    )
    return write_root_summary(
        output_dir=output_dir,
        cases=cases,
        run_type="graph_tuning",
        phase_summary=graph_phase_summary,
        selected_parser_backend=selected_parser_backend,
        resource_cache_summary=resource_cache_summary,
    )
