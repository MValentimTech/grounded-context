"""Candidate evaluation loop for retrieval-refinement stages."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from grounded_context.artifacts.io import append_jsonl_row
from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.context.scenarios.builder import build_scenario_context
from grounded_context.context.shared.text_blocks import sanitize_model_facing_context
from grounded_context.evaluation.response.intrinsic_metrics import (
    context_token_precision,
    token_counter,
    token_f1,
)
from grounded_context.execution.records import Case
from grounded_context.scenarios.resources import ScenarioResources

from .candidates import RefinementCandidate
from .persistence import (
    candidate_checkpoint_paths,
    write_candidate_progress,
)
from .resources import ResourceCacheSummary, prepare_refinement_resources


def evaluate_candidate(
    *,
    phase_dir: Path,
    cases: list[Case],
    candidate: RefinementCandidate,
    base_retrieval_config: RetrievalConfig,
    prepared_resource_keys: set[tuple[object, ...]],
    resource_cache_summary: ResourceCacheSummary,
    progress_logger: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Evaluate one refinement candidate over the reserved subset."""

    paths = candidate_checkpoint_paths(
        phase_dir=phase_dir,
        candidate_id=candidate.candidate_id,
    )
    resources = prepare_refinement_resources(
        cases=cases,
        scenario_specs=candidate.scenario_specs,
        base_retrieval_config=base_retrieval_config,
        retrieval_overrides=candidate.retrieval_overrides,
        prepared_resource_keys=prepared_resource_keys,
        resource_cache_summary=resource_cache_summary,
        progress_logger=progress_logger,
    )
    preparation_diagnostics = next(
        iter(resources.retrieval_prepare_diagnostics.values()),
        {},
    )
    preparation_timings = preparation_diagnostics.get("timings_s") or {}
    preparation_counts = preparation_diagnostics.get("counts") or {}
    preparation_cache = preparation_diagnostics.get("resource_cache") or {}
    preparation_metrics = {
        "prepare_graph_enabled": preparation_diagnostics.get("graph_enabled"),
        "prepare_sentence_parser_backend": resources.retrieval_prepare_diagnostics
        and next(iter(resources.retrieval_prepare_diagnostics)),
        "prepare_sentence_chunk_count": preparation_counts.get("sentence_chunks"),
        "prepare_hard_chunk_count": preparation_counts.get("hard_chunks"),
        "prepare_graph_block_count": preparation_counts.get("graph_blocks"),
        "prepare_long_sentence_split_count": preparation_counts.get(
            "long_sentence_split_count"
        ),
        "prepare_chunking_s": preparation_timings.get("chunking"),
        "prepare_embedding_s": preparation_timings.get("embedding"),
        "prepare_index_build_s": preparation_timings.get("index_build"),
        "prepare_lexical_index_s": preparation_timings.get("lexical_index"),
        "prepare_graph_build_s": preparation_timings.get("graph_build"),
        "prepare_total_s": preparation_timings.get("total"),
        "prepare_resource_reused": preparation_cache.get("reused"),
    }
    rows: list[dict[str, object]] = []
    total_cases = len(cases)
    total_rows = total_cases * len(candidate.scenario_names)

    write_candidate_progress(
        phase_dir=phase_dir,
        candidate=candidate,
        status="running",
        completed_case_count=0,
        total_case_count=total_cases,
        completed_row_count=0,
        total_row_count=total_rows,
    )

    for case_index, case in enumerate(cases, start=1):
        case_resources = ScenarioResources(
            case_id=case.case_id,
            ordered_context_sources=resources.ordered_context_sources,
            corpus_order_diagnostics=resources.corpus_order_diagnostics,
            retrieval_corpora=resources.retrieval_corpora,
            retrieval_prepare_diagnostics=resources.retrieval_prepare_diagnostics,
        )
        gold_context = sanitize_model_facing_context(case.context or "")
        gold_counter = token_counter(gold_context)
        case_rows: list[dict[str, object]] = []

        for scenario_name, spec in zip(
            candidate.scenario_names,
            candidate.scenario_specs,
            strict=True,
        ):
            retrieved_context, diagnostics = build_scenario_context(
                spec=spec,
                user_prompt=case.question,
                context=case.context,
                resources=case_resources,
                context_budget_tokens=None,
            )
            retrieved_text = (retrieved_context or "").strip()
            retrieved_counter = token_counter(retrieved_text)
            retrieval_diagnostics = dict(diagnostics.get("retrieval") or {})
            graph_prepare = retrieval_diagnostics.get("graph_prepare") or {}
            timings_s = retrieval_diagnostics.get("timings_s") or {}
            graph_expansion = retrieval_diagnostics.get("graph_expansion") or {}
            sentence_parser_backend = graph_prepare.get(
                "sentence_parser_backend",
                diagnostics.get("sentence_parser_backend"),
            )
            prepare_diagnostics = resources.retrieval_prepare_diagnostics.get(
                str(sentence_parser_backend),
                {},
            )
            prepare_counts = prepare_diagnostics.get("counts") or {}
            selected_case_ids = list(retrieval_diagnostics.get("selected_case_ids") or [])
            selected_case_count = len(selected_case_ids)
            selected_distinct_case_count = len(set(selected_case_ids))
            same_case_selected_count = sum(
                1
                for selected_case_id in selected_case_ids
                if selected_case_id == case.case_id
            )
            row = {
                "candidate_id": candidate.candidate_id,
                "phase": candidate.phase,
                "scenario_name": scenario_name,
                "analysis_group": spec.analysis_group,
                "case_id": case.case_id,
                "sentence_parser_backend": sentence_parser_backend,
                "retrieval_method": retrieval_diagnostics.get("method"),
                "retrieval_top_k": resources.retrieval_config.retrieval_top_k,
                "graph_seed_limit": resources.retrieval_config.graph_seed_limit,
                "graph_max_hops": resources.retrieval_config.graph_max_hops,
                "graph_strong_edge_threshold": (
                    resources.retrieval_config.graph_strong_edge_threshold
                ),
                "graph_strong_path_threshold": (
                    resources.retrieval_config.graph_strong_path_threshold
                ),
                "context_token_precision": context_token_precision(
                    retrieved_text,
                    gold_context,
                ),
                "context_token_f1": (
                    token_f1(retrieved_counter, gold_counter)
                    if gold_context
                    else None
                ),
                "retrieved_token_count": len(retrieved_counter),
                "selected_case_count": selected_case_count,
                "selected_distinct_case_count": selected_distinct_case_count,
                "same_case_selected_count": same_case_selected_count,
                "same_case_share": (
                    same_case_selected_count / selected_case_count
                    if selected_case_count > 0
                    else None
                ),
                "foreign_case_share": (
                    (selected_case_count - same_case_selected_count) / selected_case_count
                    if selected_case_count > 0
                    else None
                ),
                "own_case_hit": same_case_selected_count > 0,
                "selected_case_ids": selected_case_ids,
                "latency_s": (
                    float(timings_s["total"]) if timings_s.get("total") is not None else None
                ),
                "first_hop_count": graph_expansion.get("first_hop_count"),
                "second_hop_count": graph_expansion.get("second_hop_count"),
                "third_hop_count": graph_expansion.get("third_hop_count"),
                "long_sentence_split_count": prepare_counts.get(
                    "long_sentence_split_count"
                ),
            }
            rows.append(row)
            case_rows.append(row)

        for row in case_rows:
            append_jsonl_row(row, paths.rows_path)

        completed_row_count = len(rows)
        write_candidate_progress(
            phase_dir=phase_dir,
            candidate=candidate,
            status="running",
            completed_case_count=case_index,
            total_case_count=total_cases,
            completed_row_count=completed_row_count,
            total_row_count=total_rows,
            last_case_id=case.case_id,
        )
        if progress_logger is not None:
            progress_logger(
                "phase="
                f"{candidate.phase} candidate={candidate.candidate_id} "
                f"case={case_index}/{total_cases} rows={completed_row_count}/{total_rows}"
            )

    return rows, preparation_metrics
