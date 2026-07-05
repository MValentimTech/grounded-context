"""Assemble scenario-specific context payloads from prepared resources."""

from __future__ import annotations

from dataclasses import replace

from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.retrieval import (
    retrieve_hybrid_hard_chunks,
    retrieve_hybrid_semantic_logical_graph,
    retrieve_hybrid_sentence_neighbors,
    retrieve_semantic_hard_chunks,
    retrieve_semantic_logical_graph,
    retrieve_semantic_sentence_neighbors,
)
from grounded_context.context.shared.text_blocks import sanitize_model_facing_context
from grounded_context.scenarios.resources import ScenarioResources
from grounded_context.scenarios.specs import (
    ContextStrategySpec,
    ScenarioSpec,
    build_summary_artifact_key,
    resolve_scenario_sentence_parser_backend,
)

from .distractors import build_distractor_context


_RETRIEVAL_BUILDERS = {
    "semantic_hard_chunks": retrieve_semantic_hard_chunks,
    "hybrid_hard_chunks": retrieve_hybrid_hard_chunks,
    "semantic_sentence_window_neighbors": retrieve_semantic_sentence_neighbors,
    "hybrid_sentence_window_neighbors": retrieve_hybrid_sentence_neighbors,
    "semantic_logical_graph_retrieval": retrieve_semantic_logical_graph,
    "hybrid_semantic_logical_graph_retrieval": retrieve_hybrid_semantic_logical_graph,
}


def _require_context(context: str | None) -> str:
    if context and context.strip():
        return context.strip()
    raise ValueError("This scenario requires a non-empty context.")


def _build_plain_context(context: str | None) -> str | None:
    if not context or not context.strip():
        return None
    return sanitize_model_facing_context(context)


def _build_plain_scenario_context(
    *,
    context: str | None,
) -> tuple[str | None, dict[str, object]]:
    return _build_plain_context(context), {}


def _build_distractor_scenario_context(
    *,
    strategy: ContextStrategySpec,
    context: str | None,
    resources: ScenarioResources,
) -> tuple[str, dict[str, object]]:
    useful_context = sanitize_model_facing_context(_require_context(context))
    diagnostics: dict[str, object] = {
        "corpus_order": resources.corpus_order_diagnostics,
    }

    distractor_context, distractor_diagnostics = build_distractor_context(
        useful_context=useful_context,
        ordered_context_sources=resources.ordered_context_sources,
        case_id=resources.case_id,
        structured_case_blocks=(
            resources.structured_case_blocks if strategy.structured else None
        ),
        distractor_level=strategy.distractor_level or "full",
        context_layout=strategy.layout or "mid",
        moderate_noise_ratio=resources.moderate_noise_ratio,
    )
    if strategy.structured and resources.case_id is not None:
        diagnostics["context_structuring"] = (
            resources.structured_prepare_diagnostics.get(resources.case_id, {})
        )
    diagnostics["distractor_context"] = distractor_diagnostics
    return distractor_context, diagnostics


def _build_retrieval_scenario_context(
    *,
    strategy: ContextStrategySpec,
    user_prompt: str,
    resources: ScenarioResources,
    context_budget_tokens: int | None,
) -> tuple[str, dict[str, object]]:
    sentence_parser_backend = resolve_scenario_sentence_parser_backend(
        strategy,
        default_backend=load_structuring_config().sentence_parser_backend,
    )
    retrieval_corpus = resources.retrieval_corpora.get(sentence_parser_backend)
    if retrieval_corpus is None:
        raise ValueError(
            "This scenario requires prepared retrieval resources for "
            f"sentence_parser_backend={sentence_parser_backend}."
        )
    if strategy.graph_max_hops is not None:
        retrieval_corpus = replace(
            retrieval_corpus,
            config=replace(
                retrieval_corpus.config,
                graph_max_hops=strategy.graph_max_hops,
            ),
        )

    retrieval_result = _run_retrieval(
        user_prompt=user_prompt,
        corpus=retrieval_corpus,
        method=strategy.retrieval_method or "",
        context_budget_tokens=context_budget_tokens,
    )
    return retrieval_result.context, {
        "sentence_parser_backend": sentence_parser_backend,
        "retrieval_prepare": resources.retrieval_prepare_diagnostics.get(
            sentence_parser_backend,
            {},
        ),
        "retrieval": retrieval_result.diagnostics,
    }


def _run_retrieval(
    *,
    user_prompt: str,
    corpus,
    method: str,
    context_budget_tokens: int | None,
):
    retrieval_builder = _RETRIEVAL_BUILDERS.get(method)
    if retrieval_builder is None:
        raise ValueError(f"Unknown retrieval method: {method}")
    return retrieval_builder(
        user_prompt,
        corpus,
        context_budget_tokens=context_budget_tokens,
    )


def _build_summary_scenario_context(
    *,
    strategy: ContextStrategySpec,
    resources: ScenarioResources,
) -> tuple[str, dict[str, object]]:
    summary_variant = strategy.summary_variant or "no_struct"
    summary_target_ratio = strategy.summary_target_ratio
    if summary_target_ratio is None:
        raise ValueError("Summary scenarios require an explicit summary target ratio.")

    summary_key = build_summary_artifact_key(summary_variant, summary_target_ratio)
    artifact = resources.global_summary_artifacts.get(summary_key)
    if artifact is None:
        raise ValueError(
            f"This scenario requires a precomputed global summary artifact: {summary_key}."
        )

    summary_text = str(artifact.get("summary_text") or "").strip()
    if not summary_text:
        raise ValueError(f"Summary artifact {summary_key} is empty.")

    diagnostics: dict[str, object] = {
        "summary_artifact_key": summary_key,
        "global_summary": dict(artifact.get("diagnostics") or {}),
    }
    return summary_text, diagnostics


def build_scenario_context(
    *,
    spec: ScenarioSpec,
    user_prompt: str,
    context: str | None,
    resources: ScenarioResources,
    context_budget_tokens: int | None,
) -> tuple[str | None, dict[str, object]]:
    """Build the context text and preprocessing diagnostics for one case/scenario pair."""

    strategy = spec.context_strategy
    if strategy.kind == "none":
        return None, {}
    if strategy.kind == "plain":
        return _build_plain_scenario_context(context=context)
    if strategy.kind == "distractors":
        return _build_distractor_scenario_context(
            strategy=strategy,
            context=context,
            resources=resources,
        )
    if strategy.kind == "summary":
        return _build_summary_scenario_context(
            strategy=strategy,
            resources=resources,
        )
    if strategy.kind == "retrieval":
        return _build_retrieval_scenario_context(
            strategy=strategy,
            user_prompt=user_prompt,
            resources=resources,
            context_budget_tokens=context_budget_tokens,
        )
    raise ValueError(f"Unsupported context strategy kind: {strategy.kind}")
