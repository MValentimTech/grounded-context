"""Prepare reusable retrieval, structured-context, and summary resources."""

from __future__ import annotations

from dataclasses import dataclass, replace

from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.config.runtime import RuntimeConfig
from grounded_context.config.structured_context import StructuringConfig
from grounded_context.context.retrieval import (
    PreparedRetrievalCorpus,
    prepare_retrieval_corpus,
)
from grounded_context.context.scenarios.distractors import ContextSource
from grounded_context.context.shared.text_blocks import (
    CaseTextSpan,
    SourceTextBlock,
    approximate_token_count,
    build_continuous_corpus_with_spans,
    sanitize_model_facing_context,
)
from grounded_context.context.structure import (
    StructuredContextBlock,
    get_context_engine,
    render_structured_block,
    render_structured_blocks,
    structure_context_with_diagnostics,
)
from grounded_context.context.structure.summarization import (
    build_global_summary_with_diagnostics,
)
from grounded_context.execution.records import Case
from grounded_context.execution.resource_store import (
    load_prepared_retrieval_corpus,
    load_prepared_structured_case,
    load_prepared_summary_artifact,
    store_prepared_retrieval_corpus,
    store_prepared_structured_case,
    store_prepared_summary_artifact,
)
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.inference.shared import ChatClient
from grounded_context.scenarios.specs import (
    ScenarioSpec,
    build_summary_artifact_key,
    resolve_summary_source_variant,
    resolve_scenario_sentence_parser_backend,
)


_GRAPH_RETRIEVAL_METHOD_NAMES = frozenset(
    {
        "semantic_logical_graph_retrieval",
        "hybrid_semantic_logical_graph_retrieval",
    }
)

_SUMMARY_VARIANT_BUILD_ORDER = {
    "no_struct": 0,
    "pre_struct": 1,
    "post_struct": 2,
    "pre_post_struct": 3,
}


@dataclass(frozen=True)
class GlobalSummaryArtifactSpec:
    """One reusable global-summary artifact required by the selected scenarios."""

    summary_variant: str
    source_variant: str
    artifact_key: str
    target_ratio: float


def _build_global_corpus_material(
    ordered_context_sources: tuple[ContextSource, ...],
) -> tuple[tuple[SourceTextBlock, ...], tuple[str, ...], tuple[CaseTextSpan, ...]]:
    ordered_case_texts = tuple(
        (source.case_id, source.context.strip())
        for source in ordered_context_sources
        if source.context.strip()
    )
    corpus_text, case_text_spans = build_continuous_corpus_with_spans(ordered_case_texts)
    source_blocks = ((SourceTextBlock(title="", text=corpus_text),) if corpus_text else ())
    ordered_case_ids = tuple(case_id for case_id, _ in ordered_case_texts)
    return source_blocks, ordered_case_ids, case_text_spans


def _requires_structured_case_resources(
    scenario_specs: tuple[ScenarioSpec, ...],
) -> bool:
    for spec in scenario_specs:
        strategy = spec.context_strategy
        if strategy.kind == "distractors" and strategy.structured:
            return True
        if strategy.kind != "summary":
            continue
        summary_variant = strategy.summary_variant or "no_struct"
        if summary_variant in {"pre_struct", "pre_post_struct"}:
            return True
    return False

def _prepare_global_retrieval_corpus(
    *,
    ordered_context_sources: tuple[ContextSource, ...],
    retrieval_config: RetrievalConfig,
    include_graph: bool,
    sentence_parser_backend: str,
) -> PreparedRetrievalCorpus:
    source_blocks, ordered_case_ids, case_text_spans = _build_global_corpus_material(
        ordered_context_sources
    )
    if not source_blocks:
        raise ValueError(
            "This run requires retrieval resources, but the ordered experiment corpus is empty."
        )

    stored_corpus = load_prepared_retrieval_corpus(
        source_blocks=source_blocks,
        document_case_ids=ordered_case_ids,
        retrieval_config=retrieval_config,
        sentence_parser_backend=sentence_parser_backend,
        include_graph=include_graph,
    )
    if stored_corpus is not None:
        prepared_corpus, artifact_path = stored_corpus
        return replace(
            prepared_corpus,
            diagnostics={
                **prepared_corpus.diagnostics,
                "prepared_resource_store": {
                    "reused": True,
                    "path": str(artifact_path),
                },
            },
        )

    prepared_corpus = prepare_retrieval_corpus(
        source_blocks,
        retrieval_config,
        include_graph=include_graph,
        sentence_parser_backend=sentence_parser_backend,
        document_case_ids=ordered_case_ids,
        case_text_spans=case_text_spans,
    )
    artifact_path = store_prepared_retrieval_corpus(
        prepared_corpus=prepared_corpus,
        include_graph=include_graph,
    )
    return replace(
        prepared_corpus,
        diagnostics={
            **prepared_corpus.diagnostics,
            "prepared_resource_store": {
                "reused": False,
                "path": str(artifact_path),
            },
        },
    )

def _prepare_global_summary_artifact(
    *,
    ordered_context_sources: tuple[ContextSource, ...],
    retrieval_corpora: dict[str, PreparedRetrievalCorpus],
    default_sentence_parser_backend: str,
    summary_client: ChatClient,
    summary_provider: str,
    summary_model: str,
    summary_keep_alive: str | None,
    summary_variant: str,
    target_ratio: float,
) -> tuple[str, dict[str, object]]:
    source_blocks, _, _ = _build_global_corpus_material(ordered_context_sources)
    corpus_text = source_blocks[0].text if source_blocks else ""
    if summary_variant == "pre_struct":
        retrieval_corpus = retrieval_corpora.get(default_sentence_parser_backend)
        if retrieval_corpus is None or not retrieval_corpus.graph_blocks:
            raise ValueError(
                "This run requires global structured sentence blocks for the pre_struct summary variant."
            )
        source_units = [
            render_structured_block(block)
            for block in retrieval_corpus.graph_blocks
        ]
        corpus_text = render_structured_blocks(retrieval_corpus.graph_blocks)
    else:
        source_units = None
    if not corpus_text:
        raise ValueError(
            "This run requires global summary artifacts, but the ordered experiment corpus is empty."
        )

    stored_artifact = load_prepared_summary_artifact(
        ordered_case_ids=tuple(source.case_id for source in ordered_context_sources),
        source_text=corpus_text,
        artifact_key=build_summary_artifact_key(summary_variant, target_ratio),
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    if stored_artifact is not None:
        artifact, artifact_path = stored_artifact
        diagnostics = {
            **dict(artifact.get("diagnostics") or {}),
            "prepared_resource_store": {
                "reused": True,
                "path": str(artifact_path),
            },
        }
        return str(artifact.get("summary_text") or ""), diagnostics

    summary_text, diagnostics = build_global_summary_with_diagnostics(
        corpus_text,
        client=summary_client,
        provider=summary_provider,
        model=summary_model,
        target_ratio=target_ratio,
        keep_alive=summary_keep_alive,
        input_is_structured=(summary_variant == "pre_struct"),
        source_units=source_units,
    )
    diagnostics = {
        **diagnostics,
        "summary_variant": summary_variant,
        "summary_artifact_key": build_summary_artifact_key(summary_variant, target_ratio),
        "source_case_count": len(ordered_context_sources),
        "source_case_ids": [source.case_id for source in ordered_context_sources],
        "source_token_estimate": approximate_token_count(corpus_text),
    }
    artifact_path = store_prepared_summary_artifact(
        ordered_case_ids=tuple(source.case_id for source in ordered_context_sources),
        source_text=corpus_text,
        artifact_key=build_summary_artifact_key(summary_variant, target_ratio),
        summary_provider=summary_provider,
        summary_model=summary_model,
        summary_text=summary_text,
        diagnostics=diagnostics,
    )
    diagnostics = {
        **diagnostics,
        "prepared_resource_store": {
            "reused": False,
            "path": str(artifact_path),
        },
    }
    return summary_text, diagnostics

def _prepare_post_structured_summary_artifact(
    *,
    ordered_context_sources: tuple[ContextSource, ...],
    artifact_key: str,
    source_artifact_key: str,
    source_artifact: dict[str, object],
    summary_provider: str,
    summary_model: str,
) -> tuple[str, dict[str, object]]:
    summary_text = str(source_artifact.get("summary_text") or "").strip()
    if not summary_text:
        raise ValueError(f"Summary artifact {source_artifact_key} is empty.")

    stored_artifact = load_prepared_summary_artifact(
        ordered_case_ids=tuple(source.case_id for source in ordered_context_sources),
        source_text=summary_text,
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
    )
    if stored_artifact is not None:
        artifact, artifact_path = stored_artifact
        diagnostics = {
            **dict(artifact.get("diagnostics") or {}),
            "prepared_resource_store": {
                "reused": True,
                "path": str(artifact_path),
            },
        }
        return str(artifact.get("summary_text") or ""), diagnostics

    structured_summary_text, post_structuring_diagnostics = (
        structure_context_with_diagnostics(summary_text)
    )
    source_diagnostics = dict(source_artifact.get("diagnostics") or {})
    timings = dict(source_diagnostics.get("timings_s") or {})
    post_structuring_total = (
        (post_structuring_diagnostics.get("timings_s") or {}).get("total")
        if isinstance(post_structuring_diagnostics, dict)
        else None
    )
    if post_structuring_total is not None:
        timings["post_structuring"] = post_structuring_total
    if timings:
        timings["total"] = sum(
            value for value in timings.values() if isinstance(value, (int, float))
        )

    diagnostics = {
        **source_diagnostics,
        "summary_variant": artifact_key.split("_comp_")[0],
        "summary_artifact_key": artifact_key,
        "source_summary_artifact_key": source_artifact_key,
        "summary_input_mode": "post_structured_summary_artifact",
        "post_structuring": post_structuring_diagnostics,
        "timings_s": timings,
    }
    artifact_path = store_prepared_summary_artifact(
        ordered_case_ids=tuple(source.case_id for source in ordered_context_sources),
        source_text=summary_text,
        artifact_key=artifact_key,
        summary_provider=summary_provider,
        summary_model=summary_model,
        summary_text=structured_summary_text,
        diagnostics=diagnostics,
    )
    diagnostics = {
        **diagnostics,
        "prepared_resource_store": {
            "reused": False,
            "path": str(artifact_path),
        },
    }
    return structured_summary_text, diagnostics

def resolve_provider_context_window_limit(
    *,
    client: ChatClient,
    runtime_config: RuntimeConfig,
    configured_limit: int,
) -> tuple[int, str]:
    """Resolve the effective provider context-window limit for one run."""

    try:
        model_info = client.show_model(runtime_config.generator_model)
    except Exception:
        return configured_limit, "configured_limit_on_probe_error"

    reported_context_window = model_info.context_window
    if reported_context_window is None:
        return configured_limit, "configured_limit_missing_provider_value"
    return max(1, int(reported_context_window)), "provider_reported"

def build_ordered_context_sources(
    cases: tuple[Case, ...],
) -> tuple[tuple[ContextSource, ...], int]:
    """Build the ordered shared corpus sources and track the largest useful context."""

    ordered_context_sources: list[ContextSource] = []
    max_case_context_tokens = 0

    for case in cases:
        sanitized_context = sanitize_model_facing_context(case.context or "")
        if not sanitized_context:
            continue
        max_case_context_tokens = max(
            max_case_context_tokens,
            approximate_token_count(sanitized_context),
        )
        ordered_context_sources.append(
            ContextSource(
                case_id=case.case_id,
                context=sanitized_context,
            )
        )

    return tuple(ordered_context_sources), max_case_context_tokens

def prepare_structured_case_resources(
    *,
    cases: tuple[Case, ...],
    structuring_config: StructuringConfig,
    scenario_specs: tuple[ScenarioSpec, ...],
) -> tuple[
    dict[str, tuple[StructuredContextBlock, ...]],
    dict[str, dict[str, object]],
]:
    """Prepare reusable structured sentence blocks for cases that need them."""

    if not _requires_structured_case_resources(scenario_specs):
        return {}, {}

    engine = get_context_engine()
    structured_case_blocks: dict[str, tuple[StructuredContextBlock, ...]] = {}
    structured_prepare_diagnostics: dict[str, dict[str, object]] = {}

    for case in cases:
        sanitized_context = sanitize_model_facing_context(case.context or "")
        if not sanitized_context:
            continue

        stored_case = load_prepared_structured_case(
            case=case,
            config=structuring_config,
        )
        if stored_case is not None:
            blocks, diagnostics, artifact_path = stored_case
            structured_case_blocks[case.case_id] = blocks
            structured_prepare_diagnostics[case.case_id] = {
                **diagnostics,
                "prepared_resource_store": {
                    "reused": True,
                    "path": str(artifact_path),
                },
            }
            continue

        blocks, diagnostics = engine.annotate_context_with_diagnostics(sanitized_context)
        artifact_path = store_prepared_structured_case(
            case=case,
            config=structuring_config,
            blocks=blocks,
            diagnostics=diagnostics,
        )
        structured_case_blocks[case.case_id] = blocks
        structured_prepare_diagnostics[case.case_id] = {
            **diagnostics,
            "prepared_resource_store": {
                "reused": False,
                "path": str(artifact_path),
            },
        }

    return structured_case_blocks, structured_prepare_diagnostics

def build_global_summary_artifact_specs(
    scenario_specs: tuple[ScenarioSpec, ...],
) -> tuple[GlobalSummaryArtifactSpec, ...]:
    """List the reusable global summaries required by the selected scenarios."""

    artifact_specs: set[GlobalSummaryArtifactSpec] = set()
    for spec in scenario_specs:
        strategy = spec.context_strategy
        if strategy.kind != "summary":
            continue
        summary_variant = strategy.summary_variant or "no_struct"
        target_ratio = strategy.summary_target_ratio
        if target_ratio is None:
            continue
        artifact_specs.add(
            GlobalSummaryArtifactSpec(
                summary_variant=summary_variant,
                source_variant=resolve_summary_source_variant(summary_variant),
                artifact_key=build_summary_artifact_key(summary_variant, target_ratio),
                target_ratio=target_ratio,
            )
        )
    return tuple(
        sorted(
            artifact_specs,
            key=lambda item: (
                int(round(item.target_ratio * 100)),
                _SUMMARY_VARIANT_BUILD_ORDER[item.summary_variant],
            ),
        )
    )

def prepare_retrieval_resources(
    *,
    retrieval_specs: tuple[ScenarioSpec, ...],
    summary_artifact_specs: tuple[GlobalSummaryArtifactSpec, ...],
    retrieval_config: RetrievalConfig,
    ordered_context_sources: tuple[ContextSource, ...],
    default_sentence_parser_backend: str,
) -> tuple[
    dict[str, PreparedRetrievalCorpus],
    dict[str, dict[str, object]],
]:
    """Prepare the retrieval corpora required by the selected scenarios."""

    retrieval_corpora: dict[str, PreparedRetrievalCorpus] = {}
    retrieval_prepare_diagnostics: dict[str, dict[str, object]] = {}
    summary_requires_pre_struct = any(
        spec.source_variant == "pre_struct" for spec in summary_artifact_specs
    )
    if not retrieval_specs and not summary_requires_pre_struct:
        return retrieval_corpora, retrieval_prepare_diagnostics

    retrieval_backends = {
        resolve_scenario_sentence_parser_backend(
            spec.context_strategy,
            default_backend=default_sentence_parser_backend,
        )
        for spec in retrieval_specs
    }
    if summary_requires_pre_struct:
        retrieval_backends.add(default_sentence_parser_backend)

    for sentence_parser_backend in sorted(retrieval_backends):
        include_graph_retrieval = any(
            resolve_scenario_sentence_parser_backend(
                spec.context_strategy,
                default_backend=default_sentence_parser_backend,
            )
            == sentence_parser_backend
            and spec.context_strategy.retrieval_method in _GRAPH_RETRIEVAL_METHOD_NAMES
            for spec in retrieval_specs
        )
        include_graph_retrieval = include_graph_retrieval or (
            summary_requires_pre_struct
            and sentence_parser_backend == default_sentence_parser_backend
        )
        retrieval_corpus = _prepare_global_retrieval_corpus(
            ordered_context_sources=ordered_context_sources,
            retrieval_config=retrieval_config,
            include_graph=include_graph_retrieval,
            sentence_parser_backend=sentence_parser_backend,
        )
        retrieval_corpora[sentence_parser_backend] = retrieval_corpus
        retrieval_prepare_diagnostics[sentence_parser_backend] = retrieval_corpus.diagnostics

    return retrieval_corpora, retrieval_prepare_diagnostics

def prepare_global_summary_artifacts(
    *,
    summary_artifact_specs: tuple[GlobalSummaryArtifactSpec, ...],
    ordered_context_sources: tuple[ContextSource, ...],
    retrieval_corpora: dict[str, PreparedRetrievalCorpus],
    default_sentence_parser_backend: str,
    frozen_global_summary_artifacts: dict[str, dict[str, object]] | None,
    client: ChatClient,
    runtime_config: RuntimeConfig,
) -> dict[str, dict[str, object]]:
    """Prepare the reusable global summaries required by the selected scenarios."""

    global_summary_artifacts: dict[str, dict[str, object]] = {}

    if frozen_global_summary_artifacts is not None:
        for artifact_key, artifact in frozen_global_summary_artifacts.items():
            diagnostics = {
                **dict(artifact.get("diagnostics") or {}),
                "reused_from_frozen_artifact": True,
            }
            global_summary_artifacts[artifact_key] = {
                "summary_text": str(artifact.get("summary_text") or ""),
                "diagnostics": diagnostics,
            }
        return global_summary_artifacts

    if not summary_artifact_specs:
        return global_summary_artifacts

    summary_provider = runtime_config.summary_execution_provider
    summary_model = runtime_config.summary_model
    summary_keep_alive = runtime_config.summary_keep_alive
    summary_client = (
        client
        if summary_provider == runtime_config.llm_provider
        else build_chat_client(
            runtime_config,
            provider=summary_provider,
            timeout_s=runtime_config.request_timeout_s,
        )
    )
    if runtime_config.summary_prewarm:
        summary_client.warm_model(
            model=summary_model,
            keep_alive=summary_keep_alive,
        )

    for summary_artifact_spec in summary_artifact_specs:
        print(
            "[resources] summary_artifact "
            f"start key={summary_artifact_spec.artifact_key} "
            f"variant={summary_artifact_spec.summary_variant} "
            f"ratio={summary_artifact_spec.target_ratio:.2f}",
            flush=True,
        )
        try:
            if (
                summary_artifact_spec.summary_variant
                == summary_artifact_spec.source_variant
            ):
                summary_text, diagnostics = _prepare_global_summary_artifact(
                    ordered_context_sources=ordered_context_sources,
                    retrieval_corpora=retrieval_corpora,
                    default_sentence_parser_backend=default_sentence_parser_backend,
                    summary_client=summary_client,
                    summary_provider=summary_provider,
                    summary_model=summary_model,
                    summary_keep_alive=summary_keep_alive,
                    summary_variant=summary_artifact_spec.summary_variant,
                    target_ratio=summary_artifact_spec.target_ratio,
                )
            else:
                source_artifact_key = build_summary_artifact_key(
                    summary_artifact_spec.source_variant,
                    summary_artifact_spec.target_ratio,
                )
                source_artifact = global_summary_artifacts.get(source_artifact_key)
                if source_artifact is None:
                    raise ValueError(
                        "This run requires a base global summary artifact before "
                        f"deriving {summary_artifact_spec.artifact_key}: "
                        f"missing {source_artifact_key}."
                    )
                summary_text, diagnostics = _prepare_post_structured_summary_artifact(
                    ordered_context_sources=ordered_context_sources,
                    artifact_key=summary_artifact_spec.artifact_key,
                    source_artifact_key=source_artifact_key,
                    source_artifact=source_artifact,
                    summary_provider=summary_provider,
                    summary_model=summary_model,
                )
        except Exception as error:
            print(
                "[resources] summary_artifact "
                f"failed key={summary_artifact_spec.artifact_key} "
                f"variant={summary_artifact_spec.summary_variant} "
                f"error={type(error).__name__}: {error}",
                flush=True,
            )
            raise
        global_summary_artifacts[summary_artifact_spec.artifact_key] = {
            "summary_text": summary_text,
            "diagnostics": {
                **diagnostics,
                "reused_from_frozen_artifact": False,
            },
        }
        prepared_resource_store = diagnostics.get("prepared_resource_store") or {}
        summary_status = diagnostics.get("summary_status") or "unknown"
        summary_stop_reason = diagnostics.get("summary_stop_reason") or "unknown"
        print(
            "[resources] summary_artifact "
            f"done key={summary_artifact_spec.artifact_key} "
            f"status={summary_status} stop={summary_stop_reason} "
            f"reused={prepared_resource_store.get('reused')}",
            flush=True,
        )

    return global_summary_artifacts
