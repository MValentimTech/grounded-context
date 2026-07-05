"""Reusable retrieval-resource preparation for refinement runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Callable

from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.context.retrieval import (
    PreparedRetrievalCorpus,
    prepare_retrieval_corpus,
)
from grounded_context.context.scenarios.distractors import ContextSource
from grounded_context.context.shared.text_blocks import (
    SourceTextBlock,
    build_continuous_corpus_with_spans,
    sanitize_model_facing_context,
)
from grounded_context.execution.records import Case
from grounded_context.scenarios.specs import (
    ScenarioSpec,
    resolve_scenario_sentence_parser_backend,
)

from .candidates import GRAPH_METHOD_NAMES

__all__ = [
    "PreparedRefinementResources",
    "ResourceCacheSummary",
    "prepare_refinement_resources",
]

_PREPARATION_CONFIG_FIELDS = (
    "embedding_model",
    "hard_chunk_tokens",
    "hard_chunk_overlap_tokens",
    "bm25_k1",
    "bm25_b",
    "graph_semantic_weight",
    "graph_relation_weight",
    "graph_entity_weight",
)


@dataclass(frozen=True)
class PreparedRefinementResources:
    """Prepared retrieval resources reused across refinement candidates."""

    ordered_context_sources: tuple[ContextSource, ...]
    corpus_order_diagnostics: dict[str, object]
    retrieval_corpora: dict[str, PreparedRetrievalCorpus]
    retrieval_prepare_diagnostics: dict[str, dict[str, object]]
    retrieval_config: RetrievalConfig


@dataclass(frozen=True)
class ResourceCacheEntry:
    """One reusable preparation entry materialized during refinement."""

    parser_backend: str
    include_graph: bool
    case_count: int
    preparation_config: dict[str, object]


@dataclass
class ResourceCacheSummary:
    """High-level cache accounting for refinement artifact reuse."""

    build_count: int = 0
    reuse_count: int = 0
    entries: list[ResourceCacheEntry] = field(default_factory=list)

    def record_build(
        self,
        *,
        parser_backend: str,
        include_graph: bool,
        case_count: int,
        preparation_config: RetrievalConfig,
    ) -> None:
        self.build_count += 1
        self.entries.append(
            ResourceCacheEntry(
                parser_backend=parser_backend,
                include_graph=include_graph,
                case_count=case_count,
                preparation_config=asdict(preparation_config),
            )
        )

    def record_reuse(self) -> None:
        self.reuse_count += 1

    def to_payload(self) -> dict[str, object]:
        return asdict(self)


def _apply_retrieval_overrides(
    base_config: RetrievalConfig,
    overrides: dict[str, object],
) -> RetrievalConfig:
    """Apply query-time retrieval overrides over one base retrieval config."""

    allowed_fields = set(RetrievalConfig.__dataclass_fields__)
    filtered_overrides = {
        field_name: field_value
        for field_name, field_value in overrides.items()
        if field_name in allowed_fields
    }
    if not filtered_overrides:
        return base_config
    return replace(base_config, **filtered_overrides)


def _build_preparation_retrieval_config(
    retrieval_config: RetrievalConfig,
) -> RetrievalConfig:
    """Project one retrieval config onto the fields that affect corpus preparation."""

    return replace(
        RetrievalConfig(),
        **{
            field_name: getattr(retrieval_config, field_name)
            for field_name in _PREPARATION_CONFIG_FIELDS
        },
    )


def prepare_refinement_resources(
    *,
    cases: list[Case],
    scenario_specs: tuple[ScenarioSpec, ...],
    base_retrieval_config: RetrievalConfig,
    retrieval_overrides: dict[str, object],
    prepared_resource_keys: set[tuple[object, ...]],
    resource_cache_summary: ResourceCacheSummary,
    progress_logger: Callable[[str], None] | None = None,
) -> PreparedRefinementResources:
    """Prepare reusable retrieval corpora for one refinement candidate."""

    retrieval_config = _apply_retrieval_overrides(
        base_retrieval_config,
        retrieval_overrides,
    )
    preparation_config = _build_preparation_retrieval_config(retrieval_config)

    ordered_context_sources: list[ContextSource] = []
    for case in cases:
        sanitized_context = sanitize_model_facing_context(case.context or "")
        if not sanitized_context:
            continue
        ordered_context_sources.append(
            ContextSource(case_id=case.case_id, context=sanitized_context)
        )
    ordered_case_texts = tuple(
        (source.case_id, source.context) for source in ordered_context_sources
    )
    corpus_text, case_text_spans = build_continuous_corpus_with_spans(
        ordered_case_texts
    )
    source_blocks = (
        (SourceTextBlock(title="", text=corpus_text),) if corpus_text else ()
    )
    document_case_ids = tuple(source.case_id for source in ordered_context_sources)

    retrieval_backends = {
        resolve_scenario_sentence_parser_backend(
            spec.context_strategy,
            default_backend="spacyparser",
        )
        for spec in scenario_specs
    }
    case_ids = tuple(case.case_id for case in cases)
    retrieval_corpora: dict[str, PreparedRetrievalCorpus] = {}
    retrieval_prepare_diagnostics: dict[str, dict[str, object]] = {}

    for parser_backend in sorted(retrieval_backends):
        include_graph = any(
            resolve_scenario_sentence_parser_backend(
                spec.context_strategy,
                default_backend="spacyparser",
            )
            == parser_backend
            and (spec.context_strategy.retrieval_method or "") in GRAPH_METHOD_NAMES
            for spec in scenario_specs
        )
        cache_key = (
            parser_backend,
            include_graph,
            preparation_config,
            case_ids,
        )
        cache_reused = cache_key in prepared_resource_keys
        if cache_reused:
            resource_cache_summary.record_reuse()
            if progress_logger is not None:
                progress_logger(
                    "retrieval_prepare "
                    f"parser_backend={parser_backend} include_graph={include_graph} "
                    "reusing_prepared_resources"
                )
        else:
            prepared_resource_keys.add(cache_key)
            resource_cache_summary.record_build(
                parser_backend=parser_backend,
                include_graph=include_graph,
                case_count=len(case_ids),
                preparation_config=preparation_config,
            )
            if progress_logger is not None:
                progress_logger(
                    "retrieval_prepare "
                    f"parser_backend={parser_backend} include_graph={include_graph} "
                    "starting_preparation"
                )

        prepared_corpus = prepare_retrieval_corpus(
            source_blocks,
            preparation_config,
            include_graph=include_graph,
            sentence_parser_backend=parser_backend,
            document_case_ids=document_case_ids,
            case_text_spans=case_text_spans,
            progress_logger=progress_logger,
        )
        retrieval_corpora[parser_backend] = replace(
            prepared_corpus,
            config=retrieval_config,
        )
        retrieval_prepare_diagnostics[parser_backend] = {
            **prepared_corpus.diagnostics,
            "resource_cache": {
                "reused": cache_reused,
                "parser_backend": parser_backend,
                "include_graph": include_graph,
                "case_count": len(case_ids),
            },
        }

    return PreparedRefinementResources(
        ordered_context_sources=tuple(ordered_context_sources),
        corpus_order_diagnostics={
            "case_count": len(cases),
            "case_ids": [case.case_id for case in cases],
        },
        retrieval_corpora=retrieval_corpora,
        retrieval_prepare_diagnostics=retrieval_prepare_diagnostics,
        retrieval_config=retrieval_config,
    )
