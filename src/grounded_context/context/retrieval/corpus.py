"""Prepared retrieval-corpus artifacts and corpus-building logic."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Callable

from grounded_context.config.retrieval import RetrievalConfig, load_retrieval_config
from grounded_context.context.shared.budgeting import BudgetedTextBlock
from grounded_context.context.shared.semantic_models import (
    build_faiss_index,
    get_runtime_snapshot,
    load_sentence_transformer,
    resolve_model_device,
)
from grounded_context.context.shared.sentence_parsing import (
    describe_sentence_parser,
    resolve_sentence_parser_backend,
)
from grounded_context.context.shared.text_blocks import (
    CaseTextSpan,
    SourceTextBlock,
    split_source_blocks_for_modeling,
)

from .chunks import (
    RetrievalChunk,
    build_hard_chunks as _build_hard_chunks,
    build_sentence_chunks as _build_sentence_chunks,
    encode_texts as _encode_texts,
)
from .graph_build import _build_graph_artifacts
from .ranking import _BM25Scorer


@dataclass(frozen=True)
class RetrievedContext:
    """Rendered retrieval output plus diagnostics."""

    context: str
    diagnostics: dict[str, object]


@dataclass(frozen=True)
class PreparedRetrievalCorpus:
    """Reusable retrieval artifacts prepared once for one local or global corpus."""

    source_blocks: tuple[SourceTextBlock, ...]
    sentence_parser_backend: str
    sentence_chunks: tuple[RetrievalChunk, ...]
    hard_chunks: tuple[RetrievalChunk, ...]
    sentence_embeddings: object
    hard_embeddings: object
    sentence_index: object
    hard_index: object
    sentence_bm25: _BM25Scorer
    hard_bm25: _BM25Scorer
    graph_blocks: tuple[object, ...]
    graph_network: object | None
    graph_budget_blocks: dict[str, BudgetedTextBlock]
    diagnostics: dict[str, object]
    config: RetrievalConfig
    document_case_ids: tuple[str, ...] = ()


@lru_cache(maxsize=256)
def prepare_retrieval_corpus(
    source_material: str | tuple[SourceTextBlock, ...],
    config: RetrievalConfig | None = None,
    *,
    include_graph: bool = False,
    sentence_parser_backend: str | None = None,
    document_case_ids: tuple[str, ...] | None = None,
    case_text_spans: tuple[CaseTextSpan, ...] | None = None,
    progress_logger: Callable[[str], None] | None = None,
) -> PreparedRetrievalCorpus:
    """Build reusable retrieval artifacts for one local or global corpus."""

    config = config or load_retrieval_config()
    resolved_parser_backend = resolve_sentence_parser_backend(sentence_parser_backend)
    timings: dict[str, float] = {}
    build_start = perf_counter()
    log_prefix = (
        "retrieval_prepare "
        f"parser_backend={resolved_parser_backend} include_graph={include_graph}"
    )

    if progress_logger is not None:
        progress_logger(f"{log_prefix} building_parser_corpus")

    if isinstance(source_material, str):
        if case_text_spans is not None:
            source_blocks = (SourceTextBlock(title="", text=source_material),)
            context_scope = "global_continuous"
        else:
            source_blocks = split_source_blocks_for_modeling(source_material)
            context_scope = "case_local"
    else:
        source_blocks = tuple(source_material)
        context_scope = "global_continuous" if case_text_spans is not None else "global"

    resolved_document_case_ids = (
        tuple(document_case_ids)
        if document_case_ids is not None
        else tuple("" for _ in source_blocks)
    )
    if case_text_spans is None and len(resolved_document_case_ids) != len(source_blocks):
        raise ValueError(
            "document_case_ids must match the number of source blocks in the retrieval corpus."
        )

    if progress_logger is not None:
        progress_logger(f"{log_prefix} chunking_sentences_and_hard_chunks")
    chunk_start = perf_counter()
    sentence_chunks, long_sentence_split_count = _build_sentence_chunks(
        source_blocks,
        parser_backend=resolved_parser_backend,
        block_case_ids=resolved_document_case_ids if case_text_spans is None else None,
        case_text_spans=case_text_spans,
    )
    hard_chunks = _build_hard_chunks(
        source_blocks,
        chunk_tokens=config.hard_chunk_tokens,
        overlap_tokens=config.hard_chunk_overlap_tokens,
        block_case_ids=resolved_document_case_ids if case_text_spans is None else None,
        case_text_spans=case_text_spans,
    )
    timings["chunking"] = perf_counter() - chunk_start

    if progress_logger is not None:
        progress_logger(f"{log_prefix} encoding_embeddings")
    embedding_start = perf_counter()
    sentence_embeddings = _encode_texts(
        [chunk.text for chunk in sentence_chunks],
        model_name=config.embedding_model,
    )
    hard_embeddings = _encode_texts(
        [chunk.text for chunk in hard_chunks],
        model_name=config.embedding_model,
    )
    timings["embedding"] = perf_counter() - embedding_start

    if progress_logger is not None:
        progress_logger(f"{log_prefix} building_vector_indexes")
    index_start = perf_counter()
    sentence_index = (
        build_faiss_index(sentence_embeddings) if len(sentence_chunks) else None
    )
    hard_index = build_faiss_index(hard_embeddings) if len(hard_chunks) else None
    timings["index_build"] = perf_counter() - index_start

    if progress_logger is not None:
        progress_logger(f"{log_prefix} building_lexical_index")
    lexical_start = perf_counter()
    sentence_bm25 = _BM25Scorer(
        [chunk.lexical_tokens for chunk in sentence_chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    hard_bm25 = _BM25Scorer(
        [chunk.lexical_tokens for chunk in hard_chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    timings["lexical_index"] = perf_counter() - lexical_start

    graph_blocks: tuple[object, ...] = ()
    graph_network = None
    graph_budget_blocks: dict[str, BudgetedTextBlock] = {}
    if include_graph and sentence_chunks:
        if progress_logger is not None:
            progress_logger(f"{log_prefix} building_graph")
        graph_start = perf_counter()
        graph_blocks, graph_network, graph_budget_blocks = _build_graph_artifacts(
            sentence_chunks,
            config=config,
        )
        timings["graph_build"] = perf_counter() - graph_start

    timings["total"] = perf_counter() - build_start
    if progress_logger is not None:
        progress_logger(
            f"{log_prefix} preparation_done "
            f"chunking_s={timings.get('chunking', 0.0):.2f} "
            f"embedding_s={timings.get('embedding', 0.0):.2f} "
            f"graph_s={timings.get('graph_build', 0.0):.2f} "
            f"total_s={timings.get('total', 0.0):.2f}"
        )

    model = load_sentence_transformer(config.embedding_model)
    diagnostics = {
        "runtime": {
            "accelerator": get_runtime_snapshot(),
            "embedding_model": config.embedding_model,
            "embedding_device": resolve_model_device(model),
            "sentence_parser": describe_sentence_parser(resolved_parser_backend),
        },
        "counts": {
            "source_blocks": len(source_blocks),
            "source_case_count": len(resolved_document_case_ids),
            "sentence_chunks": len(sentence_chunks),
            "hard_chunks": len(hard_chunks),
            "graph_blocks": len(graph_blocks),
            "long_sentence_split_count": long_sentence_split_count,
        },
        "context_scope": context_scope,
        "graph_enabled": include_graph,
        "timings_s": timings,
    }

    return PreparedRetrievalCorpus(
        source_blocks=source_blocks,
        sentence_parser_backend=resolved_parser_backend,
        sentence_chunks=sentence_chunks,
        hard_chunks=hard_chunks,
        sentence_embeddings=sentence_embeddings,
        hard_embeddings=hard_embeddings,
        sentence_index=sentence_index,
        hard_index=hard_index,
        sentence_bm25=sentence_bm25,
        hard_bm25=hard_bm25,
        graph_blocks=graph_blocks,
        graph_network=graph_network,
        graph_budget_blocks=graph_budget_blocks,
        diagnostics=diagnostics,
        config=config,
        document_case_ids=resolved_document_case_ids,
    )
