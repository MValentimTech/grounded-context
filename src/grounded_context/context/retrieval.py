"""Shared retrieval infrastructure for RAG experiment variants."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from time import perf_counter

from grounded_context.context.budgeting import (
    BudgetedTextBlock,
    build_budgeted_block,
    pack_ranked_blocks,
)
from grounded_context.context.schema import ContextRelation, StructuredContextBlock
from grounded_context.context.structure import get_context_engine, render_structured_blocks
from grounded_context.prompts.base import build_titled_block
from grounded_context.runtime.semantic_runtime import (
    build_faiss_index,
    get_runtime_snapshot,
    load_sentence_transformer,
    resolve_model_device,
)
from grounded_context.context.text_blocks import (
    SourceTextBlock,
    approximate_token_count,
    lexical_tokens,
    split_into_sentences,
    split_source_blocks,
)


DEFAULT_RETRIEVAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_HARD_CHUNK_TOKENS = 120
DEFAULT_HARD_CHUNK_OVERLAP_TOKENS = 24
DEFAULT_SENTENCE_NEIGHBOR_WINDOW = 1
DEFAULT_RETRIEVAL_TOP_K = 4
DEFAULT_HYBRID_CANDIDATE_POOL = 12
DEFAULT_HYBRID_SEMANTIC_WEIGHT = 0.8
DEFAULT_HYBRID_LEXICAL_WEIGHT = 0.2
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_GRAPH_SEED_LIMIT = 4
DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD = 0.72
DEFAULT_GRAPH_STRONG_PATH_THRESHOLD = 0.6
DEFAULT_GRAPH_HOP_DECAY = 0.85

# Edge weighting stays simple on purpose: semantic relevance still leads, but
# logical relations and entity overlap can lift graph neighbors above raw
# cosine similarity when the connection is meaningfully grounded.
GRAPH_SEMANTIC_WEIGHT = 0.45
GRAPH_RELATION_WEIGHT = 0.45
GRAPH_ENTITY_WEIGHT = 0.10
GRAPH_TWO_HOP_RELATIONS = frozenset(
    {"SUPPORTS", "EVIDENCE_FROM", "CAUSE_FROM", "CONDITION_WITH", "CORROBORATES"}
)


@dataclass(frozen=True)
class RetrievalConfig:
    embedding_model: str = DEFAULT_RETRIEVAL_EMBEDDING_MODEL
    hard_chunk_tokens: int = DEFAULT_HARD_CHUNK_TOKENS
    hard_chunk_overlap_tokens: int = DEFAULT_HARD_CHUNK_OVERLAP_TOKENS
    sentence_neighbor_window: int = DEFAULT_SENTENCE_NEIGHBOR_WINDOW
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K
    hybrid_candidate_pool: int = DEFAULT_HYBRID_CANDIDATE_POOL
    hybrid_semantic_weight: float = DEFAULT_HYBRID_SEMANTIC_WEIGHT
    hybrid_lexical_weight: float = DEFAULT_HYBRID_LEXICAL_WEIGHT
    bm25_k1: float = DEFAULT_BM25_K1
    bm25_b: float = DEFAULT_BM25_B
    graph_seed_limit: int = DEFAULT_GRAPH_SEED_LIMIT
    graph_strong_edge_threshold: float = DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD
    graph_strong_path_threshold: float = DEFAULT_GRAPH_STRONG_PATH_THRESHOLD
    graph_hop_decay: float = DEFAULT_GRAPH_HOP_DECAY


@dataclass(frozen=True)
class RetrievalChunk:
    chunk_id: str
    source_index: int
    source_title: str
    text: str
    token_count: int
    sentence_start: int
    sentence_end: int
    case_id: str | None = None
    source_id: str | None = None


@dataclass(frozen=True)
class ScoredChunk:
    chunk: RetrievalChunk
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    final_score: float = 0.0


@dataclass(frozen=True)
class GraphEdge:
    source_block_id: str
    target_block_id: str
    semantic_score: float = 0.0
    relation_confidence: float = 0.0
    entity_overlap: float = 0.0
    relation_labels: tuple[str, ...] = ()
    strength: float = 0.0


@dataclass(frozen=True)
class GraphRankedBlock:
    block_id: str
    final_score: float
    depth: int
    parent_block_id: str | None = None
    semantic_score: float = 0.0
    relation_score: float = 0.0
    entity_score: float = 0.0
    path_strength: float | None = None
    via_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class RetrievedContext:
    context: str
    diagnostics: dict[str, object]


@dataclass(frozen=True)
class PreparedRetrievalCorpus:
    source_blocks: tuple[SourceTextBlock, ...]
    source_chunks: tuple[RetrievalChunk, ...]
    sentence_chunks: tuple[RetrievalChunk, ...]
    hard_chunks: tuple[RetrievalChunk, ...]
    source_embeddings: object
    sentence_embeddings: object
    hard_embeddings: object
    source_index: object
    sentence_index: object
    hard_index: object
    source_bm25: "_BM25Scorer"
    sentence_bm25: "_BM25Scorer"
    graph_blocks: tuple[StructuredContextBlock, ...]
    graph_edges: dict[str, tuple[GraphEdge, ...]]
    graph_budget_blocks: dict[str, BudgetedTextBlock]
    diagnostics: dict[str, object]
    config: RetrievalConfig


def load_retrieval_config() -> RetrievalConfig:
    """Load retrieval defaults from environment variables."""

    return RetrievalConfig(
        embedding_model=os.getenv(
            "RETRIEVAL_EMBEDDING_MODEL",
            DEFAULT_RETRIEVAL_EMBEDDING_MODEL,
        ),
        hard_chunk_tokens=int(
            os.getenv("RETRIEVAL_HARD_CHUNK_TOKENS", str(DEFAULT_HARD_CHUNK_TOKENS))
        ),
        hard_chunk_overlap_tokens=int(
            os.getenv(
                "RETRIEVAL_HARD_CHUNK_OVERLAP_TOKENS",
                str(DEFAULT_HARD_CHUNK_OVERLAP_TOKENS),
            )
        ),
        sentence_neighbor_window=int(
            os.getenv(
                "RETRIEVAL_SENTENCE_NEIGHBOR_WINDOW",
                str(DEFAULT_SENTENCE_NEIGHBOR_WINDOW),
            )
        ),
        retrieval_top_k=int(
            os.getenv("RETRIEVAL_TOP_K", str(DEFAULT_RETRIEVAL_TOP_K))
        ),
        hybrid_candidate_pool=int(
            os.getenv(
                "RETRIEVAL_HYBRID_CANDIDATE_POOL",
                str(DEFAULT_HYBRID_CANDIDATE_POOL),
            )
        ),
        hybrid_semantic_weight=float(
            os.getenv(
                "RETRIEVAL_HYBRID_SEMANTIC_WEIGHT",
                str(DEFAULT_HYBRID_SEMANTIC_WEIGHT),
            )
        ),
        hybrid_lexical_weight=float(
            os.getenv(
                "RETRIEVAL_HYBRID_LEXICAL_WEIGHT",
                str(DEFAULT_HYBRID_LEXICAL_WEIGHT),
            )
        ),
        bm25_k1=float(os.getenv("RETRIEVAL_BM25_K1", str(DEFAULT_BM25_K1))),
        bm25_b=float(os.getenv("RETRIEVAL_BM25_B", str(DEFAULT_BM25_B))),
        graph_seed_limit=int(
            os.getenv("RETRIEVAL_GRAPH_SEED_LIMIT", str(DEFAULT_GRAPH_SEED_LIMIT))
        ),
        graph_strong_edge_threshold=float(
            os.getenv(
                "RETRIEVAL_GRAPH_STRONG_EDGE_THRESHOLD",
                str(DEFAULT_GRAPH_STRONG_EDGE_THRESHOLD),
            )
        ),
        graph_strong_path_threshold=float(
            os.getenv(
                "RETRIEVAL_GRAPH_STRONG_PATH_THRESHOLD",
                str(DEFAULT_GRAPH_STRONG_PATH_THRESHOLD),
            )
        ),
        graph_hop_decay=float(
            os.getenv("RETRIEVAL_GRAPH_HOP_DECAY", str(DEFAULT_GRAPH_HOP_DECAY))
        ),
    )


@lru_cache(maxsize=256)
def prepare_retrieval_corpus(
    source_material: str | tuple[SourceTextBlock, ...],
    config: RetrievalConfig | None = None,
    include_graph: bool = False,
) -> PreparedRetrievalCorpus:
    """Build reusable retrieval artifacts for one local or global corpus."""

    config = config or load_retrieval_config()
    timings: dict[str, float] = {}
    build_start = perf_counter()

    if isinstance(source_material, str):
        source_blocks = split_source_blocks(source_material)
        context_scope = "case_local"
    else:
        source_blocks = tuple(source_material)
        context_scope = "global"

    chunk_start = perf_counter()
    source_chunks = _build_source_chunks(source_blocks)
    sentence_chunks = _build_sentence_chunks(source_blocks)
    hard_chunks = _build_hard_chunks(
        source_blocks,
        chunk_tokens=config.hard_chunk_tokens,
        overlap_tokens=config.hard_chunk_overlap_tokens,
    )
    timings["chunking"] = perf_counter() - chunk_start

    embedding_start = perf_counter()
    source_embeddings = _encode_texts(
        [chunk.text for chunk in source_chunks],
        model_name=config.embedding_model,
    )
    sentence_embeddings = _encode_texts(
        [chunk.text for chunk in sentence_chunks],
        model_name=config.embedding_model,
    )
    hard_embeddings = _encode_texts(
        [chunk.text for chunk in hard_chunks],
        model_name=config.embedding_model,
    )
    timings["embedding"] = perf_counter() - embedding_start

    index_start = perf_counter()
    source_index = build_faiss_index(source_embeddings) if len(source_chunks) else None
    sentence_index = build_faiss_index(sentence_embeddings) if len(sentence_chunks) else None
    hard_index = build_faiss_index(hard_embeddings) if len(hard_chunks) else None
    timings["index_build"] = perf_counter() - index_start

    lexical_start = perf_counter()
    source_bm25 = _BM25Scorer(
        [lexical_tokens(chunk.text) for chunk in source_chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    sentence_bm25 = _BM25Scorer(
        [lexical_tokens(chunk.text) for chunk in sentence_chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    timings["lexical_index"] = perf_counter() - lexical_start

    graph_blocks: tuple[StructuredContextBlock, ...] = ()
    graph_edges: dict[str, tuple[GraphEdge, ...]] = {}
    graph_budget_blocks: dict[str, BudgetedTextBlock] = {}
    if include_graph and source_chunks:
        graph_start = perf_counter()
        graph_blocks, graph_edges, graph_budget_blocks = _build_graph_artifacts(
            source_chunks
        )
        timings["graph_build"] = perf_counter() - graph_start

    timings["total"] = perf_counter() - build_start

    model = load_sentence_transformer(config.embedding_model)
    diagnostics = {
        "runtime": {
            "accelerator": get_runtime_snapshot(),
            "embedding_model": config.embedding_model,
            "embedding_device": resolve_model_device(model),
        },
        "counts": {
            "source_blocks": len(source_blocks),
            "source_chunks": len(source_chunks),
            "sentence_chunks": len(sentence_chunks),
            "hard_chunks": len(hard_chunks),
            "graph_blocks": len(graph_blocks),
        },
        "context_scope": context_scope,
        "graph_enabled": include_graph,
        "timings_s": timings,
    }

    return PreparedRetrievalCorpus(
        source_blocks=source_blocks,
        source_chunks=source_chunks,
        sentence_chunks=sentence_chunks,
        hard_chunks=hard_chunks,
        source_embeddings=source_embeddings,
        sentence_embeddings=sentence_embeddings,
        hard_embeddings=hard_embeddings,
        source_index=source_index,
        sentence_index=sentence_index,
        hard_index=hard_index,
        source_bm25=source_bm25,
        sentence_bm25=sentence_bm25,
        graph_blocks=graph_blocks,
        graph_edges=graph_edges,
        graph_budget_blocks=graph_budget_blocks,
        diagnostics=diagnostics,
        config=config,
    )


def retrieve_semantic_hard_chunks(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run dense retrieval over hard chunks only."""

    timings: dict[str, float] = {}
    query_start = perf_counter()
    query_embedding = _encode_query(question, model_name=corpus.config.embedding_model)
    timings["query_embedding"] = perf_counter() - query_start

    search_start = perf_counter()
    ranked_chunks = _semantic_rank(
        query_embedding=query_embedding,
        index=corpus.hard_index,
        chunks=corpus.hard_chunks,
        limit=corpus.config.retrieval_top_k,
    )
    timings["semantic_search"] = perf_counter() - search_start

    packing_start = perf_counter()
    packed_chunks = _pack_ranked_chunks(ranked_chunks, budget_tokens=context_budget_tokens)
    timings["packing"] = perf_counter() - packing_start

    render_start = perf_counter()
    rendered = _render_ranked_chunks(packed_chunks)
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return RetrievedContext(
        context=rendered,
        diagnostics={
            "method": "semantic_hard_chunks",
            "runtime": corpus.diagnostics["runtime"],
            "counts": {
                **corpus.diagnostics["counts"],
                "selected_blocks": len(packed_chunks),
            },
            "selected_chunk_ids": [item.chunk.chunk_id for item in packed_chunks],
            "context_budget_tokens": context_budget_tokens,
            "timings_s": timings,
        },
    )


def retrieve_semantic_sentence_neighbors(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run dense retrieval over sentence seeds and expand locally."""

    timings: dict[str, float] = {}
    query_start = perf_counter()
    query_embedding = _encode_query(question, model_name=corpus.config.embedding_model)
    timings["query_embedding"] = perf_counter() - query_start

    search_start = perf_counter()
    seed_chunks = _semantic_rank(
        query_embedding=query_embedding,
        index=corpus.sentence_index,
        chunks=corpus.sentence_chunks,
        limit=corpus.config.retrieval_top_k,
    )
    timings["semantic_search"] = perf_counter() - search_start

    expand_start = perf_counter()
    expanded_chunks = _expand_sentence_windows(
        seed_chunks,
        sentence_chunks=corpus.sentence_chunks,
        window_size=corpus.config.sentence_neighbor_window,
        limit=corpus.config.retrieval_top_k,
    )
    timings["window_expansion"] = perf_counter() - expand_start

    packing_start = perf_counter()
    packed_chunks = _pack_ranked_chunks(expanded_chunks, budget_tokens=context_budget_tokens)
    timings["packing"] = perf_counter() - packing_start

    render_start = perf_counter()
    rendered = _render_ranked_chunks(packed_chunks)
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return RetrievedContext(
        context=rendered,
        diagnostics={
            "method": "semantic_sentence_window_neighbors",
            "runtime": corpus.diagnostics["runtime"],
            "counts": {
                **corpus.diagnostics["counts"],
                "seed_count": len(seed_chunks),
                "selected_blocks": len(packed_chunks),
            },
            "selected_chunk_ids": [item.chunk.chunk_id for item in packed_chunks],
            "context_budget_tokens": context_budget_tokens,
            "timings_s": timings,
        },
    )


def retrieve_hybrid_sentence_neighbors(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run hybrid dense+lexical retrieval over sentence seeds and expand locally."""

    timings: dict[str, float] = {}
    query_start = perf_counter()
    query_embedding = _encode_query(question, model_name=corpus.config.embedding_model)
    timings["query_embedding"] = perf_counter() - query_start

    semantic_start = perf_counter()
    semantic_candidates = _semantic_rank(
        query_embedding=query_embedding,
        index=corpus.sentence_index,
        chunks=corpus.sentence_chunks,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.sentence_chunks)),
    )
    timings["semantic_search"] = perf_counter() - semantic_start

    lexical_start = perf_counter()
    lexical_scores = corpus.sentence_bm25.score(question)
    lexical_candidates = _top_lexical_candidates(
        corpus.sentence_chunks,
        lexical_scores,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.sentence_chunks)),
    )
    timings["lexical_search"] = perf_counter() - lexical_start

    rerank_start = perf_counter()
    merged_candidates = _merge_hybrid_candidates(
        semantic_candidates,
        lexical_candidates,
        semantic_weight=corpus.config.hybrid_semantic_weight,
        lexical_weight=corpus.config.hybrid_lexical_weight,
    )
    seed_chunks = merged_candidates[: corpus.config.retrieval_top_k]
    timings["hybrid_rerank"] = perf_counter() - rerank_start

    expand_start = perf_counter()
    expanded_chunks = _expand_sentence_windows(
        seed_chunks,
        sentence_chunks=corpus.sentence_chunks,
        window_size=corpus.config.sentence_neighbor_window,
        limit=corpus.config.retrieval_top_k,
    )
    timings["window_expansion"] = perf_counter() - expand_start

    packing_start = perf_counter()
    packed_chunks = _pack_ranked_chunks(expanded_chunks, budget_tokens=context_budget_tokens)
    timings["packing"] = perf_counter() - packing_start

    render_start = perf_counter()
    rendered = _render_ranked_chunks(packed_chunks)
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return RetrievedContext(
        context=rendered,
        diagnostics={
            "method": "hybrid_sentence_window_neighbors",
            "runtime": corpus.diagnostics["runtime"],
            "weights": {
                "semantic": corpus.config.hybrid_semantic_weight,
                "lexical": corpus.config.hybrid_lexical_weight,
            },
            "counts": {
                **corpus.diagnostics["counts"],
                "semantic_candidate_count": len(semantic_candidates),
                "lexical_candidate_count": len(lexical_candidates),
                "selected_blocks": len(packed_chunks),
            },
            "selected_chunk_ids": [item.chunk.chunk_id for item in packed_chunks],
            "context_budget_tokens": context_budget_tokens,
            "timings_s": timings,
        },
    )


def retrieve_hybrid_semantic_logical_graph(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run the authoral graph retrieval over globally structured source blocks."""

    if not corpus.graph_blocks or not corpus.graph_edges:
        raise ValueError(
            "This retrieval variant requires graph-enabled prepared retrieval resources."
        )

    timings: dict[str, float] = {}
    query_start = perf_counter()
    query_embedding = _encode_query(question, model_name=corpus.config.embedding_model)
    timings["query_embedding"] = perf_counter() - query_start

    semantic_start = perf_counter()
    semantic_candidates = _semantic_rank(
        query_embedding=query_embedding,
        index=corpus.source_index,
        chunks=corpus.source_chunks,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.source_chunks)),
    )
    timings["semantic_search"] = perf_counter() - semantic_start

    lexical_start = perf_counter()
    lexical_scores = corpus.source_bm25.score(question)
    lexical_candidates = _top_lexical_candidates(
        corpus.source_chunks,
        lexical_scores,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.source_chunks)),
    )
    timings["lexical_search"] = perf_counter() - lexical_start

    rerank_start = perf_counter()
    merged_candidates = _merge_hybrid_candidates(
        semantic_candidates,
        lexical_candidates,
        semantic_weight=corpus.config.hybrid_semantic_weight,
        lexical_weight=corpus.config.hybrid_lexical_weight,
    )
    seed_candidates = merged_candidates[: corpus.config.graph_seed_limit]
    timings["seed_rerank"] = perf_counter() - rerank_start

    graph_start = perf_counter()
    ranked_blocks, graph_diagnostics = _expand_graph_candidates(
        seed_candidates=seed_candidates,
        corpus=corpus,
    )
    timings["graph_expansion"] = perf_counter() - graph_start

    packing_start = perf_counter()
    packed_blocks = _pack_graph_blocks(
        ranked_blocks,
        corpus=corpus,
        budget_tokens=context_budget_tokens,
    )
    timings["packing"] = perf_counter() - packing_start

    render_start = perf_counter()
    rendered = _render_graph_blocks(packed_blocks, corpus=corpus)
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return RetrievedContext(
        context=rendered,
        diagnostics={
            "method": "hybrid_semantic_logical_graph_retrieval",
            "runtime": corpus.diagnostics["runtime"],
            "counts": {
                **corpus.diagnostics["counts"],
                "seed_count": len(seed_candidates),
                "selected_blocks": len(packed_blocks),
                "graph_edge_count": sum(len(edges) for edges in corpus.graph_edges.values()),
            },
            "seed_block_ids": [item.chunk.chunk_id for item in seed_candidates],
            "selected_block_ids": [item.block_id for item in packed_blocks],
            "selected_depths": {item.block_id: item.depth for item in packed_blocks},
            "context_budget_tokens": context_budget_tokens,
            "graph_prepare": {
                "graph_enabled": corpus.diagnostics.get("graph_enabled", False),
                "graph_block_count": len(corpus.graph_blocks),
            },
            "graph_expansion": graph_diagnostics,
            "timings_s": timings,
        },
    )


def _build_source_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
) -> tuple[RetrievalChunk, ...]:
    chunks: list[RetrievalChunk] = []
    for source_index, source_block in enumerate(source_blocks, start=1):
        chunks.append(
            RetrievalChunk(
                chunk_id=f"P{source_index:03d}",
                source_index=source_index - 1,
                source_title=_render_graph_source_title(source_block),
                text=source_block.text,
                token_count=approximate_token_count(source_block.text),
                sentence_start=0,
                sentence_end=0,
                case_id=source_block.case_id,
                source_id=source_block.source_id,
            )
        )
    return tuple(chunks)


def _build_sentence_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
) -> tuple[RetrievalChunk, ...]:
    chunks: list[RetrievalChunk] = []
    chunk_counter = 1
    for source_index, source_block in enumerate(source_blocks):
        sentences = split_into_sentences(source_block.text)
        for sentence_index, sentence in enumerate(sentences):
            chunks.append(
                RetrievalChunk(
                    chunk_id=f"S{chunk_counter:03d}",
                    source_index=source_index,
                    source_title=source_block.title,
                    text=sentence,
                    token_count=approximate_token_count(sentence),
                    sentence_start=sentence_index,
                    sentence_end=sentence_index,
                    case_id=source_block.case_id,
                    source_id=source_block.source_id,
                )
            )
            chunk_counter += 1
    return tuple(chunks)


def _build_hard_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
    *,
    chunk_tokens: int,
    overlap_tokens: int,
) -> tuple[RetrievalChunk, ...]:
    chunks: list[RetrievalChunk] = []
    chunk_counter = 1
    step = max(1, chunk_tokens - overlap_tokens)

    for source_index, source_block in enumerate(source_blocks):
        tokens = source_block.text.split()
        if not tokens:
            continue

        start = 0
        while start < len(tokens):
            end = min(start + chunk_tokens, len(tokens))
            chunk_text = " ".join(tokens[start:end]).strip()
            if chunk_text:
                chunks.append(
                    RetrievalChunk(
                        chunk_id=f"H{chunk_counter:03d}",
                        source_index=source_index,
                        source_title=source_block.title,
                        text=chunk_text,
                        token_count=end - start,
                        sentence_start=start,
                        sentence_end=end - 1,
                        case_id=source_block.case_id,
                        source_id=source_block.source_id,
                    )
                )
                chunk_counter += 1

            if end == len(tokens):
                break
            start += step

    return tuple(chunks)


def _encode_texts(texts: list[str], *, model_name: str):
    if not texts:
        import numpy as np

        return np.zeros((0, 1), dtype="float32")

    model = load_sentence_transformer(model_name)
    if hasattr(model, "encode_document"):
        embeddings = model.encode_document(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    else:
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return embeddings.astype("float32")


def _build_graph_artifacts(
    source_chunks: tuple[RetrievalChunk, ...],
) -> tuple[
    tuple[StructuredContextBlock, ...],
    dict[str, tuple[GraphEdge, ...]],
    dict[str, BudgetedTextBlock],
]:
    engine = get_context_engine()
    annotated_blocks = engine.annotator.annotate_many(
        (chunk.chunk_id, chunk.source_title, chunk.text) for chunk in source_chunks
    )
    neighbors = engine.neighbor_finder.find_neighbors(annotated_blocks)
    relations = engine.relation_extractor.infer_relations(annotated_blocks, neighbors)
    graph_blocks = tuple(
        replace(block, relations=relations.get(block.block_id, ()))
        for block in annotated_blocks
    )
    graph_edges = _build_graph_edges(graph_blocks, neighbors)
    graph_budget_blocks = {
        block.block_id: build_budgeted_block(
            block_id=block.block_id,
            text=block.text,
            rendered_text=render_structured_blocks((block,)),
        )
        for block in graph_blocks
    }
    return graph_blocks, graph_edges, graph_budget_blocks


def _encode_query(question: str, *, model_name: str):
    model = load_sentence_transformer(model_name)
    if hasattr(model, "encode_query"):
        embedding = model.encode_query(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    else:
        embedding = model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
    return embedding.astype("float32")


def _build_graph_edges(
    graph_blocks: tuple[StructuredContextBlock, ...],
    neighbors,
) -> dict[str, tuple[GraphEdge, ...]]:
    block_map = {block.block_id: block for block in graph_blocks}
    edges: dict[str, tuple[GraphEdge, ...]] = {}

    for block in graph_blocks:
        relation_map = _group_relations_by_target(block.relations)
        candidate_targets = {
            candidate.target_block_id for candidate in neighbors.get(block.block_id, ())
        } | set(relation_map)
        block_edges: list[GraphEdge] = []
        for target_block_id in candidate_targets:
            semantic_score = _neighbor_score(
                neighbors.get(block.block_id, ()),
                target_block_id,
            )
            relation_items = relation_map.get(target_block_id, ())
            relation_confidence = max(
                (relation.confidence or 0.0) for relation in relation_items
            ) if relation_items else 0.0
            relation_labels = tuple(
                sorted({relation.label for relation in relation_items})
            )
            entity_overlap = _entity_overlap_score(
                block,
                block_map[target_block_id],
            )
            strength = _compute_graph_edge_strength(
                semantic_score=semantic_score,
                relation_confidence=relation_confidence,
                entity_overlap=entity_overlap,
            )
            block_edges.append(
                GraphEdge(
                    source_block_id=block.block_id,
                    target_block_id=target_block_id,
                    semantic_score=semantic_score,
                    relation_confidence=relation_confidence,
                    entity_overlap=entity_overlap,
                    relation_labels=relation_labels,
                    strength=strength,
                )
            )

        edges[block.block_id] = tuple(
            sorted(block_edges, key=lambda edge: edge.strength, reverse=True)
        )

    return edges


def _expand_graph_candidates(
    *,
    seed_candidates: list[ScoredChunk],
    corpus: PreparedRetrievalCorpus,
) -> tuple[list[GraphRankedBlock], dict[str, object]]:
    ranked_by_id: dict[str, GraphRankedBlock] = {}
    first_hop_ids: set[str] = set()
    second_hop_ids: set[str] = set()
    graph_edges = corpus.graph_edges

    for seed in seed_candidates:
        ranked_by_id[seed.chunk.chunk_id] = GraphRankedBlock(
            block_id=seed.chunk.chunk_id,
            final_score=seed.final_score,
            depth=0,
            semantic_score=seed.semantic_score,
            relation_score=0.0,
            entity_score=0.0,
        )

    for seed in seed_candidates:
        seed_id = seed.chunk.chunk_id
        seed_record = ranked_by_id[seed_id]
        for edge in graph_edges.get(seed_id, ()):
            candidate = GraphRankedBlock(
                block_id=edge.target_block_id,
                final_score=_score_graph_hop(
                    parent_score=seed_record.final_score,
                    edge=edge,
                    depth=1,
                    hop_decay=corpus.config.graph_hop_decay,
                ),
                depth=1,
                parent_block_id=seed_id,
                semantic_score=edge.semantic_score,
                relation_score=edge.relation_confidence,
                entity_score=edge.entity_overlap,
                path_strength=edge.strength,
                via_labels=edge.relation_labels,
            )
            if _should_keep_graph_candidate(candidate, ranked_by_id):
                ranked_by_id[candidate.block_id] = candidate
                first_hop_ids.add(candidate.block_id)

    for first_hop_id in tuple(first_hop_ids):
        first_hop = ranked_by_id.get(first_hop_id)
        if first_hop is None or first_hop.path_strength is None:
            continue
        if not _allows_second_hop_from_first(first_hop, corpus.config):
            continue

        for edge in graph_edges.get(first_hop_id, ()):
            if edge.target_block_id in ranked_by_id:
                continue
            path_strength = min(first_hop.path_strength, edge.strength)
            if not _allows_second_hop_edge(
                edge,
                path_strength=path_strength,
                config=corpus.config,
            ):
                continue
            candidate = GraphRankedBlock(
                block_id=edge.target_block_id,
                final_score=_score_graph_hop(
                    parent_score=first_hop.final_score,
                    edge=edge,
                    depth=2,
                    hop_decay=corpus.config.graph_hop_decay,
                ),
                depth=2,
                parent_block_id=first_hop_id,
                semantic_score=edge.semantic_score,
                relation_score=edge.relation_confidence,
                entity_score=edge.entity_overlap,
                path_strength=path_strength,
                via_labels=edge.relation_labels,
            )
            if _should_keep_graph_candidate(candidate, ranked_by_id):
                ranked_by_id[candidate.block_id] = candidate
                second_hop_ids.add(candidate.block_id)

    ranked = sorted(
        ranked_by_id.values(),
        key=lambda item: (item.final_score, -item.depth),
        reverse=True,
    )
    diagnostics = {
        "first_hop_count": len(first_hop_ids),
        "second_hop_count": len(second_hop_ids),
        "first_hop_ids": sorted(first_hop_ids),
        "second_hop_ids": sorted(second_hop_ids),
    }
    return ranked, diagnostics


def _pack_graph_blocks(
    ranked_blocks: list[GraphRankedBlock],
    *,
    corpus: PreparedRetrievalCorpus,
    budget_tokens: int | None,
) -> list[GraphRankedBlock]:
    cached_budget_blocks = getattr(corpus, "graph_budget_blocks", None)
    if cached_budget_blocks is None:
        block_map = {block.block_id: block for block in corpus.graph_blocks}
        ranked_budgeted_blocks = [
            build_budgeted_block(
                block_id=item.block_id,
                text=block_map[item.block_id].text,
                rendered_text=render_structured_blocks((block_map[item.block_id],)),
                metadata={
                    "final_score": item.final_score,
                    "depth": item.depth,
                },
            )
            for item in ranked_blocks
            if item.block_id in block_map
        ]
    else:
        ranked_budgeted_blocks = [
            replace(
                cached_budget_blocks[item.block_id],
                metadata={
                    "final_score": item.final_score,
                    "depth": item.depth,
                },
            )
            for item in ranked_blocks
            if item.block_id in cached_budget_blocks
        ]
    selected_ids = {
        block.block_id
        for block in pack_ranked_blocks(
            ranked_budgeted_blocks,
            budget_tokens=budget_tokens,
        )
    }
    return [item for item in ranked_blocks if item.block_id in selected_ids]


def _render_graph_blocks(
    ranked_blocks: list[GraphRankedBlock],
    *,
    corpus: PreparedRetrievalCorpus,
) -> str:
    if not ranked_blocks:
        return ""

    selected_ids = {item.block_id for item in ranked_blocks}
    block_map = {block.block_id: block for block in corpus.graph_blocks}
    ordered_blocks = tuple(
        _prefix_graph_block_title(block_map[item.block_id], rank=rank)
        for rank, item in enumerate(ranked_blocks, start=1)
        if item.block_id in block_map
    )
    return render_structured_blocks(
        ordered_blocks,
        visible_block_ids=selected_ids,
    )


def _prefix_graph_block_title(
    block: StructuredContextBlock,
    *,
    rank: int,
) -> StructuredContextBlock:
    return replace(block, title=f"Retrieved Graph Context R{rank:02d} | {block.title}")


def _group_relations_by_target(
    relations: tuple[ContextRelation, ...],
) -> dict[str, tuple[ContextRelation, ...]]:
    grouped: dict[str, list[ContextRelation]] = {}
    for relation in relations:
        grouped.setdefault(relation.target_block_id, []).append(relation)
    return {key: tuple(value) for key, value in grouped.items()}


def _neighbor_score(neighbors, target_block_id: str) -> float:
    for neighbor in neighbors:
        if neighbor.target_block_id == target_block_id:
            return float(neighbor.score)
    return 0.0


def _entity_overlap_score(
    source_block: StructuredContextBlock,
    target_block: StructuredContextBlock,
) -> float:
    source_entities = {entity.text.strip().lower() for entity in source_block.entities if entity.text.strip()}
    target_entities = {entity.text.strip().lower() for entity in target_block.entities if entity.text.strip()}
    if not source_entities or not target_entities:
        return 0.0
    overlap = source_entities & target_entities
    if not overlap:
        return 0.0
    union = source_entities | target_entities
    return len(overlap) / len(union)


def _compute_graph_edge_strength(
    *,
    semantic_score: float,
    relation_confidence: float,
    entity_overlap: float,
) -> float:
    return (
        GRAPH_SEMANTIC_WEIGHT * semantic_score
        + GRAPH_RELATION_WEIGHT * relation_confidence
        + GRAPH_ENTITY_WEIGHT * entity_overlap
    )


def _score_graph_hop(
    *,
    parent_score: float,
    edge: GraphEdge,
    depth: int,
    hop_decay: float,
) -> float:
    depth_penalty = hop_decay ** depth
    return ((parent_score + edge.strength) / 2.0) * depth_penalty


def _should_keep_graph_candidate(
    candidate: GraphRankedBlock,
    ranked_by_id: dict[str, GraphRankedBlock],
) -> bool:
    current = ranked_by_id.get(candidate.block_id)
    if current is None:
        return True
    return candidate.final_score > current.final_score


def _allows_second_hop_from_first(
    candidate: GraphRankedBlock,
    config: RetrievalConfig,
) -> bool:
    if candidate.path_strength is None:
        return False
    if candidate.path_strength >= config.graph_strong_edge_threshold:
        return True
    return any(label in GRAPH_TWO_HOP_RELATIONS for label in candidate.via_labels)


def _allows_second_hop_edge(
    edge: GraphEdge,
    *,
    path_strength: float,
    config: RetrievalConfig,
) -> bool:
    if path_strength >= config.graph_strong_path_threshold:
        return True
    return (
        edge.relation_confidence >= config.graph_strong_edge_threshold
        and any(label in GRAPH_TWO_HOP_RELATIONS for label in edge.relation_labels)
    )


def _semantic_rank(
    *,
    query_embedding,
    index,
    chunks: tuple[RetrievalChunk, ...],
    limit: int,
) -> list[ScoredChunk]:
    if index is None or not chunks or limit <= 0:
        return []

    search_k = min(limit, len(chunks))
    scores, indices = index.search(query_embedding, search_k)
    ranked: list[ScoredChunk] = []
    for score, chunk_index in zip(scores[0], indices[0]):
        ranked.append(
            ScoredChunk(
                chunk=chunks[int(chunk_index)],
                semantic_score=float(score),
                final_score=float(score),
            )
        )
    return ranked


def _top_lexical_candidates(
    chunks: tuple[RetrievalChunk, ...],
    scores: list[float],
    *,
    limit: int,
) -> list[ScoredChunk]:
    ranked_indices = sorted(
        range(len(chunks)),
        key=lambda index: scores[index],
        reverse=True,
    )[:limit]
    return [
        ScoredChunk(
            chunk=chunks[index],
            lexical_score=float(scores[index]),
            final_score=float(scores[index]),
        )
        for index in ranked_indices
    ]


def _merge_hybrid_candidates(
    semantic_candidates: list[ScoredChunk],
    lexical_candidates: list[ScoredChunk],
    *,
    semantic_weight: float,
    lexical_weight: float,
) -> list[ScoredChunk]:
    semantic_map = {item.chunk.chunk_id: item for item in semantic_candidates}
    lexical_map = {item.chunk.chunk_id: item for item in lexical_candidates}
    all_ids = set(semantic_map) | set(lexical_map)

    normalized_semantic = _normalize_scores(
        {chunk_id: item.semantic_score for chunk_id, item in semantic_map.items()}
    )
    normalized_lexical = _normalize_scores(
        {chunk_id: item.lexical_score for chunk_id, item in lexical_map.items()}
    )

    merged: list[ScoredChunk] = []
    for chunk_id in all_ids:
        semantic_item = semantic_map.get(chunk_id)
        lexical_item = lexical_map.get(chunk_id)
        base_chunk = semantic_item.chunk if semantic_item is not None else lexical_item.chunk
        semantic_score = semantic_item.semantic_score if semantic_item is not None else 0.0
        lexical_score = lexical_item.lexical_score if lexical_item is not None else 0.0
        final_score = (
            semantic_weight * normalized_semantic.get(chunk_id, 0.0)
            + lexical_weight * normalized_lexical.get(chunk_id, 0.0)
        )
        merged.append(
            ScoredChunk(
                chunk=base_chunk,
                semantic_score=semantic_score,
                lexical_score=lexical_score,
                final_score=final_score,
            )
        )

    return sorted(merged, key=lambda item: item.final_score, reverse=True)


def _normalize_scores(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}

    values = list(scores.values())
    minimum = min(values)
    maximum = max(values)
    if math.isclose(minimum, maximum):
        baseline = 1.0 if maximum > 0 else 0.0
        return {key: baseline for key in scores}

    span = maximum - minimum
    return {key: (value - minimum) / span for key, value in scores.items()}


def _expand_sentence_windows(
    seeds: list[ScoredChunk],
    *,
    sentence_chunks: tuple[RetrievalChunk, ...],
    window_size: int,
    limit: int,
) -> list[ScoredChunk]:
    if not seeds:
        return []

    sentence_lookup: dict[tuple[int, int], RetrievalChunk] = {
        (chunk.source_index, chunk.sentence_start): chunk for chunk in sentence_chunks
    }
    source_groups: dict[int, list[tuple[int, int, ScoredChunk]]] = {}
    for seed in seeds:
        source_groups.setdefault(seed.chunk.source_index, []).append(
            (
                max(0, seed.chunk.sentence_start - window_size),
                seed.chunk.sentence_end + window_size,
                seed,
            )
        )

    expanded: list[ScoredChunk] = []
    for source_index, items in source_groups.items():
        merged_windows = _merge_windows(items)
        for window_start, window_end, window_score, semantic_score, lexical_score in merged_windows:
            texts: list[str] = []
            token_count = 0
            for sentence_index in range(window_start, window_end + 1):
                chunk = sentence_lookup.get((source_index, sentence_index))
                if chunk is None:
                    continue
                texts.append(chunk.text)
                token_count += chunk.token_count
            if not texts:
                continue
            seed_chunk = sentence_lookup.get((source_index, window_start))
            source_title = seed_chunk.source_title if seed_chunk is not None else "passage"
            expanded.append(
                ScoredChunk(
                    chunk=RetrievalChunk(
                        chunk_id=f"W{source_index:02d}-{window_start:02d}-{window_end:02d}",
                        source_index=source_index,
                        source_title=source_title,
                        text=" ".join(texts),
                        token_count=token_count,
                        sentence_start=window_start,
                        sentence_end=window_end,
                        case_id=seed_chunk.case_id if seed_chunk is not None else None,
                        source_id=seed_chunk.source_id if seed_chunk is not None else None,
                    ),
                    semantic_score=semantic_score,
                    lexical_score=lexical_score,
                    final_score=window_score,
                )
            )

    return sorted(expanded, key=lambda item: item.final_score, reverse=True)[:limit]


def _merge_windows(
    items: list[tuple[int, int, ScoredChunk]],
) -> list[tuple[int, int, float, float, float]]:
    ordered = sorted(items, key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int, float, float, float]] = []

    current_start, current_end, current_chunk = ordered[0]
    best_final = current_chunk.final_score
    best_semantic = current_chunk.semantic_score
    best_lexical = current_chunk.lexical_score

    for start, end, chunk in ordered[1:]:
        if start <= current_end + 1:
            current_end = max(current_end, end)
            best_final = max(best_final, chunk.final_score)
            best_semantic = max(best_semantic, chunk.semantic_score)
            best_lexical = max(best_lexical, chunk.lexical_score)
            continue

        merged.append((current_start, current_end, best_final, best_semantic, best_lexical))
        current_start, current_end = start, end
        best_final = chunk.final_score
        best_semantic = chunk.semantic_score
        best_lexical = chunk.lexical_score

    merged.append((current_start, current_end, best_final, best_semantic, best_lexical))
    return merged


def _render_ranked_chunks(chunks: list[ScoredChunk]) -> str:
    if not chunks:
        return ""

    rendered: list[str] = []
    for rank, item in enumerate(chunks, start=1):
        title = _render_retrieved_title(rank, item.chunk)
        rendered.append(build_titled_block(title, item.chunk.text))
    return "\n\n".join(rendered)


def _pack_ranked_chunks(
    chunks: list[ScoredChunk],
    *,
    budget_tokens: int | None,
) -> list[ScoredChunk]:
    ranked_budgeted_blocks = [
        build_budgeted_block(
            block_id=item.chunk.chunk_id,
            text=item.chunk.text,
            rendered_text=build_titled_block(_render_retrieved_title(rank, item.chunk), item.chunk.text),
        )
        for rank, item in enumerate(chunks, start=1)
    ]
    selected_ids = {
        block.block_id
        for block in pack_ranked_blocks(
            ranked_budgeted_blocks,
            budget_tokens=budget_tokens,
        )
    }
    return [item for item in chunks if item.chunk.chunk_id in selected_ids]


def _render_retrieved_title(rank: int, chunk: RetrievalChunk) -> str:
    title = f"Retrieved Context R{rank:02d} | source: {chunk.source_title}"
    if chunk.case_id:
        title = f"{title} | case: {chunk.case_id}"
    if chunk.source_id:
        title = f"{title} | source_id: {chunk.source_id}"
    return title


def _render_graph_source_title(source_block: SourceTextBlock) -> str:
    title = source_block.title
    if source_block.case_id:
        title = f"{title} | case: {source_block.case_id}"
    if source_block.source_id:
        title = f"{title} | source_id: {source_block.source_id}"
    return title


class _BM25Scorer:
    """Small BM25 implementation for the local hybrid baseline."""

    def __init__(self, documents: list[list[str]], *, k1: float, b: float) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.doc_lengths = [len(document) for document in documents]
        self.avg_doc_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )

        self.term_frequencies: list[Counter[str]] = []
        self.document_frequencies: Counter[str] = Counter()
        for document in documents:
            frequencies = Counter(document)
            self.term_frequencies.append(frequencies)
            for token in frequencies:
                self.document_frequencies[token] += 1

    def score(self, query: str) -> list[float]:
        if not self.documents:
            return []

        query_tokens = lexical_tokens(query)
        scores = [0.0] * self.doc_count
        for token in query_tokens:
            document_frequency = self.document_frequencies.get(token, 0)
            if document_frequency == 0:
                continue

            idf = math.log(1 + (self.doc_count - document_frequency + 0.5) / (document_frequency + 0.5))
            for index, frequencies in enumerate(self.term_frequencies):
                term_frequency = frequencies.get(token, 0)
                if term_frequency == 0:
                    continue
                doc_length = self.doc_lengths[index]
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * doc_length / max(self.avg_doc_length, 1.0)
                )
                scores[index] += idf * (
                    term_frequency * (self.k1 + 1) / denominator
                )

        return scores


