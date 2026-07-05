"""Query-time retrieval methods built on prepared corpora."""

from __future__ import annotations

from time import perf_counter

from .corpus import PreparedRetrievalCorpus, RetrievedContext
from .graph import (
    _expand_graph_candidates,
    _pack_graph_blocks,
    _render_graph_blocks,
)
from .ranking import (
    ScoredChunk,
    _expand_sentence_windows,
    _merge_hybrid_candidates,
    _pack_ranked_chunks,
    _render_ranked_chunks,
    _semantic_rank,
    _sort_chunks_for_rendering,
    _top_lexical_candidates,
)
from .chunks import encode_query as _encode_query

def _selected_case_ids_from_chunks(
    chunks: list[ScoredChunk],
    *,
    corpus: PreparedRetrievalCorpus,
) -> list[str]:
    case_ids: list[str] = []
    for item in chunks:
        case_ids.extend(item.chunk.provenance_case_ids)
    return case_ids

def _selected_case_ids_from_graph_blocks(
    blocks,
    *,
    corpus: PreparedRetrievalCorpus,
) -> list[str]:
    case_ids: list[str] = []
    sentence_chunk_by_id = {
        chunk.chunk_id: chunk for chunk in corpus.sentence_chunks
    }
    for item in blocks:
        chunk = sentence_chunk_by_id.get(item.block_id)
        if chunk is None:
            continue
        case_ids.extend(chunk.provenance_case_ids)
    return case_ids

def _build_retrieved_context(
    *,
    method: str,
    corpus: PreparedRetrievalCorpus,
    counts: dict[str, object],
    selected_ids: list[str],
    selected_case_ids: list[str],
    context_budget_tokens: int | None,
    timings: dict[str, float],
    rendered: str,
    extra_diagnostics: dict[str, object] | None = None,
) -> RetrievedContext:
    diagnostics = {
        "method": method,
        "runtime": corpus.diagnostics["runtime"],
        "counts": {
            **corpus.diagnostics["counts"],
            **counts,
        },
        "selected_chunk_ids": selected_ids,
        "selected_case_ids": selected_case_ids,
        "context_budget_tokens": context_budget_tokens,
        "timings_s": timings,
    }
    if extra_diagnostics:
        diagnostics.update(extra_diagnostics)
    return RetrievedContext(context=rendered, diagnostics=diagnostics)

def _retrieve_graph_context(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None,
    method: str,
    use_lexical_seeds: bool,
) -> RetrievedContext:
    if not corpus.graph_blocks or corpus.graph_network is None:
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
        index=corpus.sentence_index,
        chunks=corpus.sentence_chunks,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.sentence_chunks)),
    )
    timings["semantic_search"] = perf_counter() - semantic_start

    lexical_candidates: list[ScoredChunk] = []
    if use_lexical_seeds:
        lexical_start = perf_counter()
        lexical_scores = corpus.sentence_bm25.score(question)
        lexical_candidates = _top_lexical_candidates(
            corpus.sentence_chunks,
            lexical_scores,
            limit=min(corpus.config.hybrid_candidate_pool, len(corpus.sentence_chunks)),
        )
        timings["lexical_search"] = perf_counter() - lexical_start

    rerank_start = perf_counter()
    if use_lexical_seeds:
        merged_candidates = _merge_hybrid_candidates(
            semantic_candidates,
            lexical_candidates,
            semantic_weight=corpus.config.hybrid_semantic_weight,
            lexical_weight=corpus.config.hybrid_lexical_weight,
        )
        seed_candidates = merged_candidates[: corpus.config.graph_seed_limit]
    else:
        seed_candidates = semantic_candidates[: corpus.config.graph_seed_limit]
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
            "method": method,
            "runtime": corpus.diagnostics["runtime"],
            "counts": {
                **corpus.diagnostics["counts"],
                "seed_count": len(seed_candidates),
                "selected_blocks": len(packed_blocks),
                "graph_edge_count": corpus.graph_network.number_of_edges(),
            },
            "seed_block_ids": [item.chunk.chunk_id for item in seed_candidates],
            "selected_block_ids": [item.block_id for item in packed_blocks],
            "selected_case_ids": _selected_case_ids_from_graph_blocks(
                packed_blocks,
                corpus=corpus,
            ),
            "selected_depths": {item.block_id: item.depth for item in packed_blocks},
            "context_budget_tokens": context_budget_tokens,
            "graph_prepare": {
                "graph_enabled": corpus.diagnostics.get("graph_enabled", False),
                "graph_block_count": len(corpus.graph_blocks),
                "sentence_parser_backend": corpus.sentence_parser_backend,
            },
            "graph_expansion": graph_diagnostics,
            "timings_s": timings,
        },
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
    rendered = _render_ranked_chunks(_sort_chunks_for_rendering(packed_chunks))
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return _build_retrieved_context(
        method="semantic_hard_chunks",
        corpus=corpus,
        counts={"selected_blocks": len(packed_chunks)},
        selected_ids=[item.chunk.chunk_id for item in packed_chunks],
        selected_case_ids=_selected_case_ids_from_chunks(
            packed_chunks,
            corpus=corpus,
        ),
        context_budget_tokens=context_budget_tokens,
        timings=timings,
        rendered=rendered,
    )

def retrieve_hybrid_hard_chunks(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run hybrid dense+lexical retrieval over hard chunks only."""

    timings: dict[str, float] = {}
    query_start = perf_counter()
    query_embedding = _encode_query(question, model_name=corpus.config.embedding_model)
    timings["query_embedding"] = perf_counter() - query_start

    semantic_start = perf_counter()
    semantic_candidates = _semantic_rank(
        query_embedding=query_embedding,
        index=corpus.hard_index,
        chunks=corpus.hard_chunks,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.hard_chunks)),
    )
    timings["semantic_search"] = perf_counter() - semantic_start

    lexical_start = perf_counter()
    lexical_scores = corpus.hard_bm25.score(question)
    lexical_candidates = _top_lexical_candidates(
        corpus.hard_chunks,
        lexical_scores,
        limit=min(corpus.config.hybrid_candidate_pool, len(corpus.hard_chunks)),
    )
    timings["lexical_search"] = perf_counter() - lexical_start

    rerank_start = perf_counter()
    merged_candidates = _merge_hybrid_candidates(
        semantic_candidates,
        lexical_candidates,
        semantic_weight=corpus.config.hybrid_semantic_weight,
        lexical_weight=corpus.config.hybrid_lexical_weight,
    )
    ranked_chunks = merged_candidates[: corpus.config.retrieval_top_k]
    timings["hybrid_rerank"] = perf_counter() - rerank_start

    packing_start = perf_counter()
    packed_chunks = _pack_ranked_chunks(ranked_chunks, budget_tokens=context_budget_tokens)
    timings["packing"] = perf_counter() - packing_start

    render_start = perf_counter()
    rendered = _render_ranked_chunks(_sort_chunks_for_rendering(packed_chunks))
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return _build_retrieved_context(
        method="hybrid_hard_chunks",
        corpus=corpus,
        counts={
            "semantic_candidate_count": len(semantic_candidates),
            "lexical_candidate_count": len(lexical_candidates),
            "selected_blocks": len(packed_chunks),
        },
        selected_ids=[item.chunk.chunk_id for item in packed_chunks],
        selected_case_ids=_selected_case_ids_from_chunks(
            packed_chunks,
            corpus=corpus,
        ),
        context_budget_tokens=context_budget_tokens,
        timings=timings,
        rendered=rendered,
        extra_diagnostics={
            "weights": {
                "semantic": corpus.config.hybrid_semantic_weight,
                "lexical": corpus.config.hybrid_lexical_weight,
            }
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
    rendered = _render_ranked_chunks(_sort_chunks_for_rendering(packed_chunks))
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return _build_retrieved_context(
        method="semantic_sentence_window_neighbors",
        corpus=corpus,
        counts={
            "seed_count": len(seed_chunks),
            "selected_blocks": len(packed_chunks),
        },
        selected_ids=[item.chunk.chunk_id for item in packed_chunks],
        selected_case_ids=_selected_case_ids_from_chunks(
            packed_chunks,
            corpus=corpus,
        ),
        context_budget_tokens=context_budget_tokens,
        timings=timings,
        rendered=rendered,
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
    rendered = _render_ranked_chunks(_sort_chunks_for_rendering(packed_chunks))
    timings["render"] = perf_counter() - render_start
    timings["total"] = sum(timings.values())

    return _build_retrieved_context(
        method="hybrid_sentence_window_neighbors",
        corpus=corpus,
        counts={
            "semantic_candidate_count": len(semantic_candidates),
            "lexical_candidate_count": len(lexical_candidates),
            "selected_blocks": len(packed_chunks),
        },
        selected_ids=[item.chunk.chunk_id for item in packed_chunks],
        selected_case_ids=_selected_case_ids_from_chunks(
            packed_chunks,
            corpus=corpus,
        ),
        context_budget_tokens=context_budget_tokens,
        timings=timings,
        rendered=rendered,
        extra_diagnostics={
            "weights": {
                "semantic": corpus.config.hybrid_semantic_weight,
                "lexical": corpus.config.hybrid_lexical_weight,
            }
        },
    )

def retrieve_semantic_logical_graph(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run semantic graph-expanded retrieval over structured sentence blocks."""

    return _retrieve_graph_context(
        question,
        corpus,
        context_budget_tokens=context_budget_tokens,
        method="semantic_logical_graph_retrieval",
        use_lexical_seeds=False,
    )

def retrieve_hybrid_semantic_logical_graph(
    question: str,
    corpus: PreparedRetrievalCorpus,
    *,
    context_budget_tokens: int | None = None,
) -> RetrievedContext:
    """Run hybrid graph-expanded retrieval over structured sentence blocks."""

    return _retrieve_graph_context(
        question,
        corpus,
        context_budget_tokens=context_budget_tokens,
        method="hybrid_semantic_logical_graph_retrieval",
        use_lexical_seeds=True,
    )
