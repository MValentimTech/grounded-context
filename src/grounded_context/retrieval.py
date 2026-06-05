"""Shared retrieval infrastructure for RAG experiment variants."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

from grounded_context.budgeting import build_budgeted_block, pack_ranked_blocks
from grounded_context.prompting import build_titled_block
from grounded_context.semantic_runtime import (
    build_faiss_index,
    get_runtime_snapshot,
    load_sentence_transformer,
    resolve_model_device,
)
from grounded_context.text_blocks import (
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
class RetrievedContext:
    context: str
    diagnostics: dict[str, object]


@dataclass(frozen=True)
class PreparedRetrievalCorpus:
    source_blocks: tuple[SourceTextBlock, ...]
    sentence_chunks: tuple[RetrievalChunk, ...]
    hard_chunks: tuple[RetrievalChunk, ...]
    sentence_embeddings: object
    hard_embeddings: object
    sentence_index: object
    hard_index: object
    sentence_bm25: "_BM25Scorer"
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
    )


@lru_cache(maxsize=256)
def prepare_retrieval_corpus(
    source_material: str | tuple[SourceTextBlock, ...],
    config: RetrievalConfig | None = None,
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
    sentence_chunks = _build_sentence_chunks(source_blocks)
    hard_chunks = _build_hard_chunks(
        source_blocks,
        chunk_tokens=config.hard_chunk_tokens,
        overlap_tokens=config.hard_chunk_overlap_tokens,
    )
    timings["chunking"] = perf_counter() - chunk_start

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

    index_start = perf_counter()
    sentence_index = build_faiss_index(sentence_embeddings) if len(sentence_chunks) else None
    hard_index = build_faiss_index(hard_embeddings) if len(hard_chunks) else None
    timings["index_build"] = perf_counter() - index_start

    lexical_start = perf_counter()
    sentence_bm25 = _BM25Scorer(
        [lexical_tokens(chunk.text) for chunk in sentence_chunks],
        k1=config.bm25_k1,
        b=config.bm25_b,
    )
    timings["lexical_index"] = perf_counter() - lexical_start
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
            "sentence_chunks": len(sentence_chunks),
            "hard_chunks": len(hard_chunks),
        },
        "context_scope": context_scope,
        "timings_s": timings,
    }

    return PreparedRetrievalCorpus(
        source_blocks=source_blocks,
        sentence_chunks=sentence_chunks,
        hard_chunks=hard_chunks,
        sentence_embeddings=sentence_embeddings,
        hard_embeddings=hard_embeddings,
        sentence_index=sentence_index,
        hard_index=hard_index,
        sentence_bm25=sentence_bm25,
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
