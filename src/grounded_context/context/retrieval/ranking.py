"""Rank, expand, and pack retrieval units before rendering."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from grounded_context.context.shared.budgeting import (
    build_budgeted_block,
    pack_ranked_blocks,
)
from grounded_context.context.shared.text_blocks import (
    join_compact_text_blocks,
    lexical_tokens,
)

from .chunks import RetrievalChunk


@dataclass(frozen=True)
class ScoredChunk:
    """Retrieval chunk plus the scores used to rank it."""

    chunk: RetrievalChunk
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    final_score: float = 0.0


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

            idf = math.log(
                1
                + (self.doc_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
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
        (chunk.document_index, chunk.sentence_start): chunk for chunk in sentence_chunks
    }
    selected_sentences: dict[tuple[int, int], ScoredChunk] = {}
    for seed in seeds:
        for sentence_index in range(
            max(0, seed.chunk.sentence_start - window_size),
            seed.chunk.sentence_end + window_size + 1,
        ):
            key = (seed.chunk.document_index, sentence_index)
            sentence_chunk = sentence_lookup.get(key)
            if sentence_chunk is None:
                continue
            current = selected_sentences.get(key)
            candidate = ScoredChunk(
                chunk=sentence_chunk,
                semantic_score=seed.semantic_score,
                lexical_score=seed.lexical_score,
                final_score=seed.final_score,
            )
            if current is None or candidate.final_score > current.final_score:
                selected_sentences[key] = candidate

    expanded: list[ScoredChunk] = []
    grouped_by_document: dict[int, list[ScoredChunk]] = {}
    for (_, _), chunk in selected_sentences.items():
        grouped_by_document.setdefault(chunk.chunk.document_index, []).append(chunk)

    for selected_in_document in grouped_by_document.values():
        ordered_selected = sorted(
            selected_in_document,
            key=lambda item: item.chunk.sentence_start,
        )
        window_items: list[ScoredChunk] = []
        for selected_chunk in ordered_selected:
            if (
                window_items
                and selected_chunk.chunk.sentence_start
                != window_items[-1].chunk.sentence_end + 1
            ):
                expanded.append(_build_sentence_window_chunk(window_items))
                window_items = []
            window_items.append(selected_chunk)
        if window_items:
            expanded.append(_build_sentence_window_chunk(window_items))

    return sorted(expanded, key=lambda item: item.final_score, reverse=True)[:limit]


def _render_ranked_chunks(chunks: list[ScoredChunk]) -> str:
    if not chunks:
        return ""

    return join_compact_text_blocks(item.chunk.text for item in chunks)


def _sort_chunks_for_rendering(chunks: list[ScoredChunk]) -> list[ScoredChunk]:
    return sorted(
        chunks,
        key=lambda item: (
            item.chunk.document_index,
            item.chunk.sentence_start,
            item.chunk.sentence_end,
            item.chunk.chunk_id,
        ),
    )


def _pack_ranked_chunks(
    chunks: list[ScoredChunk],
    *,
    budget_tokens: int | None,
) -> list[ScoredChunk]:
    ranked_budgeted_blocks = [
        build_budgeted_block(
            block_id=item.chunk.chunk_id,
            text=item.chunk.text,
            rendered_text=item.chunk.text,
        )
        for item in chunks
    ]
    selected_ids = {
        block.block_id
        for block in pack_ranked_blocks(
            ranked_budgeted_blocks,
            budget_tokens=budget_tokens,
        )
    }
    return [item for item in chunks if item.chunk.chunk_id in selected_ids]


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


def _build_sentence_window_chunk(window_items: list[ScoredChunk]) -> ScoredChunk:
    first_chunk = window_items[0].chunk
    last_chunk = window_items[-1].chunk
    merged_text = " ".join(item.chunk.text for item in window_items).strip()
    return ScoredChunk(
        chunk=RetrievalChunk(
            chunk_id=(
                "W"
                f"{first_chunk.document_index:03d}-"
                f"{first_chunk.sentence_start:03d}-"
                f"{last_chunk.sentence_end:03d}"
            ),
            document_index=first_chunk.document_index,
            document_title=first_chunk.document_title,
            text=merged_text,
            token_count=sum(item.chunk.token_count for item in window_items),
            sentence_start=first_chunk.sentence_start,
            sentence_end=last_chunk.sentence_end,
            lexical_tokens=tuple(lexical_tokens(merged_text)),
        ),
        semantic_score=max(item.semantic_score for item in window_items),
        lexical_score=max(item.lexical_score for item in window_items),
        final_score=max(item.final_score for item in window_items),
    )
