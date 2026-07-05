"""Build retrieval chunks and embeddings from sanitized corpus text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from grounded_context.context.shared.semantic_models import load_sentence_transformer
from grounded_context.context.shared.sentence_parsing import parse_sentences_with_stats
from grounded_context.context.shared.text_blocks import (
    CaseTextSpan,
    SourceTextBlock,
    approximate_token_count,
    lexical_tokens,
)


_NON_WHITESPACE_TOKEN_PATTERN = re.compile(r"\S+")


@dataclass(frozen=True)
class RetrievalChunk:
    chunk_id: str
    document_index: int
    document_title: str
    text: str
    token_count: int
    sentence_start: int
    sentence_end: int
    lexical_tokens: tuple[str, ...] = ()
    provenance_case_ids: tuple[str, ...] = ()


def _ordered_unique_case_ids(case_ids: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for case_id in case_ids:
        normalized_case_id = case_id.strip()
        if not normalized_case_id or normalized_case_id in seen:
            continue
        seen.add(normalized_case_id)
        ordered.append(normalized_case_id)
    return tuple(ordered)


def _case_ids_for_span(
    *,
    start_char: int | None,
    end_char: int | None,
    case_text_spans: tuple[CaseTextSpan, ...],
) -> tuple[str, ...]:
    if start_char is None or end_char is None:
        return ()
    if end_char <= start_char:
        return ()

    overlapping_case_ids = [
        span.case_id
        for span in case_text_spans
        if not (end_char <= span.start_char or start_char >= span.end_char)
    ]
    return _ordered_unique_case_ids(overlapping_case_ids)


def _iter_non_whitespace_tokens_with_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    return tuple(
        (match.group(0), int(match.start()), int(match.end()))
        for match in _NON_WHITESPACE_TOKEN_PATTERN.finditer(text)
    )


def build_source_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
) -> tuple[RetrievalChunk, ...]:
    """Build one retrieval chunk per source passage."""

    chunks: list[RetrievalChunk] = []
    for document_index, source_block in enumerate(source_blocks, start=1):
        chunks.append(
            RetrievalChunk(
                chunk_id=f"P{document_index:03d}",
                document_index=document_index - 1,
                document_title=source_block.title,
                text=source_block.text,
                token_count=approximate_token_count(source_block.text),
                sentence_start=0,
                sentence_end=0,
                lexical_tokens=tuple(lexical_tokens(source_block.text)),
                provenance_case_ids=(),
            )
        )
    return tuple(chunks)


def build_sentence_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
    *,
    parser_backend: str | None = None,
    block_case_ids: tuple[str, ...] | None = None,
    case_text_spans: tuple[CaseTextSpan, ...] | None = None,
) -> tuple[tuple[RetrievalChunk, ...], int]:
    """Split each source block into sentence-sized retrieval chunks."""

    chunks: list[RetrievalChunk] = []
    chunk_counter = 1
    long_sentence_split_count = 0
    if case_text_spans is not None:
        if len(source_blocks) != 1:
            raise ValueError(
                "Continuous retrieval sentence chunking expects exactly one global source block."
            )
        sentences, long_sentence_split_count = parse_sentences_with_stats(
            source_blocks[0].text,
            parser_backend=parser_backend,
        )
        for sentence_index, sentence in enumerate(sentences):
            chunks.append(
                RetrievalChunk(
                    chunk_id=f"S{chunk_counter:03d}",
                    document_index=0,
                    document_title=source_blocks[0].title,
                    text=sentence.text,
                    token_count=approximate_token_count(sentence.text),
                    sentence_start=sentence_index,
                    sentence_end=sentence_index,
                    lexical_tokens=tuple(lexical_tokens(sentence.text)),
                    provenance_case_ids=_case_ids_for_span(
                        start_char=sentence.start_char,
                        end_char=sentence.end_char,
                        case_text_spans=case_text_spans,
                    ),
                )
            )
            chunk_counter += 1
        return tuple(chunks), long_sentence_split_count

    for document_index, source_block in enumerate(source_blocks):
        sentences, block_long_sentence_split_count = parse_sentences_with_stats(
            source_block.text,
            parser_backend=parser_backend,
        )
        long_sentence_split_count += block_long_sentence_split_count
        block_case_id = (
            block_case_ids[document_index]
            if block_case_ids is not None and document_index < len(block_case_ids)
            else ""
        )
        for sentence_index, sentence in enumerate(sentences):
            chunks.append(
                RetrievalChunk(
                    chunk_id=f"S{chunk_counter:03d}",
                    document_index=document_index,
                    document_title=source_block.title,
                    text=sentence.text,
                    token_count=approximate_token_count(sentence.text),
                    sentence_start=sentence_index,
                    sentence_end=sentence_index,
                    lexical_tokens=tuple(lexical_tokens(sentence.text)),
                    provenance_case_ids=((block_case_id,) if block_case_id else ()),
                )
            )
            chunk_counter += 1
    return tuple(chunks), long_sentence_split_count


def build_hard_chunks(
    source_blocks: tuple[SourceTextBlock, ...],
    *,
    chunk_tokens: int,
    overlap_tokens: int,
    block_case_ids: tuple[str, ...] | None = None,
    case_text_spans: tuple[CaseTextSpan, ...] | None = None,
) -> tuple[RetrievalChunk, ...]:
    """Split each source block into fixed-width overlapping chunks."""

    chunks: list[RetrievalChunk] = []
    chunk_counter = 1
    step = max(1, chunk_tokens - overlap_tokens)
    if case_text_spans is not None:
        if len(source_blocks) != 1:
            raise ValueError(
                "Continuous retrieval hard chunking expects exactly one global source block."
            )

        global_text = source_blocks[0].text
        tokens_with_spans = _iter_non_whitespace_tokens_with_spans(global_text)
        if not tokens_with_spans:
            return ()

        start = 0
        while start < len(tokens_with_spans):
            end = min(start + chunk_tokens, len(tokens_with_spans))
            chunk_tokens_with_spans = tokens_with_spans[start:end]
            chunk_text = " ".join(token for token, _, _ in chunk_tokens_with_spans).strip()
            if chunk_text:
                provenance_case_ids = _ordered_unique_case_ids(
                    [
                        case_id
                        for _, token_start, token_end in chunk_tokens_with_spans
                        for case_id in _case_ids_for_span(
                            start_char=token_start,
                            end_char=token_end,
                            case_text_spans=case_text_spans,
                        )
                    ]
                )
                chunks.append(
                    RetrievalChunk(
                        chunk_id=f"H{chunk_counter:03d}",
                        document_index=0,
                        document_title=source_blocks[0].title,
                        text=chunk_text,
                        token_count=end - start,
                        sentence_start=start,
                        sentence_end=end - 1,
                        lexical_tokens=tuple(lexical_tokens(chunk_text)),
                        provenance_case_ids=provenance_case_ids,
                    )
                )
                chunk_counter += 1

            if end == len(tokens_with_spans):
                break
            start += step

        return tuple(chunks)

    for document_index, source_block in enumerate(source_blocks):
        tokens = source_block.text.split()
        if not tokens:
            continue
        block_case_id = (
            block_case_ids[document_index]
            if block_case_ids is not None and document_index < len(block_case_ids)
            else ""
        )

        start = 0
        while start < len(tokens):
            end = min(start + chunk_tokens, len(tokens))
            chunk_text = " ".join(tokens[start:end]).strip()
            if chunk_text:
                chunks.append(
                    RetrievalChunk(
                        chunk_id=f"H{chunk_counter:03d}",
                        document_index=document_index,
                        document_title=source_block.title,
                        text=chunk_text,
                        token_count=end - start,
                        sentence_start=start,
                        sentence_end=end - 1,
                        lexical_tokens=tuple(lexical_tokens(chunk_text)),
                        provenance_case_ids=((block_case_id,) if block_case_id else ()),
                    )
                )
                chunk_counter += 1

            if end == len(tokens):
                break
            start += step

    return tuple(chunks)


def encode_texts(texts: list[str], *, model_name: str):
    """Encode retrieval texts using the configured embedding model."""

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


def encode_query(question: str, *, model_name: str):
    """Encode one retrieval query using the configured embedding model."""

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
