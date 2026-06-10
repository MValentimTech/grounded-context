"""Helpers for splitting and counting textual context blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable


_TITLED_BLOCK_PATTERN = re.compile(
    r"^(?P<title>[^\n]+)\n(?P<underline>-{3,})\n(?P<content>.*)$",
    flags=re.DOTALL,
)
_PASSAGE_BLOCK_PATTERN = re.compile(
    r"^(?P<title>passage\s+\d+:)\s*(?P<content>.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
_FALLBACK_SENTENCE_SPLITTERS = (";", ":", ",")
_LEXICAL_TOKEN_PATTERN = re.compile(r"\b\w+\b")
# Token-like units used only for rough prompt budgeting, not linguistic tokenization.
_BUDGET_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]+", flags=re.UNICODE)


# Lightweight fallback guard for chat-like text with missing sentence punctuation.
DEFAULT_MAX_SENTENCE_TOKENS = 80


@dataclass(frozen=True)
class SourceTextBlock:
    title: str
    text: str
    case_id: str | None = None
    source_id: str | None = None


def split_source_blocks(context: str) -> tuple[SourceTextBlock, ...]:
    """Split a raw context string into named source blocks."""

    if not context or not context.strip():
        return ()

    blocks: list[SourceTextBlock] = []
    raw_chunks = [chunk.strip() for chunk in re.split(r"\n\s*\n", context.strip()) if chunk.strip()]
    for raw_block in raw_chunks:
        titled_match = _TITLED_BLOCK_PATTERN.match(raw_block)
        if titled_match:
            blocks.append(
                SourceTextBlock(
                    title=titled_match.group("title").strip(),
                    text=titled_match.group("content").strip(),
                )
            )
            continue

        passage_match = _PASSAGE_BLOCK_PATTERN.match(raw_block)
        if passage_match:
            blocks.append(
                SourceTextBlock(
                    title=passage_match.group("title").strip(),
                    text=passage_match.group("content").strip(),
                )
            )
            continue

        blocks.append(SourceTextBlock(title="passage", text=raw_block))

    return tuple(blocks)


def split_into_sentences(text: str) -> tuple[str, ...]:
    """Split a text span into lightweight sentence units."""

    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return ()

    parts = tuple(part.strip() for part in _SENTENCE_BOUNDARY_PATTERN.split(cleaned) if part.strip())
    normalized: list[str] = []
    for part in parts:
        normalized.extend(_split_long_text_unit(part))
    return tuple(normalized)


def iter_atomic_blocks(context: str) -> Iterable[tuple[str, str]]:
    """Yield sentence-level blocks while preserving their source title."""

    for source_block in split_source_blocks(context):
        for sentence in split_into_sentences(source_block.text):
            normalized = sentence.strip()
            if normalized:
                yield source_block.title, normalized


def approximate_token_count(text: str) -> int:
    """Approximate token count with whitespace splitting for budgeting."""

    return len(_BUDGET_TOKEN_PATTERN.findall(text))


def lexical_tokens(text: str) -> list[str]:
    """Tokenize text for lexical retrieval with a compact, stable policy."""

    return [token.lower() for token in _LEXICAL_TOKEN_PATTERN.findall(text)]


def _split_long_text_unit(text: str) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []

    if approximate_token_count(normalized) <= DEFAULT_MAX_SENTENCE_TOKENS:
        return [normalized]

    for delimiter in _FALLBACK_SENTENCE_SPLITTERS:
        pieces = [piece.strip() for piece in normalized.split(delimiter) if piece.strip()]
        if len(pieces) <= 1:
            continue

        rebuilt: list[str] = []
        for piece in pieces:
            candidate = f"{piece}{delimiter}".strip()
            rebuilt.extend(_split_long_text_unit(candidate))
        return rebuilt

    tokens = normalized.split()
    fallback_chunks: list[str] = []
    for start in range(0, len(tokens), DEFAULT_MAX_SENTENCE_TOKENS):
        fallback_chunks.append(
            " ".join(tokens[start : start + DEFAULT_MAX_SENTENCE_TOKENS]).strip()
        )
    return fallback_chunks
