"""Helpers for rendering, splitting, and counting textual context blocks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from .sentence_parsing import parse_sentences_with_stats, split_sentence_texts

_TITLED_BLOCK_PATTERN = re.compile(
    r"^(?P<title>[^\n]+)\n(?P<underline>-{3,})\n(?P<content>.*)$",
    flags=re.DOTALL,
)
_PASSAGE_BLOCK_PATTERN = re.compile(
    r"^(?P<title>passage\s+\d+:)\s*(?P<content>.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_LEXICAL_TOKEN_PATTERN = re.compile(r"\b\w+\b")
# Token-like units used only for rough prompt budgeting, not linguistic tokenization.
_BUDGET_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]+", flags=re.UNICODE)


@dataclass(frozen=True)
class SourceTextBlock:
    title: str
    text: str


@dataclass(frozen=True)
class CaseTextSpan:
    case_id: str
    start_char: int
    end_char: int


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


def split_source_blocks_for_modeling(context: str) -> tuple[SourceTextBlock, ...]:
    """Split a context into content-only blocks safe for model-facing workflows."""

    return tuple(
        SourceTextBlock(
            title="",
            text=block.text.strip(),
        )
        for block in split_source_blocks(context)
        if block.text.strip()
    )


def sanitize_model_facing_context(context: str) -> str:
    """Remove benchmark markup and return clean model-facing context text."""

    return join_compact_text_blocks(
        block.text.strip() for block in split_source_blocks_for_modeling(context)
    )


def build_continuous_corpus_with_spans(
    case_texts: Iterable[tuple[str, str]],
) -> tuple[str, tuple[CaseTextSpan, ...]]:
    """Join ordered case texts into one corpus while keeping case-level char spans."""

    fragments: list[str] = []
    spans: list[CaseTextSpan] = []
    cursor = 0
    for case_id, text in case_texts:
        normalized_text = text.strip()
        if not normalized_text:
            continue
        if fragments:
            fragments.append("\n")
            cursor += 1
        start_char = cursor
        fragments.append(normalized_text)
        cursor += len(normalized_text)
        spans.append(
            CaseTextSpan(
                case_id=case_id,
                start_char=start_char,
                end_char=cursor,
            )
        )
    return "".join(fragments), tuple(spans)


def render_titled_block(title: str, content: str) -> str:
    """Render a titled block with a matching underline."""

    normalized = content.strip()
    return "\n".join([title, "-" * len(title), normalized])


def join_rendered_blocks(blocks: Iterable[str | None]) -> str:
    """Join non-empty rendered blocks with blank lines."""

    return "\n\n".join(block for block in blocks if block and block.strip())


def join_compact_text_blocks(blocks: Iterable[str | None]) -> str:
    """Join non-empty text spans with a light single-line separator."""

    return "\n".join(block.strip() for block in blocks if block and block.strip())


def split_into_sentences(
    text: str,
    *,
    parser_backend: str | None = None,
) -> tuple[str, ...]:
    """Split text into parser-based sentence units."""

    return split_sentence_texts(text, parser_backend=parser_backend)


def iter_atomic_blocks(
    context: str,
    *,
    parser_backend: str | None = None,
) -> Iterable[tuple[str, str]]:
    """Yield parser-based atomic blocks while preserving their source title."""

    atomic_blocks, _ = collect_atomic_blocks(
        context,
        parser_backend=parser_backend,
    )
    yield from atomic_blocks


def collect_atomic_blocks(
    context: str,
    *,
    parser_backend: str | None = None,
) -> tuple[tuple[tuple[str, str], ...], int]:
    """Collect parser-based atomic blocks and count long-sentence safety splits."""

    atomic_blocks: list[tuple[str, str]] = []
    long_sentence_split_count = 0
    for source_block in split_source_blocks_for_modeling(context):
        sentences, block_long_sentence_split_count = parse_sentences_with_stats(
            source_block.text,
            parser_backend=parser_backend,
        )
        long_sentence_split_count += block_long_sentence_split_count
        for sentence in sentences:
            normalized = sentence.text.strip()
            if normalized:
                atomic_blocks.append((source_block.title, normalized))
    return tuple(atomic_blocks), long_sentence_split_count


def approximate_token_count(text: str) -> int:
    """Count token-like regex units for budgeting, not provider tokenizer tokens."""

    return len(_BUDGET_TOKEN_PATTERN.findall(text))


def lexical_tokens(text: str) -> list[str]:
    """Tokenize text for lexical retrieval with a compact, stable policy."""

    return [token.lower() for token in _LEXICAL_TOKEN_PATTERN.findall(text)]
