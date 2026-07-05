"""Sentence parsing backends shared by retrieval and structured-context workflows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.shared.semantic_models import select_torch_device


_FALLBACK_SENTENCE_SPLITTERS = (";", ":", ",")
_BUDGET_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]+", flags=re.UNICODE)
_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedSentence:
    """One parser-derived sentence unit."""

    text: str
    start_char: int | None = None
    end_char: int | None = None

def _parse_with_spacy(
    text: str,
    *,
    model_name: str,
) -> tuple[ParsedSentence, ...]:
    nlp, _ = _load_spacy_pipeline(model_name)
    document = nlp(text)
    return tuple(
        ParsedSentence(
            text=_normalize_sentence_text(span.text),
            start_char=int(span.start_char),
            end_char=int(span.end_char),
        )
        for span in document.sents
        if _normalize_sentence_text(span.text)
    )

def _parse_with_stanza(
    text: str,
    *,
    language: str,
) -> tuple[ParsedSentence, ...]:
    pipeline = _load_stanza_pipeline(language)
    document = pipeline(text)
    parsed_sentences: list[ParsedSentence] = []
    cursor = 0
    for sentence in document.sentences:
        sentence_text = _normalize_sentence_text(
            " ".join(token.text for token in sentence.tokens)
        )
        if not sentence_text:
            continue
        start_char = text.find(sentence_text, cursor)
        end_char = None
        if start_char >= 0:
            end_char = start_char + len(sentence_text)
            cursor = end_char
        parsed_sentences.append(
            ParsedSentence(
                text=sentence_text,
                start_char=start_char if start_char >= 0 else None,
                end_char=end_char,
            )
        )
    return tuple(parsed_sentences)

def _split_oversized_sentences(
    sentences: tuple[ParsedSentence, ...],
) -> tuple[tuple[ParsedSentence, ...], int]:
    config = load_structuring_config()
    normalized: list[ParsedSentence] = []
    long_sentence_split_count = 0
    for sentence in sentences:
        normalized_text = _normalize_sentence_text(sentence.text)
        was_oversized = (
            _approximate_token_count(normalized_text) > config.max_sentence_tokens
        )
        split_sentences = _split_one_oversized_sentence(
            sentence,
            max_sentence_tokens=config.max_sentence_tokens,
        )
        if was_oversized and len(split_sentences) > 1:
            long_sentence_split_count += 1
        normalized.extend(split_sentences)
    return tuple(normalized), long_sentence_split_count

def _split_one_oversized_sentence(
    sentence: ParsedSentence,
    *,
    max_sentence_tokens: int,
) -> list[ParsedSentence]:
    normalized_text = _normalize_sentence_text(sentence.text)
    if not normalized_text:
        return []

    if _approximate_token_count(normalized_text) <= max_sentence_tokens:
        return [
            ParsedSentence(
                text=normalized_text,
                start_char=sentence.start_char,
                end_char=sentence.end_char,
            )
        ]

    pieces = _split_once_by_delimiter(normalized_text)
    if pieces is None:
        split_sentences = _split_by_token_budget(
            normalized_text,
            max_sentence_tokens=max_sentence_tokens,
        )
        return _apply_local_char_offsets(
            split_sentences,
            parent_text=normalized_text,
            parent_start_char=sentence.start_char,
        )

    rebuilt: list[ParsedSentence] = []
    for piece in pieces:
        rebuilt.extend(
            _split_by_token_budget(
                piece,
                max_sentence_tokens=max_sentence_tokens,
            )
        )
    return _apply_local_char_offsets(
        rebuilt,
        parent_text=normalized_text,
        parent_start_char=sentence.start_char,
    )

def _split_once_by_delimiter(text: str) -> list[str] | None:
    for delimiter in _FALLBACK_SENTENCE_SPLITTERS:
        pieces = [
            f"{piece.strip()}{delimiter}".strip()
            for piece in text.split(delimiter)
            if piece.strip()
        ]
        if len(pieces) > 1:
            if not text.rstrip().endswith(delimiter):
                pieces[-1] = pieces[-1][: -len(delimiter)].strip()
            return pieces
    return None

def _split_by_token_budget(
    text: str,
    *,
    max_sentence_tokens: int,
) -> list[ParsedSentence]:
    tokens = text.split()
    chunk_size = max(1, max_sentence_tokens)
    return [
        ParsedSentence(text=" ".join(tokens[start : start + chunk_size]).strip())
        for start in range(0, len(tokens), chunk_size)
        if " ".join(tokens[start : start + chunk_size]).strip()
    ]


def _apply_local_char_offsets(
    sentences: list[ParsedSentence],
    *,
    parent_text: str,
    parent_start_char: int | None,
) -> list[ParsedSentence]:
    if parent_start_char is None:
        return sentences

    rebuilt: list[ParsedSentence] = []
    cursor = 0
    for sentence in sentences:
        local_start = parent_text.find(sentence.text, cursor)
        if local_start < 0:
            rebuilt.append(sentence)
            continue
        local_end = local_start + len(sentence.text)
        rebuilt.append(
            ParsedSentence(
                text=sentence.text,
                start_char=parent_start_char + local_start,
                end_char=parent_start_char + local_end,
            )
        )
        cursor = local_end
    return rebuilt

def _normalize_sentence_text(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", text).strip()

def _approximate_token_count(text: str) -> int:
    return len(_BUDGET_TOKEN_PATTERN.findall(text))

def _load_spacy_pipeline(model_name: str):
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is required for parser-based sentence segmentation. Install the project with the context extra."
        ) from exc

    try:
        pipeline = spacy.load(
            model_name,
            exclude=["ner", "lemmatizer", "textcat"],
        )
        return pipeline, "dependency_parser"
    except OSError as exc:
        raise RuntimeError(
            "The configured spaCy sentence parser model is not available locally. "
            f"Install {model_name!r} before using the spacyparser backend."
        ) from exc

def _load_stanza_pipeline(language: str):
    try:
        import stanza
        from stanza.pipeline.core import DownloadMethod
    except ImportError as exc:
        raise RuntimeError(
            "Stanza is required for stanza-based sentence segmentation. Install the project with the context extra."
        ) from exc

    use_gpu = select_torch_device() == "cuda"
    try:
        return stanza.Pipeline(
            lang=language,
            processors="tokenize",
            use_gpu=use_gpu,
            logging_level="ERROR",
            download_method=DownloadMethod.REUSE_RESOURCES,
        )
    except Exception as exc:
        raise RuntimeError(
            "Stanza sentence segmentation resources are not available locally. "
            f"Install the '{language}' tokenize resources before using the stanza parser backend."
        ) from exc

def resolve_sentence_parser_backend(parser_backend: str | None = None) -> str:
    """Resolve the configured sentence parser backend."""

    if parser_backend is not None:
        return parser_backend
    return load_structuring_config().sentence_parser_backend

def describe_sentence_parser(parser_backend: str | None = None) -> dict[str, object]:
    """Describe the active sentence parser backend and runtime mode."""

    resolved_backend = resolve_sentence_parser_backend(parser_backend)
    config = load_structuring_config()
    if resolved_backend == "spacyparser":
        _, runtime_mode = _load_spacy_pipeline(config.spacy_sentence_model)
        return {
            "backend": resolved_backend,
            "model": config.spacy_sentence_model,
            "mode": runtime_mode,
        }
    if resolved_backend == "stanzaparser":
        return {
            "backend": resolved_backend,
            "language": config.stanza_sentence_language,
            "mode": "tokenize",
        }
    raise ValueError(f"Unsupported sentence parser backend: {resolved_backend}")

def parse_sentences(
    text: str,
    *,
    parser_backend: str | None = None,
) -> tuple[ParsedSentence, ...]:
    """Split text into parser-derived sentence units."""

    parsed_sentences, _ = parse_sentences_with_stats(
        text,
        parser_backend=parser_backend,
    )
    return parsed_sentences

def parse_sentences_with_stats(
    text: str,
    *,
    parser_backend: str | None = None,
) -> tuple[tuple[ParsedSentence, ...], int]:
    """Split text into parser-derived sentence units."""

    normalized_text = text.strip()
    if not normalized_text:
        return (), 0

    resolved_backend = resolve_sentence_parser_backend(parser_backend)
    config = load_structuring_config()
    if resolved_backend == "spacyparser":
        parsed_sentences = _parse_with_spacy(
            normalized_text,
            model_name=config.spacy_sentence_model,
        )
    elif resolved_backend == "stanzaparser":
        parsed_sentences = _parse_with_stanza(
            normalized_text,
            language=config.stanza_sentence_language,
        )
    else:
        raise ValueError(f"Unsupported sentence parser backend: {resolved_backend}")

    return _split_oversized_sentences(parsed_sentences)

def split_sentence_texts(
    text: str,
    *,
    parser_backend: str | None = None,
) -> tuple[str, ...]:
    """Return only the sentence texts produced by the active parser backend."""

    return tuple(
        sentence.text for sentence in parse_sentences(text, parser_backend=parser_backend)
    )
