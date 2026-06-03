"""Context structuring helpers backed by spaCy."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from functools import lru_cache

from grounded_context.prompting import build_titled_block


DEFAULT_SPACY_MODEL = "en_core_web_sm"

NEGATION_LEMMAS = {"no", "not", "never", "neither", "nor", "without"}
ABSOLUTE_SCOPE_LEMMAS = {"all", "always", "every", "never", "none", "only"}
FREQUENCY_LEMMAS = {"always", "frequently", "never", "often", "rarely", "usually"}
MODAL_UNCERTAINTY_LEMMAS = {"may", "might", "could", "possibly", "likely", "perhaps"}
CONDITION_LEMMAS = {"if", "unless", "provided", "providing"}
CAUSE_LEMMAS = {"because", "cause", "caused", "causing", "due", "since"}
RESULT_LEMMAS = {"therefore", "thus", "consequently", "hence"}
CONTRAST_LEMMAS = {"but", "however", "whereas", "instead"}
TEMPORAL_LEMMAS = {"before", "after", "when", "then", "during", "while"}
EVIDENCE_ATTRIBUTION_PATTERNS = (
    re.compile(r"\baccording to\b", flags=re.IGNORECASE),
    re.compile(r"\bbased on\b", flags=re.IGNORECASE),
    re.compile(r"\breported by\b", flags=re.IGNORECASE),
    re.compile(r"\bsaid by\b", flags=re.IGNORECASE),
)
NUMERIC_ENTITY_LABELS = {"CARDINAL", "DATE", "MONEY", "ORDINAL", "PERCENT", "QUANTITY", "TIME"}


@dataclass(frozen=True)
class SentenceFeatures:
    """Sentence-level features extracted from a context block."""

    text: str
    tags: tuple[str, ...]
    token_count: int


@dataclass(frozen=True)
class StructuredBlock:
    """Context block with sentence-level annotations."""

    title: str
    sentences: tuple[SentenceFeatures, ...]
    is_titled_block: bool


def annotate_context_blocks(context: str) -> tuple[StructuredBlock, ...]:
    """Return reusable sentence-level annotations for a context string."""

    nlp = _load_spacy_model()
    structured_blocks: list[StructuredBlock] = []

    for raw_block in _split_context_blocks(context):
        title, content, is_titled_block = _split_block(raw_block)
        if not content:
            continue

        doc = nlp(content)
        sentences: list[SentenceFeatures] = []
        for sentence in doc.sents:
            sentence_text = sentence.text.strip()
            if not sentence_text:
                continue
            sentences.append(
                SentenceFeatures(
                    text=sentence_text,
                    tags=_detect_tags(sentence),
                    token_count=_approximate_token_count(sentence_text),
                )
            )

        if not sentences:
            normalized = content.strip()
            if normalized:
                sentences.append(
                    SentenceFeatures(
                        text=normalized,
                        tags=("ASSERTION",),
                        token_count=_approximate_token_count(normalized),
                    )
                )

        structured_blocks.append(
            StructuredBlock(
                title=title,
                sentences=tuple(sentences),
                is_titled_block=is_titled_block,
            )
        )

    return tuple(structured_blocks)


def structure_context(context: str) -> str:
    """Annotate a context with explicit logical and discourse tags."""

    rendered_blocks: list[str] = []
    for block in annotate_context_blocks(context):
        rendered_sentences = [
            f"[{' | '.join(sentence.tags)}] {sentence.text}" for sentence in block.sentences
        ]
        rendered_blocks.append(_render_block(block.title, rendered_sentences, block.is_titled_block))

    return "\n\n".join(rendered_blocks)


def summarize_context_window(context: str, *, target_tokens: int) -> str:
    """Compress a long context window using query-agnostic sentence selection."""

    blocks = annotate_context_blocks(context)
    if not blocks or target_tokens <= 0:
        return context.strip()

    selected = _select_summary_sentences(blocks, target_tokens)
    if not selected:
        return context.strip()

    rendered_blocks: list[str] = []
    for block, sentences in selected:
        rendered_blocks.append(
            _render_block(
                block.title,
                [sentence.text for sentence in sentences],
                block.is_titled_block,
            )
        )

    return "\n\n".join(rendered_blocks)


@lru_cache(maxsize=1)
def _load_spacy_model():
    try:
        import spacy
    except ImportError as exc:
        raise RuntimeError(
            "spaCy is required for context_structured variants. "
            "Install the project with the context extra and download the English model."
        ) from exc

    model_name = os.getenv("SPACY_MODEL", DEFAULT_SPACY_MODEL)
    try:
        return spacy.load(model_name)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{model_name}' is required for context_structured variants. "
            "Download it before running those variants."
        ) from exc


def _split_context_blocks(context: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", context.strip()) if block.strip()]


def _split_block(block: str) -> tuple[str, str, bool]:
    titled_match = re.match(
        r"^(?P<title>[^\n]+)\n(?P<underline>-{3,})\n(?P<content>.*)$",
        block,
        flags=re.DOTALL,
    )
    if titled_match:
        return titled_match.group("title").strip(), titled_match.group("content").strip(), True

    passage_match = re.match(
        r"^(?P<title>passage\s+\d+:)\s*(?P<content>.*)$",
        block,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if passage_match:
        return passage_match.group("title"), passage_match.group("content").strip(), False

    return "passage", block.strip(), False


def _detect_tags(sentence) -> tuple[str, ...]:
    tags: list[str] = []
    lemmas = {token.lemma_.lower() for token in sentence if token.lemma_}
    lowered_text = sentence.text.lower()

    if any(token.dep_ == "neg" for token in sentence) or NEGATION_LEMMAS & lemmas:
        tags.append("NEGATION")
    if ABSOLUTE_SCOPE_LEMMAS & lemmas:
        tags.append("ABSOLUTE_SCOPE")
    if FREQUENCY_LEMMAS & lemmas:
        tags.append("FREQUENCY_CUE")
    if MODAL_UNCERTAINTY_LEMMAS & lemmas:
        tags.append("MODAL_UNCERTAINTY")
    if CONDITION_LEMMAS & lemmas:
        tags.append("CONDITION")
    if CAUSE_LEMMAS & lemmas:
        tags.append("CAUSE")
    if RESULT_LEMMAS & lemmas:
        tags.append("RESULT")
    if CONTRAST_LEMMAS & lemmas:
        tags.append("CONTRAST")
    if TEMPORAL_LEMMAS & lemmas:
        tags.append("TEMPORAL_RELATION")
    if any(pattern.search(lowered_text) for pattern in EVIDENCE_ATTRIBUTION_PATTERNS):
        tags.append("EVIDENCE_ATTRIBUTION")
    if any(token.like_num for token in sentence) or any(
        entity.label_ in NUMERIC_ENTITY_LABELS for entity in sentence.ents
    ):
        tags.append("NUMERIC_SCOPE")

    if not tags:
        tags.append("ASSERTION")

    return tuple(tags)


def _select_summary_sentences(
    blocks: tuple[StructuredBlock, ...],
    target_tokens: int,
) -> list[tuple[StructuredBlock, list[SentenceFeatures]]]:
    indexed_candidates: list[tuple[int, int, float, SentenceFeatures]] = []
    for block_index, block in enumerate(blocks):
        for sentence_index, sentence in enumerate(block.sentences):
            indexed_candidates.append(
                (
                    block_index,
                    sentence_index,
                    _sentence_score(sentence, sentence_index),
                    sentence,
                )
            )

    if not indexed_candidates:
        return []

    selected_keys: set[tuple[int, int]] = set()
    selected_tokens = 0

    for block_index, block in enumerate(blocks):
        if not block.sentences:
            continue
        best_sentence_index, best_sentence = max(
            enumerate(block.sentences),
            key=lambda item: _sentence_score(item[1], item[0]),
        )
        selected_tokens = _try_select_sentence(
            block_index=block_index,
            sentence_index=best_sentence_index,
            sentence=best_sentence,
            selected_keys=selected_keys,
            selected_tokens=selected_tokens,
            target_tokens=target_tokens,
        )

    ranked_candidates = sorted(
        indexed_candidates,
        key=lambda item: (-item[2], item[0], item[1]),
    )
    for block_index, sentence_index, _, sentence in ranked_candidates:
        selected_tokens = _try_select_sentence(
            block_index=block_index,
            sentence_index=sentence_index,
            sentence=sentence,
            selected_keys=selected_keys,
            selected_tokens=selected_tokens,
            target_tokens=target_tokens,
        )

    if not selected_keys:
        selected_keys.add((0, 0))

    selected_by_block: list[tuple[StructuredBlock, list[SentenceFeatures]]] = []
    for block_index, block in enumerate(blocks):
        chosen_sentences = [
            sentence
            for sentence_index, sentence in enumerate(block.sentences)
            if (block_index, sentence_index) in selected_keys
        ]
        if chosen_sentences:
            selected_by_block.append((block, chosen_sentences))

    return selected_by_block


def _try_select_sentence(
    *,
    block_index: int,
    sentence_index: int,
    sentence: SentenceFeatures,
    selected_keys: set[tuple[int, int]],
    selected_tokens: int,
    target_tokens: int,
) -> int:
    key = (block_index, sentence_index)
    if key in selected_keys:
        return selected_tokens

    if selected_tokens and selected_tokens + sentence.token_count > target_tokens:
        return selected_tokens

    selected_keys.add(key)
    return selected_tokens + sentence.token_count


def _sentence_score(sentence: SentenceFeatures, sentence_index: int) -> float:
    score = 1.0
    informative_tag_count = len([tag for tag in sentence.tags if tag != "ASSERTION"])
    score += 0.25 * informative_tag_count
    if sentence_index == 0:
        score += 0.15
    if 6 <= sentence.token_count <= 40:
        score += 0.1
    return score


def _approximate_token_count(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def _render_block(title: str, lines: list[str], is_titled_block: bool) -> str:
    if not lines:
        return ""

    content = "\n".join(lines)
    if is_titled_block:
        return build_titled_block(title, content)
    return f"{title}\n{content}"
