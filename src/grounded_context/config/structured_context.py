"""Configuration for structured-context annotation, rendering, and summarization."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_STRUCTURED_CONTEXT_GLINER_MODEL = "fastino/gliner2-base-v1"
DEFAULT_STRUCTURED_CONTEXT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_STRUCTURED_CONTEXT_RELATION_MODEL = "cross-encoder/nli-deberta-v3-base"
DEFAULT_STRUCTURED_CONTEXT_SENTENCE_PARSER_BACKEND = "spacyparser"
DEFAULT_STRUCTURED_CONTEXT_SPACY_SENTENCE_MODEL = "en_core_web_sm"
DEFAULT_STRUCTURED_CONTEXT_STANZA_SENTENCE_LANGUAGE = "en"
DEFAULT_STRUCTURED_CONTEXT_TAG_THRESHOLD = 0.45
DEFAULT_STRUCTURED_CONTEXT_ENTITY_THRESHOLD = 0.45
DEFAULT_STRUCTURED_CONTEXT_RELATION_THRESHOLD = 0.55
DEFAULT_STRUCTURED_CONTEXT_NEIGHBOR_COUNT = 3
DEFAULT_STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS = 4
DEFAULT_STRUCTURED_CONTEXT_GLINER_BATCH_SIZE = 8

DEFAULT_SUMMARY_TAG_BONUS_WEIGHT = 0.03
DEFAULT_SUMMARY_ENTITY_BONUS_WEIGHT = 0.02
DEFAULT_STRUCTURED_SUMMARY_BATCH_TOKENS = 1600
DEFAULT_STRUCTURED_SUMMARY_OUTPUT_TOKENS = 25000
DEFAULT_STRUCTURED_SUMMARY_MAX_DEPTH = 4
DEFAULT_STRUCTURED_CONTEXT_MAX_SENTENCE_TOKENS = 80


@dataclass(frozen=True)
class StructuringConfig:
    """Configuration that governs structured-context annotation and relation inference."""

    gliner_model: str = DEFAULT_STRUCTURED_CONTEXT_GLINER_MODEL
    embedding_model: str = DEFAULT_STRUCTURED_CONTEXT_EMBEDDING_MODEL
    relation_model: str = DEFAULT_STRUCTURED_CONTEXT_RELATION_MODEL
    sentence_parser_backend: str = DEFAULT_STRUCTURED_CONTEXT_SENTENCE_PARSER_BACKEND
    spacy_sentence_model: str = DEFAULT_STRUCTURED_CONTEXT_SPACY_SENTENCE_MODEL
    stanza_sentence_language: str = DEFAULT_STRUCTURED_CONTEXT_STANZA_SENTENCE_LANGUAGE
    tag_threshold: float = DEFAULT_STRUCTURED_CONTEXT_TAG_THRESHOLD
    entity_threshold: float = DEFAULT_STRUCTURED_CONTEXT_ENTITY_THRESHOLD
    relation_threshold: float = DEFAULT_STRUCTURED_CONTEXT_RELATION_THRESHOLD
    neighbor_count: int = DEFAULT_STRUCTURED_CONTEXT_NEIGHBOR_COUNT
    max_visible_relations: int = DEFAULT_STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS
    gliner_batch_size: int = DEFAULT_STRUCTURED_CONTEXT_GLINER_BATCH_SIZE
    summary_tag_bonus_weight: float = DEFAULT_SUMMARY_TAG_BONUS_WEIGHT
    summary_entity_bonus_weight: float = DEFAULT_SUMMARY_ENTITY_BONUS_WEIGHT
    structured_summary_batch_tokens: int = DEFAULT_STRUCTURED_SUMMARY_BATCH_TOKENS
    structured_summary_output_tokens: int = DEFAULT_STRUCTURED_SUMMARY_OUTPUT_TOKENS
    structured_summary_max_depth: int = DEFAULT_STRUCTURED_SUMMARY_MAX_DEPTH
    max_sentence_tokens: int = DEFAULT_STRUCTURED_CONTEXT_MAX_SENTENCE_TOKENS


def load_structuring_config() -> StructuringConfig:
    """Load structured-context configuration from environment variables."""

    return StructuringConfig(
        gliner_model=os.getenv(
            "STRUCTURED_CONTEXT_GLINER_MODEL",
            DEFAULT_STRUCTURED_CONTEXT_GLINER_MODEL,
        ),
        embedding_model=os.getenv(
            "STRUCTURED_CONTEXT_EMBEDDING_MODEL",
            DEFAULT_STRUCTURED_CONTEXT_EMBEDDING_MODEL,
        ),
        relation_model=os.getenv(
            "STRUCTURED_CONTEXT_RELATION_MODEL",
            DEFAULT_STRUCTURED_CONTEXT_RELATION_MODEL,
        ),
        sentence_parser_backend=os.getenv(
            "STRUCTURED_CONTEXT_SENTENCE_PARSER_BACKEND",
            DEFAULT_STRUCTURED_CONTEXT_SENTENCE_PARSER_BACKEND,
        ),
        spacy_sentence_model=os.getenv(
            "STRUCTURED_CONTEXT_SPACY_SENTENCE_MODEL",
            DEFAULT_STRUCTURED_CONTEXT_SPACY_SENTENCE_MODEL,
        ),
        stanza_sentence_language=os.getenv(
            "STRUCTURED_CONTEXT_STANZA_SENTENCE_LANGUAGE",
            DEFAULT_STRUCTURED_CONTEXT_STANZA_SENTENCE_LANGUAGE,
        ),
        tag_threshold=float(
            os.getenv(
                "STRUCTURED_CONTEXT_TAG_THRESHOLD",
                str(DEFAULT_STRUCTURED_CONTEXT_TAG_THRESHOLD),
            )
        ),
        entity_threshold=float(
            os.getenv(
                "STRUCTURED_CONTEXT_ENTITY_THRESHOLD",
                str(DEFAULT_STRUCTURED_CONTEXT_ENTITY_THRESHOLD),
            )
        ),
        relation_threshold=float(
            os.getenv(
                "STRUCTURED_CONTEXT_RELATION_THRESHOLD",
                str(DEFAULT_STRUCTURED_CONTEXT_RELATION_THRESHOLD),
            )
        ),
        neighbor_count=int(
            os.getenv(
                "STRUCTURED_CONTEXT_NEIGHBOR_COUNT",
                str(DEFAULT_STRUCTURED_CONTEXT_NEIGHBOR_COUNT),
            )
        ),
        max_visible_relations=int(
            os.getenv(
                "STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS",
                str(DEFAULT_STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS),
            )
        ),
        gliner_batch_size=int(
            os.getenv(
                "STRUCTURED_CONTEXT_GLINER_BATCH_SIZE",
                str(DEFAULT_STRUCTURED_CONTEXT_GLINER_BATCH_SIZE),
            )
        ),
        summary_tag_bonus_weight=float(
            os.getenv(
                "STRUCTURED_CONTEXT_SUMMARY_TAG_BONUS_WEIGHT",
                str(DEFAULT_SUMMARY_TAG_BONUS_WEIGHT),
            )
        ),
        summary_entity_bonus_weight=float(
            os.getenv(
                "STRUCTURED_CONTEXT_SUMMARY_ENTITY_BONUS_WEIGHT",
                str(DEFAULT_SUMMARY_ENTITY_BONUS_WEIGHT),
            )
        ),
        structured_summary_batch_tokens=int(
            os.getenv(
                "STRUCTURED_CONTEXT_SUMMARY_BATCH_TOKENS",
                str(DEFAULT_STRUCTURED_SUMMARY_BATCH_TOKENS),
            )
        ),
        structured_summary_output_tokens=int(
            os.getenv(
                "STRUCTURED_CONTEXT_SUMMARY_OUTPUT_TOKENS",
                str(DEFAULT_STRUCTURED_SUMMARY_OUTPUT_TOKENS),
            )
        ),
        structured_summary_max_depth=int(
            os.getenv(
                "STRUCTURED_CONTEXT_SUMMARY_MAX_DEPTH",
                str(DEFAULT_STRUCTURED_SUMMARY_MAX_DEPTH),
            )
        ),
        max_sentence_tokens=int(
            os.getenv(
                "STRUCTURED_CONTEXT_MAX_SENTENCE_TOKENS",
                str(DEFAULT_STRUCTURED_CONTEXT_MAX_SENTENCE_TOKENS),
            )
        ),
    )
