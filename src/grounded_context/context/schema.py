"""Shared schema objects for structured-context rendering."""

from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_GLINER_MODEL = "fastino/gliner2-base-v1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RELATION_MODEL = "cross-encoder/nli-deberta-v3-base"
DEFAULT_TAG_THRESHOLD = 0.45
DEFAULT_ENTITY_THRESHOLD = 0.45
DEFAULT_RELATION_THRESHOLD = 0.55
DEFAULT_NEIGHBOR_COUNT = 3
DEFAULT_MAX_VISIBLE_RELATIONS = 4
DEFAULT_GLINER_BATCH_SIZE = 8


TAG_SCHEMA: dict[str, str] = {
    "NEGATION": "Explicit language that negates or rejects a proposition.",
    "ABSOLUTE_SCOPE": "Language expressing absolutes, universals, or exclusivity.",
    "FREQUENCY": "Language expressing frequency or recurrence.",
    "MODAL_UNCERTAINTY": "Language expressing uncertainty, possibility, or hedging.",
    "NUMERIC": "A numeric, quantitative, percentage, money, date, or time expression.",
    "TEMPORAL": "A temporal expression or ordering cue.",
    "CONDITION": "A local condition or prerequisite stated in the block.",
    "CAUSE": "A local causal explanation or trigger stated in the block.",
    "RESULT": "A local result or consequence stated in the block.",
    "CONTRAST": "A local contrast or opposition cue stated in the block.",
    "EVIDENCE_ATTRIBUTION": "An explicit attribution of evidence or claim to a source.",
    "EXCEPTION": "An exception, limitation, or carve-out stated in the block.",
    "COMPARISON": "A comparison between alternatives, magnitudes, or options.",
}

ENTITY_SCHEMA: dict[str, str] = {
    "RELEVANT_ENTITY": (
        "A person, organization, place, institution, role, object, or named concept "
        "that is central to the meaning of the block."
    ),
    "SOURCE_ENTITY": (
        "A speaker, authority, publication, institution, or document explicitly cited "
        "as the source of a claim."
    ),
}

RELATION_HYPOTHESES: dict[str, str] = {
    "CONTRAST": "The first block presents information that contrasts with the second block.",
    "CAUSE_FROM": "The first block describes an outcome caused or explained by the second block.",
    "RESULT_FOR": "The first block gives a result or consequence for the second block.",
    "CONDITION_WITH": "The first block depends on a condition stated in the second block.",
    "TEMPORAL_BEFORE": "The event or situation in the first block happens before the second block.",
    "TEMPORAL_AFTER": "The event or situation in the first block happens after the second block.",
    "EVIDENCE_FROM": "The first block attributes or draws evidence from the second block.",
    "SUPPORTS": "The first block supports or strengthens the claim made in the second block.",
    "CORROBORATES": (
        "The first block independently corroborates the same claim or conclusion as the second block."
    ),
    "SAME_OR_SIMILAR_ENTITY": (
        "The first and second blocks refer to the same or nearly the same entity."
    ),
    "LINKED_ENTITIES": (
        "The first and second blocks describe different entities that are directly linked."
    ),
}

VISIBLE_RELATION_LABELS = (
    "CONTRAST",
    "CAUSE_FROM",
    "RESULT_FOR",
    "CONDITION_WITH",
    "TEMPORAL_BEFORE",
    "TEMPORAL_AFTER",
    "EVIDENCE_FROM",
    "SUPPORTS",
    "CORROBORATES",
)
INTERNAL_RELATION_LABELS = frozenset({"SAME_OR_SIMILAR_ENTITY", "LINKED_ENTITIES"})
ANCHOR_TAG_ORDER = tuple(TAG_SCHEMA)


@dataclass(frozen=True)
class ContextAnchor:
    tag: str
    text: str
    start: int | None = None
    end: int | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class ContextEntity:
    label: str
    text: str
    start: int | None = None
    end: int | None = None
    confidence: float | None = None


@dataclass(frozen=True)
class ContextRelation:
    label: str
    target_block_id: str
    confidence: float | None = None
    internal_only: bool = False


@dataclass(frozen=True)
class StructuredContextBlock:
    block_id: str
    title: str
    text: str
    tags: tuple[str, ...]
    anchors: tuple[ContextAnchor, ...]
    entities: tuple[ContextEntity, ...]
    relations: tuple[ContextRelation, ...]
    token_count: int


@dataclass(frozen=True)
class NeighborCandidate:
    target_block_id: str
    score: float


@dataclass(frozen=True)
class StructuringConfig:
    gliner_model: str = DEFAULT_GLINER_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    relation_model: str = DEFAULT_RELATION_MODEL
    tag_threshold: float = DEFAULT_TAG_THRESHOLD
    entity_threshold: float = DEFAULT_ENTITY_THRESHOLD
    relation_threshold: float = DEFAULT_RELATION_THRESHOLD
    neighbor_count: int = DEFAULT_NEIGHBOR_COUNT
    max_visible_relations: int = DEFAULT_MAX_VISIBLE_RELATIONS
    gliner_batch_size: int = DEFAULT_GLINER_BATCH_SIZE


def load_structuring_config() -> StructuringConfig:
    """Load context-structuring configuration from environment variables."""

    return StructuringConfig(
        gliner_model=os.getenv("STRUCTURED_CONTEXT_GLINER_MODEL", DEFAULT_GLINER_MODEL),
        embedding_model=os.getenv(
            "STRUCTURED_CONTEXT_EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL,
        ),
        relation_model=os.getenv(
            "STRUCTURED_CONTEXT_RELATION_MODEL",
            DEFAULT_RELATION_MODEL,
        ),
        tag_threshold=float(
            os.getenv("STRUCTURED_CONTEXT_TAG_THRESHOLD", str(DEFAULT_TAG_THRESHOLD))
        ),
        entity_threshold=float(
            os.getenv("STRUCTURED_CONTEXT_ENTITY_THRESHOLD", str(DEFAULT_ENTITY_THRESHOLD))
        ),
        relation_threshold=float(
            os.getenv(
                "STRUCTURED_CONTEXT_RELATION_THRESHOLD",
                str(DEFAULT_RELATION_THRESHOLD),
            )
        ),
        neighbor_count=int(
            os.getenv("STRUCTURED_CONTEXT_NEIGHBOR_COUNT", str(DEFAULT_NEIGHBOR_COUNT))
        ),
        max_visible_relations=int(
            os.getenv(
                "STRUCTURED_CONTEXT_MAX_VISIBLE_RELATIONS",
                str(DEFAULT_MAX_VISIBLE_RELATIONS),
            )
        ),
        gliner_batch_size=int(
            os.getenv("STRUCTURED_CONTEXT_GLINER_BATCH_SIZE", str(DEFAULT_GLINER_BATCH_SIZE))
        ),
    )
