"""Shared schema objects for structured-context rendering."""

from __future__ import annotations

from dataclasses import dataclass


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
    "CONTRASTS_WITH",
    "CAUSES",
    "RESULTS_IN",
    "CONDITIONS",
    "PRECEDES",
    "SUPPORTS",
    "CORROBORATES",
)
INTERNAL_RELATION_LABELS = frozenset({"SAME_ENTITY", "LINKED_ENTITIES", "PREV", "NEXT"})
ANCHOR_TAG_ORDER = tuple(TAG_SCHEMA)
STRONG_ANCHOR_TAGS = (
    "NUMERIC",
    "TEMPORAL",
    "CONDITION",
    "CAUSE",
    "NEGATION",
)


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
    semantic_score: float = 0.0
    candidate_channels: tuple[str, ...] = ()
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
class RelationCandidate:
    target_block_id: str
    semantic_score: float = 0.0
    candidate_channels: tuple[str, ...] = ()
