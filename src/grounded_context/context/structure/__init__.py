"""Structured-context annotation, rendering, and summary entrypoints."""

from .block_annotator import GLiNER2BlockAnnotator
from .engine import (
    StructuredContextEngine,
    get_context_engine,
    structure_context,
    structure_context_with_diagnostics,
    summarize_context_window,
    summarize_context_window_with_diagnostics,
)
from .relation_extractor import CrossEncoderRelationExtractor
from .rendering import render_structured_block, render_structured_blocks
from .schema import (
    ANCHOR_TAG_ORDER,
    ENTITY_SCHEMA,
    INTERNAL_RELATION_LABELS,
    RELATION_HYPOTHESES,
    STRONG_ANCHOR_TAGS,
    TAG_SCHEMA,
    VISIBLE_RELATION_LABELS,
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    NeighborCandidate,
    RelationCandidate,
    StructuredContextBlock,
)
from .serialization import (
    reindex_structured_block_groups,
    structured_blocks_from_payload,
    structured_blocks_to_payload,
)
from .semantic_neighbors import SemanticNeighborFinder

__all__ = [
    "ANCHOR_TAG_ORDER",
    "CrossEncoderRelationExtractor",
    "ContextAnchor",
    "ContextEntity",
    "ContextRelation",
    "ENTITY_SCHEMA",
    "GLiNER2BlockAnnotator",
    "INTERNAL_RELATION_LABELS",
    "NeighborCandidate",
    "RELATION_HYPOTHESES",
    "RelationCandidate",
    "SemanticNeighborFinder",
    "STRONG_ANCHOR_TAGS",
    "StructuredContextBlock",
    "StructuredContextEngine",
    "TAG_SCHEMA",
    "VISIBLE_RELATION_LABELS",
    "get_context_engine",
    "render_structured_block",
    "render_structured_blocks",
    "reindex_structured_block_groups",
    "structure_context",
    "structure_context_with_diagnostics",
    "structured_blocks_from_payload",
    "structured_blocks_to_payload",
    "summarize_context_window",
    "summarize_context_window_with_diagnostics",
]
