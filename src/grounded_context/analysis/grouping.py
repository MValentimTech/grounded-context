"""Analytical grouping metadata for experiment scenarios."""

from __future__ import annotations


ANALYSIS_GROUP_ORDER = (
    "controls",
    "instruction_variants",
    "duplication_variants",
    "distractors_plain_context",
    "distractors_structured_context",
    "summary_context",
    "retrieval_standard",
    "retrieval_logical_semantic_graph",
)

ANALYSIS_GROUP_LABELS_ES = {
    "controls": "Controles",
    "instruction_variants": "Instrucciones",
    "duplication_variants": "Duplicación",
    "distractors_plain_context": "Distractores con contexto plano",
    "distractors_structured_context": "Distractores con contexto estructurado",
    "summary_context": "Resumen global",
    "retrieval_standard": "Recuperación estándar",
    "retrieval_logical_semantic_graph": "Recuperación lógico-semántica con grafo",
}

ANALYSIS_GROUP_COLORS = {
    "controls": "#64748B",
    "instruction_variants": "#2563EB",
    "duplication_variants": "#7C3AED",
    "distractors_plain_context": "#D97706",
    "distractors_structured_context": "#0EA5A4",
    "summary_context": "#C2410C",
    "retrieval_standard": "#059669",
    "retrieval_logical_semantic_graph": "#BE123C",
}
