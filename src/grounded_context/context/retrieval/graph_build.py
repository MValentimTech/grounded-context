"""Graph-artifact construction for retrieval over structured sentence blocks."""

from __future__ import annotations

from dataclasses import replace

from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.context.shared.budgeting import (
    BudgetedTextBlock,
    build_budgeted_block,
)
from grounded_context.context.structure import get_context_engine, render_structured_blocks
from grounded_context.context.structure.relation_extractor import (
    build_relation_candidates,
)
from grounded_context.context.structure.schema import (
    ContextRelation,
    StructuredContextBlock,
)

from .chunks import RetrievalChunk
from .graph import GraphEdge

def _group_relations_by_target(
    relations: tuple[ContextRelation, ...],
) -> dict[str, tuple[ContextRelation, ...]]:
    grouped: dict[str, list[ContextRelation]] = {}
    for relation in relations:
        grouped.setdefault(relation.target_block_id, []).append(relation)
    return {key: tuple(value) for key, value in grouped.items()}

def _entity_overlap_score(
    source_block: StructuredContextBlock,
    target_block: StructuredContextBlock,
) -> float:
    source_entities = {
        entity.text.strip().lower()
        for entity in source_block.entities
        if entity.text.strip()
    }
    target_entities = {
        entity.text.strip().lower()
        for entity in target_block.entities
        if entity.text.strip()
    }
    if not source_entities or not target_entities:
        return 0.0
    overlap = source_entities & target_entities
    if not overlap:
        return 0.0
    union = source_entities | target_entities
    return len(overlap) / len(union)

def _compute_graph_edge_strength(
    *,
    semantic_score: float,
    relation_confidence: float,
    entity_overlap: float,
    config: RetrievalConfig,
) -> float:
    return (
        config.graph_semantic_weight * semantic_score
        + config.graph_relation_weight * relation_confidence
        + config.graph_entity_weight * entity_overlap
    )

def _compute_structural_edge_strength(
    *,
    entity_overlap: float,
) -> float:
    return max(0.2, entity_overlap * 0.25)

def _build_structural_relations(
    adjacent_pairs: tuple[tuple[str, str], ...],
) -> dict[str, tuple[ContextRelation, ...]]:
    structural_relations: dict[str, list[ContextRelation]] = {}
    for previous_block_id, next_block_id in adjacent_pairs:
        structural_relations.setdefault(previous_block_id, []).append(
            ContextRelation(
                label="NEXT",
                target_block_id=next_block_id,
                confidence=None,
                semantic_score=0.0,
                candidate_channels=("adjacent",),
                internal_only=True,
            )
        )
        structural_relations.setdefault(next_block_id, []).append(
            ContextRelation(
                label="PREV",
                target_block_id=previous_block_id,
                confidence=None,
                semantic_score=0.0,
                candidate_channels=("adjacent",),
                internal_only=True,
            )
        )
    return {
        block_id: tuple(relations)
        for block_id, relations in structural_relations.items()
    }

def _collect_chunk_adjacency_pairs(
    sentence_chunks: tuple[RetrievalChunk, ...],
) -> tuple[tuple[str, str], ...]:
    adjacency_pairs: list[tuple[str, str]] = []
    for previous_chunk, next_chunk in zip(
        sentence_chunks,
        sentence_chunks[1:],
        strict=False,
    ):
        if previous_chunk.document_index != next_chunk.document_index:
            continue
        if next_chunk.sentence_start != previous_chunk.sentence_end + 1:
            continue
        adjacency_pairs.append((previous_chunk.chunk_id, next_chunk.chunk_id))
    return tuple(adjacency_pairs)

def _iter_graph_edges(
    graph_blocks: tuple[StructuredContextBlock, ...],
    *,
    config: RetrievalConfig,
):
    block_map = {block.block_id: block for block in graph_blocks}
    for block in graph_blocks:
        relation_map = _group_relations_by_target(block.relations)
        for target_block_id, relation_items in relation_map.items():
            semantic_score = max(
                (relation.semantic_score for relation in relation_items),
                default=0.0,
            )
            relation_confidence = max(
                (relation.confidence or 0.0) for relation in relation_items
            )
            relation_labels = tuple(sorted({relation.label for relation in relation_items}))
            candidate_channels = tuple(
                sorted(
                    {
                        channel
                        for relation in relation_items
                        for channel in relation.candidate_channels
                    }
                )
            )
            entity_overlap = _entity_overlap_score(block, block_map[target_block_id])
            if set(relation_labels).issubset({"PREV", "NEXT"}):
                strength = _compute_structural_edge_strength(
                    entity_overlap=entity_overlap
                )
            else:
                strength = _compute_graph_edge_strength(
                    semantic_score=semantic_score,
                    relation_confidence=relation_confidence,
                    entity_overlap=entity_overlap,
                    config=config,
                )
            yield GraphEdge(
                source_block_id=block.block_id,
                target_block_id=target_block_id,
                semantic_score=semantic_score,
                relation_confidence=relation_confidence,
                entity_overlap=entity_overlap,
                relation_labels=relation_labels,
                candidate_channels=candidate_channels,
                strength=strength,
            )

def _build_graph_artifacts(
    sentence_chunks: tuple[RetrievalChunk, ...],
    *,
    config: RetrievalConfig,
) -> tuple[
    tuple[StructuredContextBlock, ...],
    object,
    dict[str, BudgetedTextBlock],
]:
    engine = get_context_engine()
    annotated_blocks = engine.annotator.annotate_many(
        (chunk.chunk_id, chunk.document_title, chunk.text) for chunk in sentence_chunks
    )
    neighbors = engine.neighbor_finder.find_neighbors(annotated_blocks)
    adjacent_pairs = _collect_chunk_adjacency_pairs(sentence_chunks)
    relation_candidates = build_relation_candidates(
        annotated_blocks,
        neighbors,
        adjacent_pairs=adjacent_pairs,
    )
    inferred_relations = engine.relation_extractor.infer_relations(
        annotated_blocks,
        relation_candidates,
    )
    structural_relations = _build_structural_relations(adjacent_pairs)
    graph_blocks = tuple(
        replace(
            block,
            relations=tuple(
                [
                    *inferred_relations.get(block.block_id, ()),
                    *structural_relations.get(block.block_id, ()),
                ]
            ),
        )
        for block in annotated_blocks
    )
    graph_network, graph_budget_blocks = build_runtime_graph_artifacts(
        graph_blocks,
        config=config,
    )
    return graph_blocks, graph_network, graph_budget_blocks

def build_runtime_graph_artifacts(
    graph_blocks: tuple[StructuredContextBlock, ...],
    *,
    config: RetrievalConfig,
) -> tuple[object, dict[str, BudgetedTextBlock]]:
    """Materialize the in-memory graph network and budget blocks from structured blocks."""

    import networkx as nx

    graph_network = nx.DiGraph()
    for block in graph_blocks:
        graph_network.add_node(block.block_id, block=block)
    for edge in _iter_graph_edges(graph_blocks, config=config):
        graph_network.add_edge(
            edge.source_block_id,
            edge.target_block_id,
            edge=edge,
        )
    graph_budget_blocks = {
        block.block_id: build_budgeted_block(
            block_id=block.block_id,
            text=block.text,
            rendered_text=render_structured_blocks((block,)),
        )
        for block in graph_blocks
    }
    return graph_network, graph_budget_blocks
