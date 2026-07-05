"""Query-time graph expansion and rendering for structured retrieval blocks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from grounded_context.context.shared.budgeting import (
    build_budgeted_block,
    pack_ranked_blocks,
)
from grounded_context.context.structure import render_structured_blocks

if TYPE_CHECKING:
    import networkx as nx

    from .corpus import PreparedRetrievalCorpus
    from .ranking import ScoredChunk


GRAPH_TWO_HOP_RELATIONS = frozenset(
    {
        "SUPPORTS",
        "CAUSES",
        "CONDITIONS",
        "RESULTS_IN",
        "CORROBORATES",
        "PRECEDES",
    }
)


@dataclass(frozen=True)
class GraphEdge:
    """Weighted connection between two structured sentence blocks."""

    source_block_id: str
    target_block_id: str
    semantic_score: float = 0.0
    relation_confidence: float = 0.0
    entity_overlap: float = 0.0
    relation_labels: tuple[str, ...] = ()
    candidate_channels: tuple[str, ...] = ()
    strength: float = 0.0


@dataclass(frozen=True)
class GraphRankedBlock:
    """Graph-expanded block plus path metadata used for reranking."""

    block_id: str
    final_score: float
    depth: int
    parent_block_id: str | None = None
    semantic_score: float = 0.0
    relation_score: float = 0.0
    entity_score: float = 0.0
    path_strength: float | None = None
    via_labels: tuple[str, ...] = ()


def _iter_outgoing_edges(graph_network: "nx.DiGraph", block_id: str) -> tuple[GraphEdge, ...]:
    return tuple(
        edge_data["edge"]
        for _, _, edge_data in graph_network.out_edges(block_id, data=True)
    )


def _iter_traversable_edges(graph_network: "nx.DiGraph", block_id: str) -> tuple[GraphEdge, ...]:
    traversable: dict[tuple[str, str], GraphEdge] = {}
    for edge in _iter_outgoing_edges(graph_network, block_id):
        traversable[(edge.source_block_id, edge.target_block_id)] = edge

    for source_block_id, _, edge_data in graph_network.in_edges(block_id, data=True):
        incoming_edge: GraphEdge = edge_data["edge"]
        reversed_edge = GraphEdge(
            source_block_id=block_id,
            target_block_id=source_block_id,
            semantic_score=incoming_edge.semantic_score,
            relation_confidence=incoming_edge.relation_confidence,
            entity_overlap=incoming_edge.entity_overlap,
            relation_labels=incoming_edge.relation_labels,
            candidate_channels=incoming_edge.candidate_channels,
            strength=incoming_edge.strength,
        )
        traversable[(reversed_edge.source_block_id, reversed_edge.target_block_id)] = (
            reversed_edge
        )

    return tuple(traversable.values())


def _score_graph_hop(
    *,
    parent_score: float,
    edge: GraphEdge,
    depth: int,
    hop_decay: float,
) -> float:
    depth_penalty = hop_decay**depth
    return ((parent_score + edge.strength) / 2.0) * depth_penalty


def _should_keep_graph_candidate(
    candidate: GraphRankedBlock,
    ranked_by_id: dict[str, GraphRankedBlock],
) -> bool:
    current = ranked_by_id.get(candidate.block_id)
    if current is None:
        return True
    return candidate.final_score > current.final_score


def _allows_graph_expansion_from_parent(
    candidate: GraphRankedBlock,
    *,
    depth: int,
    config,
) -> bool:
    if depth <= 1:
        return True
    if candidate.path_strength is None:
        return False
    if candidate.path_strength >= config.graph_strong_edge_threshold:
        return True
    return any(label in GRAPH_TWO_HOP_RELATIONS for label in candidate.via_labels)


def _allows_graph_edge_for_depth(
    edge: GraphEdge,
    *,
    depth: int,
    path_strength: float,
    config,
) -> bool:
    if depth <= 1:
        return True
    if path_strength >= config.graph_strong_path_threshold:
        return True
    return (
        edge.relation_confidence >= config.graph_strong_edge_threshold
        and any(label in GRAPH_TWO_HOP_RELATIONS for label in edge.relation_labels)
    )


def _numeric_suffix(block_id: str) -> int:
    digits = "".join(character for character in block_id if character.isdigit())
    return int(digits) if digits else 0


def _sort_graph_blocks_for_rendering(
    ranked_blocks: list[GraphRankedBlock],
) -> list[GraphRankedBlock]:
    return sorted(
        ranked_blocks,
        key=lambda item: (_numeric_suffix(item.block_id), item.block_id),
    )


def _expand_graph_candidates(
    *,
    seed_candidates: list[ScoredChunk],
    corpus: PreparedRetrievalCorpus,
) -> tuple[list[GraphRankedBlock], dict[str, object]]:
    graph_network = corpus.graph_network
    if graph_network is None:
        return [], {
            "graph_max_hops": 0,
            "first_hop_count": 0,
            "second_hop_count": 0,
            "third_hop_count": 0,
            "hop_counts": {},
        }

    ranked_by_id: dict[str, GraphRankedBlock] = {}
    seed_block_ids = {seed.chunk.chunk_id for seed in seed_candidates}
    hop_ids_by_depth: dict[int, set[str]] = {}
    max_hops = max(0, int(corpus.config.graph_max_hops))

    for seed in seed_candidates:
        ranked_by_id[seed.chunk.chunk_id] = GraphRankedBlock(
            block_id=seed.chunk.chunk_id,
            final_score=seed.final_score,
            depth=0,
            semantic_score=seed.semantic_score,
            relation_score=0.0,
            entity_score=0.0,
        )

    frontier_ids = set(seed_block_ids)
    for depth in range(1, max_hops + 1):
        next_frontier_ids: set[str] = set()
        for parent_block_id in tuple(frontier_ids):
            parent_candidate = ranked_by_id.get(parent_block_id)
            if parent_candidate is None:
                continue
            if not _allows_graph_expansion_from_parent(
                parent_candidate,
                depth=depth,
                config=corpus.config,
            ):
                continue

            for edge in _iter_traversable_edges(graph_network, parent_block_id):
                if edge.target_block_id in seed_block_ids:
                    continue
                path_strength = (
                    edge.strength
                    if parent_candidate.path_strength is None
                    else min(parent_candidate.path_strength, edge.strength)
                )
                if not _allows_graph_edge_for_depth(
                    edge,
                    depth=depth,
                    path_strength=path_strength,
                    config=corpus.config,
                ):
                    continue
                candidate = GraphRankedBlock(
                    block_id=edge.target_block_id,
                    final_score=_score_graph_hop(
                        parent_score=parent_candidate.final_score,
                        edge=edge,
                        depth=depth,
                        hop_decay=corpus.config.graph_hop_decay,
                    ),
                    depth=depth,
                    parent_block_id=parent_block_id,
                    semantic_score=edge.semantic_score,
                    relation_score=edge.relation_confidence,
                    entity_score=edge.entity_overlap,
                    path_strength=path_strength,
                    via_labels=edge.relation_labels,
                )
                if _should_keep_graph_candidate(candidate, ranked_by_id):
                    ranked_by_id[candidate.block_id] = candidate
                    next_frontier_ids.add(candidate.block_id)
        hop_ids_by_depth[depth] = next_frontier_ids
        frontier_ids = next_frontier_ids
        if not frontier_ids:
            break

    ranked = sorted(
        ranked_by_id.values(),
        key=lambda item: (item.final_score, -item.depth),
        reverse=True,
    )
    diagnostics = {
        "graph_max_hops": max_hops,
        "first_hop_count": len(hop_ids_by_depth.get(1, ())),
        "second_hop_count": len(hop_ids_by_depth.get(2, ())),
        "third_hop_count": len(hop_ids_by_depth.get(3, ())),
        "first_hop_ids": sorted(hop_ids_by_depth.get(1, ())),
        "second_hop_ids": sorted(hop_ids_by_depth.get(2, ())),
        "third_hop_ids": sorted(hop_ids_by_depth.get(3, ())),
        "hop_counts": {
            str(depth): len(block_ids)
            for depth, block_ids in sorted(hop_ids_by_depth.items())
        },
    }
    return ranked, diagnostics


def _pack_graph_blocks(
    ranked_blocks: list[GraphRankedBlock],
    *,
    corpus: PreparedRetrievalCorpus,
    budget_tokens: int | None,
) -> list[GraphRankedBlock]:
    block_map = {block.block_id: block for block in corpus.graph_blocks}
    cached_budget_blocks = corpus.graph_budget_blocks
    ranked_budgeted_blocks = [
        replace(
            cached_budget_blocks[item.block_id],
            metadata={"final_score": item.final_score, "depth": item.depth},
        )
        for item in ranked_blocks
        if item.block_id in cached_budget_blocks
    ]
    if not ranked_budgeted_blocks:
        ranked_budgeted_blocks = [
            build_budgeted_block(
                block_id=item.block_id,
                text=block_map[item.block_id].text,
                rendered_text=render_structured_blocks((block_map[item.block_id],)),
                metadata={"final_score": item.final_score, "depth": item.depth},
            )
            for item in ranked_blocks
            if item.block_id in block_map
        ]
    selected_ids = {
        block.block_id
        for block in pack_ranked_blocks(
            ranked_budgeted_blocks,
            budget_tokens=budget_tokens,
        )
    }
    return [item for item in ranked_blocks if item.block_id in selected_ids]


def _render_graph_blocks(
    ranked_blocks: list[GraphRankedBlock],
    *,
    corpus: PreparedRetrievalCorpus,
) -> str:
    if not ranked_blocks:
        return ""

    selected_ids = {item.block_id for item in ranked_blocks}
    block_map = {block.block_id: block for block in corpus.graph_blocks}
    ordered_blocks = tuple(
        block_map[item.block_id]
        for item in _sort_graph_blocks_for_rendering(ranked_blocks)
        if item.block_id in block_map
    )
    return render_structured_blocks(
        ordered_blocks,
        visible_block_ids=selected_ids,
        include_internal_relations=True,
    )
