"""Relation extraction over plausible structured-block pairs."""

from __future__ import annotations

from collections import defaultdict

from grounded_context.context.shared.semantic_models import (
    load_cross_encoder,
    resolve_entailment_index,
    resolve_model_device,
)

from .schema import (
    INTERNAL_RELATION_LABELS,
    RELATION_HYPOTHESES,
    STRONG_ANCHOR_TAGS,
    VISIBLE_RELATION_LABELS,
    ContextRelation,
    NeighborCandidate,
    RelationCandidate,
    StructuredContextBlock,
)


class CrossEncoderRelationExtractor:
    """Infer typed relations between plausible structured-block pairs."""

    def __init__(
        self,
        *,
        model_name: str,
        relation_threshold: float,
        max_visible_relations: int,
    ) -> None:
        self.model_name = model_name
        self.relation_threshold = relation_threshold
        self.max_visible_relations = max_visible_relations

    def infer_relations(
        self,
        blocks: tuple[StructuredContextBlock, ...],
        candidates: dict[str, tuple[RelationCandidate, ...]],
    ) -> dict[str, tuple[ContextRelation, ...]]:
        if len(blocks) < 2 or not candidates:
            return {}

        model = load_cross_encoder(self.model_name)
        entailment_index = resolve_entailment_index(model)
        block_map = {block.block_id: block for block in blocks}
        grouped_relations: dict[str, list[ContextRelation]] = defaultdict(list)

        for block in blocks:
            for candidate in candidates.get(block.block_id, ()):
                target = block_map[candidate.target_block_id]
                premise = f"First block: {block.text}\n\nSecond block: {target.text}"
                relation_inputs = [
                    (premise, hypothesis) for hypothesis in RELATION_HYPOTHESES.values()
                ]
                scores = model.predict(
                    relation_inputs,
                    apply_softmax=True,
                    show_progress_bar=False,
                )
                for label, row in zip(RELATION_HYPOTHESES, scores, strict=True):
                    score = float(row[entailment_index])
                    if score < self.relation_threshold:
                        continue
                    for owner_block_id, relation in _normalize_relation(
                        label=label,
                        source_block_id=block.block_id,
                        target_block_id=target.block_id,
                        confidence=score,
                        semantic_score=candidate.semantic_score,
                        candidate_channels=candidate.candidate_channels,
                    ):
                        grouped_relations[owner_block_id].append(relation)

        return {
            block.block_id: tuple(
                _select_visible_relations(
                    grouped_relations.get(block.block_id, []),
                    max_visible=self.max_visible_relations,
                )
            )
            for block in blocks
        }

    def describe_runtime(self) -> dict[str, object]:
        model = load_cross_encoder(self.model_name)
        return {"model": self.model_name, "device": resolve_model_device(model)}

def _select_visible_relations(
    relations: list[ContextRelation],
    *,
    max_visible: int,
) -> list[ContextRelation]:
    deduped: dict[tuple[str, str], ContextRelation] = {}
    for relation in relations:
        key = (relation.label, relation.target_block_id)
        current = deduped.get(key)
        if current is None or (relation.confidence or 0.0) > (current.confidence or 0.0):
            deduped[key] = relation

    sorted_relations = sorted(
        deduped.values(),
        key=lambda relation: (
            relation.internal_only,
            -(relation.confidence or 0.0),
            relation.label,
            relation.target_block_id,
        ),
    )

    visible_count = 0
    selected: list[ContextRelation] = []
    for relation in sorted_relations:
        if relation.label not in VISIBLE_RELATION_LABELS and relation.internal_only:
            selected.append(relation)
            continue
        if relation.internal_only:
            selected.append(relation)
            continue
        if visible_count >= max_visible:
            continue
        visible_count += 1
        selected.append(relation)
    return selected

def _normalize_relation(
    *,
    label: str,
    source_block_id: str,
    target_block_id: str,
    confidence: float,
    semantic_score: float,
    candidate_channels: tuple[str, ...],
) -> tuple[tuple[str, ContextRelation], ...]:
    relation_kwargs = {
        "confidence": confidence,
        "semantic_score": semantic_score,
        "candidate_channels": candidate_channels,
    }

    if label == "CONTRAST":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="CONTRASTS_WITH",
                    target_block_id=target_block_id,
                    **relation_kwargs,
                ),
            ),
            (
                target_block_id,
                ContextRelation(
                    label="CONTRASTS_WITH",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "CAUSE_FROM":
        return (
            (
                target_block_id,
                ContextRelation(
                    label="CAUSES",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "RESULT_FOR":
        return (
            (
                target_block_id,
                ContextRelation(
                    label="RESULTS_IN",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "CONDITION_WITH":
        return (
            (
                target_block_id,
                ContextRelation(
                    label="CONDITIONS",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "TEMPORAL_BEFORE":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="PRECEDES",
                    target_block_id=target_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "TEMPORAL_AFTER":
        return (
            (
                target_block_id,
                ContextRelation(
                    label="PRECEDES",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "EVIDENCE_FROM":
        return (
            (
                target_block_id,
                ContextRelation(
                    label="SUPPORTS",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "SUPPORTS":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="SUPPORTS",
                    target_block_id=target_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "CORROBORATES":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="CORROBORATES",
                    target_block_id=target_block_id,
                    **relation_kwargs,
                ),
            ),
            (
                target_block_id,
                ContextRelation(
                    label="CORROBORATES",
                    target_block_id=source_block_id,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "SAME_OR_SIMILAR_ENTITY":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="SAME_ENTITY",
                    target_block_id=target_block_id,
                    internal_only=True,
                    **relation_kwargs,
                ),
            ),
            (
                target_block_id,
                ContextRelation(
                    label="SAME_ENTITY",
                    target_block_id=source_block_id,
                    internal_only=True,
                    **relation_kwargs,
                ),
            ),
        )
    if label == "LINKED_ENTITIES":
        return (
            (
                source_block_id,
                ContextRelation(
                    label="LINKED_ENTITIES",
                    target_block_id=target_block_id,
                    internal_only=True,
                    **relation_kwargs,
                ),
            ),
            (
                target_block_id,
                ContextRelation(
                    label="LINKED_ENTITIES",
                    target_block_id=source_block_id,
                    internal_only=True,
                    **relation_kwargs,
                ),
            ),
        )
    return (
        (
            source_block_id,
            ContextRelation(
                label=label,
                target_block_id=target_block_id,
                internal_only=label in INTERNAL_RELATION_LABELS,
                **relation_kwargs,
            ),
        ),
    )

def _group_blocks_by_shared_entity(
    blocks: tuple[StructuredContextBlock, ...],
) -> dict[str, set[str]]:
    grouped: dict[str, set[str]] = defaultdict(set)
    for block in blocks:
        for entity in block.entities:
            normalized_text = entity.text.strip().lower()
            if not normalized_text:
                continue
            grouped[normalized_text].add(block.block_id)
    return grouped

def _group_blocks_by_strong_anchor(
    blocks: tuple[StructuredContextBlock, ...],
) -> dict[tuple[str, str], set[str]]:
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for block in blocks:
        for anchor in block.anchors:
            if anchor.tag not in STRONG_ANCHOR_TAGS:
                continue
            normalized_text = anchor.text.strip().lower()
            if not normalized_text:
                continue
            grouped[(anchor.tag, normalized_text)].add(block.block_id)
    return grouped

def _register_all_pairs(
    block_ids: set[str],
    *,
    channel: str,
    register,
) -> None:
    ordered_ids = sorted(block_ids)
    for source_block_id in ordered_ids:
        for target_block_id in ordered_ids:
            if source_block_id == target_block_id:
                continue
            register(source_block_id, target_block_id, channel=channel)

def build_relation_candidates(
    blocks: tuple[StructuredContextBlock, ...],
    neighbors: dict[str, tuple[NeighborCandidate, ...]],
    *,
    adjacent_pairs: tuple[tuple[str, str], ...] | None = None,
) -> dict[str, tuple[RelationCandidate, ...]]:
    """Build plausible relation-candidate pairs from multiple local signals."""

    if len(blocks) < 2:
        return {}

    block_by_id = {block.block_id: block for block in blocks}
    relation_channels: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    semantic_scores: dict[str, dict[str, float]] = defaultdict(dict)

    def register(
        source_block_id: str,
        target_block_id: str,
        *,
        channel: str,
        semantic_score: float = 0.0,
    ) -> None:
        if source_block_id == target_block_id:
            return
        if source_block_id not in block_by_id or target_block_id not in block_by_id:
            return
        relation_channels[source_block_id][target_block_id].add(channel)
        current_score = semantic_scores[source_block_id].get(target_block_id, 0.0)
        semantic_scores[source_block_id][target_block_id] = max(
            current_score,
            float(semantic_score),
        )

    for source_block_id, semantic_neighbors in neighbors.items():
        for neighbor in semantic_neighbors:
            register(
                source_block_id,
                neighbor.target_block_id,
                channel="semantic",
                semantic_score=neighbor.score,
            )

    if adjacent_pairs is None:
        adjacent_pairs = tuple(
            (source_block.block_id, target_block.block_id)
            for source_block, target_block in zip(blocks, blocks[1:], strict=False)
        )
    for source_block_id, target_block_id in adjacent_pairs:
        register(source_block_id, target_block_id, channel="adjacent")
        register(target_block_id, source_block_id, channel="adjacent")

    for block_id_group in _group_blocks_by_shared_entity(blocks).values():
        _register_all_pairs(block_id_group, channel="entity", register=register)

    for block_id_group in _group_blocks_by_strong_anchor(blocks).values():
        _register_all_pairs(block_id_group, channel="anchor", register=register)

    return {
        source_block_id: tuple(
            RelationCandidate(
                target_block_id=target_block_id,
                semantic_score=semantic_scores[source_block_id].get(
                    target_block_id,
                    0.0,
                ),
                candidate_channels=tuple(
                    sorted(relation_channels[source_block_id][target_block_id])
                ),
            )
            for target_block_id in sorted(target_map)
        )
        for source_block_id, target_map in relation_channels.items()
    }
