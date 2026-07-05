"""Serialize structured-context blocks and reindex them after regrouping."""

from __future__ import annotations

from dataclasses import replace

from .schema import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
)


def structured_blocks_to_payload(
    blocks: tuple[StructuredContextBlock, ...],
) -> list[dict[str, object]]:
    """Serialize structured blocks into JSON-friendly payloads."""

    return [
        {
            "block_id": block.block_id,
            "title": block.title,
            "text": block.text,
            "tags": list(block.tags),
            "anchors": [
                {
                    "tag": anchor.tag,
                    "text": anchor.text,
                    "start": anchor.start,
                    "end": anchor.end,
                    "confidence": anchor.confidence,
                }
                for anchor in block.anchors
            ],
            "entities": [
                {
                    "label": entity.label,
                    "text": entity.text,
                    "start": entity.start,
                    "end": entity.end,
                    "confidence": entity.confidence,
                }
                for entity in block.entities
            ],
            "relations": [
                {
                    "label": relation.label,
                    "target_block_id": relation.target_block_id,
                    "confidence": relation.confidence,
                    "semantic_score": relation.semantic_score,
                    "candidate_channels": list(relation.candidate_channels),
                    "internal_only": relation.internal_only,
                }
                for relation in block.relations
            ],
            "token_count": block.token_count,
        }
        for block in blocks
    ]


def structured_blocks_from_payload(
    payload: list[dict[str, object]] | tuple[dict[str, object], ...],
) -> tuple[StructuredContextBlock, ...]:
    """Deserialize structured blocks from JSON-friendly payloads."""

    return tuple(
        StructuredContextBlock(
            block_id=str(item["block_id"]),
            title=str(item.get("title") or ""),
            text=str(item.get("text") or ""),
            tags=tuple(str(tag) for tag in item.get("tags") or ()),
            anchors=tuple(
                ContextAnchor(
                    tag=str(anchor["tag"]),
                    text=str(anchor["text"]),
                    start=anchor.get("start"),
                    end=anchor.get("end"),
                    confidence=anchor.get("confidence"),
                )
                for anchor in item.get("anchors") or ()
            ),
            entities=tuple(
                ContextEntity(
                    label=str(entity["label"]),
                    text=str(entity["text"]),
                    start=entity.get("start"),
                    end=entity.get("end"),
                    confidence=entity.get("confidence"),
                )
                for entity in item.get("entities") or ()
            ),
            relations=tuple(
                ContextRelation(
                    label=str(relation["label"]),
                    target_block_id=str(relation["target_block_id"]),
                    confidence=relation.get("confidence"),
                    semantic_score=float(relation.get("semantic_score") or 0.0),
                    candidate_channels=tuple(
                        str(channel)
                        for channel in relation.get("candidate_channels") or ()
                    ),
                    internal_only=bool(relation.get("internal_only")),
                )
                for relation in item.get("relations") or ()
            ),
            token_count=int(item.get("token_count") or 0),
        )
        for item in payload
    )


def reindex_structured_block_groups(
    block_groups: tuple[tuple[StructuredContextBlock, ...], ...],
) -> tuple[StructuredContextBlock, ...]:
    """Reindex multiple structured block groups into one continuous visible sequence."""

    reindexed_groups: list[StructuredContextBlock] = []
    visible_index = 1

    for block_group in block_groups:
        block_id_map = {
            block.block_id: f"B{index:02d}"
            for index, block in enumerate(block_group, start=visible_index)
        }
        visible_index += len(block_group)

        for block in block_group:
            reindexed_groups.append(
                replace(
                    block,
                    block_id=block_id_map[block.block_id],
                    relations=tuple(
                        replace(
                            relation,
                            target_block_id=block_id_map.get(
                                relation.target_block_id,
                                relation.target_block_id,
                            ),
                        )
                        for relation in block.relations
                    ),
                )
            )

    return tuple(reindexed_groups)
