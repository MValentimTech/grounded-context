"""Render pre-annotated structured-context blocks into model-facing text."""

from __future__ import annotations

from dataclasses import replace
from typing import Iterable

from grounded_context.context.shared.text_blocks import render_titled_block

from .schema import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
)


def _render_block(block: StructuredContextBlock) -> str:
    header = (
        f"Block {block.block_id} | source: {block.title}"
        if block.title and block.title.strip()
        else f"Block {block.block_id}"
    )
    lines = [
        f"[Tags: {', '.join(block.tags)}]",
        f"[Anchors: {_render_anchors(block.anchors)}]",
    ]

    if block.entities:
        lines.append(f"[Entities: {_render_entities(block.entities)}]")

    visible_relations = [
        relation for relation in block.relations if not relation.internal_only
    ]
    if visible_relations:
        lines.append(f"[Relations: {_render_relations(visible_relations)}]")

    lines.append(block.text)
    return render_titled_block(header, "\n".join(lines))


def _render_anchors(anchors: tuple[ContextAnchor, ...]) -> str:
    if not anchors:
        return "none"
    return "; ".join(f'{anchor.tag}="{anchor.text}"' for anchor in anchors)


def _render_entities(entities: tuple[ContextEntity, ...]) -> str:
    seen: set[tuple[str, str]] = set()
    ordered: list[str] = []
    for entity in entities:
        key = (entity.label, entity.text)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(entity.text)
    return ", ".join(ordered) if ordered else "none"


def _render_relations(relations: list[ContextRelation]) -> str:
    return "; ".join(f"{relation.label}->{relation.target_block_id}" for relation in relations)


def render_structured_blocks(
    blocks: Iterable[StructuredContextBlock],
    *,
    visible_block_ids: set[str] | None = None,
    include_internal_relations: bool = False,
) -> str:
    """Render pre-annotated blocks while optionally filtering visible relation targets."""

    prepared_blocks: list[StructuredContextBlock] = []
    for block in blocks:
        if visible_block_ids is None:
            if include_internal_relations:
                prepared_blocks.append(
                    replace(
                        block,
                        relations=tuple(
                            replace(relation, internal_only=False)
                            for relation in block.relations
                        ),
                    )
                )
                continue
            prepared_blocks.append(
                replace(
                    block,
                    relations=tuple(
                        relation for relation in block.relations if not relation.internal_only
                    ),
                )
            )
            continue
        prepared_blocks.append(
            replace(
                block,
                relations=tuple(
                    (
                        replace(relation, internal_only=False)
                        if include_internal_relations and relation.internal_only
                        else relation
                    )
                    for relation in block.relations
                    if (
                        (include_internal_relations or not relation.internal_only)
                        and relation.target_block_id in visible_block_ids
                    )
                ),
            )
        )
    return "\n\n".join(_render_block(block) for block in prepared_blocks)


def render_structured_block(block: StructuredContextBlock) -> str:
    """Render one structured block with tags, anchors, entities, and visible relations."""

    return _render_block(block)
