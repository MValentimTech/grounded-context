"""Block-level semantic annotation for structured-context workflows."""

from __future__ import annotations

from typing import Iterable

from grounded_context.context.shared.semantic_models import (
    load_gliner_model,
    resolve_model_device,
)
from grounded_context.context.shared.text_blocks import approximate_token_count

from .schema import (
    ANCHOR_TAG_ORDER,
    ENTITY_SCHEMA,
    TAG_SCHEMA,
    ContextAnchor,
    ContextEntity,
    StructuredContextBlock,
)


class GLiNER2BlockAnnotator:
    """Extract tags, anchors, and entities for one or more blocks."""

    def __init__(
        self,
        *,
        model_name: str,
        tag_threshold: float,
        entity_threshold: float,
        batch_size: int,
    ) -> None:
        self.model_name = model_name
        self.tag_threshold = tag_threshold
        self.entity_threshold = entity_threshold
        self.batch_size = batch_size

    def annotate(self, block_id: str, title: str, text: str) -> StructuredContextBlock:
        return self.annotate_many(((block_id, title, text),))[0]

    def annotate_many(
        self,
        blocks: Iterable[tuple[str, str, str]],
    ) -> tuple[StructuredContextBlock, ...]:
        prepared_blocks = tuple(blocks)
        if not prepared_blocks:
            return ()

        extractor = load_gliner_model(self.model_name)
        texts = [text for _, _, text in prepared_blocks]
        tag_payloads = extractor.batch_extract_entities(
            texts,
            TAG_SCHEMA,
            batch_size=self.batch_size,
            threshold=self.tag_threshold,
            include_confidence=True,
            include_spans=True,
        )
        entity_payloads = extractor.batch_extract_entities(
            texts,
            ENTITY_SCHEMA,
            batch_size=self.batch_size,
            threshold=self.entity_threshold,
            include_confidence=True,
            include_spans=True,
        )

        structured_blocks: list[StructuredContextBlock] = []
        for (block_id, title, text), tag_payload, entity_payload in zip(
            prepared_blocks,
            tag_payloads,
            entity_payloads,
            strict=True,
        ):
            anchors = _parse_anchors(tag_payload)
            tags = _ordered_unique(anchor.tag for anchor in anchors) or ("ASSERTION",)
            entities = _parse_entities(entity_payload)
            structured_blocks.append(
                StructuredContextBlock(
                    block_id=block_id,
                    title=title,
                    text=text.strip(),
                    tags=tags,
                    anchors=anchors,
                    entities=entities,
                    relations=(),
                    token_count=approximate_token_count(text),
                )
            )

        return tuple(structured_blocks)

    def describe_runtime(self) -> dict[str, object]:
        model = load_gliner_model(self.model_name)
        return {
            "model": self.model_name,
            "device": resolve_model_device(model),
            "batch_size": self.batch_size,
        }


def _parse_anchors(payload: dict) -> tuple[ContextAnchor, ...]:
    entities = payload.get("entities", {})
    anchors: list[ContextAnchor] = []

    for tag in TAG_SCHEMA:
        for item in entities.get(tag, ()):
            anchors.append(
                ContextAnchor(
                    tag=tag,
                    text=item["text"],
                    start=item.get("start"),
                    end=item.get("end"),
                    confidence=item.get("confidence"),
                )
            )

    anchors.sort(key=lambda anchor: ((anchor.start or 0), anchor.tag, anchor.text))
    return tuple(anchors)


def _parse_entities(payload: dict) -> tuple[ContextEntity, ...]:
    entities = payload.get("entities", {})
    parsed: list[ContextEntity] = []

    for label, values in entities.items():
        for item in values:
            parsed.append(
                ContextEntity(
                    label=label,
                    text=item["text"],
                    start=item.get("start"),
                    end=item.get("end"),
                    confidence=item.get("confidence"),
                )
            )

    parsed.sort(key=lambda entity: ((entity.start or 0), entity.label, entity.text))
    return tuple(parsed)


def _ordered_unique(values: Iterable[str]) -> tuple[str, ...]:
    ordered_values = tuple(values)
    seen: set[str] = set()
    ordered: list[str] = []
    for preferred in ANCHOR_TAG_ORDER:
        for value in ordered_values:
            if value != preferred or value in seen:
                continue
            seen.add(value)
            ordered.append(value)
    for value in ordered_values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return tuple(ordered)
