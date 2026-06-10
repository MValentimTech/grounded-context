"""Structured-context helpers backed by local semantic models."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from time import perf_counter
from typing import Iterable

from grounded_context.context.budgeting import build_budgeted_block, pack_ranked_blocks
from grounded_context.context.schema import (
    ANCHOR_TAG_ORDER,
    ENTITY_SCHEMA,
    INTERNAL_RELATION_LABELS,
    RELATION_HYPOTHESES,
    TAG_SCHEMA,
    VISIBLE_RELATION_LABELS,
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    NeighborCandidate,
    StructuredContextBlock,
    StructuringConfig,
    load_structuring_config,
)
from grounded_context.prompts.base import build_titled_block
from grounded_context.runtime.semantic_runtime import (
    build_faiss_index,
    get_runtime_snapshot,
    load_cross_encoder,
    load_gliner_model,
    load_sentence_transformer,
    normalize_matrix,
    resolve_entailment_index,
    resolve_model_device,
)
from grounded_context.context.text_blocks import (
    approximate_token_count,
    iter_atomic_blocks,
)


# Small bonuses that help preserve semantically rich blocks during extractive compression.
SUMMARY_TAG_BONUS_WEIGHT = 0.03
SUMMARY_ENTITY_BONUS_WEIGHT = 0.02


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


class SemanticNeighborFinder:
    """Find semantically close candidate blocks."""

    def __init__(self, *, model_name: str, neighbor_count: int) -> None:
        self.model_name = model_name
        self.neighbor_count = neighbor_count

    def find_neighbors(
        self,
        blocks: tuple[StructuredContextBlock, ...],
    ) -> dict[str, tuple[NeighborCandidate, ...]]:
        if len(blocks) < 2:
            return {}

        embeddings = self._encode_blocks(blocks)
        index = build_faiss_index(embeddings)
        search_k = min(self.neighbor_count + 1, len(blocks))
        distances, indices = index.search(embeddings, search_k)

        block_ids = [block.block_id for block in blocks]
        neighbors: dict[str, tuple[NeighborCandidate, ...]] = {}
        for row_index, block_id in enumerate(block_ids):
            candidates: list[NeighborCandidate] = []
            for score, candidate_index in zip(distances[row_index], indices[row_index]):
                target_block_id = block_ids[candidate_index]
                if target_block_id == block_id:
                    continue
                candidates.append(
                    NeighborCandidate(
                        target_block_id=target_block_id,
                        score=float(score),
                    )
                )
            neighbors[block_id] = tuple(candidates[: self.neighbor_count])

        return neighbors

    def score_centrality(
        self,
        blocks: tuple[StructuredContextBlock, ...],
    ) -> dict[str, float]:
        if not blocks:
            return {}

        embeddings = self._encode_blocks(blocks)
        centroid = embeddings.mean(axis=0)
        centroid = normalize_matrix(centroid.reshape(1, -1))[0]
        scores = embeddings @ centroid
        return {
            block.block_id: float(score)
            for block, score in zip(blocks, scores, strict=True)
        }

    def describe_runtime(self) -> dict[str, object]:
        model = load_sentence_transformer(self.model_name)
        return {"model": self.model_name, "device": resolve_model_device(model)}

    def _encode_blocks(self, blocks: tuple[StructuredContextBlock, ...]):
        model = load_sentence_transformer(self.model_name)
        embeddings = model.encode(
            [block.text for block in blocks],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.astype("float32")


class CrossEncoderRelationExtractor:
    """Infer typed relations between semantically close blocks."""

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
        neighbors: dict[str, tuple[NeighborCandidate, ...]],
    ) -> dict[str, tuple[ContextRelation, ...]]:
        if len(blocks) < 2 or not neighbors:
            return {}

        model = load_cross_encoder(self.model_name)
        entailment_index = resolve_entailment_index(model)
        block_map = {block.block_id: block for block in blocks}
        results: dict[str, tuple[ContextRelation, ...]] = {}

        for block in blocks:
            candidate_relations: list[ContextRelation] = []
            for neighbor in neighbors.get(block.block_id, ()):
                target = block_map[neighbor.target_block_id]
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
                    candidate_relations.append(
                        ContextRelation(
                            label=label,
                            target_block_id=target.block_id,
                            confidence=score,
                            internal_only=label in INTERNAL_RELATION_LABELS,
                        )
                    )

            results[block.block_id] = tuple(
                _select_visible_relations(
                    candidate_relations,
                    max_visible=self.max_visible_relations,
                )
            )

        return results

    def describe_runtime(self) -> dict[str, object]:
        model = load_cross_encoder(self.model_name)
        return {"model": self.model_name, "device": resolve_model_device(model)}


class StructuredContextEngine:
    """Three-layer context structuring engine."""

    def __init__(
        self,
        *,
        annotator: GLiNER2BlockAnnotator,
        neighbor_finder: SemanticNeighborFinder,
        relation_extractor: CrossEncoderRelationExtractor,
    ) -> None:
        self.annotator = annotator
        self.neighbor_finder = neighbor_finder
        self.relation_extractor = relation_extractor

    def annotate_context(self, context: str) -> tuple[StructuredContextBlock, ...]:
        blocks, _ = self.annotate_context_with_diagnostics(context)
        return blocks

    def annotate_context_with_diagnostics(
        self,
        context: str,
    ) -> tuple[tuple[StructuredContextBlock, ...], dict[str, object]]:
        diagnostics: dict[str, object] = {
            "runtime": self.describe_runtime(),
            "timings_s": {},
        }

        local_start = perf_counter()
        base_blocks = self._annotate_local_blocks(context)
        diagnostics["timings_s"]["local_annotation"] = perf_counter() - local_start

        neighbor_start = perf_counter()
        neighbors = self.neighbor_finder.find_neighbors(base_blocks)
        diagnostics["timings_s"]["neighbor_search"] = perf_counter() - neighbor_start

        relation_start = perf_counter()
        relations = self.relation_extractor.infer_relations(base_blocks, neighbors)
        diagnostics["timings_s"]["relation_inference"] = perf_counter() - relation_start

        final_blocks = tuple(
            replace(block, relations=relations.get(block.block_id, ()))
            for block in base_blocks
        )
        diagnostics["block_count"] = len(final_blocks)
        diagnostics["visible_relation_count"] = sum(
            1
            for block in final_blocks
            for relation in block.relations
            if not relation.internal_only
        )
        diagnostics["internal_relation_count"] = sum(
            1 for block in final_blocks for relation in block.relations if relation.internal_only
        )

        return final_blocks, diagnostics

    def render_context(self, context: str) -> str:
        rendered, _ = self.render_context_with_diagnostics(context)
        return rendered

    def render_context_with_diagnostics(self, context: str) -> tuple[str, dict[str, object]]:
        blocks, diagnostics = self.annotate_context_with_diagnostics(context)
        render_start = perf_counter()
        rendered_blocks = [_render_block(block) for block in blocks]
        diagnostics["timings_s"]["render"] = perf_counter() - render_start
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return "\n\n".join(rendered_blocks), diagnostics

    def summarize_context(self, context: str, *, target_tokens: int) -> str:
        summarized, _ = self.summarize_context_with_diagnostics(
            context,
            target_tokens=target_tokens,
        )
        return summarized

    def summarize_context_with_diagnostics(
        self,
        context: str,
        *,
        target_tokens: int,
    ) -> tuple[str, dict[str, object]]:
        diagnostics: dict[str, object] = {
            "runtime": self.describe_runtime(),
            "target_tokens": target_tokens,
            "timings_s": {},
        }

        annotation_start = perf_counter()
        blocks = self._annotate_local_blocks(context)
        diagnostics["timings_s"]["local_annotation"] = perf_counter() - annotation_start

        if not blocks or target_tokens <= 0:
            diagnostics["selected_block_count"] = len(blocks)
            diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
            return context.strip(), diagnostics

        centrality_start = perf_counter()
        centrality = self.neighbor_finder.score_centrality(blocks)
        diagnostics["timings_s"]["centrality"] = perf_counter() - centrality_start

        selection_start = perf_counter()
        ranked = sorted(
            blocks,
            key=lambda block: (
                centrality.get(block.block_id, 0.0)
                + SUMMARY_TAG_BONUS_WEIGHT * len(block.tags)
                + SUMMARY_ENTITY_BONUS_WEIGHT * len(block.entities)
            ),
            reverse=True,
        )
        selected_blocks = _select_blocks_for_summary(
            ranked,
            blocks=blocks,
            target_tokens=target_tokens,
        )
        diagnostics["timings_s"]["selection"] = perf_counter() - selection_start

        render_start = perf_counter()
        summarized = "\n\n".join(_render_block(block) for block in selected_blocks)
        diagnostics["timings_s"]["render"] = perf_counter() - render_start
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        diagnostics["selected_block_count"] = len(selected_blocks)
        return summarized, diagnostics

    def describe_runtime(self) -> dict[str, object]:
        return {
            "accelerator": get_runtime_snapshot(),
            "annotation": self.annotator.describe_runtime(),
            "semantic_neighbors": self.neighbor_finder.describe_runtime(),
            "relations": self.relation_extractor.describe_runtime(),
        }

    def _annotate_local_blocks(self, context: str) -> tuple[StructuredContextBlock, ...]:
        atomic_blocks = tuple(
            (f"B{index:02d}", title, text)
            for index, (title, text) in enumerate(iter_atomic_blocks(context), start=1)
        )
        return self.annotator.annotate_many(atomic_blocks)


def structure_context(context: str) -> str:
    """Render a context in a semi-structured format for the generator."""

    return get_context_engine().render_context(context)


def structure_context_with_diagnostics(context: str) -> tuple[str, dict[str, object]]:
    """Render a context plus stage-level diagnostics for logging."""

    return get_context_engine().render_context_with_diagnostics(context)


def summarize_context_window(context: str, *, target_tokens: int) -> str:
    """Compress a long distractor window into a smaller structured context."""

    return get_context_engine().summarize_context(context, target_tokens=target_tokens)


def summarize_context_window_with_diagnostics(
    context: str,
    *,
    target_tokens: int,
) -> tuple[str, dict[str, object]]:
    """Compress a long distractor window plus stage-level diagnostics."""

    return get_context_engine().summarize_context_with_diagnostics(
        context,
        target_tokens=target_tokens,
    )


def render_structured_blocks(
    blocks: Iterable[StructuredContextBlock],
    *,
    visible_block_ids: set[str] | None = None,
) -> str:
    """Render pre-annotated blocks while optionally filtering visible relation targets."""

    prepared_blocks: list[StructuredContextBlock] = []
    for block in blocks:
        if visible_block_ids is None:
            prepared_blocks.append(block)
            continue
        prepared_blocks.append(
            replace(
                block,
                relations=tuple(
                    relation
                    for relation in block.relations
                    if relation.internal_only or relation.target_block_id in visible_block_ids
                ),
            )
        )
    return "\n\n".join(_render_block(block) for block in prepared_blocks)


@lru_cache(maxsize=1)
def get_context_engine() -> StructuredContextEngine:
    config = load_structuring_config()
    return StructuredContextEngine(
        annotator=GLiNER2BlockAnnotator(
            model_name=config.gliner_model,
            tag_threshold=config.tag_threshold,
            entity_threshold=config.entity_threshold,
            batch_size=config.gliner_batch_size,
        ),
        neighbor_finder=SemanticNeighborFinder(
            model_name=config.embedding_model,
            neighbor_count=config.neighbor_count,
        ),
        relation_extractor=CrossEncoderRelationExtractor(
            model_name=config.relation_model,
            relation_threshold=config.relation_threshold,
            max_visible_relations=config.max_visible_relations,
        ),
    )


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


def _select_blocks_for_summary(
    ranked_blocks: list[StructuredContextBlock],
    *,
    blocks: tuple[StructuredContextBlock, ...],
    target_tokens: int,
) -> list[StructuredContextBlock]:
    ranked_budgeted_blocks = [
        build_budgeted_block(
            block_id=block.block_id,
            text=block.text,
            rendered_text=_render_block(block),
        )
        for block in ranked_blocks
    ]
    selected_ids = {
        block.block_id
        for block in pack_ranked_blocks(
            ranked_budgeted_blocks,
            budget_tokens=target_tokens,
        )
    }

    if not selected_ids:
        return [ranked_blocks[0]] if ranked_blocks else list(blocks)

    return [block for block in blocks if block.block_id in selected_ids]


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


def _render_block(block: StructuredContextBlock) -> str:
    header = f"Block {block.block_id} | source: {block.title}"
    lines = [
        f"[Tags: {', '.join(block.tags)}]",
        f"[Anchors: {_render_anchors(block.anchors)}]",
    ]

    if block.entities:
        lines.append(f"[Entities: {_render_entities(block.entities)}]")

    visible_relations = [relation for relation in block.relations if not relation.internal_only]
    if visible_relations:
        lines.append(f"[Relations: {_render_relations(visible_relations)}]")

    lines.append(block.text)
    return build_titled_block(header, "\n".join(lines))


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


