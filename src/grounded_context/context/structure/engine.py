"""Structured-context orchestration for annotation, relation inference, and summarization."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from time import perf_counter

from grounded_context.config.structured_context import (
    DEFAULT_SUMMARY_ENTITY_BONUS_WEIGHT,
    DEFAULT_SUMMARY_TAG_BONUS_WEIGHT,
    load_structuring_config,
)
from grounded_context.context.shared.budgeting import (
    build_budgeted_block,
    pack_ranked_blocks,
)
from grounded_context.context.shared.sentence_parsing import describe_sentence_parser
from grounded_context.context.shared.semantic_models import get_runtime_snapshot
from grounded_context.context.shared.text_blocks import collect_atomic_blocks

from .block_annotator import GLiNER2BlockAnnotator
from .relation_extractor import (
    CrossEncoderRelationExtractor,
    build_relation_candidates,
)
from .rendering import render_structured_block, render_structured_blocks
from .schema import StructuredContextBlock
from .semantic_neighbors import SemanticNeighborFinder


class StructuredContextEngine:
    """Three-layer context structuring engine."""

    def __init__(
        self,
        *,
        annotator: GLiNER2BlockAnnotator,
        neighbor_finder: SemanticNeighborFinder,
        relation_extractor: CrossEncoderRelationExtractor,
        sentence_parser_backend: str,
        summary_tag_bonus_weight: float = DEFAULT_SUMMARY_TAG_BONUS_WEIGHT,
        summary_entity_bonus_weight: float = DEFAULT_SUMMARY_ENTITY_BONUS_WEIGHT,
    ) -> None:
        self.annotator = annotator
        self.neighbor_finder = neighbor_finder
        self.relation_extractor = relation_extractor
        self.sentence_parser_backend = sentence_parser_backend
        self.summary_tag_bonus_weight = summary_tag_bonus_weight
        self.summary_entity_bonus_weight = summary_entity_bonus_weight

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
        base_blocks, long_sentence_split_count = self._annotate_local_blocks(context)
        diagnostics["timings_s"]["local_annotation"] = perf_counter() - local_start
        diagnostics["long_sentence_split_count"] = long_sentence_split_count

        neighbor_start = perf_counter()
        neighbors = self.neighbor_finder.find_neighbors(base_blocks)
        diagnostics["timings_s"]["neighbor_search"] = perf_counter() - neighbor_start
        candidate_start = perf_counter()
        relation_candidates = build_relation_candidates(base_blocks, neighbors)
        diagnostics["timings_s"]["relation_candidate_build"] = (
            perf_counter() - candidate_start
        )

        relation_start = perf_counter()
        relations = self.relation_extractor.infer_relations(
            base_blocks,
            relation_candidates,
        )
        diagnostics["timings_s"]["relation_inference"] = perf_counter() - relation_start

        final_blocks = tuple(
            replace(block, relations=relations.get(block.block_id, ()))
            for block in base_blocks
        )
        diagnostics["block_count"] = len(final_blocks)
        diagnostics["relation_candidate_count"] = sum(
            len(candidates) for candidates in relation_candidates.values()
        )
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
        rendered = render_structured_blocks(blocks)
        diagnostics["timings_s"]["render"] = perf_counter() - render_start
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return rendered, diagnostics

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
        blocks, long_sentence_split_count = self._annotate_local_blocks(context)
        diagnostics["timings_s"]["local_annotation"] = perf_counter() - annotation_start
        diagnostics["long_sentence_split_count"] = long_sentence_split_count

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
                + self.summary_tag_bonus_weight * len(block.tags)
                + self.summary_entity_bonus_weight * len(block.entities)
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
        summarized = "\n\n".join(
            render_structured_block(block) for block in selected_blocks
        )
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
            "sentence_parser": describe_sentence_parser(self.sentence_parser_backend),
        }

    def _annotate_local_blocks(
        self,
        context: str,
    ) -> tuple[tuple[StructuredContextBlock, ...], int]:
        raw_atomic_blocks, long_sentence_split_count = collect_atomic_blocks(
            context,
            parser_backend=self.sentence_parser_backend,
        )
        atomic_blocks = tuple(
            (f"B{index:02d}", title, text)
            for index, (title, text) in enumerate(raw_atomic_blocks, start=1)
        )
        return self.annotator.annotate_many(atomic_blocks), long_sentence_split_count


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
            rendered_text=render_structured_block(block),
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
        sentence_parser_backend=config.sentence_parser_backend,
        summary_tag_bonus_weight=config.summary_tag_bonus_weight,
        summary_entity_bonus_weight=config.summary_entity_bonus_weight,
    )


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
