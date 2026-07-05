import pytest

from grounded_context.context.structure import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
    StructuredContextEngine,
)
from grounded_context.context.structure.summarization import (
    _BATCH_SUMMARY_CACHE,
    _group_units_by_budget,
    build_global_summary_with_diagnostics,
    _split_raw_summary_units,
)
from grounded_context.inference.shared import InferenceError


class _FakeAnnotator:
    def annotate(self, block_id: str, title: str, text: str) -> StructuredContextBlock:
        return StructuredContextBlock(
            block_id=block_id,
            title=title,
            text=text,
            tags=("NEGATION", "TEMPORAL"),
            anchors=(
                ContextAnchor(tag="NEGATION", text="never"),
                ContextAnchor(tag="TEMPORAL", text="after 1960"),
            ),
            entities=(
                ContextEntity(label="RELEVANT_ENTITY", text="Rio de Janeiro"),
                ContextEntity(label="SOURCE_ENTITY", text="WHO"),
            ),
            relations=(),
            token_count=len(text.split()),
        )

    def annotate_many(self, blocks):
        return tuple(self.annotate(block_id, title, text) for block_id, title, text in blocks)

    def describe_runtime(self):
        return {"model": "fake-gliner", "device": "cpu", "batch_size": 2}


class _FakeNeighborFinder:
    def find_neighbors(self, blocks):
        if len(blocks) < 2:
            return {}
        return {
            blocks[0].block_id: tuple(),
            blocks[1].block_id: tuple(),
        }

    def score_centrality(self, blocks):
        return {
            block.block_id: score
            for block, score in zip(blocks, (0.9, 0.1), strict=False)
        }

    def describe_runtime(self):
        return {"model": "fake-encoder", "device": "cpu"}


class _FakeRelationExtractor:
    def infer_relations(self, blocks, neighbors):
        if len(blocks) < 2:
            return {}
        return {
            blocks[0].block_id: (
                ContextRelation(label="SUPPORTS", target_block_id=blocks[1].block_id),
                ContextRelation(
                    label="SAME_OR_SIMILAR_ENTITY",
                    target_block_id=blocks[1].block_id,
                    internal_only=True,
                ),
            ),
            blocks[1].block_id: (),
        }

    def describe_runtime(self):
        return {"model": "fake-cross-encoder", "device": "cpu"}


class _FakeSummaryResult:
    def __init__(self, content: str) -> None:
        self.content = content


class _SequenceSummaryClient:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)

    def chat(self, **kwargs):
        if not self._responses:
            raise AssertionError("Unexpected extra summary call.")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return _FakeSummaryResult(response)


def _build_engine() -> StructuredContextEngine:
    return StructuredContextEngine(
        annotator=_FakeAnnotator(),
        neighbor_finder=_FakeNeighborFinder(),
        relation_extractor=_FakeRelationExtractor(),
        sentence_parser_backend="spacyparser",
    )


def test_render_context_includes_tags_anchors_entities_and_visible_relations() -> None:
    engine = _build_engine()

    rendered = engine.render_context(
        "Relevant Context (Middle)\n-------------------------\nRio de Janeiro was never reopened after 1960."
        "\n\npassage 2: WHO reported the closure."
    )

    assert "[Tags: NEGATION, TEMPORAL]" in rendered
    assert '[Anchors: NEGATION="never"; TEMPORAL="after 1960"]' in rendered
    assert "[Entities: Rio de Janeiro, WHO]" in rendered
    assert "[Relations: SUPPORTS->B02]" in rendered
    assert "SAME_OR_SIMILAR_ENTITY" not in rendered


def test_summarize_context_window_keeps_highest_ranked_blocks_in_original_order() -> None:
    engine = _build_engine()

    summarized = engine.summarize_context(
        "passage 1: First block carries the main evidence.\n\npassage 2: Second block is secondary.",
        target_tokens=7,
    )

    assert "First block carries the main evidence." in summarized
    assert "Second block is secondary." not in summarized


def test_global_summary_uses_last_successful_summary_state_on_partial_failure(
) -> None:
    _BATCH_SUMMARY_CACHE.clear()
    client = _SequenceSummaryClient(
        [
            "alpha beta",
            InferenceError("second pass failed"),
        ]
    )

    summary_text, diagnostics = build_global_summary_with_diagnostics(
        "unused raw corpus",
        client=client,
        provider="azure",
        model="gpt-4.1-mini",
        target_ratio=0.05,
        keep_alive=None,
        input_is_structured=True,
    )

    assert summary_text == "alpha beta"
    assert diagnostics["summary_generation"]["summary_status"] == "partial_summarization"
    assert diagnostics["summary_generation"]["summary_stop_reason"] == "inference_error"
    assert diagnostics["summary_generation"]["effective_summary_depth"] == 1
    assert diagnostics["summary_status"] == "partial_summarization"
    assert diagnostics["summary_stop_reason"] == "inference_error"


def test_global_summary_marks_not_summarized_when_summary_never_starts(
) -> None:
    _BATCH_SUMMARY_CACHE.clear()
    client = _SequenceSummaryClient([InferenceError("first pass failed")])

    summary_text, diagnostics = build_global_summary_with_diagnostics(
        "unused raw corpus",
        client=client,
        provider="azure",
        model="gpt-4.1-mini",
        target_ratio=0.05,
        keep_alive=None,
        input_is_structured=True,
    )

    assert summary_text == "unused raw corpus"
    assert diagnostics["selected_strategy"] == "recursive_global_summary"
    assert diagnostics["summary_status"] == "not_summarized"
    assert diagnostics["summary_stop_reason"] == "inference_error"
    assert diagnostics["effective_summary_depth"] == 0


def test_split_raw_summary_units_falls_back_to_sentences_when_blocks_do_not_split() -> None:
    units = _split_raw_summary_units(
        "Alpha evidence. Beta evidence.\nGamma evidence continues."
    )

    assert len(units) >= 2
    assert units[0] == "Alpha evidence."


def test_split_raw_summary_units_does_not_keep_case_sized_blocks() -> None:
    units = _split_raw_summary_units(
        "Alpha evidence. Alpha continuation.\n\nBeta evidence."
    )

    assert units == [
        "Alpha evidence.",
        "Alpha continuation.",
        "Beta evidence.",
    ]


def test_group_units_by_budget_uses_incremental_unit_counts() -> None:
    groups = _group_units_by_budget(
        [
            "alpha beta",
            "gamma delta",
            "epsilon",
        ],
        batch_budget_tokens=4,
    )

    assert groups == [
        "alpha beta\ngamma delta",
        "epsilon",
    ]
