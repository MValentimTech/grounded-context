from grounded_context.context.structure import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
    StructuredContextEngine,
)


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


def _build_engine() -> StructuredContextEngine:
    return StructuredContextEngine(
        annotator=_FakeAnnotator(),
        neighbor_finder=_FakeNeighborFinder(),
        relation_extractor=_FakeRelationExtractor(),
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

