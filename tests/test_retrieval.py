from types import SimpleNamespace

from grounded_context.context.schema import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
)
from grounded_context.context.retrieval import (
    GraphEdge,
    RetrievalChunk,
    RetrievalConfig,
    ScoredChunk,
    _BM25Scorer,
    _build_hard_chunks,
    _build_sentence_chunks,
    _expand_graph_candidates,
    _expand_sentence_windows,
    _merge_hybrid_candidates,
    _pack_ranked_chunks,
    retrieve_hybrid_semantic_logical_graph,
)
from grounded_context.context.text_blocks import SourceTextBlock


def test_build_sentence_chunks_preserves_source_titles() -> None:
    chunks = _build_sentence_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text="First sentence. Second sentence.",
            ),
        )
    )

    assert [chunk.text for chunk in chunks] == ["First sentence.", "Second sentence."]
    assert all(chunk.source_title == "passage 1:" for chunk in chunks)


def test_build_sentence_chunks_falls_back_for_chat_like_long_text() -> None:
    chunks = _build_sentence_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text=", ".join(f"item{i}" for i in range(120)),
            ),
        )
    )

    assert len(chunks) >= 2


def test_build_hard_chunks_uses_overlap_step_without_dropping_tail() -> None:
    chunks = _build_hard_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text="one two three four five six seven eight nine ten",
            ),
        ),
        chunk_tokens=4,
        overlap_tokens=1,
    )

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "four five six seven",
        "seven eight nine ten",
    ]


def test_expand_sentence_windows_merges_overlapping_neighbors() -> None:
    sentence_chunks = (
        RetrievalChunk("S001", 0, "passage 1:", "Alpha.", 1, 0, 0),
        RetrievalChunk("S002", 0, "passage 1:", "Beta.", 1, 1, 1),
        RetrievalChunk("S003", 0, "passage 1:", "Gamma.", 1, 2, 2),
    )
    seeds = [
        ScoredChunk(chunk=sentence_chunks[0], semantic_score=0.8, final_score=0.8),
        ScoredChunk(chunk=sentence_chunks[1], semantic_score=0.7, final_score=0.7),
    ]

    expanded = _expand_sentence_windows(
        seeds,
        sentence_chunks=sentence_chunks,
        window_size=1,
        limit=4,
    )

    assert len(expanded) == 1
    assert expanded[0].chunk.text == "Alpha. Beta. Gamma."


def test_merge_hybrid_candidates_combines_semantic_and_lexical_scores() -> None:
    chunk_a = RetrievalChunk("S001", 0, "passage 1:", "Alpha.", 1, 0, 0)
    chunk_b = RetrievalChunk("S002", 0, "passage 1:", "Beta.", 1, 1, 1)

    merged = _merge_hybrid_candidates(
        semantic_candidates=[
            ScoredChunk(chunk=chunk_a, semantic_score=0.9, final_score=0.9),
        ],
        lexical_candidates=[
            ScoredChunk(chunk=chunk_b, lexical_score=1.0, final_score=1.0),
        ],
        semantic_weight=0.8,
        lexical_weight=0.2,
    )

    assert [item.chunk.chunk_id for item in merged] == ["S001", "S002"]


def test_bm25_prefers_documents_with_more_query_overlap() -> None:
    scorer = _BM25Scorer(
        [["rio", "de", "janeiro"], ["rio", "capital"], ["paris", "france"]],
        k1=1.5,
        b=0.75,
    )

    scores = scorer.score("rio capital")

    assert scores[1] > scores[0] > scores[2]


def test_pack_ranked_chunks_respects_budget_without_reordering() -> None:
    ranked = [
        ScoredChunk(
            chunk=RetrievalChunk("R001", 0, "passage 1:", "Alpha short.", 2, 0, 0),
            final_score=0.9,
        ),
        ScoredChunk(
            chunk=RetrievalChunk(
                "R002",
                0,
                "passage 1:",
                "Beta block with more words for testing.",
                7,
                1,
                1,
            ),
            final_score=0.8,
        ),
        ScoredChunk(
            chunk=RetrievalChunk("R003", 0, "passage 1:", "Gamma compact.", 2, 2, 2),
            final_score=0.7,
        ),
    ]

    packed = _pack_ranked_chunks(ranked, budget_tokens=32)

    assert [item.chunk.chunk_id for item in packed] == ["R001", "R003"]


def test_expand_graph_candidates_keeps_second_hop_only_for_strong_paths() -> None:
    seed_candidates = [
        ScoredChunk(
            chunk=RetrievalChunk("P001", 0, "passage 1:", "Seed.", 1, 0, 0),
            semantic_score=0.9,
            lexical_score=0.8,
            final_score=0.9,
        )
    ]
    corpus = SimpleNamespace(
        graph_edges={
            "P001": (
                GraphEdge(
                    "P001",
                    "P002",
                    semantic_score=0.82,
                    relation_confidence=0.9,
                    entity_overlap=0.5,
                    relation_labels=("SUPPORTS",),
                    strength=0.834,
                ),
                GraphEdge(
                    "P001",
                    "P004",
                    semantic_score=0.3,
                    relation_confidence=0.2,
                    entity_overlap=0.0,
                    relation_labels=(),
                    strength=0.225,
                ),
            ),
            "P002": (
                GraphEdge(
                    "P002",
                    "P003",
                    semantic_score=0.75,
                    relation_confidence=0.88,
                    entity_overlap=0.0,
                    relation_labels=("EVIDENCE_FROM",),
                    strength=0.7335,
                ),
            ),
            "P004": (
                GraphEdge(
                    "P004",
                    "P005",
                    semantic_score=0.92,
                    relation_confidence=0.91,
                    entity_overlap=0.0,
                    relation_labels=("SUPPORTS",),
                    strength=0.8195,
                ),
            ),
        },
        config=RetrievalConfig(),
    )

    ranked, diagnostics = _expand_graph_candidates(
        seed_candidates=seed_candidates,
        corpus=corpus,
    )

    ranked_ids = [item.block_id for item in ranked]
    assert "P002" in ranked_ids
    assert "P003" in ranked_ids
    assert "P005" not in ranked_ids
    assert diagnostics["second_hop_count"] == 1


def test_retrieve_hybrid_semantic_logical_graph_renders_structured_blocks(monkeypatch) -> None:
    source_chunks = (
        RetrievalChunk("P001", 0, "passage 1: | case: case-1 | source_id: source-1", "Alpha block.", 2, 0, 0, "case-1", "source-1"),
        RetrievalChunk("P002", 1, "passage 2: | case: case-2 | source_id: source-2", "Beta block.", 2, 0, 0, "case-2", "source-2"),
        RetrievalChunk("P003", 2, "passage 3: | case: case-3 | source_id: source-3", "Gamma block.", 2, 0, 0, "case-3", "source-3"),
    )
    graph_blocks = (
        StructuredContextBlock(
            block_id="P001",
            title=source_chunks[0].source_title,
            text="Alpha block.",
            tags=("ASSERTION",),
            anchors=(ContextAnchor(tag="NEGATION", text="no"),),
            entities=(ContextEntity(label="RELEVANT_ENTITY", text="Alpha"),),
            relations=(ContextRelation(label="SUPPORTS", target_block_id="P002", confidence=0.91),),
            token_count=2,
        ),
        StructuredContextBlock(
            block_id="P002",
            title=source_chunks[1].source_title,
            text="Beta block.",
            tags=("EVIDENCE_ATTRIBUTION",),
            anchors=(ContextAnchor(tag="EVIDENCE_ATTRIBUTION", text="according to"),),
            entities=(ContextEntity(label="SOURCE_ENTITY", text="Beta"),),
            relations=(ContextRelation(label="EVIDENCE_FROM", target_block_id="P003", confidence=0.88),),
            token_count=2,
        ),
        StructuredContextBlock(
            block_id="P003",
            title=source_chunks[2].source_title,
            text="Gamma block.",
            tags=("TEMPORAL",),
            anchors=(ContextAnchor(tag="TEMPORAL", text="after 1960"),),
            entities=(ContextEntity(label="RELEVANT_ENTITY", text="Gamma"),),
            relations=(),
            token_count=2,
        ),
    )

    class _FakeBm25:
        def score(self, query: str):
            return [0.8, 0.4, 0.2]

    corpus = SimpleNamespace(
        source_blocks=(),
        source_chunks=source_chunks,
        sentence_chunks=(),
        hard_chunks=(),
        source_embeddings=None,
        sentence_embeddings=None,
        hard_embeddings=None,
        source_index=object(),
        sentence_index=None,
        hard_index=None,
        source_bm25=_FakeBm25(),
        sentence_bm25=_FakeBm25(),
        graph_blocks=graph_blocks,
        graph_edges={
            "P001": (
                GraphEdge("P001", "P002", 0.82, 0.91, 0.0, ("SUPPORTS",), 0.7785),
            ),
            "P002": (
                GraphEdge("P002", "P003", 0.74, 0.88, 0.0, ("EVIDENCE_FROM",), 0.726),
            ),
            "P003": (),
        },
        diagnostics={
            "runtime": {"preferred_device": "cpu"},
            "counts": {
                "source_blocks": 3,
                "source_chunks": 3,
                "sentence_chunks": 0,
                "hard_chunks": 0,
                "graph_blocks": 3,
            },
            "graph_enabled": True,
        },
        config=RetrievalConfig(graph_seed_limit=2),
    )

    monkeypatch.setattr(
        "grounded_context.context.retrieval._encode_query",
        lambda question, model_name: object(),
    )
    monkeypatch.setattr(
        "grounded_context.context.retrieval._semantic_rank",
        lambda query_embedding, index, chunks, limit: [
            ScoredChunk(chunk=source_chunks[0], semantic_score=0.9, final_score=0.9),
            ScoredChunk(chunk=source_chunks[1], semantic_score=0.7, final_score=0.7),
        ],
    )

    retrieved = retrieve_hybrid_semantic_logical_graph(
        "What happened?",
        corpus,
        context_budget_tokens=300,
    )

    assert retrieved.diagnostics["method"] == "hybrid_semantic_logical_graph_retrieval"
    assert "Retrieved Graph Context R01" in retrieved.context
    assert "SUPPORTS->P002" in retrieved.context
    assert "EVIDENCE_FROM->P003" in retrieved.context

