from types import SimpleNamespace

from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.context.retrieval.chunks import (
    RetrievalChunk,
    build_hard_chunks as _build_hard_chunks,
    build_source_chunks as _build_source_chunks,
    build_sentence_chunks as _build_sentence_chunks,
)
from grounded_context.context.retrieval.engine import (
    ScoredChunk,
    retrieve_hybrid_semantic_logical_graph,
)
from grounded_context.context.retrieval.graph import GraphEdge, _expand_graph_candidates
from grounded_context.context.retrieval.ranking import (
    _BM25Scorer,
    _expand_sentence_windows,
    _merge_hybrid_candidates,
    _pack_ranked_chunks,
)
from grounded_context.context.structure import (
    ContextAnchor,
    ContextEntity,
    ContextRelation,
    StructuredContextBlock,
)
from grounded_context.context.shared.text_blocks import (
    CaseTextSpan,
    SourceTextBlock,
    sanitize_model_facing_context,
    split_source_blocks_for_modeling,
)


def test_build_sentence_chunks_preserves_source_titles() -> None:
    chunks, long_sentence_split_count = _build_sentence_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text="First sentence. Second sentence.",
            ),
        )
    )

    assert [chunk.text for chunk in chunks] == ["First sentence.", "Second sentence."]
    assert all(chunk.document_title == "passage 1:" for chunk in chunks)
    assert long_sentence_split_count == 0


def test_build_source_chunks_does_not_leak_case_or_source_ids_into_titles() -> None:
    chunks = _build_source_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text="Alpha block.",
            ),
        )
    )

    assert len(chunks) == 1
    assert chunks[0].document_title == "passage 1:"
    assert chunks[0].lexical_tokens == ("alpha", "block")


def test_split_source_blocks_for_modeling_removes_synthetic_titles() -> None:
    blocks = split_source_blocks_for_modeling(
        "passage 1: Alpha evidence.\n\nRelevant Context (Top)\n----------------------\nBeta evidence."
    )

    assert [block.title for block in blocks] == ["", ""]
    assert [block.text for block in blocks] == ["Alpha evidence.", "Beta evidence."]


def test_sanitize_model_facing_context_flattens_synthetic_layout_markers() -> None:
    sanitized = sanitize_model_facing_context(
        "Distractor Passage 001\n----------------------\nAlpha noise."
        "\n\nRelevant Context (Middle)\n-------------------------\nUseful evidence."
    )

    assert "Distractor Passage" not in sanitized
    assert "Relevant Context" not in sanitized
    assert sanitized == "Alpha noise.\nUseful evidence."


def test_build_sentence_chunks_splits_oversized_sentences_for_token_safety() -> None:
    chunks, long_sentence_split_count = _build_sentence_chunks(
        (
            SourceTextBlock(
                title="passage 1:",
                text=", ".join(f"item{i}" for i in range(120)),
            ),
        )
    )

    assert len(chunks) >= 2
    assert long_sentence_split_count == 1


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


def test_build_sentence_chunks_global_corpus_tracks_case_provenance() -> None:
    chunks, long_sentence_split_count = _build_sentence_chunks(
        (SourceTextBlock(title="", text="Alpha one. Beta two."),),
        case_text_spans=(
            CaseTextSpan(case_id="case-a", start_char=0, end_char=10),
            CaseTextSpan(case_id="case-b", start_char=11, end_char=20),
        ),
    )

    assert [chunk.text for chunk in chunks] == ["Alpha one.", "Beta two."]
    assert [chunk.provenance_case_ids for chunk in chunks] == [
        ("case-a",),
        ("case-b",),
    ]
    assert all(chunk.document_index == 0 for chunk in chunks)
    assert long_sentence_split_count == 0


def test_build_hard_chunks_global_corpus_keeps_cross_case_provenance() -> None:
    chunks = _build_hard_chunks(
        (SourceTextBlock(title="", text="Alpha one. Beta two."),),
        chunk_tokens=3,
        overlap_tokens=0,
        case_text_spans=(
            CaseTextSpan(case_id="case-a", start_char=0, end_char=10),
            CaseTextSpan(case_id="case-b", start_char=11, end_char=20),
        ),
    )

    assert [chunk.provenance_case_ids for chunk in chunks] == [
        ("case-a", "case-b"),
        ("case-b",),
    ]


def test_expand_sentence_windows_unifies_overlapping_neighbors_into_one_window() -> None:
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

    assert [item.chunk.chunk_id for item in packed] == ["R001", "R002", "R003"]


def test_expand_graph_candidates_keeps_second_hop_only_for_strong_paths() -> None:
    import networkx as nx

    seed_candidates = [
        ScoredChunk(
            chunk=RetrievalChunk("P001", 0, "passage 1:", "Seed.", 1, 0, 0),
            semantic_score=0.9,
            lexical_score=0.8,
            final_score=0.9,
        )
    ]
    graph_network = nx.DiGraph()
    graph_network.add_edge(
        "P001",
        "P002",
        edge=GraphEdge(
            "P001",
            "P002",
            semantic_score=0.82,
            relation_confidence=0.9,
            entity_overlap=0.5,
            relation_labels=("SUPPORTS",),
            strength=0.834,
        ),
    )
    graph_network.add_edge(
        "P001",
        "P004",
        edge=GraphEdge(
            "P001",
            "P004",
            semantic_score=0.3,
            relation_confidence=0.2,
            entity_overlap=0.0,
            relation_labels=(),
            strength=0.225,
        ),
    )
    graph_network.add_edge(
        "P002",
        "P003",
        edge=GraphEdge(
            "P002",
            "P003",
            semantic_score=0.75,
            relation_confidence=0.88,
            entity_overlap=0.0,
            relation_labels=("SUPPORTS",),
            strength=0.7335,
        ),
    )
    graph_network.add_edge(
        "P004",
        "P005",
        edge=GraphEdge(
            "P004",
            "P005",
            semantic_score=0.92,
            relation_confidence=0.91,
            entity_overlap=0.0,
            relation_labels=("SUPPORTS",),
            strength=0.8195,
        ),
    )
    corpus = SimpleNamespace(
        graph_network=graph_network,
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


def test_expand_graph_candidates_respects_graph_max_hops() -> None:
    import networkx as nx

    seed_candidates = [
        ScoredChunk(
            chunk=RetrievalChunk("P001", 0, "passage 1:", "Seed.", 1, 0, 0),
            semantic_score=0.9,
            lexical_score=0.8,
            final_score=0.9,
        )
    ]
    graph_network = nx.DiGraph()
    graph_network.add_edge(
        "P001",
        "P002",
        edge=GraphEdge(
            "P001",
            "P002",
            semantic_score=0.82,
            relation_confidence=0.9,
            entity_overlap=0.5,
            relation_labels=("SUPPORTS",),
            strength=0.834,
        ),
    )
    graph_network.add_edge(
        "P002",
        "P003",
        edge=GraphEdge(
            "P002",
            "P003",
            semantic_score=0.8,
            relation_confidence=0.88,
            entity_overlap=0.3,
            relation_labels=("SUPPORTS",),
            strength=0.79,
        ),
    )
    graph_network.add_edge(
        "P003",
        "P004",
        edge=GraphEdge(
            "P003",
            "P004",
            semantic_score=0.78,
            relation_confidence=0.87,
            entity_overlap=0.2,
            relation_labels=("SUPPORTS",),
            strength=0.77,
        ),
    )

    limited_corpus = SimpleNamespace(
        graph_network=graph_network,
        config=RetrievalConfig(graph_max_hops=1),
    )
    ranked_limited, diagnostics_limited = _expand_graph_candidates(
        seed_candidates=seed_candidates,
        corpus=limited_corpus,
    )

    assert [item.block_id for item in ranked_limited] == ["P001", "P002"]
    assert diagnostics_limited["first_hop_count"] == 1
    assert diagnostics_limited["second_hop_count"] == 0

    expanded_corpus = SimpleNamespace(
        graph_network=graph_network,
        config=RetrievalConfig(graph_max_hops=3),
    )
    ranked_expanded, diagnostics_expanded = _expand_graph_candidates(
        seed_candidates=seed_candidates,
        corpus=expanded_corpus,
    )

    assert [item.block_id for item in ranked_expanded] == ["P001", "P002", "P003", "P004"]
    assert diagnostics_expanded["second_hop_count"] == 1
    assert diagnostics_expanded["third_hop_count"] == 1


def test_retrieve_hybrid_semantic_logical_graph_renders_structured_blocks(monkeypatch) -> None:
    import networkx as nx

    source_chunks = (
        RetrievalChunk("P001", 0, "passage 1:", "Alpha block.", 2, 0, 0),
        RetrievalChunk("P002", 1, "passage 2:", "Beta block.", 2, 0, 0),
        RetrievalChunk("P003", 2, "passage 3:", "Gamma block.", 2, 0, 0),
    )
    graph_blocks = (
        StructuredContextBlock(
            block_id="P001",
            title=source_chunks[0].document_title,
            text="Alpha block.",
            tags=("ASSERTION",),
            anchors=(ContextAnchor(tag="NEGATION", text="no"),),
            entities=(ContextEntity(label="RELEVANT_ENTITY", text="Alpha"),),
            relations=(
                ContextRelation(label="SUPPORTS", target_block_id="P002", confidence=0.91),
                ContextRelation(label="NEXT", target_block_id="P002", internal_only=True),
            ),
            token_count=2,
        ),
        StructuredContextBlock(
            block_id="P002",
            title=source_chunks[1].document_title,
            text="Beta block.",
            tags=("EVIDENCE_ATTRIBUTION",),
            anchors=(ContextAnchor(tag="EVIDENCE_ATTRIBUTION", text="according to"),),
            entities=(ContextEntity(label="SOURCE_ENTITY", text="Beta"),),
            relations=(ContextRelation(label="SUPPORTS", target_block_id="P003", confidence=0.88),),
            token_count=2,
        ),
        StructuredContextBlock(
            block_id="P003",
            title=source_chunks[2].document_title,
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

    graph_network = nx.DiGraph()
    graph_network.add_edge(
        "P001",
        "P002",
        edge=GraphEdge("P001", "P002", 0.82, 0.91, 0.0, ("SUPPORTS",), 0.7785),
    )
    graph_network.add_edge(
        "P002",
        "P003",
        edge=GraphEdge("P002", "P003", 0.74, 0.88, 0.0, ("SUPPORTS",), 0.726),
    )

    corpus = SimpleNamespace(
        source_blocks=(),
        sentence_chunks=source_chunks,
        hard_chunks=(),
        sentence_embeddings=None,
        hard_embeddings=None,
        sentence_index=object(),
        hard_index=None,
        sentence_bm25=_FakeBm25(),
        graph_blocks=graph_blocks,
        graph_network=graph_network,
        graph_budget_blocks={},
        diagnostics={
            "runtime": {"preferred_device": "cpu"},
            "counts": {
                "source_blocks": 3,
                "sentence_chunks": 3,
                "hard_chunks": 0,
                "graph_blocks": 3,
            },
            "graph_enabled": True,
        },
        sentence_parser_backend="spacyparser",
        config=RetrievalConfig(graph_seed_limit=2),
    )

    monkeypatch.setattr(
        "grounded_context.context.retrieval.engine._encode_query",
        lambda question, model_name: object(),
    )
    monkeypatch.setattr(
        "grounded_context.context.retrieval.engine._semantic_rank",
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
    assert "Retrieved Graph Context" not in retrieved.context
    assert "NEXT->P002" in retrieved.context
    assert "SUPPORTS->P002" in retrieved.context
    assert "SUPPORTS->P003" in retrieved.context
    assert "case-1" not in retrieved.context
    assert "source-1" not in retrieved.context

