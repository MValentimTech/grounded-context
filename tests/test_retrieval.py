from grounded_context.retrieval import (
    RetrievalChunk,
    ScoredChunk,
    _BM25Scorer,
    _build_hard_chunks,
    _build_sentence_chunks,
    _expand_sentence_windows,
    _merge_hybrid_candidates,
    _pack_ranked_chunks,
)
from grounded_context.text_blocks import SourceTextBlock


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
