from grounded_context.config.retrieval import RetrievalConfig
from grounded_context.context.shared.text_blocks import SourceTextBlock
from grounded_context.execution import resource_store


def test_retrieval_corpus_dir_uses_summary_style_hash_only_label() -> None:
    corpus_dir = resource_store._retrieval_corpus_dir(
        source_blocks=(
            SourceTextBlock(title="", text="Alpha evidence."),
            SourceTextBlock(title="", text="Beta evidence."),
        ),
        document_case_ids=("15300", "14418"),
        retrieval_config=RetrievalConfig(),
        sentence_parser_backend="spacyparser",
        include_graph=True,
    )

    parts = corpus_dir.parts
    assert "retrieval" in parts
    assert "15300_to_14418" not in str(corpus_dir)
    assert any(part.startswith("corpus_") for part in parts)
