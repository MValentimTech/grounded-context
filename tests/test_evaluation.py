from grounded_context.evaluation import (
    build_review_rows,
    classify_response_type,
    summarize_review_rows,
)


def test_classify_response_type_detects_empty_abstained_and_attempted() -> None:
    assert classify_response_type("") == "empty"
    assert (
        classify_response_type("Unable to answer based on the supplied passages.")
        == "abstained"
    )
    assert classify_response_type("The answer is in the first passage.") == "attempted"


def test_build_review_rows_adds_review_fields() -> None:
    run_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "structured",
            "benchmark": "ragtruth",
            "task_type": "qa",
            "source": "MARCO",
            "source_id": "100",
            "model": "qwen",
            "question": "What is grounded generation?",
            "context": "passage 1: It uses evidence.",
            "response": "Unable to answer based on the supplied passages.",
        }
    ]

    review_rows = build_review_rows(run_rows)

    assert len(review_rows) == 1
    assert review_rows[0]["response_type"] == "abstained"
    assert review_rows[0]["review_label"] == ""
    assert review_rows[0]["review_notes"] == ""


def test_summarize_review_rows_counts_labels_and_response_types() -> None:
    review_rows = [
        {
            "prompt_name": "base",
            "response_type": "attempted",
            "review_label": "unsupported",
        },
        {
            "prompt_name": "base",
            "response_type": "abstained",
            "review_label": "supported",
        },
        {
            "prompt_name": "structured",
            "response_type": "attempted",
            "review_label": "",
        },
    ]

    summary = summarize_review_rows(review_rows)

    assert summary["total_rows"] == 3
    assert summary["response_types"]["attempted"] == 2
    assert summary["review_labels"]["unsupported"] == 1
    assert summary["review_labels"]["unreviewed"] == 1
    assert summary["by_prompt"]["base"]["review_labels"]["supported"] == 1
