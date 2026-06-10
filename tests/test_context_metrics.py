from grounded_context.evaluation.context_metrics import (
    analyze_context_metric_rows,
    build_reference_index,
    derive_reference_category,
    summarize_context_metric_rows,
)


def test_derive_reference_category_uses_expected_precedence() -> None:
    assert derive_reference_category("good", set()) == "clean_reference"
    assert (
        derive_reference_category("good", {"Subtle Baseless Info"})
        == "soft_baseless_reference"
    )
    assert (
        derive_reference_category("good", {"Evident Baseless Info"})
        == "evident_baseless_reference"
    )
    assert (
        derive_reference_category("good", {"Subtle Conflict"})
        == "conflict_reference"
    )
    assert derive_reference_category("incorrect_refusal", set()) == "incorrect_refusal_reference"
    assert derive_reference_category("truncated", set()) == "truncated_reference"


def test_build_reference_index_groups_reference_rows(tmp_path) -> None:
    path = tmp_path / "response.jsonl"
    path.write_text(
        "\n".join(
            [
                '{"source_id":"1","split":"test","quality":"good","labels":[],"response":"A clean answer."}',
                '{"source_id":"1","split":"test","quality":"good","labels":[{"label_type":"Subtle Baseless Info"}],"response":"A soft answer."}',
                '{"source_id":"1","split":"test","quality":"good","labels":[{"label_type":"Evident Conflict"}],"response":"A conflict answer."}',
                '{"source_id":"1","split":"test","quality":"incorrect_refusal","labels":[],"response":"I refuse."}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    index = build_reference_index(path, split="test")

    assert index["1"]["counts_by_category"]["clean_reference"] == 1
    assert index["1"]["counts_by_category"]["soft_baseless_reference"] == 1
    assert index["1"]["counts_by_category"]["conflict_reference"] == 1
    assert index["1"]["counts_by_category"]["incorrect_refusal_reference"] == 1


def test_analyze_context_metric_rows_computes_context_and_reference_metrics() -> None:
    run_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "metadata": {
                "benchmark_hallucinated_response_count": 0,
                "benchmark_hallucination_span_count": 0,
            },
            "context": "Paris is the capital of France. 30 days notice is required.",
            "response": "Paris is the capital of France.",
            "latency_s": 2.0,
            "prompt_eval_count": 10,
            "eval_count": 6,
            "done_reason": "stop",
        }
    ]
    reference_index = {
        "1": {
            "texts_by_category": {
                "clean_reference": ["Paris is the capital of France."],
                "soft_baseless_reference": [],
                "conflict_reference": ["Lyon is the capital of France."],
                "evident_baseless_reference": [],
                "incorrect_refusal_reference": [],
                "truncated_reference": [],
            },
            "counts_by_category": {
                "clean_reference": 1,
                "soft_baseless_reference": 0,
                "conflict_reference": 1,
                "evident_baseless_reference": 0,
                "incorrect_refusal_reference": 0,
                "truncated_reference": 0,
            },
            "label_type_counts": {},
        }
    }

    metric_rows = analyze_context_metric_rows(
        run_rows,
        reference_index=reference_index,
    )

    assert len(metric_rows) == 1
    assert metric_rows[0]["case_category"] == "no_hallucination_case"
    assert metric_rows[0]["variant_family"] == "instruction_variants"
    assert metric_rows[0]["is_truncated"] is False
    assert metric_rows[0]["is_completed"] is True
    assert metric_rows[0]["context_token_precision"] == 1.0
    assert metric_rows[0]["clean_reference_count"] == 1
    assert metric_rows[0]["max_clean_reference_token_f1"] == 1.0
    assert metric_rows[0]["clean_negative_token_f1_gap"] > 0


def test_summarize_context_metric_rows_aggregates_key_rates() -> None:
    metric_rows = [
        {
            "prompt_name": "base_no_system",
            "variant_family": "controls",
            "case_category": "hallucination_case",
            "latency_s": 2.0,
            "prompt_tokens": 10,
            "response_tokens": 5,
            "total_tokens": 15,
            "response_tokens_per_second": 2.5,
            "done_reason": "stop",
            "is_truncated": False,
            "is_completed": True,
            "is_empty_response": False,
            "context_token_precision": 0.5,
            "numeric_grounding_rate": None,
            "ungrounded_numeric_count": 0,
            "unsupported_novelty_rate": 0.3,
            "max_clean_reference_token_f1": 0.8,
            "max_negative_reference_token_f1": 0.2,
            "clean_negative_token_f1_gap": 0.6,
        },
        {
            "prompt_name": "base_no_system",
            "variant_family": "controls",
            "case_category": "no_hallucination_case",
            "latency_s": 4.0,
            "prompt_tokens": 12,
            "response_tokens": 4,
            "total_tokens": 16,
            "response_tokens_per_second": 1.0,
            "done_reason": "length",
            "is_truncated": True,
            "is_completed": False,
            "is_empty_response": False,
            "context_token_precision": 0.25,
            "numeric_grounding_rate": 1.0,
            "ungrounded_numeric_count": 0,
            "unsupported_novelty_rate": 0.5,
            "max_clean_reference_token_f1": 0.4,
            "max_negative_reference_token_f1": 0.1,
            "clean_negative_token_f1_gap": 0.3,
        },
    ]

    summary = summarize_context_metric_rows(metric_rows)

    assert summary["overall"]["row_count"] == 2
    assert summary["by_prompt"]["base_no_system"]["truncation_rate"] == 0.5
    assert summary["by_prompt"]["base_no_system"]["completion_rate"] == 0.5
    assert summary["by_family"]["controls"]["row_count"] == 2
    assert (
        summary["by_case_category"]["hallucination_case"]["avg_context_token_precision"]
        == 0.5
    )

