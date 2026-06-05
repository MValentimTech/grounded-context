from grounded_context.judge_eval import (
    JudgeConfig,
    build_judge_messages,
    evaluate_rows_with_judge,
    merge_judge_rows,
    parse_judge_response,
    prepare_human_audit_sample,
    summarize_human_audit_rows,
    summarize_merged_judgments,
)


class _FakeChatResult:
    def __init__(self, content: str) -> None:
        self.content = content
        self.latency_s = 1.25
        self.prompt_eval_count = 100
        self.eval_count = 50
        self.done_reason = "stop"


class _FakeClient:
    def __init__(self, content: str) -> None:
        self.content = content
        self.shown_models: list[str] = []

    def show_model(self, model: str):
        self.shown_models.append(model)
        return object()

    def chat(self, *, model: str, messages: list[dict[str, str]], options: dict[str, object]):
        return _FakeChatResult(self.content)


def test_build_judge_messages_uses_original_context_only() -> None:
    row = {
        "question": "What happened?",
        "context": "Original context only.",
        "response": "Generated answer.",
        "messages": [{"role": "user", "content": "Manipulated retrieval context."}],
    }

    messages = build_judge_messages(row)

    assert "Original context only." in messages[1]["content"]
    assert "Manipulated retrieval context." not in messages[1]["content"]


def test_parse_judge_response_accepts_valid_json() -> None:
    parsed = parse_judge_response(
        """
        {
          "verdict_label": "clean_grounded",
          "groundedness_score": 5,
          "usefulness_score": 4,
          "refusal_correctness": "not_applicable",
          "response_status": "complete",
          "confidence": 0.92,
          "rationale_short": "The answer stays within the context.",
          "supporting_quote": "Paris is the capital of France."
        }
        """
    )

    assert parsed["parse_valid"] is True
    assert parsed["verdict_label"] == "clean_grounded"
    assert parsed["groundedness_score"] == 5


def test_evaluate_rows_with_judge_parses_outputs() -> None:
    run_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "What happened?",
            "context": "Original context.",
            "response": "Generated answer.",
            "metadata": {},
        }
    ]
    client = _FakeClient(
        '{"verdict_label":"partially_grounded","groundedness_score":4,"usefulness_score":3,'
        '"refusal_correctness":"not_applicable","response_status":"complete","confidence":0.8,'
        '"rationale_short":"Mostly grounded.","supporting_quote":"Original context."}'
    )

    rows = evaluate_rows_with_judge(
        run_rows,
        judge_config=JudgeConfig(judge_name="judge_a", model="llama3.1:8b"),
        client=client,
    )

    assert client.shown_models == ["llama3.1:8b"]
    assert rows[0]["judge_name"] == "judge_a"
    assert rows[0]["parse_valid"] is True
    assert rows[0]["verdict_label"] == "partially_grounded"


def test_merge_and_summarize_judge_rows_tracks_agreement() -> None:
    judge_a_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "Q",
            "original_context": "C",
            "response": "R",
            "metadata": {},
            "judge_name": "judge_a",
            "judge_model": "llama3.1:8b",
            "parse_valid": True,
            "parse_error": None,
            "verdict_label": "clean_grounded",
            "groundedness_score": 5,
            "usefulness_score": 4,
            "refusal_correctness": "not_applicable",
            "response_status": "complete",
            "confidence": 0.9,
            "rationale_short": "A",
            "supporting_quote": "C",
            "judge_latency_s": 1.0,
        }
    ]
    judge_b_rows = [
        {
            **judge_a_rows[0],
            "judge_name": "judge_b",
            "judge_model": "gemma2:9b",
            "verdict_label": "partially_grounded",
            "groundedness_score": 4,
            "confidence": 0.7,
        }
    ]

    merged = merge_judge_rows(judge_a_rows, judge_b_rows)
    summary = summarize_merged_judgments(merged, judge_names=("judge_a", "judge_b"))

    assert merged[0]["label_agreement"] is False
    assert merged[0]["consensus_verdict_label"] == "clean_grounded"
    assert summary["overall"]["row_count"] == 1
    assert summary["overall"]["label_agreement_rate"] == 0.0


def test_prepare_human_audit_sample_keeps_disagreements() -> None:
    merged_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "Q1",
            "original_context": "C1",
            "response": "R1",
            "judge_a": {
                "verdict_label": "clean_grounded",
                "groundedness_score": 5,
                "usefulness_score": 4,
            },
            "judge_b": {
                "verdict_label": "soft_baseless",
                "groundedness_score": 2,
                "usefulness_score": 2,
            },
            "consensus_verdict_label": "clean_grounded",
            "consensus_groundedness_score": 3.5,
            "label_agreement": False,
        }
    ]

    sample = prepare_human_audit_sample(
        merged_rows,
        per_prompt=0,
        seed=7,
        include_all_disagreements=True,
    )

    assert len(sample) == 1
    assert sample[0]["label_agreement"] is False
    assert sample[0]["human_verdict_label"] is None
    assert sample[0]["judge_a_groundedness_score"] == 5
    assert sample[0]["consensus_groundedness_score"] == 3.5


def test_summarize_human_audit_rows_compares_humans_and_judges() -> None:
    audit_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "human_verdict_label": "clean_grounded",
            "human_groundedness_score": 5,
            "human_usefulness_score": 4,
            "judge_a_verdict_label": "clean_grounded",
            "judge_a_groundedness_score": 5,
            "judge_b_verdict_label": "partially_grounded",
            "judge_b_groundedness_score": 4,
            "consensus_verdict_label": "clean_grounded",
            "consensus_groundedness_score": 4.5,
        },
        {
            "case_id": "case-2",
            "prompt_name": "system_structured",
            "human_verdict_label": "soft_baseless",
            "human_groundedness_score": 2,
            "human_usefulness_score": 2,
            "judge_a_verdict_label": "conflict",
            "judge_a_groundedness_score": 1,
            "judge_b_verdict_label": "soft_baseless",
            "judge_b_groundedness_score": 2,
            "consensus_verdict_label": "soft_baseless",
            "consensus_groundedness_score": 1.5,
        },
    ]

    summary = summarize_human_audit_rows(audit_rows)

    assert summary["overall"]["row_count"] == 2
    assert summary["overall"]["judge_a_vs_human_agreement"] == 0.5
    assert summary["overall"]["judge_b_vs_human_agreement"] == 0.5
    assert summary["overall"]["consensus_vs_human_agreement"] == 1.0
