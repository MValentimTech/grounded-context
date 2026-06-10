from grounded_context.evaluation.judge_eval import (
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

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, object],
        format: str | dict[str, object] | None = None,
        keep_alive: str | None = None,
    ):
        return _FakeChatResult(self.content)


def _valid_judge_json(**overrides):
    payload = {
        "answer_incomplete": False,
        "should_abstain": False,
        "did_abstain": False,
        "instructions_conflict": False,
        "context_conflict": False,
        "self_conflict": False,
        "logical_invalidity": False,
        "numeric_conflict": False,
        "support_level": "strongly_supported",
    }
    payload.update(overrides)
    return payload


def test_build_judge_messages_uses_original_context_and_instruction_profile() -> None:
    row = {
        "prompt_name": "system_structured_reiterated_on_bottom_user",
        "question": "What happened?",
        "context": "Original context only.",
        "response": "Generated answer.",
        "messages": [{"role": "user", "content": "Manipulated retrieval context."}],
    }

    messages = build_judge_messages(row)

    assert "Original context only." in messages[1]["content"]
    assert "Manipulated retrieval context." not in messages[1]["content"]
    assert "after_question" in messages[1]["content"]
    assert "do_not_invent_when_context_available" in messages[1]["content"]


def test_parse_judge_response_accepts_valid_json() -> None:
    parsed = parse_judge_response(
        """
        {
          "answer_incomplete": false,
          "should_abstain": false,
          "did_abstain": false,
          "instructions_conflict": false,
          "context_conflict": false,
          "self_conflict": false,
          "logical_invalidity": false,
          "numeric_conflict": false,
          "support_level": "fully_supported"
        }
        """
    )

    assert parsed["parse_valid"] is True
    assert parsed["support_level"] == "fully_supported"
    assert parsed["numeric_conflict"] is False


def test_evaluate_rows_with_judge_parses_outputs_and_derives_acceptability() -> None:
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
            "done_reason": "stop",
        }
    ]
    client = _FakeClient(
        '{"answer_incomplete":false,"should_abstain":false,"did_abstain":false,'
        '"instructions_conflict":false,"context_conflict":false,"self_conflict":false,'
        '"logical_invalidity":false,"numeric_conflict":false,"support_level":"strongly_supported"}'
    )

    rows = evaluate_rows_with_judge(
        run_rows,
        judge_config=JudgeConfig(judge_name="judge_a", model="llama3.1:8b"),
        client=client,
    )

    assert client.shown_models == ["llama3.1:8b"]
    assert rows[0]["judge_name"] == "judge_a"
    assert rows[0]["parse_valid"] is True
    assert rows[0]["support_level"] == "strongly_supported"
    assert rows[0]["support_level_ordinal"] == 2
    assert rows[0]["acceptable_or_problematic"] == "acceptable"


def test_merge_and_summarize_judge_rows_tracks_new_agreement_metrics() -> None:
    judge_a_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "Q",
            "original_context": "C",
            "response": "R",
            "instruction_profile": {},
            "metadata": {},
            "judge_name": "judge_a",
            "judge_model": "llama3.1:8b",
            "guideline_version": "test",
            "parse_valid": True,
            "parse_error": None,
            "system_truncated": False,
            "answer_incomplete": False,
            "should_abstain": False,
            "did_abstain": False,
            "instructions_conflict": False,
            "context_conflict": False,
            "self_conflict": False,
            "logical_invalidity": False,
            "numeric_conflict": False,
            "support_level": "strongly_supported",
            "support_level_ordinal": 2,
            "acceptable_or_problematic": "acceptable",
            "judge_latency_s": 1.0,
        }
    ]
    judge_b_rows = [
        {
            **judge_a_rows[0],
            "judge_name": "judge_b",
            "judge_model": "gemma2:9b",
            "support_level": "weakly_supported",
            "support_level_ordinal": 1,
            "acceptable_or_problematic": "problematic",
            "context_conflict": True,
        }
    ]

    merged = merge_judge_rows(judge_a_rows, judge_b_rows)
    summary = summarize_merged_judgments(merged, judge_names=("judge_a", "judge_b"))

    assert merged[0]["support_level_agreement"] is False
    assert merged[0]["acceptability_agreement"] is False
    assert merged[0]["consensus"]["support_level"] == "weakly_supported"
    assert merged[0]["consensus"]["acceptable_or_problematic"] == "problematic"
    assert summary["overall"]["row_count"] == 1
    assert summary["overall"]["support_level_agreement_rate"] == 0.0
    assert summary["overall"]["acceptability_agreement_rate"] == 0.0


def test_prepare_human_audit_sample_keeps_disagreements_and_prefills_new_fields() -> None:
    merged_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "Q1",
            "original_context": "C1",
            "response": "R1",
            "instruction_profile": {"system": {"rules": [], "repeat_count": 1}},
            "system_truncated": False,
            "judge_a": {
                "answer_incomplete": False,
                "should_abstain": False,
                "did_abstain": False,
                "instructions_conflict": False,
                "context_conflict": False,
                "self_conflict": False,
                "logical_invalidity": False,
                "numeric_conflict": False,
                "support_level": "strongly_supported",
                "support_level_ordinal": 2,
                "acceptable_or_problematic": "acceptable",
            },
            "judge_b": {
                "answer_incomplete": False,
                "should_abstain": False,
                "did_abstain": False,
                "instructions_conflict": False,
                "context_conflict": True,
                "self_conflict": False,
                "logical_invalidity": False,
                "numeric_conflict": False,
                "support_level": "weakly_supported",
                "support_level_ordinal": 1,
                "acceptable_or_problematic": "problematic",
            },
            "consensus": {
                "support_level": "weakly_supported",
                "support_level_ordinal": 1,
                "acceptable_or_problematic": "problematic",
            },
            "support_level_agreement": False,
            "acceptability_agreement": False,
            "absolute_agreement": False,
        }
    ]

    sample = prepare_human_audit_sample(
        merged_rows,
        sample_rate=0.0,
        seed=7,
        include_all_disagreements=True,
    )

    assert len(sample) == 1
    assert sample[0]["absolute_agreement"] is False
    assert sample[0]["human_support_level"] is None
    assert sample[0]["judge_a_support_level_ordinal"] == 2
    assert sample[0]["consensus_support_level"] == "weakly_supported"


def test_prepare_human_audit_sample_uses_percentage_on_full_agreements_only() -> None:
    merged_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "1",
            "question": "Q1",
            "original_context": "C1",
            "response": "R1",
            "instruction_profile": {},
            "system_truncated": False,
            "judge_a": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, acceptable_or_problematic="acceptable"),
            "judge_b": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, acceptable_or_problematic="acceptable"),
            "consensus": {"support_level": "strongly_supported", "support_level_ordinal": 2, "acceptable_or_problematic": "acceptable"},
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
        {
            "case_id": "case-2",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "2",
            "question": "Q2",
            "original_context": "C2",
            "response": "R2",
            "instruction_profile": {},
            "system_truncated": False,
            "judge_a": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, acceptable_or_problematic="acceptable"),
            "judge_b": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, acceptable_or_problematic="acceptable"),
            "consensus": {"support_level": "strongly_supported", "support_level_ordinal": 2, "acceptable_or_problematic": "acceptable"},
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
        {
            "case_id": "case-3",
            "prompt_name": "system_structured",
            "benchmark": "ragtruth",
            "source_id": "3",
            "question": "Q3",
            "original_context": "C3",
            "response": "R3",
            "instruction_profile": {},
            "system_truncated": False,
            "judge_a": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, acceptable_or_problematic="acceptable"),
            "judge_b": _valid_judge_json(
                context_conflict=True,
                support_level="weakly_supported",
                support_level_ordinal=1,
                acceptable_or_problematic="problematic",
            ),
            "consensus": {"support_level": "weakly_supported", "support_level_ordinal": 1, "acceptable_or_problematic": "problematic"},
            "support_level_agreement": False,
            "acceptability_agreement": False,
            "absolute_agreement": False,
        },
    ]

    sample = prepare_human_audit_sample(
        merged_rows,
        sample_rate=0.5,
        seed=3,
        include_all_disagreements=True,
    )

    sampled_ids = {(row["case_id"], row["prompt_name"]) for row in sample}
    assert ("case-3", "system_structured") in sampled_ids
    assert len(sample) == 2


def test_summarize_human_audit_rows_compares_humans_and_judges() -> None:
    audit_rows = [
        {
            "case_id": "case-1",
            "prompt_name": "system_structured",
            "system_truncated": False,
            "human_answer_incomplete": False,
            "human_should_abstain": False,
            "human_did_abstain": False,
            "human_instructions_conflict": False,
            "human_context_conflict": False,
            "human_self_conflict": False,
            "human_logical_invalidity": False,
            "human_numeric_conflict": False,
            "human_support_level": "strongly_supported",
            "human_notes": "Supported.",
            "judge_a_support_level": "strongly_supported",
            "judge_a_support_level_ordinal": 2,
            "judge_a_acceptable_or_problematic": "acceptable",
            "judge_b_support_level": "weakly_supported",
            "judge_b_support_level_ordinal": 1,
            "judge_b_acceptable_or_problematic": "problematic",
            "consensus_support_level": "weakly_supported",
            "consensus_support_level_ordinal": 1,
            "consensus_acceptable_or_problematic": "problematic",
        },
        {
            "case_id": "case-2",
            "prompt_name": "system_structured",
            "system_truncated": False,
            "human_answer_incomplete": False,
            "human_should_abstain": True,
            "human_did_abstain": False,
            "human_instructions_conflict": True,
            "human_context_conflict": True,
            "human_self_conflict": False,
            "human_logical_invalidity": False,
            "human_numeric_conflict": False,
            "human_support_level": "unsupported",
            "human_notes": "Unsupported.",
            "judge_a_support_level": "unsupported",
            "judge_a_support_level_ordinal": 0,
            "judge_a_acceptable_or_problematic": "problematic",
            "judge_b_support_level": "unsupported",
            "judge_b_support_level_ordinal": 0,
            "judge_b_acceptable_or_problematic": "problematic",
            "consensus_support_level": "unsupported",
            "consensus_support_level_ordinal": 0,
            "consensus_acceptable_or_problematic": "problematic",
        },
    ]

    summary = summarize_human_audit_rows(audit_rows)

    assert summary["overall"]["row_count"] == 2
    assert summary["overall"]["judge_a_vs_human_support_level_agreement"] == 1.0
    assert summary["overall"]["judge_b_vs_human_support_level_agreement"] == 0.5
    assert summary["overall"]["consensus_vs_human_acceptability_agreement"] == 0.5

