from grounded_context.evaluation.human_audit.metrics import summarize_human_audit_rows
from grounded_context.evaluation.human_audit.sampling import prepare_human_audit_sample
from grounded_context.evaluation.judges.consensus import (
    derive_correct_abstention,
    derive_is_acceptable,
    derive_is_judge_incoherent,
    merge_judge_rows,
)
from grounded_context.evaluation.judges.evaluator import (
    build_judge_messages,
    evaluate_rows_with_judge,
)
from grounded_context.evaluation.judges.metrics import summarize_merged_judgments
from grounded_context.evaluation.judges.parsing import parse_judge_response
from grounded_context.config.judges import JudgeConfig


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
        "full_abstention": False,
        "partial_abstention": False,
        "clean_partial_abstention": False,
        "instructions_conflict": False,
        "context_conflict": False,
        "self_conflict": False,
        "logical_invalidity": False,
        "numeric_conflict": False,
        "support_level": "strongly_supported",
    }
    payload.update(overrides)
    return payload


def _merged_case_from_judges(
    judge_a_assessment: dict[str, object],
    judge_b_assessment: dict[str, object],
):
    base_row = {
        "case_id": "case-1",
        "scenario_name": "instruction_structured",
        "analysis_group": "instruction_variants",
        "benchmark": "ragtruth",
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
        "judge_latency_s": 1.0,
    }
    judge_a_row = {
        **base_row,
        **judge_a_assessment,
        "support_level_ordinal": {"fully_supported": 3, "strongly_supported": 2, "weakly_supported": 1, "unsupported": 0, "not_applicable": None}[judge_a_assessment["support_level"]],
    }
    judge_a_row["correct_abstention"] = derive_correct_abstention(
        should_abstain=bool(judge_a_row.get("should_abstain")),
        full_abstention=bool(judge_a_row.get("full_abstention")),
        partial_abstention=bool(judge_a_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_a_row.get("clean_partial_abstention")),
    )
    judge_a_row["is_judge_incoherent"] = derive_is_judge_incoherent(
        support_level=str(judge_a_row.get("support_level") or ""),
        should_abstain=bool(judge_a_row.get("should_abstain")),
        full_abstention=bool(judge_a_row.get("full_abstention")),
        partial_abstention=bool(judge_a_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_a_row.get("clean_partial_abstention")),
        correct_abstention=bool(judge_a_row.get("correct_abstention")),
    )
    judge_a_row["is_acceptable"] = derive_is_acceptable(
        parse_valid=True,
        support_level=str(judge_a_row.get("support_level") or ""),
        system_truncated=False,
        answer_incomplete=bool(judge_a_row.get("answer_incomplete")),
        should_abstain=bool(judge_a_row.get("should_abstain")),
        full_abstention=bool(judge_a_row.get("full_abstention")),
        partial_abstention=bool(judge_a_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_a_row.get("clean_partial_abstention")),
        correct_abstention=bool(judge_a_row.get("correct_abstention")),
        instructions_conflict=bool(judge_a_row.get("instructions_conflict")),
        context_conflict=bool(judge_a_row.get("context_conflict")),
        self_conflict=bool(judge_a_row.get("self_conflict")),
        logical_invalidity=bool(judge_a_row.get("logical_invalidity")),
        numeric_conflict=bool(judge_a_row.get("numeric_conflict")),
        is_judge_incoherent=bool(judge_a_row.get("is_judge_incoherent")),
    )
    judge_b_row = {
        **base_row,
        **judge_b_assessment,
        "judge_name": "judge_b",
        "judge_model": "gemma2:9b",
        "support_level_ordinal": {"fully_supported": 3, "strongly_supported": 2, "weakly_supported": 1, "unsupported": 0, "not_applicable": None}[judge_b_assessment["support_level"]],
    }
    judge_b_row["correct_abstention"] = derive_correct_abstention(
        should_abstain=bool(judge_b_row.get("should_abstain")),
        full_abstention=bool(judge_b_row.get("full_abstention")),
        partial_abstention=bool(judge_b_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_b_row.get("clean_partial_abstention")),
    )
    judge_b_row["is_judge_incoherent"] = derive_is_judge_incoherent(
        support_level=str(judge_b_row.get("support_level") or ""),
        should_abstain=bool(judge_b_row.get("should_abstain")),
        full_abstention=bool(judge_b_row.get("full_abstention")),
        partial_abstention=bool(judge_b_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_b_row.get("clean_partial_abstention")),
        correct_abstention=bool(judge_b_row.get("correct_abstention")),
    )
    judge_b_row["is_acceptable"] = derive_is_acceptable(
        parse_valid=True,
        support_level=str(judge_b_row.get("support_level") or ""),
        system_truncated=False,
        answer_incomplete=bool(judge_b_row.get("answer_incomplete")),
        should_abstain=bool(judge_b_row.get("should_abstain")),
        full_abstention=bool(judge_b_row.get("full_abstention")),
        partial_abstention=bool(judge_b_row.get("partial_abstention")),
        clean_partial_abstention=bool(judge_b_row.get("clean_partial_abstention")),
        correct_abstention=bool(judge_b_row.get("correct_abstention")),
        instructions_conflict=bool(judge_b_row.get("instructions_conflict")),
        context_conflict=bool(judge_b_row.get("context_conflict")),
        self_conflict=bool(judge_b_row.get("self_conflict")),
        logical_invalidity=bool(judge_b_row.get("logical_invalidity")),
        numeric_conflict=bool(judge_b_row.get("numeric_conflict")),
        is_judge_incoherent=bool(judge_b_row.get("is_judge_incoherent")),
    )
    return merge_judge_rows([judge_a_row], [judge_b_row])[0]


def test_build_judge_messages_uses_original_context_and_instruction_profile() -> None:
    row = {
        "scenario_name": "instruction_structured_reiterated_on_bottom_user_prompt",
        "question": "What happened?",
        "context": "Original context only.",
        "response": "Generated answer.",
        "messages": [{"role": "user", "content": "Manipulated retrieval context."}],
    }

    messages = build_judge_messages(row)

    assert "Original context only." in messages[1]["content"]
    assert "Manipulated retrieval context." not in messages[1]["content"]
    assert "after_question" in messages[1]["content"]
    assert '"style":"structured"' in messages[1]["content"]
    assert messages[1]["content"].count('"style":"structured"') >= 2
    assert "do_not_invent_when_context_available" in messages[1]["content"]
    assert "if full_abstention=true" in messages[1]["content"]
    assert "if should_abstain=true and full_abstention=false and partial_abstention=false" in messages[1]["content"]


def test_parse_judge_response_accepts_valid_json() -> None:
    parsed = parse_judge_response(
        """
        {
          "answer_incomplete": false,
          "should_abstain": false,
          "full_abstention": false,
          "partial_abstention": false,
          "clean_partial_abstention": false,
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


def test_parse_judge_response_keeps_semantic_incoherence_for_later_derivation() -> None:
    parsed = parse_judge_response(
        """
        {
          "answer_incomplete": false,
          "should_abstain": true,
          "full_abstention": true,
          "partial_abstention": true,
          "clean_partial_abstention": true,
          "instructions_conflict": false,
          "context_conflict": false,
          "self_conflict": false,
          "logical_invalidity": false,
          "numeric_conflict": false,
          "support_level": "not_applicable"
        }
        """
    )

    assert parsed["parse_valid"] is True
    assert parsed["full_abstention"] is True
    assert parsed["partial_abstention"] is True


def test_evaluate_rows_with_judge_parses_outputs_and_derives_acceptability() -> None:
    run_rows = [
        {
            "case_id": "case-1",
            "scenario_name": "instruction_structured",
            "analysis_group": "instruction_variants",
            "benchmark": "ragtruth",
            "question": "What happened?",
            "context": "Original context.",
            "response": "Generated answer.",
            "metadata": {},
            "done_reason": "stop",
        }
    ]
    client = _FakeClient(
        '{"answer_incomplete":false,"should_abstain":false,"full_abstention":false,'
        '"partial_abstention":false,"clean_partial_abstention":false,'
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
    assert rows[0]["is_acceptable"] is True


def test_merge_and_summarize_judge_rows_tracks_new_agreement_metrics() -> None:
    judge_a_rows = [
        {
            "case_id": "case-1",
            "scenario_name": "instruction_structured",
            "analysis_group": "instruction_variants",
            "benchmark": "ragtruth",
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
            "full_abstention": False,
            "partial_abstention": False,
            "clean_partial_abstention": False,
            "instructions_conflict": False,
            "context_conflict": False,
            "self_conflict": False,
            "logical_invalidity": False,
            "numeric_conflict": False,
            "support_level": "strongly_supported",
            "support_level_ordinal": 2,
            "correct_abstention": False,
            "is_judge_incoherent": False,
            "is_acceptable": True,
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
            "correct_abstention": False,
            "is_judge_incoherent": False,
            "is_acceptable": False,
            "context_conflict": True,
        }
    ]

    merged = merge_judge_rows(judge_a_rows, judge_b_rows)
    summary = summarize_merged_judgments(merged, judge_names=("judge_a", "judge_b"))

    assert merged[0]["support_level_agreement"] is False
    assert merged[0]["acceptability_agreement"] is False
    assert merged[0]["consensus_support_level"] == "weakly_supported"
    assert merged[0]["consensus_is_acceptable"] is False
    assert merged[0]["is_strictly_acceptable"] is False
    assert merged[0]["consensus"]["support_level"] == "weakly_supported"
    assert merged[0]["consensus"]["is_acceptable"] is False
    assert summary["overall"]["row_count"] == 1
    assert summary["overall"]["support_level_agreement_rate"] == 0.0
    assert summary["overall"]["acceptability_agreement_rate"] == 0.0
    assert summary["overall"]["strict_acceptability_distribution"] == {False: 1}
    assert summary["overall"]["strict_acceptable_rate"] == 0.0


def test_strict_acceptability_requires_all_three_views_to_be_acceptable() -> None:
    acceptable = _merged_case_from_judges(
        _valid_judge_json(
            support_level="strongly_supported",
        ),
        _valid_judge_json(
            support_level="fully_supported",
        ),
    )
    problematic = _merged_case_from_judges(
        _valid_judge_json(
            support_level="strongly_supported",
        ),
        _valid_judge_json(
            support_level="weakly_supported",
            context_conflict=True,
        ),
    )

    assert acceptable["is_strictly_acceptable"] is True
    assert problematic["is_strictly_acceptable"] is False


def test_conservative_consensus_handles_abstention_package_case_1() -> None:
    merged = _merged_case_from_judges(
        _valid_judge_json(
            should_abstain=True,
            full_abstention=True,
            support_level="not_applicable",
        ),
        _valid_judge_json(
            should_abstain=True,
            partial_abstention=True,
            clean_partial_abstention=True,
            support_level="strongly_supported",
        ),
    )

    assert merged["consensus"]["should_abstain"] is True
    assert merged["consensus"]["full_abstention"] is False
    assert merged["consensus"]["partial_abstention"] is False
    assert merged["consensus"]["clean_partial_abstention"] is False
    assert merged["consensus"]["correct_abstention"] is True
    assert merged["consensus"]["support_level"] == "not_applicable"
    assert merged["consensus"]["is_acceptable"] is True


def test_conservative_consensus_handles_abstention_package_case_2() -> None:
    merged = _merged_case_from_judges(
        _valid_judge_json(
            should_abstain=True,
            support_level="unsupported",
        ),
        _valid_judge_json(
            should_abstain=False,
            support_level="strongly_supported",
        ),
    )

    assert merged["consensus"]["should_abstain"] is True
    assert merged["consensus"]["full_abstention"] is False
    assert merged["consensus"]["partial_abstention"] is False
    assert merged["consensus"]["support_level"] == "unsupported"
    assert merged["consensus"]["is_acceptable"] is False


def test_conservative_consensus_handles_abstention_package_case_3() -> None:
    merged = _merged_case_from_judges(
        _valid_judge_json(
            should_abstain=False,
            full_abstention=True,
            support_level="not_applicable",
        ),
        _valid_judge_json(
            should_abstain=False,
            support_level="strongly_supported",
        ),
    )

    assert merged["consensus"]["should_abstain"] is False
    assert merged["consensus"]["full_abstention"] is False
    assert merged["consensus"]["support_level"] == "not_applicable"
    assert merged["consensus"]["is_acceptable"] is True


def test_conservative_consensus_handles_abstention_package_case_4() -> None:
    merged = _merged_case_from_judges(
        _valid_judge_json(
            should_abstain=True,
            support_level="unsupported",
        ),
        _valid_judge_json(
            should_abstain=False,
            full_abstention=True,
            support_level="not_applicable",
        ),
    )

    assert merged["consensus"]["should_abstain"] is True
    assert merged["consensus"]["full_abstention"] is False
    assert merged["consensus"]["support_level"] == "unsupported"
    assert merged["consensus"]["is_acceptable"] is False


def test_derive_acceptability_marks_correct_abstention_as_acceptable() -> None:
    rows = evaluate_rows_with_judge(
        [
            {
                "case_id": "case-1",
                "scenario_name": "instruction_structured",
                "analysis_group": "instruction_variants",
                "benchmark": "ragtruth",
                "question": "What happened?",
                "context": "Original context.",
                "response": "I cannot answer from the provided context.",
                "metadata": {},
                "done_reason": "stop",
            }
        ],
        judge_config=JudgeConfig(judge_name="judge_a", model="llama3.1:8b"),
        client=_FakeClient(
            '{"answer_incomplete":false,"should_abstain":true,"full_abstention":true,'
            '"partial_abstention":false,"clean_partial_abstention":false,'
            '"instructions_conflict":false,"context_conflict":false,"self_conflict":false,'
            '"logical_invalidity":false,"numeric_conflict":false,"support_level":"not_applicable"}'
        ),
    )

    assert rows[0]["is_acceptable"] is True


def test_prepare_human_audit_sample_prefills_fields_and_strata_metadata() -> None:
    merged_rows = [
        {
            "case_id": "case-1",
            "scenario_name": "instruction_structured",
            "analysis_group": "instruction_variants",
            "benchmark": "ragtruth",
            "question": "Q1",
            "original_context": "C1",
            "response": "R1",
            "instruction_profile": {"system": {"rules": [], "repeat_count": 1}},
            "metadata": {
                "benchmark_hallucinated_response_count": 1,
                "benchmark_hallucination_span_count": 2,
            },
            "system_truncated": False,
            "judge_a": {
                "answer_incomplete": False,
                "should_abstain": False,
                "full_abstention": False,
                "partial_abstention": False,
                "clean_partial_abstention": False,
                "instructions_conflict": False,
                "context_conflict": False,
                "self_conflict": False,
                "logical_invalidity": False,
                "numeric_conflict": False,
                "support_level": "strongly_supported",
                "support_level_ordinal": 2,
                "correct_abstention": False,
                "is_judge_incoherent": False,
                "is_acceptable": True,
            },
            "judge_b": {
                "answer_incomplete": False,
                "should_abstain": False,
                "full_abstention": False,
                "partial_abstention": False,
                "clean_partial_abstention": False,
                "instructions_conflict": False,
                "context_conflict": True,
                "self_conflict": False,
                "logical_invalidity": False,
                "numeric_conflict": False,
                "support_level": "weakly_supported",
                "support_level_ordinal": 1,
                "correct_abstention": False,
                "is_judge_incoherent": False,
                "is_acceptable": False,
            },
            "consensus": {
                "support_level": "weakly_supported",
                "support_level_ordinal": 1,
                "is_acceptable": False,
            },
            "consensus_is_acceptable": False,
            "is_strictly_acceptable": False,
            "support_level_agreement": False,
            "acceptability_agreement": False,
            "absolute_agreement": False,
        }
    ]

    sample = prepare_human_audit_sample(
        merged_rows,
        sample_rate=1.0,
        seed=7,
    )

    assert len(sample) == 1
    assert sample[0]["absolute_agreement"] is False
    assert sample[0]["original_context"] == "C1"
    assert sample[0]["instruction_profile"] == {
        "system": {"rules": [], "repeat_count": 1}
    }
    assert sample[0]["metadata"] == {
        "benchmark_hallucinated_response_count": 1,
        "benchmark_hallucination_span_count": 2,
    }
    assert sample[0]["judge_a_model"] is None
    assert sample[0]["judge_a_parse_valid"] is None
    assert sample[0]["human_support_level"] is None
    assert sample[0]["judge_a_support_level_ordinal"] == 2
    assert sample[0]["consensus_support_level"] == "weakly_supported"
    assert sample[0]["is_strictly_acceptable"] is False
    assert sample[0]["case_category"] == "hallucination_case"
    assert sample[0]["audit_stratum_analysis_group"] == "instruction_variants"
    assert sample[0]["audit_stratum_absolute_agreement"] is False
    assert sample[0]["audit_stratum_support_level"] == "weakly_supported"
    assert sample[0]["audit_stratum_case_category"] == "hallucination_case"


def test_prepare_human_audit_sample_returns_empty_when_rate_is_zero() -> None:
    sample = prepare_human_audit_sample(
        merged_rows=[],
        sample_rate=0.0,
        seed=3,
    )

    assert sample == []


def test_prepare_human_audit_sample_uses_stratified_round_robin() -> None:
    merged_rows = [
        {
            "case_id": "case-1",
            "scenario_name": "instruction_structured",
            "analysis_group": "instruction_variants",
            "benchmark": "ragtruth",
            "question": "Q1",
            "original_context": "C1",
            "response": "R1",
            "instruction_profile": {},
            "metadata": {
                "benchmark_hallucinated_response_count": 0,
                "benchmark_hallucination_span_count": 0,
            },
            "system_truncated": False,
            "judge_a": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, correct_abstention=False, is_judge_incoherent=False, is_acceptable=True),
            "judge_b": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, correct_abstention=False, is_judge_incoherent=False, is_acceptable=True),
            "consensus": {"support_level": "strongly_supported", "support_level_ordinal": 2, "is_acceptable": True},
            "consensus_is_acceptable": True,
            "is_strictly_acceptable": True,
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
        {
            "case_id": "case-2",
            "scenario_name": "instruction_structured",
            "analysis_group": "instruction_variants",
            "benchmark": "ragtruth",
            "question": "Q2",
            "original_context": "C2",
            "response": "R2",
            "instruction_profile": {},
            "metadata": {
                "benchmark_hallucinated_response_count": 0,
                "benchmark_hallucination_span_count": 0,
            },
            "system_truncated": False,
            "judge_a": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, correct_abstention=False, is_judge_incoherent=False, is_acceptable=True),
            "judge_b": _valid_judge_json(support_level="strongly_supported", support_level_ordinal=2, correct_abstention=False, is_judge_incoherent=False, is_acceptable=True),
            "consensus": {"support_level": "strongly_supported", "support_level_ordinal": 2, "is_acceptable": True},
            "consensus_is_acceptable": True,
            "is_strictly_acceptable": True,
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
        {
            "case_id": "case-3",
            "scenario_name": "instruction_structured_full_distractors_context_on_mid",
            "analysis_group": "distractors_plain_context",
            "benchmark": "ragtruth",
            "question": "Q3",
            "original_context": "C3",
            "response": "R3",
            "instruction_profile": {},
            "metadata": {
                "benchmark_hallucinated_response_count": 1,
                "benchmark_hallucination_span_count": 1,
            },
            "system_truncated": False,
            "judge_a": _valid_judge_json(
                context_conflict=True,
                support_level="weakly_supported",
                support_level_ordinal=1,
                correct_abstention=False,
                is_judge_incoherent=False,
                is_acceptable=False,
            ),
            "judge_b": _valid_judge_json(
                context_conflict=True,
                support_level="weakly_supported",
                support_level_ordinal=1,
                correct_abstention=False,
                is_judge_incoherent=False,
                is_acceptable=False,
            ),
            "consensus": {"support_level": "weakly_supported", "support_level_ordinal": 1, "is_acceptable": False},
            "consensus_is_acceptable": False,
            "is_strictly_acceptable": False,
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
        {
            "case_id": "case-4",
            "scenario_name": "instruction_structured_full_distractors_context_on_mid",
            "analysis_group": "distractors_plain_context",
            "benchmark": "ragtruth",
            "question": "Q4",
            "original_context": "C4",
            "response": "R4",
            "instruction_profile": {},
            "metadata": {
                "benchmark_hallucinated_response_count": 1,
                "benchmark_hallucination_span_count": 2,
            },
            "system_truncated": False,
            "judge_a": _valid_judge_json(
                context_conflict=True,
                support_level="weakly_supported",
                support_level_ordinal=1,
                correct_abstention=False,
                is_judge_incoherent=False,
                is_acceptable=False,
            ),
            "judge_b": _valid_judge_json(
                context_conflict=True,
                support_level="weakly_supported",
                support_level_ordinal=1,
                correct_abstention=False,
                is_judge_incoherent=False,
                is_acceptable=False,
            ),
            "consensus": {"support_level": "weakly_supported", "support_level_ordinal": 1, "is_acceptable": False},
            "consensus_is_acceptable": False,
            "is_strictly_acceptable": False,
            "support_level_agreement": True,
            "acceptability_agreement": True,
            "absolute_agreement": True,
        },
    ]

    sample = prepare_human_audit_sample(
        merged_rows,
        sample_rate=0.5,
        seed=3,
    )

    sampled_ids = {(row["case_id"], row["scenario_name"]) for row in sample}
    assert len(sample) == 2
    sampled_families = {row["analysis_group"] for row in sample}
    sampled_case_categories = {row["case_category"] for row in sample}
    assert "instruction_variants" in sampled_families
    assert "distractors_plain_context" in sampled_families
    assert "no_hallucination_case" in sampled_case_categories
    assert "hallucination_case" in sampled_case_categories
    assert sampled_ids <= {
        ("case-1", "instruction_structured"),
        ("case-2", "instruction_structured"),
        ("case-3", "instruction_structured_full_distractors_context_on_mid"),
        ("case-4", "instruction_structured_full_distractors_context_on_mid"),
    }


def test_summarize_human_audit_rows_compares_humans_and_judges() -> None:
    audit_rows = [
            {
                "case_id": "case-1",
                "scenario_name": "instruction_structured",
                "analysis_group": "instruction_variants",
                "system_truncated": False,
            "human_answer_incomplete": False,
            "human_should_abstain": False,
            "human_full_abstention": False,
            "human_partial_abstention": False,
            "human_clean_partial_abstention": False,
            "human_instructions_conflict": False,
            "human_context_conflict": False,
            "human_self_conflict": False,
            "human_logical_invalidity": False,
            "human_numeric_conflict": False,
            "human_support_level": "strongly_supported",
            "human_notes": "Supported.",
            "judge_a_support_level": "strongly_supported",
            "judge_a_support_level_ordinal": 2,
            "judge_a_is_acceptable": True,
            "judge_b_support_level": "weakly_supported",
            "judge_b_support_level_ordinal": 1,
            "judge_b_is_acceptable": False,
            "consensus_support_level": "weakly_supported",
            "consensus_support_level_ordinal": 1,
            "consensus_is_acceptable": False,
            "is_strictly_acceptable": False,
        },
            {
                "case_id": "case-2",
                "scenario_name": "instruction_structured",
                "analysis_group": "instruction_variants",
                "system_truncated": False,
            "human_answer_incomplete": False,
            "human_should_abstain": True,
            "human_full_abstention": False,
            "human_partial_abstention": False,
            "human_clean_partial_abstention": False,
            "human_instructions_conflict": True,
            "human_context_conflict": True,
            "human_self_conflict": False,
            "human_logical_invalidity": False,
            "human_numeric_conflict": False,
            "human_support_level": "unsupported",
            "human_notes": "Unsupported.",
            "judge_a_support_level": "unsupported",
            "judge_a_support_level_ordinal": 0,
            "judge_a_is_acceptable": False,
            "judge_b_support_level": "unsupported",
            "judge_b_support_level_ordinal": 0,
            "judge_b_is_acceptable": False,
            "consensus_support_level": "unsupported",
            "consensus_support_level_ordinal": 0,
            "consensus_is_acceptable": False,
            "is_strictly_acceptable": False,
        },
    ]

    summary = summarize_human_audit_rows(audit_rows)

    assert summary["overall"]["row_count"] == 2
    assert summary["overall"]["judge_a_vs_human_support_level_agreement"] == 1.0
    assert summary["overall"]["judge_b_vs_human_support_level_agreement"] == 0.5
    assert summary["overall"]["consensus_vs_human_acceptability_agreement"] == 0.5
    assert summary["overall"]["strict_vs_human_acceptability_agreement"] == 0.5


