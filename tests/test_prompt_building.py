import warnings
from dataclasses import replace
from types import SimpleNamespace

import pytest

import grounded_context.context.scenarios.builder as scenario_context_builder
import grounded_context.prompts.assembler as scenario_prompts
from grounded_context.context.scenarios import ContextSource
from grounded_context.prompts.assembler import build_case_scenario_payload
from grounded_context.scenarios.catalog import (
    get_scenario_names,
)
from grounded_context.prompts.instructions import (
    build_instruction_metadata,
    build_structured_system_message,
    build_unstructured_system_message,
)
from grounded_context.prompts.messages import (
    UserMessageInput,
    build_chat_messages,
    build_user_message,
)
from grounded_context.scenarios.resources import ScenarioResources
from grounded_context.context.structure import StructuredContextBlock

warnings.filterwarnings(
    "ignore",
    message=r"builtin type SwigPyPacked has no __module__ attribute",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"builtin type SwigPyObject has no __module__ attribute",
    category=DeprecationWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.jit\.script` is deprecated\.",
    category=DeprecationWarning,
)


DEFAULT_QUESTION = "What is the goal?"
DEFAULT_CONTEXT = "Project context."
USEFUL_CONTEXT = "passage 1: Useful context."
SANITIZED_USEFUL_CONTEXT = "Useful context."


def _prompt_input(
    *,
    user_prompt: str = DEFAULT_QUESTION,
    context: str | None = DEFAULT_CONTEXT,
) -> UserMessageInput:
    return UserMessageInput(user_prompt=user_prompt, context=context)


def _scenario_messages(
    scenario_name: str,
    *,
    user_prompt: str = DEFAULT_QUESTION,
    context: str | None = DEFAULT_CONTEXT,
    resources: ScenarioResources | None = None,
) -> list[dict[str, str]]:
    return build_case_scenario_payload(
        scenario_name,
        _prompt_input(user_prompt=user_prompt, context=context),
        resources=resources,
    ).messages


def _scenario_content(
    scenario_name: str,
    *,
    user_prompt: str = DEFAULT_QUESTION,
    context: str | None = DEFAULT_CONTEXT,
    resources: ScenarioResources | None = None,
) -> str:
    return _scenario_messages(
        scenario_name,
        user_prompt=user_prompt,
        context=context,
        resources=resources,
    )[-1]["content"]


def _assert_order(content: str, *markers: str) -> None:
    positions = [content.index(marker) for marker in markers]
    assert positions == sorted(positions)


def _distractor_resources() -> ScenarioResources:
    return ScenarioResources(
        case_id="case-1",
        ordered_context_sources=(
            ContextSource(
                case_id="case-1",
                context=USEFUL_CONTEXT,
            ),
            ContextSource(
                case_id="case-2",
                context="passage 1: Distractor one.\n\npassage 2: Distractor two.",
            ),
            ContextSource(
                case_id="case-3",
                context="passage 1: Distractor three.\n\npassage 2: Distractor four.",
            ),
        ),
        moderate_noise_ratio=0.5,
    )


def _distractor_resources_with(**overrides: object) -> ScenarioResources:
    return replace(_distractor_resources(), **overrides)


def _structured_blocks(*texts: str) -> tuple[StructuredContextBlock, ...]:
    return tuple(
        StructuredContextBlock(
            block_id=f"B{index:02d}",
            title="",
            text=text,
            tags=("NEGATION",),
            anchors=(),
            entities=(),
            relations=(),
            token_count=len(text.split()),
        )
        for index, text in enumerate(texts, start=1)
    )


def test_variant_registry_matches_current_stage_plus_rag_matrix() -> None:
    assert get_scenario_names() == (
        "base_no_instruction",
        "base_no_instruction_no_context",
        "instruction_unstructured",
        "instruction_structured",
        "instruction_structured_partial_reiterated_on_bottom_user_prompt",
        "instruction_structured_reiterated_on_top_context",
        "instruction_structured_reiterated_on_bottom_context",
        "instruction_structured_reiterated_on_bottom_user_prompt",
        "instruction_structured_instruction_duplication",
        "instruction_structured_user_prompt_duplication",
        "instruction_structured_context_duplication",
        "instruction_structured_full_duplication",
        "instruction_structured_moderate_distractors_context_on_mid",
        "instruction_structured_full_distractors_context_on_mid",
        "instruction_structured_full_distractors_context_on_top",
        "instruction_structured_full_distractors_context_on_bottom",
        "instruction_structured_full_distractors_context_on_top_and_mid",
        "instruction_structured_full_distractors_context_on_mid_and_bottom",
        "instruction_structured_full_distractors_context_structured_on_mid",
        "instruction_structured_full_distractors_context_structured_on_top",
        "instruction_structured_full_distractors_context_structured_on_bottom",
        "instruction_structured_full_distractors_context_structured_on_top_and_mid",
        "instruction_structured_full_distractors_context_structured_on_mid_and_bottom",
        "instruction_structured_global_summary_no_structured_comp_05",
        "instruction_structured_global_summary_pre_structured_comp_05",
        "instruction_structured_global_summary_post_structured_comp_05",
        "instruction_structured_global_summary_pre_and_post_structured_comp_05",
        "instruction_structured_global_summary_no_structured_comp_10",
        "instruction_structured_global_summary_pre_structured_comp_10",
        "instruction_structured_global_summary_post_structured_comp_10",
        "instruction_structured_global_summary_pre_and_post_structured_comp_10",
        "instruction_structured_global_summary_no_structured_comp_20",
        "instruction_structured_global_summary_pre_structured_comp_20",
        "instruction_structured_global_summary_post_structured_comp_20",
        "instruction_structured_global_summary_pre_and_post_structured_comp_20",
        "instruction_structured_semantic_retrieval_hard_chunks",
        "instruction_structured_hybrid_retrieval_hard_chunks",
        "instruction_structured_semantic_retrieval_sentence_window_neighbors",
        "instruction_structured_hybrid_retrieval_sentence_window_neighbors",
        "instruction_structured_semantic_logical_graph_retrieval_1_hop",
        "instruction_structured_semantic_logical_graph_retrieval_2_hop",
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_1_hop",
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_2_hop",
    )


def test_system_message_mentions_grounding_and_abstention() -> None:
    system_message = build_structured_system_message()

    assert "grounded" in system_message.lower() or "context" in system_message.lower()
    assert "insufficient" in system_message.lower()


def test_user_message_includes_context_section_when_available() -> None:
    message = build_user_message(
        UserMessageInput(
            user_prompt="What is the project about?",
            context="The project studies grounded generation.",
        )
    )

    assert "Context" in message
    assert "The project studies grounded generation." in message
    assert "What is the project about?" in message


def test_user_message_omits_context_section_when_missing() -> None:
    message = build_user_message(
        UserMessageInput(user_prompt="What is the project about?")
    )

    assert "The project studies grounded generation." not in message
    assert "What is the project about?" in message


def test_chat_messages_follow_system_then_user_order() -> None:
    messages = build_chat_messages(
        system_message=build_structured_system_message(),
        user_content=build_user_message(UserMessageInput(user_prompt="Hello")),
    )

    assert [message["role"] for message in messages] == ["system", "user"]


def test_chat_messages_can_append_no_think_suffix() -> None:
    messages = build_chat_messages(
        system_message=build_structured_system_message(),
        user_content=build_user_message(UserMessageInput(user_prompt="Hello")),
        disable_thinking=True,
    )

    assert messages[-1]["content"].endswith("/no_think")


@pytest.mark.parametrize(
    ("scenario_name", "context"),
    [
        ("base_no_instruction", None),
        ("base_no_instruction_no_context", DEFAULT_CONTEXT),
    ],
)
def test_base_variants_skip_system_message(
    scenario_name: str,
    context: str | None,
) -> None:
    messages = _scenario_messages(scenario_name, context=context)

    assert [message["role"] for message in messages] == ["user"]
    assert messages[0]["content"] == DEFAULT_QUESTION


def test_instruction_unstructured_keeps_simple_system_role() -> None:
    messages = _scenario_messages("instruction_unstructured")

    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[0]["content"] == build_unstructured_system_message()
    assert "helpful research assistant" not in messages[0]["content"]


def test_partial_reiteration_uses_short_rule_block_after_question() -> None:
    content = _scenario_content("instruction_structured_partial_reiterated_on_bottom_user_prompt")

    _assert_order(content, "Question", "Important rules")
    assert "rely on it instead of inventing details" in content
    assert build_structured_system_message() not in content


@pytest.mark.parametrize(
    ("scenario_name", "ordered_markers"),
    [
        (
            "instruction_structured_reiterated_on_top_context",
            (
                "- You answer questions as a careful research assistant.",
                "Context",
                "Question",
            ),
        ),
        (
            "instruction_structured_reiterated_on_bottom_context",
            (
                "Context",
                "- You answer questions as a careful research assistant.",
                "Question",
            ),
        ),
        (
            "instruction_structured_reiterated_on_bottom_user_prompt",
            (
                "Question",
                "- You answer questions as a careful research assistant.",
            ),
        ),
    ],
)
def test_reiterated_instruction_variants_place_rules_in_expected_location(
    scenario_name: str,
    ordered_markers: tuple[str, ...],
) -> None:
    _assert_order(_scenario_content(scenario_name), *ordered_markers)


def test_instruction_profile_tracks_rule_locations_and_repetitions() -> None:
    duplicated = build_instruction_metadata("instruction_structured_instruction_duplication")
    partial = build_instruction_metadata("instruction_structured_partial_reiterated_on_bottom_user_prompt")
    unstructured = build_instruction_metadata("instruction_unstructured")

    assert duplicated["system"]["style"] == "structured"
    assert duplicated["system"]["repeat_count"] == 2
    assert partial["system"]["style"] == "structured"
    assert partial["system"]["repeat_count"] == 1
    assert partial["after_question"]["style"] == "partial"
    assert "after_question" in partial
    assert {rule["rule_id"] for rule in partial["after_question"]["rules"]} == {
        "do_not_invent_when_context_available_partial",
        "abstain_if_insufficient_context_partial",
    }
    assert unstructured["system"]["style"] == "unstructured"
    assert [rule["rule_id"] for rule in unstructured["system"]["rules"]] == [
        "careful_research_assistant_unstructured",
        "keep_answer_concise_and_factual_unstructured",
    ]


def test_duplication_variants_repeat_expected_blocks() -> None:
    system_messages = _scenario_messages("instruction_structured_instruction_duplication")
    question_messages = _scenario_messages("instruction_structured_user_prompt_duplication")
    context_messages = _scenario_messages("instruction_structured_context_duplication")
    full_messages = _scenario_messages("instruction_structured_full_duplication")

    system_message = build_structured_system_message()
    assert system_messages[0]["content"].count(system_message) == 2
    assert question_messages[1]["content"].count(
        f"Question\n--------\n{DEFAULT_QUESTION}"
    ) == 2
    assert context_messages[1]["content"].count(
        f"Context\n-------\n{DEFAULT_CONTEXT}"
    ) == 2
    assert full_messages[0]["content"].count(system_message) == 2
    assert full_messages[1]["content"].count(
        f"Question\n--------\n{DEFAULT_QUESTION}"
    ) == 2


def test_direct_variants_keep_full_context_even_with_small_prompt_budget() -> None:
    payload = build_case_scenario_payload(
        "instruction_structured_context_duplication",
        _prompt_input(
            context=(
                "passage 1: Alpha sentence. Beta sentence. Gamma sentence.\n\n"
                "passage 2: Delta sentence. Epsilon sentence. Zeta sentence."
            ),
        ),
        resources=ScenarioResources(prompt_budget_total=40),
    )

    assert payload.diagnostics["budgeting"]["context_repeat_count"] == 2
    assert "context_trimmed" not in payload.diagnostics["budgeting"]
    assert payload.messages[1]["content"].count("Delta sentence. Epsilon sentence. Zeta sentence.") == 2


@pytest.mark.parametrize(
    ("scenario_name", "ordered_markers", "resources"),
    [
        (
            "instruction_structured_moderate_distractors_context_on_mid",
            (
                "Distractor one.",
                SANITIZED_USEFUL_CONTEXT,
                "Distractor three.",
            ),
            _distractor_resources_with(moderate_noise_ratio=1.0),
        ),
        (
            "instruction_structured_full_distractors_context_on_top",
            (
                SANITIZED_USEFUL_CONTEXT,
                "Distractor one.",
            ),
            None,
        ),
        (
            "instruction_structured_full_distractors_context_on_bottom",
            (
                "Distractor one.",
                SANITIZED_USEFUL_CONTEXT,
            ),
            None,
        ),
        (
            "instruction_structured_full_distractors_context_on_top_and_mid",
            (
                SANITIZED_USEFUL_CONTEXT,
                "Distractor one.",
                "Distractor three.",
            ),
            None,
        ),
    ],
)
def test_distractor_variants_place_useful_context_in_expected_positions(
    scenario_name: str,
    ordered_markers: tuple[str, ...],
    resources: ScenarioResources | None,
) -> None:
    content = _scenario_content(
        scenario_name,
        context=USEFUL_CONTEXT,
        resources=resources or _distractor_resources(),
    )

    _assert_order(content, *ordered_markers)


def test_distractor_variant_can_place_useful_context_in_two_late_positions() -> None:
    content = _scenario_content(
        "instruction_structured_full_distractors_context_on_mid_and_bottom",
        context=USEFUL_CONTEXT,
        resources=_distractor_resources(),
    )

    _assert_order(
        content,
        "Distractor one.",
        SANITIZED_USEFUL_CONTEXT,
        "Distractor three.",
    )
    assert content.count(SANITIZED_USEFUL_CONTEXT) == 2
    assert content.index("Distractor three.") < content.rindex(SANITIZED_USEFUL_CONTEXT)


def test_distractor_variants_do_not_leak_case_or_source_ids() -> None:
    content = _scenario_content(
        "instruction_structured_full_distractors_context_on_mid",
        context=USEFUL_CONTEXT,
        resources=_distractor_resources(),
    )

    assert "case-2" not in content
    assert "source-2" not in content
    assert "Distractor Passage" not in content
    assert "Relevant Context" not in content


@pytest.mark.parametrize(
    ("scenario_name", "expected_count"),
    [
        ("instruction_structured_full_distractors_context_structured_on_mid", 1),
        ("instruction_structured_full_distractors_context_structured_on_top", 1),
        ("instruction_structured_full_distractors_context_structured_on_bottom", 1),
        ("instruction_structured_full_distractors_context_structured_on_top_and_mid", 2),
        ("instruction_structured_full_distractors_context_structured_on_mid_and_bottom", 2),
    ],
)
def test_structured_distractor_variants_use_structured_context(
    scenario_name: str,
    expected_count: int,
) -> None:
    content = _scenario_content(
        scenario_name,
        context=USEFUL_CONTEXT,
        resources=_distractor_resources_with(
            structured_case_blocks={
                "case-1": _structured_blocks("[NEGATION] Structured useful context."),
                "case-2": _structured_blocks("[NEGATION] Structured distractor one."),
                "case-3": _structured_blocks("[NEGATION] Structured distractor two."),
            },
            structured_prepare_diagnostics={
                "case-1": {"timings_s": {"total": 0.01}}
            },
        ),
    )

    assert content.count("[NEGATION] Structured useful context.") == expected_count


def test_global_summary_no_struct_variant_uses_precomputed_summary_artifact() -> None:
    messages = _scenario_messages(
        "instruction_structured_global_summary_no_structured_comp_05",
        context=USEFUL_CONTEXT,
        resources=_distractor_resources_with(
            global_summary_artifacts={
                "no_struct_comp_05": {
                    "summary_text": "Summarized global corpus.",
                    "diagnostics": {"summary_status": "completed"},
                }
            }
        ),
    )

    assert "Summarized global corpus." in messages[1]["content"]
    assert USEFUL_CONTEXT not in messages[1]["content"]


def test_global_summary_post_struct_variant_restructures_precomputed_summary() -> None:
    messages = _scenario_messages(
        "instruction_structured_global_summary_post_structured_comp_05",
        context=USEFUL_CONTEXT,
        resources=_distractor_resources_with(
            global_summary_artifacts={
                "post_struct_comp_05": {
                    "summary_text": "Block B01\n---------\nStructured summary view.",
                    "diagnostics": {"summary_status": "completed"},
                }
            }
        ),
    )

    assert "Structured summary view." in messages[1]["content"]
    assert "Raw summary body." not in messages[1]["content"]


def test_retrieval_variants_use_prepared_retrieved_context(monkeypatch) -> None:
    monkeypatch.setattr(
        scenario_context_builder,
        "_run_retrieval",
        lambda *, user_prompt, corpus, method, context_budget_tokens: SimpleNamespace(
            context="Recovered answer span.",
            diagnostics={
                "method": method,
                "context_budget_tokens": context_budget_tokens,
                "timings_s": {"total": 0.02},
            },
        ),
    )

    payload = build_case_scenario_payload(
        "instruction_structured_semantic_retrieval_hard_chunks",
        _prompt_input(context=USEFUL_CONTEXT),
        resources=ScenarioResources(
            retrieval_corpora={"spacyparser": object()},
            retrieval_prepare_diagnostics={
                "spacyparser": {"timings_s": {"total": 0.03}}
            },
        ),
    )

    assert "Recovered answer span." in payload.messages[1]["content"]
    assert payload.diagnostics["retrieval"]["method"] == "semantic_hard_chunks"

