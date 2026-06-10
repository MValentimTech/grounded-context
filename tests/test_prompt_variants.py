from types import SimpleNamespace

import grounded_context.prompts.variants as prompt_variants
from grounded_context.context.distractors import ContextSource
from grounded_context.prompts.variants import (
    VariantResources,
    build_variant_messages,
    build_variant_payload,
    get_instruction_profile,
    list_prompt_variants,
)
from grounded_context.prompts.base import PromptInput, build_system_message


def _distractor_resources() -> VariantResources:
    return VariantResources(
        case_id="case-1",
        source_id="source-1",
        distractor_sources=(
            ContextSource(
                case_id="case-2",
                source_id="source-2",
                context="passage 1: Distractor one.\n\npassage 2: Distractor two.",
            ),
            ContextSource(
                case_id="case-3",
                source_id="source-3",
                context="passage 1: Distractor three.\n\npassage 2: Distractor four.",
            ),
        ),
        moderate_noise_target_tokens=40,
        full_noise_target_tokens=80,
        window_summary_target_tokens=12,
    )


def test_variant_registry_matches_current_stage_plus_rag_matrix() -> None:
    variants = list_prompt_variants()

    assert len(variants) == 28
    assert variants == (
        "base_no_system",
        "base_no_system_no_context",
        "system_unstructured",
        "system_structured",
        "system_structured_partial_reiterated_on_bottom_user",
        "system_structured_reiterated_on_top_context",
        "system_structured_reiterated_on_bottom_context",
        "system_structured_reiterated_on_bottom_user",
        "system_structured_system_duplication",
        "system_structured_question_duplication",
        "system_structured_context_duplication",
        "system_structured_full_duplication",
        "system_structured_moderate_distractors_context_on_mid",
        "system_structured_full_distractors_context_on_mid",
        "system_structured_full_distractors_context_on_top",
        "system_structured_full_distractors_context_on_bottom",
        "system_structured_full_distractors_context_on_top_and_mid",
        "system_structured_full_distractors_context_on_mid_and_bottom",
        "system_structured_full_distractors_context_structured_on_mid",
        "system_structured_full_distractors_context_structured_on_top",
        "system_structured_full_distractors_context_structured_on_bottom",
        "system_structured_full_distractors_context_structured_on_top_and_mid",
        "system_structured_full_distractors_context_structured_on_mid_and_bottom",
        "system_structured_full_distractors_context_structured_summarized",
        "system_structured_semantic_retrieval_hard_chunks",
        "system_structured_semantic_retrieval_sentence_window_neighbors",
        "system_structured_hybrid_retrieval_sentence_window_neighbors",
        "system_structured_hybrid_semantic_logical_graph_retrieval",
    )


def test_base_no_system_has_no_system_message() -> None:
    messages = build_variant_messages(
        "base_no_system",
        PromptInput(question="What is the goal?"),
    )

    assert [message["role"] for message in messages] == ["user"]
    assert messages[0]["content"] == "What is the goal?"


def test_base_no_system_no_context_ignores_context() -> None:
    messages = build_variant_messages(
        "base_no_system_no_context",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    assert [message["role"] for message in messages] == ["user"]
    assert messages[0]["content"] == "What is the goal?"


def test_system_unstructured_keeps_simple_system_role() -> None:
    messages = build_variant_messages(
        "system_unstructured",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    assert [message["role"] for message in messages] == ["system", "user"]
    assert "helpful research assistant" in messages[0]["content"]


def test_system_structured_partial_reiterated_on_bottom_user_uses_short_rule_block() -> None:
    messages = build_variant_messages(
        "system_structured_partial_reiterated_on_bottom_user",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    content = messages[1]["content"]
    question_index = content.index("Question")
    rules_index = content.index("Important rules")

    assert question_index < rules_index
    assert "rely on it instead of inventing details" in content
    assert build_system_message() not in content


def test_system_structured_reiterated_on_top_context_places_rules_before_context() -> None:
    messages = build_variant_messages(
        "system_structured_reiterated_on_top_context",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    content = messages[1]["content"]
    rules_index = content.index("- You answer questions as a careful research assistant.")
    context_index = content.index("Context")
    question_index = content.index("Question")

    assert rules_index < context_index < question_index


def test_system_structured_reiterated_on_bottom_context_places_rules_between_blocks() -> None:
    messages = build_variant_messages(
        "system_structured_reiterated_on_bottom_context",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    content = messages[1]["content"]
    context_index = content.index("Context")
    rules_index = content.index("- You answer questions as a careful research assistant.")
    question_index = content.index("Question")

    assert context_index < rules_index < question_index


def test_system_structured_reiterated_on_bottom_user_places_rules_after_question() -> None:
    messages = build_variant_messages(
        "system_structured_reiterated_on_bottom_user",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    content = messages[1]["content"]
    question_index = content.index("Question")
    rules_index = content.index("- You answer questions as a careful research assistant.")

    assert question_index < rules_index


def test_instruction_profile_tracks_rule_locations_and_repetitions() -> None:
    duplicated = get_instruction_profile("system_structured_system_duplication")
    partial = get_instruction_profile("system_structured_partial_reiterated_on_bottom_user")

    assert duplicated["system"]["repeat_count"] == 2
    assert partial["system"]["repeat_count"] == 1
    assert "after_question" in partial
    assert {
        rule["rule_id"] for rule in partial["after_question"]["rules"]
    } == {
        "do_not_invent_when_context_available",
        "abstain_if_insufficient_context",
    }


def test_system_structured_duplication_variants_repeat_expected_blocks() -> None:
    system_messages = build_variant_messages(
        "system_structured_system_duplication",
        PromptInput(question="What is the goal?", context="Project context."),
    )
    question_messages = build_variant_messages(
        "system_structured_question_duplication",
        PromptInput(question="What is the goal?", context="Project context."),
    )
    context_messages = build_variant_messages(
        "system_structured_context_duplication",
        PromptInput(question="What is the goal?", context="Project context."),
    )
    full_messages = build_variant_messages(
        "system_structured_full_duplication",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    assert system_messages[0]["content"].count(build_system_message()) == 2
    assert question_messages[1]["content"].count("Question\n--------\nWhat is the goal?") == 2
    assert context_messages[1]["content"].count("Context\n-------\nProject context.") == 2
    assert full_messages[0]["content"].count(build_system_message()) == 2
    assert full_messages[1]["content"].count("Question\n--------\nWhat is the goal?") == 2


def test_direct_variants_trim_context_to_prompt_budget() -> None:
    payload = build_variant_payload(
        "system_structured_context_duplication",
        PromptInput(
            question="What is the goal?",
            context=(
                "passage 1: Alpha sentence. Beta sentence. Gamma sentence.\n\n"
                "passage 2: Delta sentence. Epsilon sentence. Zeta sentence."
            ),
        ),
        resources=VariantResources(prompt_budget_total=40),
    )

    assert payload.diagnostics["budgeting"]["context_trimmed"] is True
    assert payload.diagnostics["budgeting"]["context_repeat_count"] == 2
    assert "passage 2:" not in payload.messages[1]["content"]


def test_moderate_distractors_context_on_mid_places_context_between_distractors() -> None:
    messages = build_variant_messages(
        "system_structured_moderate_distractors_context_on_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )

    content = messages[1]["content"]
    prefix_index = content.index("Distractor Context (Prefix)")
    relevant_index = content.index("Relevant Context (Middle)")
    suffix_index = content.index("Distractor Context (Suffix)")

    assert prefix_index < relevant_index < suffix_index


def test_full_distractors_context_on_top_and_mid_duplicates_context_in_both_positions() -> None:
    messages = build_variant_messages(
        "system_structured_full_distractors_context_on_top_and_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )

    content = messages[1]["content"]
    top_index = content.index("Relevant Context (Top)")
    prefix_index = content.index("Distractor Context (Prefix)")
    middle_index = content.index("Relevant Context (Middle)")

    assert top_index < prefix_index < middle_index


def test_full_distractors_context_on_top_places_useful_context_before_distractors() -> None:
    messages = build_variant_messages(
        "system_structured_full_distractors_context_on_top",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )

    content = messages[1]["content"]
    top_index = content.index("Relevant Context (Top)")
    suffix_index = content.index("Distractor Context (Suffix)")

    assert top_index < suffix_index


def test_full_distractors_context_on_bottom_places_useful_context_after_distractors() -> None:
    messages = build_variant_messages(
        "system_structured_full_distractors_context_on_bottom",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )

    content = messages[1]["content"]
    prefix_index = content.index("Distractor Context (Prefix)")
    bottom_index = content.index("Relevant Context (Bottom)")

    assert prefix_index < bottom_index


def test_full_distractors_context_on_mid_and_bottom_places_context_in_two_late_positions() -> None:
    resources = VariantResources(
        **{
            **_distractor_resources().__dict__,
            "full_noise_target_tokens": 160,
        }
    )
    messages = build_variant_messages(
        "system_structured_full_distractors_context_on_mid_and_bottom",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=resources,
    )

    content = messages[1]["content"]
    prefix_index = content.index("Distractor Context (Prefix)")
    middle_index = content.index("Relevant Context (Middle)")
    bottom_index = content.index("Relevant Context (Bottom)")

    assert prefix_index < middle_index < bottom_index
    if "Distractor Context (Bridge)" in content:
        bridge_index = content.index("Distractor Context (Bridge)")
        assert middle_index < bridge_index < bottom_index


def test_full_distractors_context_structured_variants_use_structured_context(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        prompt_variants.context_structure,
        "structure_context_with_diagnostics",
        lambda context: (
            "passage 1:\n[NEGATION] Structured useful context.",
            {"timings_s": {"total": 0.01}},
        ),
    )

    mid_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )
    top_and_mid_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_top_and_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )
    top_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_top",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )
    bottom_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_bottom",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )
    mid_bottom_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_mid_and_bottom",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_distractor_resources(),
    )

    assert "[NEGATION] Structured useful context." in mid_messages[1]["content"]
    assert "[NEGATION] Structured useful context." in top_messages[1]["content"]
    assert "[NEGATION] Structured useful context." in bottom_messages[1]["content"]
    assert (
        top_and_mid_messages[1]["content"].count(
            "[NEGATION] Structured useful context."
        )
        == 2
    )
    assert mid_bottom_messages[1]["content"].count("[NEGATION] Structured useful context.") == 2


def test_full_distractors_context_structured_summarized_uses_global_summary_resource() -> None:
    messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_summarized",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=VariantResources(
            **{
                **_distractor_resources().__dict__,
                "global_structured_distractor_summary": "Block B01 | source: passage 1\n--------------------------------\nSummarized distractor pool.",
            }
        ),
    )

    assert "Global Structured Distractor Summary" in messages[1]["content"]
    assert "Summarized distractor pool." in messages[1]["content"]
    assert "Relevant Structured Context" in messages[1]["content"]


def test_retrieval_variants_use_prepared_retrieved_context(monkeypatch) -> None:
    monkeypatch.setattr(
        prompt_variants,
        "_run_retrieval_variant",
        lambda question, corpus, method, context_budget_tokens: SimpleNamespace(
            context="Retrieved Context R01\n---------------------\nRecovered answer span.",
            diagnostics={
                "method": method,
                "context_budget_tokens": context_budget_tokens,
                "timings_s": {"total": 0.02},
            },
        ),
    )

    payload = build_variant_payload(
        "system_structured_semantic_retrieval_hard_chunks",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=VariantResources(
            retrieval_corpus=object(),
            retrieval_prepare_diagnostics={"timings_s": {"total": 0.03}},
        ),
    )

    assert "Recovered answer span." in payload.messages[1]["content"]
    assert payload.diagnostics["retrieval"]["method"] == "semantic_hard_chunks"



