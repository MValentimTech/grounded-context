import grounded_context.prompt_variants as prompt_variants
from grounded_context.context_noise import ContextSource
from grounded_context.prompt_variants import (
    VariantResources,
    build_variant_messages,
    list_prompt_variants,
)
from grounded_context.prompting import PromptInput, build_system_message


def _noise_resources() -> VariantResources:
    return VariantResources(
        case_id="case-1",
        source_id="source-1",
        noise_sources=(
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
        moderate_noise_target_tokens=20,
        full_noise_target_tokens=40,
        window_summary_target_tokens=12,
    )


def test_variant_registry_matches_current_stage_one_matrix() -> None:
    variants = list_prompt_variants()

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
        "system_structured_full_distractors_context_on_top_and_mid",
        "system_structured_full_distractors_context_structured_on_mid",
        "system_structured_full_distractors_context_structured_on_top_and_mid",
        "system_structured_full_distractors_context_on_mid_window_summarized",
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


def test_moderate_distractors_context_on_mid_places_context_between_distractors() -> None:
    messages = build_variant_messages(
        "system_structured_moderate_distractors_context_on_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_noise_resources(),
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
        resources=_noise_resources(),
    )

    content = messages[1]["content"]
    top_index = content.index("Relevant Context (Top)")
    prefix_index = content.index("Distractor Context (Prefix)")
    middle_index = content.index("Relevant Context (Middle)")

    assert top_index < prefix_index < middle_index


def test_full_distractors_context_structured_variants_use_structured_context(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        prompt_variants.context_structure,
        "structure_context",
        lambda context: "passage 1:\n[NEGATION] Structured useful context.",
    )

    mid_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_noise_resources(),
    )
    top_mid_messages = build_variant_messages(
        "system_structured_full_distractors_context_structured_on_top_and_mid",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_noise_resources(),
    )

    assert "[NEGATION] Structured useful context." in mid_messages[1]["content"]
    assert top_mid_messages[1]["content"].count("[NEGATION] Structured useful context.") == 2


def test_full_distractors_context_on_mid_window_summarized_uses_summary_layer(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        prompt_variants.context_structure,
        "summarize_context_window",
        lambda context, target_tokens: "Summarized window content.",
    )

    messages = build_variant_messages(
        "system_structured_full_distractors_context_on_mid_window_summarized",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_noise_resources(),
    )

    assert "Summarized window content." in messages[1]["content"]
    assert "Distractor Context" not in messages[1]["content"]


def test_legacy_names_still_resolve_to_supported_variants() -> None:
    messages = build_variant_messages(
        "base_system_unstructured",
        PromptInput(question="What is the goal?", context="Project context."),
    )

    assert [message["role"] for message in messages] == ["system", "user"]

    structured_messages = build_variant_messages(
        "mid_full_noise_context_structured",
        PromptInput(question="What is the goal?", context="passage 1: Useful context."),
        resources=_noise_resources(),
    )

    assert [message["role"] for message in structured_messages] == ["system", "user"]
