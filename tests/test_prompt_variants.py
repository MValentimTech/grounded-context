from grounded_context.prompt_variants import build_variant_messages, list_prompt_variants
from grounded_context.prompting import PromptInput


def test_variant_registry_is_stable() -> None:
    variants = list_prompt_variants()

    assert "base" in variants
    assert "structured" in variants
    assert "structured_reiterated" in variants
    assert "full_duplication" in variants


def test_base_variant_stays_minimal() -> None:
    messages = build_variant_messages("base", PromptInput(question="What is the goal?"))

    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "What is the goal?"


def test_structured_reiterated_variant_adds_rules_block() -> None:
    question = "What is the goal?"
    messages = build_variant_messages(
        "structured_reiterated",
        PromptInput(question=question, context="Use the supplied context."),
    )

    assert question in messages[1]["content"]
    assert "Important rules" in messages[1]["content"]
    assert "When context is provided" in messages[1]["content"]


def test_full_duplication_variant_repeats_the_prompt() -> None:
    question = "What is the goal?"
    messages = build_variant_messages(
        "full_duplication",
        PromptInput(question=question, context="Project context."),
    )

    assert "Repeated prompt" in messages[1]["content"]
    assert messages[1]["content"].count(question) == 2
