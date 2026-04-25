"""Prompt variants used in the first local comparison runs."""

from __future__ import annotations

from grounded_context.prompting import (
    PromptInput,
    build_chat_messages,
    build_user_message,
)


BASE_SYSTEM_MESSAGE = (
    "You are a helpful research assistant. "
    "Answer the user's question briefly and factually."
)

VARIANT_NAMES = (
    "base",
    "structured",
    "structured_reiterated",
    "full_duplication",
)


def list_prompt_variants() -> tuple[str, ...]:
    return VARIANT_NAMES


def build_variant_messages(
    variant_name: str,
    prompt_input: PromptInput,
    *,
    disable_thinking: bool = False,
) -> list[dict[str, str]]:
    if variant_name == "base":
        return _build_base_messages(prompt_input, disable_thinking=disable_thinking)
    if variant_name == "structured":
        return build_chat_messages(prompt_input, disable_thinking=disable_thinking)
    if variant_name == "structured_reiterated":
        return _build_structured_reiterated_messages(
            prompt_input, disable_thinking=disable_thinking
        )
    if variant_name == "full_duplication":
        return _build_full_duplication_messages(
            prompt_input, disable_thinking=disable_thinking
        )

    raise ValueError(f"Unknown prompt variant: {variant_name}")


def _build_base_user_message(prompt_input: PromptInput) -> str:
    question = prompt_input.question.strip()
    context = (prompt_input.context or "").strip()

    if not context:
        return question

    return "\n".join(
        [
            "Use this context if it helps:",
            context,
            "",
            f"Question: {question}",
        ]
    )


def _append_no_think_suffix(content: str, disable_thinking: bool) -> str:
    if disable_thinking:
        return f"{content}\n\n/no_think"
    return content


def _build_base_messages(
    prompt_input: PromptInput, *, disable_thinking: bool
) -> list[dict[str, str]]:
    user_message = _build_base_user_message(prompt_input)
    user_message = _append_no_think_suffix(user_message, disable_thinking)

    return [
        {"role": "system", "content": BASE_SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


def _build_structured_reiterated_messages(
    prompt_input: PromptInput, *, disable_thinking: bool
) -> list[dict[str, str]]:
    messages = build_chat_messages(prompt_input, disable_thinking=False)
    reiterated_rules = "\n".join(
        [
            "Important rules",
            "---------------",
            "- When context is provided, rely on it instead of inventing details.",
            "- When context is provided and remains insufficient, say so clearly.",
        ]
    )
    user_message = f"{messages[-1]['content']}\n\n{reiterated_rules}"
    user_message = _append_no_think_suffix(user_message, disable_thinking)

    return [
        messages[0],
        {"role": "user", "content": user_message},
    ]


def _build_full_duplication_messages(
    prompt_input: PromptInput, *, disable_thinking: bool
) -> list[dict[str, str]]:
    base_user_message = build_user_message(prompt_input)
    duplicated_user_message = "\n".join(
        [
            base_user_message,
            "",
            "Repeated prompt",
            "---------------",
            base_user_message,
        ]
    )
    duplicated_user_message = _append_no_think_suffix(
        duplicated_user_message, disable_thinking
    )

    messages = build_chat_messages(prompt_input, disable_thinking=False)
    return [
        messages[0],
        {"role": "user", "content": duplicated_user_message},
    ]
