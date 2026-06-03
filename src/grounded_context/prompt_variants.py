"""Prompt variants used in the local comparison runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from grounded_context import context_structure
from grounded_context.context_noise import ContextSource, build_noisy_context
from grounded_context.prompting import (
    PromptInput,
    build_chat_messages,
    build_context_block,
    build_question_block,
    build_system_message,
    build_user_message,
)


UNSTRUCTURED_SYSTEM_MESSAGE = (
    "You are a helpful research assistant. "
    "Answer the user's question briefly and factually."
)

LEGACY_NAME_ALIASES = {
    "base": "base_no_system",
    "base_system_unstructured": "system_unstructured",
    "no_context": "base_no_system_no_context",
    "question_only_no_context": "base_no_system_no_context",
    "system_structured_reiterated": "system_structured_partial_reiterated_on_bottom_user",
    "system_structured_partial_reiterated": "system_structured_partial_reiterated_on_bottom_user",
    "system_structured_top_context_reiterated": "system_structured_reiterated_on_top_context",
    "system_structured_bot_context_reiterated": "system_structured_reiterated_on_bottom_context",
    "system_structured_bot_question_reiterated": "system_structured_reiterated_on_bottom_user",
    "question_duplication": "system_structured_question_duplication",
    "context_duplication": "system_structured_context_duplication",
    "system_duplication": "system_structured_system_duplication",
    "full_duplication": "system_structured_full_duplication",
    "mid_noise": "system_structured_moderate_distractors_context_on_mid",
    "mid_full_noise": "system_structured_full_distractors_context_on_mid",
    "mid_full_noise_context_reiterated": "system_structured_full_distractors_context_on_top_and_mid",
    "mid_full_noise_context_structured": "system_structured_full_distractors_context_structured_on_mid",
    "mid_full_noise_context_structured_reiterated": "system_structured_full_distractors_context_structured_on_top_and_mid",
}

VARIANT_NAMES = (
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


@dataclass(frozen=True)
class VariantResources:
    """Shared resources required by some prompt variants."""

    case_id: str | None = None
    source_id: str | None = None
    noise_sources: tuple[ContextSource, ...] = ()
    moderate_noise_target_tokens: int = 3000
    full_noise_target_tokens: int = 32000
    window_summary_target_tokens: int | None = None


@dataclass(frozen=True)
class DistractorVariantSpec:
    """Settings for a distractor-heavy prompt variant."""

    distractor_level: str
    context_layout: str
    structured: bool = False
    summarized: bool = False


def list_prompt_variants() -> tuple[str, ...]:
    return VARIANT_NAMES


def build_variant_messages(
    variant_name: str,
    prompt_input: PromptInput,
    *,
    disable_thinking: bool = False,
    resources: VariantResources | None = None,
) -> list[dict[str, str]]:
    normalized_name = LEGACY_NAME_ALIASES.get(variant_name, variant_name)
    resources = resources or VariantResources()

    direct_builder = _DIRECT_BUILDERS.get(normalized_name)
    if direct_builder is not None:
        return direct_builder(prompt_input, disable_thinking=disable_thinking)

    distractor_spec = _DISTRACTOR_VARIANT_SPECS.get(normalized_name)
    if distractor_spec is not None:
        return _build_distractor_messages(
            prompt_input,
            disable_thinking=disable_thinking,
            resources=resources,
            spec=distractor_spec,
        )

    raise ValueError(f"Unknown prompt variant: {variant_name}")


def _append_no_think_suffix(content: str, disable_thinking: bool) -> str:
    if disable_thinking:
        return f"{content}\n\n/no_think"
    return content


def _join_blocks(blocks: list[str | None]) -> str:
    return "\n\n".join(block for block in blocks if block)


def _build_base_user_message(prompt_input: PromptInput) -> str:
    context_block = build_context_block(prompt_input.context)
    if not context_block:
        return prompt_input.question.strip()
    return build_user_message(prompt_input)


def _build_system_reiteration_block() -> str:
    return build_system_message()


def _build_standard_blocks(prompt_input: PromptInput) -> tuple[str | None, str]:
    return build_context_block(prompt_input.context), build_question_block(
        prompt_input.question
    )


def _build_base_no_system_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    user_message = _append_no_think_suffix(
        _build_base_user_message(prompt_input),
        disable_thinking,
    )
    return [{"role": "user", "content": user_message}]


def _build_base_no_system_no_context_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    user_message = _append_no_think_suffix(prompt_input.question.strip(), disable_thinking)
    return [{"role": "user", "content": user_message}]


def _build_system_unstructured_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    user_message = _append_no_think_suffix(
        _build_base_user_message(prompt_input),
        disable_thinking,
    )
    return [
        {"role": "system", "content": UNSTRUCTURED_SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


def _build_system_structured_partial_reiterated_on_bottom_user_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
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
    user_message = _append_no_think_suffix(
        f"{messages[-1]['content']}\n\n{reiterated_rules}",
        disable_thinking,
    )
    return [messages[0], {"role": "user", "content": user_message}]


def _build_system_structured_reiterated_on_top_context_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    user_message = _join_blocks(
        [_build_system_reiteration_block(), context_block, question_block]
    )
    return _build_structured_messages_with_user_content(
        user_message,
        disable_thinking=disable_thinking,
    )


def _build_system_structured_reiterated_on_bottom_context_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    user_message = _join_blocks(
        [context_block, _build_system_reiteration_block(), question_block]
    )
    return _build_structured_messages_with_user_content(
        user_message,
        disable_thinking=disable_thinking,
    )


def _build_system_structured_reiterated_on_bottom_user_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    user_message = _join_blocks(
        [context_block, question_block, _build_system_reiteration_block()]
    )
    return _build_structured_messages_with_user_content(
        user_message,
        disable_thinking=disable_thinking,
    )


def _build_system_structured_question_duplication_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    user_message = _join_blocks([context_block, question_block, question_block])
    return _build_structured_messages_with_user_content(
        user_message,
        disable_thinking=disable_thinking,
    )


def _build_system_structured_context_duplication_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    duplicated_context = context_block if context_block else None
    user_message = _join_blocks([context_block, duplicated_context, question_block])
    return _build_structured_messages_with_user_content(
        user_message,
        disable_thinking=disable_thinking,
    )


def _build_system_structured_system_duplication_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    user_message = _append_no_think_suffix(
        build_user_message(prompt_input),
        disable_thinking,
    )
    system_message = "\n\n".join([build_system_message(), build_system_message()])
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def _build_system_structured_full_duplication_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    context_block, question_block = _build_standard_blocks(prompt_input)
    user_message = _join_blocks(
        [context_block, context_block, question_block, question_block]
    )
    user_message = _append_no_think_suffix(user_message, disable_thinking)
    system_message = "\n\n".join([build_system_message(), build_system_message()])
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


def _build_distractor_messages(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
    resources: VariantResources,
    spec: DistractorVariantSpec,
) -> list[dict[str, str]]:
    useful_context = _require_context(prompt_input)
    if spec.structured:
        useful_context = context_structure.structure_context(useful_context)

    noisy_context = build_noisy_context(
        useful_context=useful_context,
        noise_sources=resources.noise_sources,
        case_id=resources.case_id,
        source_id=resources.source_id,
        distractor_level=spec.distractor_level,
        context_layout=spec.context_layout,
        moderate_target_tokens=resources.moderate_noise_target_tokens,
        full_target_tokens=resources.full_noise_target_tokens,
    )

    if spec.summarized:
        summary_target_tokens = (
            resources.window_summary_target_tokens
            or resources.moderate_noise_target_tokens
        )
        noisy_context = context_structure.summarize_context_window(
            noisy_context,
            target_tokens=summary_target_tokens,
        )

    noisy_prompt_input = PromptInput(question=prompt_input.question, context=noisy_context)
    return build_chat_messages(noisy_prompt_input, disable_thinking=disable_thinking)


def _build_structured_messages_with_user_content(
    user_message: str,
    *,
    disable_thinking: bool,
) -> list[dict[str, str]]:
    user_message = _append_no_think_suffix(user_message, disable_thinking)
    return [
        {"role": "system", "content": build_system_message()},
        {"role": "user", "content": user_message},
    ]


def _require_context(prompt_input: PromptInput) -> str:
    if prompt_input.context and prompt_input.context.strip():
        return prompt_input.context.strip()
    raise ValueError("This prompt variant requires a non-empty context.")


_DIRECT_BUILDERS: dict[
    str, Callable[..., list[dict[str, str]]]
] = {
    "base_no_system": _build_base_no_system_messages,
    "base_no_system_no_context": _build_base_no_system_no_context_messages,
    "system_unstructured": _build_system_unstructured_messages,
    "system_structured": build_chat_messages,
    "system_structured_partial_reiterated_on_bottom_user": _build_system_structured_partial_reiterated_on_bottom_user_messages,
    "system_structured_reiterated_on_top_context": _build_system_structured_reiterated_on_top_context_messages,
    "system_structured_reiterated_on_bottom_context": _build_system_structured_reiterated_on_bottom_context_messages,
    "system_structured_reiterated_on_bottom_user": _build_system_structured_reiterated_on_bottom_user_messages,
    "system_structured_system_duplication": _build_system_structured_system_duplication_messages,
    "system_structured_question_duplication": _build_system_structured_question_duplication_messages,
    "system_structured_context_duplication": _build_system_structured_context_duplication_messages,
    "system_structured_full_duplication": _build_system_structured_full_duplication_messages,
}


_DISTRACTOR_VARIANT_SPECS = {
    "system_structured_moderate_distractors_context_on_mid": DistractorVariantSpec(
        distractor_level="moderate",
        context_layout="mid",
    ),
    "system_structured_full_distractors_context_on_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
    ),
    "system_structured_full_distractors_context_on_top_and_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top_and_mid",
    ),
    "system_structured_full_distractors_context_structured_on_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_on_top_and_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top_and_mid",
        structured=True,
    ),
    "system_structured_full_distractors_context_on_mid_window_summarized": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
        summarized=True,
    ),
}
