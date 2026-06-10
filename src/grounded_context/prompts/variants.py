"""Prompt variants used in the local comparison runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from grounded_context.context import structure as context_structure
from grounded_context.context import summary as context_summary
from grounded_context.prompts.base import (
    PromptInput,
    build_chat_messages,
    build_context_block,
    build_partial_reiteration_block,
    build_question_block,
    build_system_message,
    build_titled_block,
    build_user_message,
)
from grounded_context.context.text_blocks import (
    SourceTextBlock,
    approximate_token_count,
    split_into_sentences,
    split_source_blocks,
)
from grounded_context.context.distractors import ContextSource, build_distractor_context
from grounded_context.context.retrieval import (
    PreparedRetrievalCorpus,
    retrieve_hybrid_semantic_logical_graph,
    retrieve_hybrid_sentence_neighbors,
    retrieve_semantic_hard_chunks,
    retrieve_semantic_sentence_neighbors,
)
from grounded_context.runtime.config import (
    DEFAULT_FULL_NOISE_TARGET_TOKENS,
    DEFAULT_MODERATE_NOISE_TARGET_TOKENS,
    DEFAULT_WINDOW_SUMMARY_MARGIN_RATIO,
    DEFAULT_WINDOW_SUMMARY_MAX_TARGET_TOKENS,
    DEFAULT_WINDOW_SUMMARY_MIN_TARGET_TOKENS,
    DEFAULT_WINDOW_SUMMARY_TARGET_RATIO,
)


UNSTRUCTURED_SYSTEM_MESSAGE = (
    "You are a helpful research assistant. "
    "Answer the user's question briefly and factually. Prefer the shortest complete answer."
)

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

INSTRUCTION_RULE_TEXTS: dict[str, str] = {
    "careful_research_assistant": "You answer questions as a careful research assistant.",
    "use_context_when_available": "Use the supplied context when it is available.",
    "do_not_invent_when_context_available": (
        "When context is provided, do not invent supporting details that are not grounded in the provided evidence."
    ),
    "abstain_if_insufficient_context": (
        "When context is provided and remains insufficient, say so clearly."
    ),
    "keep_answer_concise_and_factual": (
        "Keep the answer concise and factual. Prefer the shortest complete answer, and avoid unnecessary background or repetition."
    ),
    "answer_briefly_and_factually": (
        "Answer the user's question briefly and factually. Prefer the shortest complete answer."
    ),
}

_STRUCTURED_RULE_IDS = (
    "careful_research_assistant",
    "use_context_when_available",
    "do_not_invent_when_context_available",
    "abstain_if_insufficient_context",
    "keep_answer_concise_and_factual",
)
_PARTIAL_REITERATION_RULE_IDS = (
    "do_not_invent_when_context_available",
    "abstain_if_insufficient_context",
)
_UNSTRUCTURED_RULE_IDS = ("answer_briefly_and_factually",)

_VARIANT_FAMILY_BY_NAME = {
    "base_no_system": "controls",
    "base_no_system_no_context": "controls",
    "system_unstructured": "instruction_variants",
    "system_structured": "instruction_variants",
    "system_structured_partial_reiterated_on_bottom_user": "instruction_variants",
    "system_structured_reiterated_on_top_context": "instruction_variants",
    "system_structured_reiterated_on_bottom_context": "instruction_variants",
    "system_structured_reiterated_on_bottom_user": "instruction_variants",
    "system_structured_system_duplication": "duplication_variants",
    "system_structured_question_duplication": "duplication_variants",
    "system_structured_context_duplication": "duplication_variants",
    "system_structured_full_duplication": "duplication_variants",
    "system_structured_moderate_distractors_context_on_mid": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_mid": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_top": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_bottom": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_top_and_mid": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_mid_and_bottom": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_on_mid": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_on_top": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_on_bottom": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_on_top_and_mid": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_on_mid_and_bottom": "distractor_position_structuring",
    "system_structured_full_distractors_context_structured_summarized": "distractor_position_structuring",
    "system_structured_full_distractors_context_on_mid_window_structured_summarized": "distractor_position_structuring",
    "system_structured_semantic_retrieval_hard_chunks": "retrieval_variants",
    "system_structured_semantic_retrieval_sentence_window_neighbors": "retrieval_variants",
    "system_structured_hybrid_retrieval_sentence_window_neighbors": "retrieval_variants",
    "system_structured_hybrid_semantic_logical_graph_retrieval": "retrieval_variants",
}


@dataclass(frozen=True)
class VariantResources:
    """Shared resources required by some prompt variants."""

    case_id: str | None = None
    source_id: str | None = None
    distractor_sources: tuple[ContextSource, ...] = ()
    moderate_noise_target_tokens: int = DEFAULT_MODERATE_NOISE_TARGET_TOKENS
    full_noise_target_tokens: int = DEFAULT_FULL_NOISE_TARGET_TOKENS
    window_summary_target_tokens: int | None = None
    window_summary_target_ratio: float = DEFAULT_WINDOW_SUMMARY_TARGET_RATIO
    window_summary_min_target_tokens: int = DEFAULT_WINDOW_SUMMARY_MIN_TARGET_TOKENS
    window_summary_max_target_tokens: int = DEFAULT_WINDOW_SUMMARY_MAX_TARGET_TOKENS
    window_summary_margin_ratio: float = DEFAULT_WINDOW_SUMMARY_MARGIN_RATIO
    model_context_window: int | None = None
    prompt_budget_total: int | None = None
    retrieval_corpus: PreparedRetrievalCorpus | None = None
    retrieval_prepare_diagnostics: dict[str, object] = field(default_factory=dict)
    global_structured_distractor_summary: str | None = None
    global_structured_distractor_summary_diagnostics: dict[str, object] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class DistractorVariantSpec:
    """Settings for a distractor-heavy prompt variant."""

    distractor_level: str
    context_layout: str
    structured: bool = False
    structured_summarized: bool = False
    global_structured_summary: bool = False


@dataclass(frozen=True)
class RetrievalVariantSpec:
    """Settings for a retrieval-backed prompt variant."""

    retrieval_method: str


@dataclass(frozen=True)
class VariantBuildResult:
    """Prompt messages plus optional preprocessing diagnostics."""

    messages: list[dict[str, str]]
    diagnostics: dict[str, object] = field(default_factory=dict)


def list_prompt_variants() -> tuple[str, ...]:
    return VARIANT_NAMES


def get_prompt_variant_family(variant_name: str) -> str:
    try:
        return _VARIANT_FAMILY_BY_NAME[variant_name]
    except KeyError as exc:
        raise ValueError(f"Unknown prompt variant: {variant_name}") from exc


def list_prompt_variant_catalog() -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "variant_name": variant_name,
            "family": get_prompt_variant_family(variant_name),
        }
        for variant_name in VARIANT_NAMES
    )


def get_instruction_profile(variant_name: str) -> dict[str, dict[str, object]]:
    profile: dict[str, dict[str, object]] = {}

    if variant_name == "base_no_system" or variant_name == "base_no_system_no_context":
        return profile

    if variant_name == "system_unstructured":
        profile["system"] = _build_instruction_location(_UNSTRUCTURED_RULE_IDS)
        return profile

    system_repeat_count = 2 if variant_name in {
        "system_structured_system_duplication",
        "system_structured_full_duplication",
    } else 1
    profile["system"] = _build_instruction_location(
        _STRUCTURED_RULE_IDS,
        repeat_count=system_repeat_count,
    )

    if variant_name == "system_structured_partial_reiterated_on_bottom_user":
        profile["after_question"] = _build_instruction_location(
            _PARTIAL_REITERATION_RULE_IDS
        )
    elif variant_name == "system_structured_reiterated_on_top_context":
        profile["before_context"] = _build_instruction_location(_STRUCTURED_RULE_IDS)
    elif variant_name == "system_structured_reiterated_on_bottom_context":
        profile["between_context_and_question"] = _build_instruction_location(
            _STRUCTURED_RULE_IDS
        )
    elif variant_name == "system_structured_reiterated_on_bottom_user":
        profile["after_question"] = _build_instruction_location(_STRUCTURED_RULE_IDS)

    return profile


def is_retrieval_variant(variant_name: str) -> bool:
    return variant_name in _RETRIEVAL_CONFIGS


def requires_graph_retrieval(variant_name: str) -> bool:
    spec = _RETRIEVAL_CONFIGS.get(variant_name)
    if spec is None:
        return False
    return spec.retrieval_method == "hybrid_semantic_logical_graph_retrieval"


def _build_instruction_location(
    rule_ids: tuple[str, ...],
    *,
    repeat_count: int = 1,
) -> dict[str, object]:
    return {
        "repeat_count": repeat_count,
        "rules": [
            {
                "rule_id": rule_id,
                "rule_text": INSTRUCTION_RULE_TEXTS[rule_id],
            }
            for rule_id in rule_ids
        ],
    }


def build_variant_messages(
    variant_name: str,
    prompt_input: PromptInput,
    *,
    disable_thinking: bool = False,
    resources: VariantResources | None = None,
) -> list[dict[str, str]]:
    return build_variant_payload(
        variant_name,
        prompt_input,
        disable_thinking=disable_thinking,
        resources=resources,
    ).messages


def build_variant_payload(
    variant_name: str,
    prompt_input: PromptInput,
    *,
    disable_thinking: bool = False,
    resources: VariantResources | None = None,
) -> VariantBuildResult:
    resources = resources or VariantResources()

    direct_builder = _DIRECT_BUILDERS.get(variant_name)
    if direct_builder is not None:
        budgeted_prompt_input, budgeting_diagnostics = _budget_direct_prompt_input(
            direct_builder,
            prompt_input,
            disable_thinking=disable_thinking,
            resources=resources,
        )
        return VariantBuildResult(
            messages=direct_builder(
                budgeted_prompt_input,
                disable_thinking=disable_thinking,
            ),
            diagnostics=budgeting_diagnostics,
        )

    distractor_spec = _DISTRACTOR_CONFIGS.get(variant_name)
    if distractor_spec is not None:
        return _build_distractor_payload(
            prompt_input,
            disable_thinking=disable_thinking,
            resources=resources,
            spec=distractor_spec,
        )

    retrieval_spec = _RETRIEVAL_CONFIGS.get(variant_name)
    if retrieval_spec is not None:
        return _build_retrieval_payload(
            prompt_input,
            disable_thinking=disable_thinking,
            resources=resources,
            spec=retrieval_spec,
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
    user_message = _append_no_think_suffix(
        f"{messages[-1]['content']}\n\n{build_partial_reiteration_block()}",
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


def _build_distractor_payload(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
    resources: VariantResources,
    spec: DistractorVariantSpec,
) -> VariantBuildResult:
    useful_context = _require_context(prompt_input)
    diagnostics: dict[str, object] = {
        "budgeting": {
            "model_context_window": resources.model_context_window,
            "prompt_budget_total": resources.prompt_budget_total,
        }
    }
    context_budget_tokens = _resolve_context_budget_tokens(
        prompt_input=prompt_input,
        disable_thinking=disable_thinking,
        prompt_budget_total=resources.prompt_budget_total,
    )
    diagnostics["budgeting"]["context_budget_tokens"] = context_budget_tokens
    if spec.structured:
        useful_context, structure_diagnostics = (
            context_structure.structure_context_with_diagnostics(useful_context)
        )
        diagnostics["context_structuring"] = structure_diagnostics

    if spec.global_structured_summary:
        summary_context = (resources.global_structured_distractor_summary or "").strip()
        if not summary_context:
            raise ValueError(
                "This prompt variant requires a precomputed global structured distractor summary."
            )
        diagnostics["global_structured_summary"] = (
            resources.global_structured_distractor_summary_diagnostics
        )
        combined_context = _join_blocks(
            [
                build_titled_block(
                    "Global Structured Distractor Summary",
                    summary_context,
                ),
                build_titled_block("Relevant Structured Context", useful_context),
            ]
        )
        prompt_with_summary = PromptInput(
            question=prompt_input.question,
            context=combined_context,
        )
        return VariantBuildResult(
            messages=build_chat_messages(
                prompt_with_summary,
                disable_thinking=disable_thinking,
            ),
            diagnostics=diagnostics,
        )

    distractor_context = build_distractor_context(
        useful_context=useful_context,
        distractor_sources=resources.distractor_sources,
        case_id=resources.case_id,
        source_id=resources.source_id,
        distractor_level=spec.distractor_level,
        context_layout=spec.context_layout,
        moderate_target_tokens=resources.moderate_noise_target_tokens,
        full_target_tokens=resources.full_noise_target_tokens,
        total_context_budget_tokens=context_budget_tokens,
    )

    if spec.structured_summarized:
        summary_target_tokens, summary_hard_cap_tokens = (
            _resolve_window_summary_budget(
                resources=resources,
                context_budget_tokens=context_budget_tokens,
            )
        )
        diagnostics["window_summary_budgeting"] = {
            "target_tokens": summary_target_tokens,
            "hard_cap_tokens": summary_hard_cap_tokens,
        }
        distractor_context, summary_diagnostics = (
            context_summary.structured_summarize_context_window_with_diagnostics(
                distractor_context,
                target_tokens=summary_target_tokens,
                hard_cap_tokens=summary_hard_cap_tokens,
            )
        )
        diagnostics["window_summary"] = summary_diagnostics

    prompt_with_distractors = PromptInput(
        question=prompt_input.question,
        context=distractor_context,
    )
    return VariantBuildResult(
        messages=build_chat_messages(
            prompt_with_distractors,
            disable_thinking=disable_thinking,
        ),
        diagnostics=diagnostics,
    )


def _build_retrieval_payload(
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
    resources: VariantResources,
    spec: RetrievalVariantSpec,
) -> VariantBuildResult:
    retrieval_corpus = resources.retrieval_corpus
    if retrieval_corpus is None:
        raise ValueError("This retrieval variant requires prepared retrieval resources.")

    retrieval_result = _run_retrieval_variant(
        question=prompt_input.question,
        corpus=retrieval_corpus,
        method=spec.retrieval_method,
        context_budget_tokens=_resolve_context_budget_tokens(
            prompt_input=prompt_input,
            disable_thinking=disable_thinking,
            prompt_budget_total=resources.prompt_budget_total,
        ),
    )
    prompt_with_retrieval = PromptInput(
        question=prompt_input.question,
        context=retrieval_result.context,
    )
    diagnostics = {
        "budgeting": {
            "model_context_window": resources.model_context_window,
            "prompt_budget_total": resources.prompt_budget_total,
            "context_budget_tokens": _resolve_context_budget_tokens(
                prompt_input=prompt_input,
                disable_thinking=disable_thinking,
                prompt_budget_total=resources.prompt_budget_total,
            ),
        },
        "retrieval_prepare": resources.retrieval_prepare_diagnostics,
        "retrieval": retrieval_result.diagnostics,
    }
    return VariantBuildResult(
        messages=build_chat_messages(
            prompt_with_retrieval,
            disable_thinking=disable_thinking,
        ),
        diagnostics=diagnostics,
    )


def _run_retrieval_variant(
    *,
    question: str,
    corpus: PreparedRetrievalCorpus,
    method: str,
    context_budget_tokens: int | None,
):
    if method == "semantic_hard_chunks":
        return retrieve_semantic_hard_chunks(
            question,
            corpus,
            context_budget_tokens=context_budget_tokens,
        )
    if method == "semantic_sentence_window_neighbors":
        return retrieve_semantic_sentence_neighbors(
            question,
            corpus,
            context_budget_tokens=context_budget_tokens,
        )
    if method == "hybrid_sentence_window_neighbors":
        return retrieve_hybrid_sentence_neighbors(
            question,
            corpus,
            context_budget_tokens=context_budget_tokens,
        )
    if method == "hybrid_semantic_logical_graph_retrieval":
        return retrieve_hybrid_semantic_logical_graph(
            question,
            corpus,
            context_budget_tokens=context_budget_tokens,
        )
    raise ValueError(f"Unknown retrieval method: {method}")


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


def _budget_direct_prompt_input(
    builder: Callable[..., list[dict[str, str]]],
    prompt_input: PromptInput,
    *,
    disable_thinking: bool,
    resources: VariantResources,
) -> tuple[PromptInput, dict[str, object]]:
    diagnostics = {
        "budgeting": {
            "model_context_window": resources.model_context_window,
            "prompt_budget_total": resources.prompt_budget_total,
            "context_budget_tokens": None,
            "context_trimmed": False,
        }
    }
    if resources.prompt_budget_total is None or not prompt_input.context:
        return prompt_input, diagnostics

    placeholder = "__CONTEXT_PLACEHOLDER__"
    template_messages = builder(
        PromptInput(question=prompt_input.question, context=placeholder),
        disable_thinking=disable_thinking,
    )
    placeholder_cost = approximate_token_count(placeholder)
    placeholder_occurrences = sum(
        message["content"].count(placeholder) for message in template_messages
    )
    if placeholder_occurrences <= 0:
        return prompt_input, diagnostics

    reserved_tokens = sum(
        approximate_token_count(message["content"]) for message in template_messages
    ) - placeholder_occurrences * placeholder_cost
    total_context_budget = max(0, resources.prompt_budget_total - reserved_tokens)
    per_copy_budget = total_context_budget // placeholder_occurrences
    trimmed_context = _trim_context_to_budget(prompt_input.context, per_copy_budget)

    diagnostics["budgeting"]["context_budget_tokens"] = per_copy_budget
    diagnostics["budgeting"]["context_trimmed"] = trimmed_context != prompt_input.context
    diagnostics["budgeting"]["context_repeat_count"] = placeholder_occurrences
    return (
        PromptInput(question=prompt_input.question, context=trimmed_context),
        diagnostics,
    )


def _resolve_context_budget_tokens(
    *,
    prompt_input: PromptInput,
    disable_thinking: bool,
    prompt_budget_total: int | None,
) -> int | None:
    if prompt_budget_total is None:
        return None

    placeholder = "__CONTEXT_PLACEHOLDER__"
    user_message = build_user_message(
        PromptInput(question=prompt_input.question, context=placeholder)
    )
    if disable_thinking:
        user_message = _append_no_think_suffix(user_message, disable_thinking)

    reserved_tokens = approximate_token_count(build_system_message())
    reserved_tokens += approximate_token_count(user_message)
    reserved_tokens -= approximate_token_count(placeholder)
    return max(0, prompt_budget_total - reserved_tokens)


def _resolve_window_summary_budget(
    *,
    resources: VariantResources,
    context_budget_tokens: int | None,
) -> tuple[int, int]:
    if resources.window_summary_target_tokens is not None:
        target_tokens = resources.window_summary_target_tokens
    else:
        dynamic_target = resources.window_summary_min_target_tokens
        if context_budget_tokens is not None:
            dynamic_target = int(
                context_budget_tokens * resources.window_summary_target_ratio
            )
        target_tokens = max(
            resources.window_summary_min_target_tokens,
            dynamic_target,
        )
        target_tokens = min(
            target_tokens,
            resources.window_summary_max_target_tokens,
        )

    if context_budget_tokens is not None:
        target_tokens = min(target_tokens, context_budget_tokens)

    target_tokens = max(1, target_tokens)
    hard_cap_tokens = max(
        target_tokens,
        int(target_tokens * (1.0 + resources.window_summary_margin_ratio)),
    )
    if context_budget_tokens is not None:
        hard_cap_tokens = min(hard_cap_tokens, context_budget_tokens)
    hard_cap_tokens = max(target_tokens, hard_cap_tokens)
    return target_tokens, hard_cap_tokens


def _trim_context_to_budget(context: str, budget_tokens: int) -> str:
    if budget_tokens <= 0:
        return ""

    source_blocks = split_source_blocks(context)
    if not source_blocks:
        return ""

    selected_blocks: list[str] = []
    for source_block in source_blocks:
        rendered_block = _render_source_block(source_block)
        candidate_context = _join_context_blocks([*selected_blocks, rendered_block])
        if _context_block_cost(candidate_context) <= budget_tokens:
            selected_blocks.append(rendered_block)
            continue

        partial_block = _trim_source_block_to_budget(
            source_block,
            selected_blocks,
            budget_tokens,
        )
        if partial_block:
            selected_blocks.append(partial_block)
        break

    return _join_context_blocks(selected_blocks)


def _trim_source_block_to_budget(
    source_block: SourceTextBlock,
    selected_blocks: list[str],
    budget_tokens: int,
) -> str | None:
    selected_sentences: list[str] = []
    for sentence in split_into_sentences(source_block.text):
        candidate_sentences = [*selected_sentences, sentence]
        rendered_candidate = _render_source_block(
            SourceTextBlock(
                title=source_block.title,
                text=" ".join(candidate_sentences),
            )
        )
        candidate_context = _join_context_blocks([*selected_blocks, rendered_candidate])
        if _context_block_cost(candidate_context) > budget_tokens:
            break
        selected_sentences.append(sentence)

    if not selected_sentences:
        return None
    return _render_source_block(
        SourceTextBlock(
            title=source_block.title,
            text=" ".join(selected_sentences),
        )
    )


def _render_source_block(source_block: SourceTextBlock) -> str:
    if source_block.title.lower().startswith("passage "):
        return f"{source_block.title} {source_block.text}".strip()
    if source_block.title.lower() == "passage":
        return source_block.text.strip()
    return build_titled_block(source_block.title, source_block.text)


def _join_context_blocks(blocks: list[str]) -> str:
    return "\n\n".join(block for block in blocks if block.strip())


def _context_block_cost(context: str) -> int:
    if not context.strip():
        return 0
    rendered_context = build_context_block(context)
    return approximate_token_count(rendered_context or "")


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


_DISTRACTOR_CONFIGS = {
    "system_structured_moderate_distractors_context_on_mid": DistractorVariantSpec(
        distractor_level="moderate",
        context_layout="mid",
    ),
    "system_structured_full_distractors_context_on_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
    ),
    "system_structured_full_distractors_context_on_top": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top",
    ),
    "system_structured_full_distractors_context_on_bottom": DistractorVariantSpec(
        distractor_level="full",
        context_layout="bottom",
    ),
    "system_structured_full_distractors_context_on_top_and_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top_and_mid",
    ),
    "system_structured_full_distractors_context_on_mid_and_bottom": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid_and_bottom",
    ),
    "system_structured_full_distractors_context_structured_on_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_on_top": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_on_bottom": DistractorVariantSpec(
        distractor_level="full",
        context_layout="bottom",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_on_top_and_mid": DistractorVariantSpec(
        distractor_level="full",
        context_layout="top_and_mid",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_on_mid_and_bottom": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid_and_bottom",
        structured=True,
    ),
    "system_structured_full_distractors_context_structured_summarized": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
        structured=True,
        global_structured_summary=True,
    ),
    "system_structured_full_distractors_context_on_mid_window_structured_summarized": DistractorVariantSpec(
        distractor_level="full",
        context_layout="mid",
        structured_summarized=True,
    ),
}


_RETRIEVAL_CONFIGS = {
    "system_structured_semantic_retrieval_hard_chunks": RetrievalVariantSpec(
        retrieval_method="semantic_hard_chunks"
    ),
    "system_structured_semantic_retrieval_sentence_window_neighbors": RetrievalVariantSpec(
        retrieval_method="semantic_sentence_window_neighbors"
    ),
    "system_structured_hybrid_retrieval_sentence_window_neighbors": RetrievalVariantSpec(
        retrieval_method="hybrid_sentence_window_neighbors"
    ),
    "system_structured_hybrid_semantic_logical_graph_retrieval": RetrievalVariantSpec(
        retrieval_method="hybrid_semantic_logical_graph_retrieval"
    ),
}


