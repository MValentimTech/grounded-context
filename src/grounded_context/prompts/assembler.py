"""Scenario assembly entrypoints driven by declarative scenario specifications."""

from __future__ import annotations

from dataclasses import dataclass, field

from grounded_context.context.scenarios import build_scenario_context
from grounded_context.context.shared.budgeting import (
    compute_context_block_wrapper_cost,
    resolve_context_copy_budget_tokens,
)
from grounded_context.prompts.instructions import (
    build_reiterated_instruction,
    build_system_message,
)
from grounded_context.prompts.messages import (
    UserMessageInput,
    build_chat_messages,
    build_context_block,
    build_user_message,
    build_user_message_from_blocks,
    build_user_prompt_block,
)
from grounded_context.scenarios.catalog import get_scenario_spec
from grounded_context.scenarios.resources import ScenarioResources
from grounded_context.scenarios.specs import ScenarioSpec


@dataclass(frozen=True)
class CaseScenarioPayload:
    """Rendered messages plus diagnostics for one concrete case/scenario pair."""

    messages: list[dict[str, str]]
    system_message: str | None = None
    user_content: str = ""
    context_text: str | None = None
    diagnostics: dict[str, object] = field(default_factory=dict)


def _assemble_case_scenario_messages(
    *,
    spec: ScenarioSpec,
    prompt_input: UserMessageInput,
    system_message: str | None,
    reiterated_instruction: str | None,
    user_prompt_block: str,
    context_text: str | None,
    disable_thinking: bool,
) -> tuple[str, list[dict[str, str]]]:
    """Assemble final chat messages for one concrete case/scenario pair."""

    if spec.system_instruction_style == "none":
        user_content = build_user_message(
            UserMessageInput(
                user_prompt=prompt_input.user_prompt,
                context=context_text,
            )
        )
        return user_content, build_chat_messages(
            system_message=None,
            user_content=user_content,
            disable_thinking=disable_thinking,
        )

    context_block = build_context_block(context_text)
    context_blocks = (
        [context_block] * spec.duplication.context_repetitions if context_block else []
    )
    user_prompt_blocks = [user_prompt_block] * spec.duplication.user_prompt_repetitions
    before_context_blocks: list[str] = []
    between_context_and_user_prompt_blocks: list[str] = []
    after_user_prompt_blocks: list[str] = []

    if spec.reiteration is not None and reiterated_instruction is not None:
        position = spec.reiteration.position
        if position == "context_top":
            before_context_blocks.append(reiterated_instruction)
        elif position == "context_bottom":
            between_context_and_user_prompt_blocks.append(reiterated_instruction)
        elif position == "user_prompt_bottom":
            after_user_prompt_blocks.append(reiterated_instruction)
        else:
            raise ValueError(f"Unsupported instruction reiteration position: {position}")

    user_content = build_user_message_from_blocks(
        context_blocks=context_blocks,
        user_prompt_blocks=user_prompt_blocks,
        before_context_blocks=before_context_blocks,
        between_context_and_user_prompt_blocks=between_context_and_user_prompt_blocks,
        after_user_prompt_blocks=after_user_prompt_blocks,
    )
    return user_content, build_chat_messages(
        system_message=system_message,
        user_content=user_content,
        disable_thinking=disable_thinking,
    )


def build_case_scenario_payload(
    scenario_name: str,
    prompt_input: UserMessageInput,
    *,
    disable_thinking: bool = False,
    resources: ScenarioResources | None = None,
) -> CaseScenarioPayload:
    """Build messages and diagnostics for one concrete case/scenario pair."""

    spec = get_scenario_spec(scenario_name)
    resources = resources or ScenarioResources()
    user_prompt_block = build_user_prompt_block(prompt_input.user_prompt)
    system_message = build_system_message(
        spec.system_instruction_style,
        repetitions=spec.duplication.system_repetitions,
    )
    reiterated_instruction = (
        build_reiterated_instruction(spec.reiteration.instruction_style)
        if spec.reiteration is not None
        else None
    )

    context_budget_tokens = None
    if spec.context_strategy.kind == "retrieval":
        context_budget_tokens = resolve_context_copy_budget_tokens(
            prompt_budget_total=resources.prompt_budget_total,
            system_message=system_message,
            user_prompt_block=user_prompt_block,
            reiterated_instruction=reiterated_instruction,
            disable_thinking=disable_thinking,
            user_prompt_repeat_count=spec.duplication.user_prompt_repetitions,
            context_repeat_count=spec.duplication.context_repetitions,
            context_wrapper_token_cost=compute_context_block_wrapper_cost(),
        )

    context_text, context_diagnostics = build_scenario_context(
        spec=spec,
        user_prompt=prompt_input.user_prompt,
        context=prompt_input.context,
        resources=resources,
        context_budget_tokens=context_budget_tokens,
    )
    user_content, messages = _assemble_case_scenario_messages(
        spec=spec,
        prompt_input=prompt_input,
        system_message=system_message,
        reiterated_instruction=reiterated_instruction,
        user_prompt_block=user_prompt_block,
        context_text=context_text,
        disable_thinking=disable_thinking,
    )

    diagnostics = {
        "budgeting": {
            "provider_context_window_limit": resources.provider_context_window_limit,
            "experiment_context_window_limit": resources.experiment_context_window_limit,
            "effective_context_window_limit": resources.effective_context_window_limit,
            "scenario_context_window_limit": resources.scenario_context_window_limit,
            "prompt_budget_total": resources.prompt_budget_total,
            "context_budget_tokens": context_budget_tokens,
            "context_repeat_count": spec.duplication.context_repetitions,
            "user_prompt_repeat_count": spec.duplication.user_prompt_repetitions,
            "system_repeat_count": spec.duplication.system_repetitions,
        }
    }
    if "budgeting" in context_diagnostics:
        diagnostics["budgeting"].update(context_diagnostics["budgeting"])
    for key, value in context_diagnostics.items():
        if key != "budgeting":
            diagnostics[key] = value

    return CaseScenarioPayload(
        messages=messages,
        system_message=system_message,
        user_content=user_content,
        context_text=context_text,
        diagnostics=diagnostics,
    )
