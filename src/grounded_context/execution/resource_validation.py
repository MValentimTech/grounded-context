"""Run a lightweight worst-case preflight before case-scenario execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from grounded_context.config.runtime import RuntimeConfig
from grounded_context.context.scenarios.distractors import build_distractor_context
from grounded_context.context.shared.budgeting import (
    compute_context_block_wrapper_cost,
    resolve_context_copy_budget_tokens,
)
from grounded_context.context.shared.text_blocks import (
    approximate_token_count,
    sanitize_model_facing_context,
)
from grounded_context.context.structure import render_structured_blocks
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
from grounded_context.scenarios.specs import build_summary_artifact_key

if TYPE_CHECKING:
    from grounded_context.execution.records import Case
    from grounded_context.execution.resources import SharedExperimentResources
    from grounded_context.scenarios.specs import ScenarioSpec


_NEAR_LIMIT_WARNING_RATIO = 0.90
_RETRIEVAL_CONTEXT_PLACEHOLDER_TOKEN = "ctx"


@dataclass(frozen=True)
class PreflightInventory:
    """Worst-case prompt ingredients reused across scenario-level validation."""

    max_question_case_id: str | None
    max_question_text: str
    max_plain_context_case_id: str | None
    max_plain_context_text: str | None
    max_structured_context_case_id: str | None
    max_structured_context_text: str | None


def _token_placeholder(token_count: int | None) -> str | None:
    if token_count is None or token_count <= 0:
        return None
    return " ".join(_RETRIEVAL_CONTEXT_PLACEHOLDER_TOKEN for _ in range(token_count))


def _build_user_content(
    *,
    spec: ScenarioSpec,
    user_prompt: str,
    context_text: str | None,
    disable_thinking: bool,
) -> str:
    if spec.system_instruction_style == "none":
        return build_chat_messages(
            system_message=None,
            user_content=build_user_message(
                UserMessageInput(
                    user_prompt=user_prompt,
                    context=context_text,
                )
            ),
            disable_thinking=disable_thinking,
        )[-1]["content"]

    reiterated_instruction = (
        build_reiterated_instruction(spec.reiteration.instruction_style)
        if spec.reiteration is not None
        else None
    )
    context_block = build_context_block(context_text)
    context_blocks = (
        [context_block] * spec.duplication.context_repetitions if context_block else []
    )
    user_prompt_blocks = [
        build_user_prompt_block(user_prompt)
    ] * spec.duplication.user_prompt_repetitions
    before_context_blocks: list[str] = []
    between_context_and_user_prompt_blocks: list[str] = []
    after_user_prompt_blocks: list[str] = []

    if spec.reiteration is not None and reiterated_instruction is not None:
        if spec.reiteration.position == "context_top":
            before_context_blocks.append(reiterated_instruction)
        elif spec.reiteration.position == "context_bottom":
            between_context_and_user_prompt_blocks.append(reiterated_instruction)
        elif spec.reiteration.position == "user_prompt_bottom":
            after_user_prompt_blocks.append(reiterated_instruction)
        else:
            raise ValueError(
                f"Unsupported instruction reiteration position: {spec.reiteration.position}"
            )

    user_content = build_user_message_from_blocks(
        context_blocks=context_blocks,
        user_prompt_blocks=user_prompt_blocks,
        before_context_blocks=before_context_blocks,
        between_context_and_user_prompt_blocks=between_context_and_user_prompt_blocks,
        after_user_prompt_blocks=after_user_prompt_blocks,
    )
    return build_chat_messages(
        system_message=build_system_message(
            spec.system_instruction_style,
            repetitions=spec.duplication.system_repetitions,
        ),
        user_content=user_content,
        disable_thinking=disable_thinking,
    )[-1]["content"]


def _build_preflight_inventory(
    *,
    cases: tuple[Case, ...],
    shared_resources: SharedExperimentResources,
) -> PreflightInventory:
    max_question_case_id: str | None = None
    max_question_text = ""
    max_question_tokens = -1

    max_plain_context_case_id: str | None = None
    max_plain_context_text: str | None = None
    max_plain_context_tokens = -1

    max_structured_context_case_id: str | None = None
    max_structured_context_text: str | None = None
    max_structured_context_tokens = -1

    for case in cases:
        question_text = case.question.strip()
        question_tokens = approximate_token_count(question_text)
        if question_tokens > max_question_tokens:
            max_question_tokens = question_tokens
            max_question_case_id = case.case_id
            max_question_text = question_text

        context_text = sanitize_model_facing_context(case.context or "")
        if context_text:
            context_tokens = approximate_token_count(context_text)
            if context_tokens > max_plain_context_tokens:
                max_plain_context_tokens = context_tokens
                max_plain_context_case_id = case.case_id
                max_plain_context_text = context_text

        structured_blocks = shared_resources.structured_case_blocks.get(case.case_id)
        if structured_blocks:
            structured_text = render_structured_blocks(structured_blocks)
            structured_tokens = approximate_token_count(structured_text)
            if structured_tokens > max_structured_context_tokens:
                max_structured_context_tokens = structured_tokens
                max_structured_context_case_id = case.case_id
                max_structured_context_text = structured_text

    return PreflightInventory(
        max_question_case_id=max_question_case_id,
        max_question_text=max_question_text,
        max_plain_context_case_id=max_plain_context_case_id,
        max_plain_context_text=max_plain_context_text,
        max_structured_context_case_id=max_structured_context_case_id,
        max_structured_context_text=max_structured_context_text,
    )


def _resolve_distractor_context(
    *,
    inventory: PreflightInventory,
    spec: ScenarioSpec,
    shared_resources: SharedExperimentResources,
) -> tuple[str, str | None]:
    strategy = spec.context_strategy
    if strategy.structured:
        reference_case_id = inventory.max_structured_context_case_id
        useful_context = inventory.max_structured_context_text or ""
        if reference_case_id is None:
            raise ValueError(
                "Structured distractor preflight requires structured case resources."
            )
        context_text, _ = build_distractor_context(
            useful_context=useful_context,
            ordered_context_sources=shared_resources.ordered_context_sources,
            case_id=reference_case_id,
            structured_case_blocks=shared_resources.structured_case_blocks,
            distractor_level=strategy.distractor_level or "full",
            context_layout=strategy.layout or "mid",
            moderate_noise_ratio=shared_resources.experiment_config.moderate_noise_ratio,
        )
        return context_text, reference_case_id

    reference_case_id = inventory.max_plain_context_case_id
    useful_context = inventory.max_plain_context_text or ""
    if reference_case_id is None:
        raise ValueError("Plain distractor preflight requires at least one non-empty context.")
    context_text, _ = build_distractor_context(
        useful_context=useful_context,
        ordered_context_sources=shared_resources.ordered_context_sources,
        case_id=reference_case_id,
        distractor_level=strategy.distractor_level or "full",
        context_layout=strategy.layout or "mid",
        moderate_noise_ratio=shared_resources.experiment_config.moderate_noise_ratio,
    )
    return context_text, reference_case_id


def _resolve_retrieval_context(
    *,
    inventory: PreflightInventory,
    spec: ScenarioSpec,
    runtime_config: RuntimeConfig,
    shared_resources: SharedExperimentResources,
) -> tuple[str | None, str | None]:
    system_message = build_system_message(
        spec.system_instruction_style,
        repetitions=spec.duplication.system_repetitions,
    )
    reiterated_instruction = (
        build_reiterated_instruction(spec.reiteration.instruction_style)
        if spec.reiteration is not None
        else None
    )
    context_budget_tokens = resolve_context_copy_budget_tokens(
        prompt_budget_total=shared_resources.prompt_budget_total,
        system_message=system_message,
        user_prompt_block=build_user_prompt_block(inventory.max_question_text),
        reiterated_instruction=reiterated_instruction,
        disable_thinking=runtime_config.disable_thinking,
        user_prompt_repeat_count=spec.duplication.user_prompt_repetitions,
        context_repeat_count=spec.duplication.context_repetitions,
        context_wrapper_token_cost=compute_context_block_wrapper_cost(),
    )
    return _token_placeholder(context_budget_tokens), None


def _resolve_summary_context(
    *,
    spec: ScenarioSpec,
    shared_resources: SharedExperimentResources,
) -> tuple[str, str | None]:
    strategy = spec.context_strategy
    summary_variant = strategy.summary_variant or "no_struct"
    target_ratio = strategy.summary_target_ratio
    if target_ratio is None:
        raise ValueError("Summary preflight requires an explicit summary target ratio.")

    artifact_key = build_summary_artifact_key(summary_variant, target_ratio)
    artifact = shared_resources.global_summary_artifacts.get(artifact_key)
    if artifact is None:
        raise ValueError(
            f"Missing precomputed global summary artifact for preflight: {artifact_key}."
        )

    summary_text = str(artifact.get("summary_text") or "").strip()
    if not summary_text:
        raise ValueError(f"Summary artifact {artifact_key} is empty.")
    return summary_text, None


def _resolve_scenario_context(
    *,
    inventory: PreflightInventory,
    spec: ScenarioSpec,
    runtime_config: RuntimeConfig,
    shared_resources: SharedExperimentResources,
) -> tuple[str | None, str | None]:
    strategy = spec.context_strategy
    if strategy.kind == "none":
        return None, None
    if strategy.kind == "plain":
        return inventory.max_plain_context_text, inventory.max_plain_context_case_id
    if strategy.kind == "distractors":
        return _resolve_distractor_context(
            inventory=inventory,
            spec=spec,
            shared_resources=shared_resources,
        )
    if strategy.kind == "summary":
        return _resolve_summary_context(
            spec=spec,
            shared_resources=shared_resources,
        )
    if strategy.kind == "retrieval":
        return _resolve_retrieval_context(
            inventory=inventory,
            spec=spec,
            runtime_config=runtime_config,
            shared_resources=shared_resources,
        )
    raise ValueError(f"Unsupported context strategy kind: {strategy.kind}")


def build_case_scenario_validation_rows(
    *,
    cases: tuple[Case, ...],
    scenario_names: list[str],
    runtime_config: RuntimeConfig,
    shared_resources: SharedExperimentResources,
) -> tuple[tuple[dict[str, object], ...], list[dict[str, object]]]:
    """Estimate one worst-case prompt budget row per selected scenario."""

    inventory = _build_preflight_inventory(
        cases=cases,
        shared_resources=shared_resources,
    )
    validation_rows: list[dict[str, object]] = []
    overflow_rows: list[dict[str, object]] = []
    warning_rows: list[dict[str, object]] = []

    print(
        "[resources] preflight_validation "
        f"start scenarios={len(scenario_names)} mode=scenario_worst_case_preflight",
        flush=True,
    )

    for index, scenario_name in enumerate(scenario_names, start=1):
        print(
            "[resources] preflight_validation "
            f"scenario {index}/{len(scenario_names)} name={scenario_name}",
            flush=True,
        )
        spec = get_scenario_spec(scenario_name)
        context_text, reference_case_id = _resolve_scenario_context(
            inventory=inventory,
            spec=spec,
            runtime_config=runtime_config,
            shared_resources=shared_resources,
        )
        system_message = build_system_message(
            spec.system_instruction_style,
            repetitions=spec.duplication.system_repetitions,
        )
        user_content = _build_user_content(
            spec=spec,
            user_prompt=inventory.max_question_text,
            context_text=context_text,
            disable_thinking=runtime_config.disable_thinking,
        )

        system_message_tokens = approximate_token_count(system_message or "")
        context_tokens = approximate_token_count(context_text or "")
        user_prompt_tokens = approximate_token_count(inventory.max_question_text)
        rendered_user_message_tokens = approximate_token_count(user_content)
        estimated_prompt_tokens = system_message_tokens + rendered_user_message_tokens
        estimated_total_with_reserved_output = (
            estimated_prompt_tokens
            + runtime_config.num_predict
            + shared_resources.experiment_config.prompt_safety_margin_tokens
        )
        effective_limit = shared_resources.effective_context_window_limit
        effective_utilization_ratio = (
            0.0
            if effective_limit <= 0
            else estimated_total_with_reserved_output / effective_limit
        )
        fits_prompt_budget = estimated_prompt_tokens <= shared_resources.prompt_budget_total
        fits_effective_context_window = (
            estimated_total_with_reserved_output <= effective_limit
        )
        warning_near_limit = (
            fits_prompt_budget
            and fits_effective_context_window
            and effective_utilization_ratio >= _NEAR_LIMIT_WARNING_RATIO
        )

        row = {
            "validation_mode": "scenario_worst_case_preflight",
            "scenario_name": scenario_name,
            "analysis_group": spec.analysis_group,
            "reference_case_id": reference_case_id,
            "reference_question_case_id": inventory.max_question_case_id,
            "context_strategy_kind": spec.context_strategy.kind,
            "system_message_tokens": system_message_tokens,
            "context_tokens": context_tokens,
            "user_prompt_tokens": user_prompt_tokens,
            "rendered_user_message_tokens": rendered_user_message_tokens,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "estimated_total_with_reserved_output": (
                estimated_total_with_reserved_output
            ),
            "provider_context_window_limit": (
                shared_resources.provider_context_window_limit
            ),
            "experiment_context_window_limit": (
                shared_resources.experiment_context_window_limit
            ),
            "scenario_context_window_limit": (
                shared_resources.scenario_context_window_limit
            ),
            "effective_context_window_limit": effective_limit,
            "prompt_budget_total": shared_resources.prompt_budget_total,
            "num_predict_reserved": runtime_config.num_predict,
            "prompt_safety_margin_tokens": (
                shared_resources.experiment_config.prompt_safety_margin_tokens
            ),
            "effective_utilization_ratio": effective_utilization_ratio,
            "warning_near_limit": warning_near_limit,
            "fits_prompt_budget": fits_prompt_budget,
            "fits_effective_context_window": fits_effective_context_window,
        }
        validation_rows.append(row)

        if warning_near_limit:
            warning_rows.append(row)
            print(
                "[resources] preflight_validation "
                f"warning scenario={scenario_name} utilization={effective_utilization_ratio:.3f}",
                flush=True,
            )
        if not fits_prompt_budget or not fits_effective_context_window:
            overflow_rows.append(row)

    print(
        "[resources] preflight_validation "
        f"done scenarios={len(validation_rows)} warnings={len(warning_rows)} "
        f"overflows={len(overflow_rows)}",
        flush=True,
    )
    return tuple(validation_rows), overflow_rows


def build_resource_plan(
    *,
    cases: tuple[Case, ...],
    experiment_case_selection_seed: int | None,
    provider_context_window_limit: int,
    provider_context_window_limit_source: str,
    experiment_context_window_limit: int,
    scenario_context_window_limit: int,
    effective_context_window_limit: int,
    prompt_budget_total: int,
    experiment_random_seed: int,
    max_case_context_tokens: int,
    corpus_order_diagnostics: dict[str, object],
    structured_prepare_diagnostics: dict[str, object],
    retrieval_prepare_diagnostics: dict[str, object],
    global_summary_artifacts: dict[str, dict[str, object]],
    case_scenario_validation_rows: tuple[dict[str, object], ...],
) -> dict[str, object]:
    """Build the persisted run-level planning payload for one experiment."""

    max_validation_row = max(
        case_scenario_validation_rows,
        key=lambda row: int(row["estimated_prompt_tokens"]),
        default=None,
    )
    max_system_message_tokens = max(
        (int(row["system_message_tokens"]) for row in case_scenario_validation_rows),
        default=0,
    )
    max_context_tokens = max(
        (int(row["context_tokens"]) for row in case_scenario_validation_rows),
        default=0,
    )
    max_user_prompt_tokens = max(
        (int(row["user_prompt_tokens"]) for row in case_scenario_validation_rows),
        default=0,
    )
    max_rendered_user_message_tokens = max(
        (
            int(row["rendered_user_message_tokens"])
            for row in case_scenario_validation_rows
        ),
        default=0,
    )
    warning_rows = [
        row for row in case_scenario_validation_rows if row.get("warning_near_limit")
    ]
    return {
        "case_count": len(cases),
        "seeds": {
            "master_seed": experiment_random_seed,
            "experiment_case_selection_seed": experiment_case_selection_seed,
        },
        "provider_context_window_limit": provider_context_window_limit,
        "provider_context_window_limit_source": provider_context_window_limit_source,
        "experiment_context_window_limit": experiment_context_window_limit,
        "scenario_context_window_limit": scenario_context_window_limit,
        "effective_context_window_limit": effective_context_window_limit,
        "prompt_budget_total": prompt_budget_total,
        "max_case_context_tokens": max_case_context_tokens,
        "corpus_order": corpus_order_diagnostics,
        "structured_prepare": structured_prepare_diagnostics,
        "retrieval_prepare": retrieval_prepare_diagnostics,
        "global_summary_artifacts": {
            artifact_key: dict(artifact.get("diagnostics") or {})
            for artifact_key, artifact in global_summary_artifacts.items()
        },
        "validation": {
            "mode": "scenario_worst_case_preflight",
            "row_count": len(case_scenario_validation_rows),
            "warning_count": len(warning_rows),
            "warning_scenario_names": [
                str(row["scenario_name"]) for row in warning_rows
            ],
            "max_system_message_tokens": max_system_message_tokens,
            "max_context_tokens": max_context_tokens,
            "max_user_prompt_tokens": max_user_prompt_tokens,
            "max_rendered_user_message_tokens": max_rendered_user_message_tokens,
            "max_estimated_prompt_tokens": (
                max_validation_row["estimated_prompt_tokens"]
                if max_validation_row is not None
                else 0
            ),
            "max_estimated_total_with_reserved_output": (
                max_validation_row["estimated_total_with_reserved_output"]
                if max_validation_row is not None
                else 0
            ),
            "max_effective_utilization_ratio": (
                max_validation_row["effective_utilization_ratio"]
                if max_validation_row is not None
                else 0.0
            ),
            "reference_case_id": (
                max_validation_row["reference_case_id"]
                if max_validation_row is not None
                else None
            ),
            "reference_question_case_id": (
                max_validation_row["reference_question_case_id"]
                if max_validation_row is not None
                else None
            ),
            "reference_scenario_name": (
                max_validation_row["scenario_name"]
                if max_validation_row is not None
                else None
            ),
        },
    }
