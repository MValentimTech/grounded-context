"""Execute generation for one case-scenario pair or a full experiment run."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

from grounded_context.config.experiment import load_experiment_config
from grounded_context.config.runtime import load_runtime_config
from grounded_context.context.shared.semantic_models import get_runtime_snapshot
from grounded_context.execution.resources import (
    SharedExperimentResources,
    prepare_experiment_resources,
)
from grounded_context.execution.records import Case, CaseScenarioResult
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.inference.shared import ChatClient, InferenceError
from grounded_context.prompts.assembler import build_case_scenario_payload
from grounded_context.prompts.instructions import build_instruction_metadata
from grounded_context.prompts.messages import UserMessageInput
from grounded_context.scenarios.catalog import (
    get_scenario_names,
    get_scenario_spec,
)
from grounded_context.scenarios.resources import ScenarioResources


class CaseScenarioExecutionError(RuntimeError):
    """Wrap one generation failure with the failing case/scenario context."""

    def __init__(
        self,
        *,
        case_id: str,
        scenario_name: str,
        model: str,
        error: Exception,
    ) -> None:
        self.case_id = case_id
        self.scenario_name = scenario_name
        self.model = model
        self.error_type = type(error).__name__
        self.error_message = str(error)
        super().__init__(
            "Case-scenario execution failed: "
            f"case_id={case_id} scenario={scenario_name} model={model} "
            f"error_type={self.error_type} error={self.error_message}"
        )


def run_case_scenario(
    *,
    client: ChatClient,
    model: str,
    scenario_name: str,
    case: Case,
    disable_thinking: bool,
    temperature: float,
    num_predict: int,
    keep_alive: str | None,
    resources: ScenarioResources,
) -> CaseScenarioResult:
    """Generate one answer for one case/scenario pair."""

    prompt_input = UserMessageInput(user_prompt=case.question, context=case.context)
    build_start = perf_counter()
    case_scenario_payload = build_case_scenario_payload(
        scenario_name,
        prompt_input,
        disable_thinking=disable_thinking,
        resources=resources,
    )
    build_latency_s = perf_counter() - build_start
    chat_result = client.chat(
        model=model,
        messages=case_scenario_payload.messages,
        options={
            "temperature": temperature,
            "num_predict": num_predict,
        },
        keep_alive=keep_alive,
    )
    scenario_spec = get_scenario_spec(scenario_name)
    return CaseScenarioResult(
        case_id=case.case_id,
        benchmark=case.benchmark,
        scenario_name=scenario_name,
        analysis_group=scenario_spec.analysis_group,
        model=chat_result.model,
        question=case.question,
        context=case.context,
        task_type=case.task_type,
        source=case.source,
        metadata=case.metadata,
        instruction_profile=build_instruction_metadata(scenario_name),
        messages=case_scenario_payload.messages,
        response=chat_result.content,
        build_latency_s=build_latency_s,
        latency_s=chat_result.latency_s,
        total_latency_s=build_latency_s + chat_result.latency_s,
        prompt_eval_count=chat_result.prompt_eval_count,
        eval_count=chat_result.eval_count,
        done_reason=chat_result.done_reason,
        scenario_diagnostics=case_scenario_payload.diagnostics,
        runtime_snapshot=get_runtime_snapshot(),
    )


def run_experiment(
    cases: list[Case],
    *,
    scenario_names: list[str] | None = None,
    experiment_case_selection_seed: int | None = None,
    shared_resources: SharedExperimentResources | None = None,
    client: ChatClient | None = None,
    skip_pairs: set[tuple[str, str]] | None = None,
    continue_on_inference_error: bool = False,
    on_inference_error: Callable[[CaseScenarioExecutionError], None] | None = None,
    on_result: Callable[[CaseScenarioResult], None] | None = None,
) -> list[CaseScenarioResult]:
    """Run the configured scenario set over all selected benchmark cases."""

    runtime_config = load_runtime_config()
    experiment_config = load_experiment_config()
    client = client or build_chat_client(runtime_config)
    if runtime_config.llm_prewarm:
        client.warm_model(
            model=runtime_config.generator_model,
            keep_alive=runtime_config.llm_keep_alive,
        )

    selected_scenario_names = scenario_names or list(get_scenario_names())
    if shared_resources is None:
        shared_resources = prepare_experiment_resources(
            cases=cases,
            scenario_names=selected_scenario_names,
            client=client,
            runtime_config=runtime_config,
            experiment_config=experiment_config,
            experiment_case_selection_seed=experiment_case_selection_seed,
        )
    completed_pairs = skip_pairs or set()
    results: list[CaseScenarioResult] = []

    for case in cases:
        resources = shared_resources.build_case_resources(case=case)
        for scenario_name in selected_scenario_names:
            key = (case.case_id, scenario_name)
            if key in completed_pairs:
                continue
            try:
                result = run_case_scenario(
                    client=client,
                    model=runtime_config.generator_model,
                    scenario_name=scenario_name,
                    case=case,
                    disable_thinking=runtime_config.disable_thinking,
                    temperature=runtime_config.temperature,
                    num_predict=runtime_config.num_predict,
                    keep_alive=runtime_config.llm_keep_alive,
                    resources=resources,
                )
            except Exception as error:
                execution_error = CaseScenarioExecutionError(
                    case_id=case.case_id,
                    scenario_name=scenario_name,
                    model=runtime_config.generator_model,
                    error=error,
                )
                if continue_on_inference_error and isinstance(error, InferenceError):
                    if on_inference_error is not None:
                        on_inference_error(execution_error)
                    continue
                raise execution_error from error
            results.append(result)
            if on_result is not None:
                on_result(result)

    return results
