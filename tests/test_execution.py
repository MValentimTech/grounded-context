from grounded_context.config.experiment import ExperimentConfig
from grounded_context.config.runtime import RuntimeConfig
from grounded_context.execution.experiment import (
    CaseScenarioExecutionError,
    run_experiment,
)
from grounded_context.execution.records import Case
from grounded_context.execution.resources import (
    prepare_experiment_resources,
)
from grounded_context.inference.shared import InferenceError
from grounded_context.inference.shared import ModelInfo


class _FakeClient:
    def show_model(self, model: str) -> ModelInfo:
        return ModelInfo(model=model, context_window=4096, raw={})

    def chat(self, **kwargs):
        raise NotImplementedError

    def warm_model(self, **kwargs) -> None:
        return None


class _FailingClient(_FakeClient):
    def chat(self, **kwargs):
        raise InferenceError("synthetic generation failure")


def _cases() -> list[Case]:
    return [
        Case(case_id="case-1", question="Q1", context="Useful context A."),
        Case(case_id="case-2", question="Q2", context="Useful context B."),
        Case(case_id="case-3", question="Q3", context="Useful context C."),
    ]


def test_prepare_experiment_resources_uses_one_ordered_experiment_corpus() -> None:
    cases = _cases()
    shared_resources = prepare_experiment_resources(
        cases=cases,
        scenario_names=["instruction_structured_full_distractors_context_on_mid"],
        client=_FakeClient(),
        runtime_config=RuntimeConfig(num_predict=128),
        experiment_config=ExperimentConfig(
            experiment_context_window_limit=4096,
            prompt_safety_margin_tokens=128,
            experiment_random_seed=314159,
        ),
        experiment_case_selection_seed=271828,
    )

    ordered_case_ids = [
        source.case_id for source in shared_resources.ordered_context_sources
    ]

    assert ordered_case_ids == [case.case_id for case in cases]
    assert shared_resources.corpus_order_diagnostics["selection_seed"] == 271828
    assert shared_resources.resource_plan["seeds"]["master_seed"] == 314159
    assert (
        shared_resources.resource_plan["seeds"]["experiment_case_selection_seed"]
        == 271828
    )
    assert shared_resources.resource_plan["validation"]["max_system_message_tokens"] > 0
    assert shared_resources.case_scenario_validation_rows
    assert all(
        "system_message_tokens" in row
        and "estimated_total_with_reserved_output" in row
        for row in shared_resources.case_scenario_validation_rows
    )


def test_prepare_experiment_resources_builds_global_summary_from_experiment_corpus() -> None:
    cases = _cases()
    from grounded_context.execution import resource_preparation

    original_builder = resource_preparation.build_global_summary_with_diagnostics
    resource_preparation.build_global_summary_with_diagnostics = (
        lambda *args, **kwargs: (
            "Compressed global summary.",
            {"source_case_ids": [case.case_id for case in cases]},
        )
    )
    try:
        shared_resources = prepare_experiment_resources(
            cases=cases,
            scenario_names=[
                "instruction_structured_global_summary_no_structured_comp_05"
            ],
            client=_FakeClient(),
            runtime_config=RuntimeConfig(num_predict=128),
            experiment_config=ExperimentConfig(
                experiment_context_window_limit=4096,
                prompt_safety_margin_tokens=128,
                experiment_random_seed=314159,
            ),
            experiment_case_selection_seed=271828,
        )
    finally:
        resource_preparation.build_global_summary_with_diagnostics = original_builder

    case_resources = shared_resources.build_case_resources(case=cases[0])

    assert "no_struct_comp_05" in shared_resources.global_summary_artifacts
    assert (
        shared_resources.global_summary_artifacts["no_struct_comp_05"]["diagnostics"][
            "source_case_ids"
        ]
        == [case.case_id for case in cases]
    )
    assert case_resources.global_summary_artifacts["no_struct_comp_05"]["summary_text"] == (
        "Compressed global summary."
    )
    assert (
        case_resources.ordered_context_sources == shared_resources.ordered_context_sources
    )


def test_run_experiment_wraps_case_scenario_failures_with_context() -> None:
    cases = _cases()[:1]
    shared_resources = prepare_experiment_resources(
        cases=cases,
        scenario_names=["instruction_structured"],
        client=_FakeClient(),
        runtime_config=RuntimeConfig(num_predict=128),
        experiment_config=ExperimentConfig(
            experiment_context_window_limit=4096,
            prompt_safety_margin_tokens=128,
            experiment_random_seed=314159,
        ),
        experiment_case_selection_seed=271828,
    )

    try:
        run_experiment(
            cases,
            scenario_names=["instruction_structured"],
            shared_resources=shared_resources,
            client=_FailingClient(),
        )
        raise AssertionError("Expected CaseScenarioExecutionError.")
    except CaseScenarioExecutionError as error:
        assert error.case_id == "case-1"
        assert error.scenario_name == "instruction_structured"
        assert error.error_type == "InferenceError"
        assert "synthetic generation failure" in error.error_message
