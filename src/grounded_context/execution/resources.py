"""Select cases and assemble the shared resource bundle for one run."""

from __future__ import annotations

import random
from dataclasses import dataclass, replace

from grounded_context.config.experiment import ExperimentConfig
from grounded_context.config.retrieval import load_retrieval_config
from grounded_context.config.runtime import RuntimeConfig
from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.retrieval import PreparedRetrievalCorpus
from grounded_context.context.scenarios.distractors import ContextSource
from grounded_context.context.structure import StructuredContextBlock
from grounded_context.execution.records import Case
from grounded_context.inference.shared import ChatClient
from grounded_context.scenarios.catalog import get_scenario_spec
from grounded_context.scenarios.resources import ScenarioResources

from .resource_preparation import (
    build_global_summary_artifact_specs,
    build_ordered_context_sources,
    prepare_global_summary_artifacts,
    prepare_retrieval_resources,
    prepare_structured_case_resources,
    resolve_provider_context_window_limit,
)
from .resource_validation import (
    build_case_scenario_validation_rows,
    build_resource_plan,
)


@dataclass(frozen=True)
class SharedExperimentResources:
    """Run-level resources reused across all cases in one experiment execution."""

    experiment_config: ExperimentConfig
    experiment_case_selection_seed: int | None
    provider_context_window_limit: int
    experiment_context_window_limit: int
    scenario_context_window_limit: int
    effective_context_window_limit: int
    prompt_budget_total: int
    max_case_context_tokens: int
    ordered_experiment_cases: tuple[Case, ...]
    ordered_context_sources: tuple[ContextSource, ...]
    structured_case_blocks: dict[str, tuple[StructuredContextBlock, ...]]
    structured_prepare_diagnostics: dict[str, dict[str, object]]
    corpus_order_diagnostics: dict[str, object]
    retrieval_corpora: dict[str, PreparedRetrievalCorpus]
    retrieval_prepare_diagnostics: dict[str, dict[str, object]]
    global_summary_artifacts: dict[str, dict[str, object]]
    case_scenario_validation_rows: tuple[dict[str, object], ...]
    resource_plan: dict[str, object]

    def build_case_resources(self, *, case: Case) -> ScenarioResources:
        """Build the per-case resource bundle consumed while rendering scenarios."""

        return ScenarioResources(
            case_id=case.case_id,
            ordered_context_sources=self.ordered_context_sources,
            structured_case_blocks=self.structured_case_blocks,
            structured_prepare_diagnostics=self.structured_prepare_diagnostics,
            corpus_order_diagnostics=self.corpus_order_diagnostics,
            retrieval_corpora=self.retrieval_corpora,
            retrieval_prepare_diagnostics=self.retrieval_prepare_diagnostics,
            global_summary_artifacts=self.global_summary_artifacts,
            moderate_noise_ratio=self.experiment_config.moderate_noise_ratio,
            provider_context_window_limit=self.provider_context_window_limit,
            experiment_context_window_limit=self.experiment_context_window_limit,
            scenario_context_window_limit=self.scenario_context_window_limit,
            effective_context_window_limit=self.effective_context_window_limit,
            prompt_budget_total=self.prompt_budget_total,
        )


def select_experiment_cases(
    cases: list[Case],
    *,
    limit: int | None,
    selection_seed: int,
) -> tuple[list[Case], int]:
    """Select and order experiment cases deterministically for one run."""

    selected_cases = list(cases)
    random.Random(selection_seed).shuffle(selected_cases)
    if limit is not None:
        selected_cases = selected_cases[:limit]
    return selected_cases, selection_seed


def prepare_experiment_resources(
    *,
    cases: list[Case],
    scenario_names: list[str],
    client: ChatClient,
    runtime_config: RuntimeConfig,
    experiment_config: ExperimentConfig,
    experiment_case_selection_seed: int | None = None,
    frozen_global_summary_artifacts: dict[str, dict[str, object]] | None = None,
) -> SharedExperimentResources:
    """Prepare run-level resources shared across all selected cases and scenarios."""

    ordered_experiment_cases = tuple(cases)
    scenario_specs = tuple(get_scenario_spec(name) for name in scenario_names)
    retrieval_specs = tuple(
        spec for spec in scenario_specs if spec.context_strategy.kind == "retrieval"
    )
    summary_artifact_specs = build_global_summary_artifact_specs(scenario_specs)

    experiment_context_window_limit = experiment_config.experiment_context_window_limit
    scenario_context_window_limit = experiment_context_window_limit
    provider_context_window_limit, provider_context_window_limit_source = (
        resolve_provider_context_window_limit(
            client=client,
            runtime_config=runtime_config,
            configured_limit=experiment_context_window_limit,
        )
    )
    effective_context_window_limit = min(
        experiment_context_window_limit,
        scenario_context_window_limit,
        provider_context_window_limit,
    )
    prompt_budget_total = max(
        0,
        effective_context_window_limit
        - runtime_config.num_predict
        - experiment_config.prompt_safety_margin_tokens,
    )

    ordered_context_sources, max_case_context_tokens = build_ordered_context_sources(
        ordered_experiment_cases
    )
    corpus_order_diagnostics = {
        "selection_seed": experiment_case_selection_seed,
        "case_count": len(ordered_experiment_cases),
        "case_ids": [case.case_id for case in ordered_experiment_cases],
    }

    retrieval_config = load_retrieval_config()
    structuring_config = load_structuring_config()
    structured_case_blocks, structured_prepare_diagnostics = (
        prepare_structured_case_resources(
            cases=ordered_experiment_cases,
            structuring_config=structuring_config,
            scenario_specs=scenario_specs,
        )
    )
    retrieval_corpora, retrieval_prepare_diagnostics = prepare_retrieval_resources(
        retrieval_specs=retrieval_specs,
        summary_artifact_specs=summary_artifact_specs,
        retrieval_config=retrieval_config,
        ordered_context_sources=ordered_context_sources,
        default_sentence_parser_backend=structuring_config.sentence_parser_backend,
    )
    global_summary_artifacts = prepare_global_summary_artifacts(
        summary_artifact_specs=summary_artifact_specs,
        ordered_context_sources=ordered_context_sources,
        retrieval_corpora=retrieval_corpora,
        default_sentence_parser_backend=structuring_config.sentence_parser_backend,
        frozen_global_summary_artifacts=frozen_global_summary_artifacts,
        client=client,
        runtime_config=runtime_config,
    )

    provisional_resources = SharedExperimentResources(
        experiment_config=experiment_config,
        experiment_case_selection_seed=experiment_case_selection_seed,
        provider_context_window_limit=provider_context_window_limit,
        experiment_context_window_limit=experiment_context_window_limit,
        scenario_context_window_limit=scenario_context_window_limit,
        effective_context_window_limit=effective_context_window_limit,
        prompt_budget_total=prompt_budget_total,
        max_case_context_tokens=max_case_context_tokens,
        ordered_experiment_cases=ordered_experiment_cases,
        ordered_context_sources=ordered_context_sources,
        structured_case_blocks=structured_case_blocks,
        structured_prepare_diagnostics=structured_prepare_diagnostics,
        corpus_order_diagnostics=corpus_order_diagnostics,
        retrieval_corpora=retrieval_corpora,
        retrieval_prepare_diagnostics=retrieval_prepare_diagnostics,
        global_summary_artifacts=global_summary_artifacts,
        case_scenario_validation_rows=(),
        resource_plan={},
    )

    case_scenario_validation_rows, overflow_rows = build_case_scenario_validation_rows(
        cases=ordered_experiment_cases,
        scenario_names=scenario_names,
        runtime_config=runtime_config,
        shared_resources=provisional_resources,
    )
    if overflow_rows:
        first_overflow = overflow_rows[0]
        raise ValueError(
            "One or more preflight scenarios exceed the effective prompt budget. "
            f"First overflow: reference_case={first_overflow.get('reference_case_id')} "
            f"scenario={first_overflow['scenario_name']} "
            f"estimated_prompt_tokens={first_overflow['estimated_prompt_tokens']} "
            f"prompt_budget_total={first_overflow['prompt_budget_total']} "
            f"estimated_total_with_reserved_output={first_overflow['estimated_total_with_reserved_output']} "
            f"effective_context_window_limit={first_overflow['effective_context_window_limit']}"
        )

    resource_plan = build_resource_plan(
        cases=ordered_experiment_cases,
        experiment_case_selection_seed=experiment_case_selection_seed,
        provider_context_window_limit=provider_context_window_limit,
        provider_context_window_limit_source=provider_context_window_limit_source,
        experiment_context_window_limit=experiment_context_window_limit,
        scenario_context_window_limit=scenario_context_window_limit,
        effective_context_window_limit=effective_context_window_limit,
        prompt_budget_total=prompt_budget_total,
        experiment_random_seed=experiment_config.experiment_random_seed,
        max_case_context_tokens=max_case_context_tokens,
        corpus_order_diagnostics=corpus_order_diagnostics,
        structured_prepare_diagnostics=structured_prepare_diagnostics,
        retrieval_prepare_diagnostics=retrieval_prepare_diagnostics,
        global_summary_artifacts=global_summary_artifacts,
        case_scenario_validation_rows=case_scenario_validation_rows,
    )
    return replace(
        provisional_resources,
        case_scenario_validation_rows=case_scenario_validation_rows,
        resource_plan=resource_plan,
    )
