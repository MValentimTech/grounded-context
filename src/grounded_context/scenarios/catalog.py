"""Canonical catalog for all experiment scenarios."""

from __future__ import annotations

from functools import lru_cache

from grounded_context.scenarios.specs import (
    ContextStrategySpec,
    DuplicationSpec,
    InstructionReiterationSpec,
    ScenarioSpec,
)


_SUMMARY_VARIANT_NAMES = (
    "no_struct",
    "pre_struct",
    "post_struct",
    "pre_post_struct",
)
_SUMMARY_TARGET_RATIOS = (0.05, 0.10, 0.20)
_DISTRACTOR_LAYOUT_NAMES = (
    "mid",
    "top",
    "bottom",
    "top_and_mid",
    "mid_and_bottom",
)
_RETRIEVAL_SCENARIO_SPECS = (
    (
        "instruction_structured_semantic_retrieval_hard_chunks",
        "retrieval_standard",
        "semantic_hard_chunks",
        None,
    ),
    (
        "instruction_structured_hybrid_retrieval_hard_chunks",
        "retrieval_standard",
        "hybrid_hard_chunks",
        None,
    ),
    (
        "instruction_structured_semantic_retrieval_sentence_window_neighbors",
        "retrieval_standard",
        "semantic_sentence_window_neighbors",
        None,
    ),
    (
        "instruction_structured_hybrid_retrieval_sentence_window_neighbors",
        "retrieval_standard",
        "hybrid_sentence_window_neighbors",
        None,
    ),
    (
        "instruction_structured_semantic_logical_graph_retrieval_1_hop",
        "retrieval_logical_semantic_graph",
        "semantic_logical_graph_retrieval",
        1,
    ),
    (
        "instruction_structured_semantic_logical_graph_retrieval_2_hop",
        "retrieval_logical_semantic_graph",
        "semantic_logical_graph_retrieval",
        2,
    ),
    (
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_1_hop",
        "retrieval_logical_semantic_graph",
        "hybrid_semantic_logical_graph_retrieval",
        1,
    ),
    (
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_2_hop",
        "retrieval_logical_semantic_graph",
        "hybrid_semantic_logical_graph_retrieval",
        2,
    ),
)


def _plain_scenario(
    name: str,
    analysis_group: str,
    *,
    system_instruction_style: str,
    duplication: DuplicationSpec | None = None,
    reiteration: InstructionReiterationSpec | None = None,
) -> ScenarioSpec:
    """Build one plain-context scenario."""

    return ScenarioSpec(
        name=name,
        analysis_group=analysis_group,
        system_instruction_style=system_instruction_style,
        context_strategy=ContextStrategySpec(kind="plain"),
        duplication=duplication or DuplicationSpec(),
        reiteration=reiteration,
    )


def _no_context_scenario(
    name: str,
    analysis_group: str,
    *,
    system_instruction_style: str,
) -> ScenarioSpec:
    """Build one scenario without any context block."""

    return ScenarioSpec(
        name=name,
        analysis_group=analysis_group,
        system_instruction_style=system_instruction_style,
        context_strategy=ContextStrategySpec(kind="none"),
    )


def _distractor_scenario(
    name: str,
    analysis_group: str,
    *,
    distractor_level: str,
    layout: str,
    structured: bool,
) -> ScenarioSpec:
    """Build one distractor-heavy scenario."""

    return ScenarioSpec(
        name=name,
        analysis_group=analysis_group,
        system_instruction_style="structured",
        context_strategy=ContextStrategySpec(
            kind="distractors",
            distractor_level=distractor_level,
            layout=layout,
            structured=structured,
        ),
    )


def _summary_variant_name(summary_variant: str) -> str:
    """Return the public scenario-name fragment for one summary variant."""

    if summary_variant == "no_struct":
        return "no_structured"
    if summary_variant == "pre_struct":
        return "pre_structured"
    if summary_variant == "post_struct":
        return "post_structured"
    if summary_variant == "pre_post_struct":
        return "pre_and_post_structured"
    raise ValueError(f"Unknown summary variant: {summary_variant}")


def _summary_scenario(summary_variant: str, target_ratio: float) -> ScenarioSpec:
    """Build one global-summary scenario."""

    return ScenarioSpec(
        name=(
            "instruction_structured_global_summary_"
            f"{_summary_variant_name(summary_variant)}_comp_{int(round(target_ratio * 100)):02d}"
        ),
        analysis_group="summary_context",
        system_instruction_style="structured",
        context_strategy=ContextStrategySpec(
            kind="summary",
            summary_variant=summary_variant,
            summary_target_ratio=target_ratio,
        ),
    )


def _retrieval_scenario(
    name: str,
    analysis_group: str,
    retrieval_method: str,
    *,
    graph_max_hops: int | None = None,
) -> ScenarioSpec:
    """Build one retrieval-driven scenario."""

    return ScenarioSpec(
        name=name,
        analysis_group=analysis_group,
        system_instruction_style="structured",
        context_strategy=ContextStrategySpec(
            kind="retrieval",
            retrieval_method=retrieval_method,
            graph_max_hops=graph_max_hops,
        ),
    )


@lru_cache(maxsize=1)
def _build_scenarios() -> tuple[ScenarioSpec, ...]:
    control_scenarios = (
        _plain_scenario(
            "base_no_instruction",
            "controls",
            system_instruction_style="none",
        ),
        _no_context_scenario(
            "base_no_instruction_no_context",
            "controls",
            system_instruction_style="none",
        ),
    )
    instruction_scenarios = (
        _plain_scenario(
            "instruction_unstructured",
            "instruction_variants",
            system_instruction_style="unstructured",
        ),
        _plain_scenario(
            "instruction_structured",
            "instruction_variants",
            system_instruction_style="structured",
        ),
        _plain_scenario(
            "instruction_structured_partial_reiterated_on_bottom_user_prompt",
            "instruction_variants",
            system_instruction_style="structured",
            reiteration=InstructionReiterationSpec(
                instruction_style="partial",
                position="user_prompt_bottom",
            ),
        ),
        _plain_scenario(
            "instruction_structured_reiterated_on_top_context",
            "instruction_variants",
            system_instruction_style="structured",
            reiteration=InstructionReiterationSpec(
                instruction_style="structured",
                position="context_top",
            ),
        ),
        _plain_scenario(
            "instruction_structured_reiterated_on_bottom_context",
            "instruction_variants",
            system_instruction_style="structured",
            reiteration=InstructionReiterationSpec(
                instruction_style="structured",
                position="context_bottom",
            ),
        ),
        _plain_scenario(
            "instruction_structured_reiterated_on_bottom_user_prompt",
            "instruction_variants",
            system_instruction_style="structured",
            reiteration=InstructionReiterationSpec(
                instruction_style="structured",
                position="user_prompt_bottom",
            ),
        ),
    )
    duplication_scenarios = (
        _plain_scenario(
            "instruction_structured_instruction_duplication",
            "duplication_variants",
            system_instruction_style="structured",
            duplication=DuplicationSpec(system_repetitions=2),
        ),
        _plain_scenario(
            "instruction_structured_user_prompt_duplication",
            "duplication_variants",
            system_instruction_style="structured",
            duplication=DuplicationSpec(user_prompt_repetitions=2),
        ),
        _plain_scenario(
            "instruction_structured_context_duplication",
            "duplication_variants",
            system_instruction_style="structured",
            duplication=DuplicationSpec(context_repetitions=2),
        ),
        _plain_scenario(
            "instruction_structured_full_duplication",
            "duplication_variants",
            system_instruction_style="structured",
            duplication=DuplicationSpec(
                system_repetitions=2,
                context_repetitions=2,
                user_prompt_repetitions=2,
            ),
        ),
    )
    full_distractor_plain_scenarios = tuple(
        _distractor_scenario(
            f"instruction_structured_full_distractors_context_on_{layout}",
            "distractors_plain_context",
            distractor_level="full",
            layout=layout,
            structured=False,
        )
        for layout in _DISTRACTOR_LAYOUT_NAMES
    )
    distractor_plain_scenarios = (
        _distractor_scenario(
            "instruction_structured_moderate_distractors_context_on_mid",
            "distractors_plain_context",
            distractor_level="moderate",
            layout="mid",
            structured=False,
        ),
        *full_distractor_plain_scenarios,
    )
    distractor_structured_scenarios = tuple(
        _distractor_scenario(
            f"instruction_structured_full_distractors_context_structured_on_{layout}",
            "distractors_structured_context",
            distractor_level="full",
            layout=layout,
            structured=True,
        )
        for layout in _DISTRACTOR_LAYOUT_NAMES
    )
    summary_scenarios = tuple(
        _summary_scenario(summary_variant, target_ratio)
        for target_ratio in _SUMMARY_TARGET_RATIOS
        for summary_variant in _SUMMARY_VARIANT_NAMES
    )
    retrieval_scenarios = tuple(
        _retrieval_scenario(
            name,
            analysis_group,
            retrieval_method,
            graph_max_hops=graph_max_hops,
        )
        for name, analysis_group, retrieval_method, graph_max_hops in _RETRIEVAL_SCENARIO_SPECS
    )
    return (
        *control_scenarios,
        *instruction_scenarios,
        *duplication_scenarios,
        *distractor_plain_scenarios,
        *distractor_structured_scenarios,
        *summary_scenarios,
        *retrieval_scenarios,
    )


@lru_cache(maxsize=1)
def _build_scenario_names() -> tuple[str, ...]:
    return tuple(spec.name for spec in _build_scenarios())


@lru_cache(maxsize=1)
def _build_scenario_analysis_catalog() -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "scenario_name": spec.name,
            "analysis_group": spec.analysis_group,
        }
        for spec in _build_scenarios()
    )


@lru_cache(maxsize=1)
def _build_scenario_by_name() -> dict[str, ScenarioSpec]:
    return {spec.name: spec for spec in _build_scenarios()}


def get_scenario_spec(scenario_name: str) -> ScenarioSpec:
    """Return the declarative specification for one experiment scenario."""

    try:
        return _build_scenario_by_name()[scenario_name]
    except KeyError as exc:
        raise ValueError(f"Unknown experiment scenario: {scenario_name}") from exc


def get_scenario_names() -> tuple[str, ...]:
    """Return the ordered tuple of default experiment scenario names."""

    return _build_scenario_names()


def get_scenario_analysis_catalog() -> tuple[dict[str, str], ...]:
    """Return the compact analysis catalog used by scenario artifacts."""

    return _build_scenario_analysis_catalog()
