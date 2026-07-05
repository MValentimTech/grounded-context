"""Scenario dataclasses plus summary-variant lookup rules used across the catalog."""

from __future__ import annotations

from dataclasses import dataclass, field


_SUMMARY_SOURCE_VARIANT_BY_SUMMARY_VARIANT = {
    "no_struct": "no_struct",
    "post_struct": "no_struct",
    "pre_struct": "pre_struct",
    "pre_post_struct": "pre_struct",
}


@dataclass(frozen=True)
class DuplicationSpec:
    """How many times each major prompt block should appear."""

    system_repetitions: int = 1
    context_repetitions: int = 1
    user_prompt_repetitions: int = 1


@dataclass(frozen=True)
class InstructionReiterationSpec:
    """Optional reiterated instruction block inserted into the USER message."""

    instruction_style: str
    position: str


@dataclass(frozen=True)
class ContextStrategySpec:
    """How contextual evidence should be prepared for one experiment scenario."""

    kind: str
    distractor_level: str | None = None
    layout: str | None = None
    structured: bool = False
    retrieval_method: str | None = None
    sentence_parser_backend: str | None = None
    graph_max_hops: int | None = None
    summary_variant: str | None = None
    summary_target_ratio: float | None = None


@dataclass(frozen=True)
class ScenarioSpec:
    """Declarative definition for one experiment scenario."""

    name: str
    analysis_group: str
    system_instruction_style: str
    context_strategy: ContextStrategySpec
    duplication: DuplicationSpec = field(default_factory=DuplicationSpec)
    reiteration: InstructionReiterationSpec | None = None


def build_summary_artifact_key(summary_variant: str, target_ratio: float) -> str:
    """Return the storage key for one reusable global-summary artifact."""

    return f"{summary_variant}_comp_{int(round(target_ratio * 100)):02d}"


def resolve_summary_source_variant(summary_variant: str) -> str:
    """Return the base summary variant used to derive one summary artifact."""

    return _SUMMARY_SOURCE_VARIANT_BY_SUMMARY_VARIANT[summary_variant]


def resolve_scenario_sentence_parser_backend(
    strategy: ContextStrategySpec,
    *,
    default_backend: str,
) -> str:
    """Resolve the sentence parser backend used by one retrieval scenario."""

    return strategy.sentence_parser_backend or default_backend
