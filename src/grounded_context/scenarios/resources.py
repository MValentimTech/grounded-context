"""Shared resource bundles consumed while rendering one case/scenario pair."""

from __future__ import annotations

from dataclasses import dataclass, field

from grounded_context.config.experiment import DEFAULT_MODERATE_NOISE_RATIO
from grounded_context.context.retrieval import PreparedRetrievalCorpus
from grounded_context.context.scenarios.distractors import ContextSource
from grounded_context.context.structure import StructuredContextBlock


@dataclass(frozen=True)
class ScenarioResources:
    """Per-case resources reused across all selected scenarios in one run."""

    case_id: str | None = None
    ordered_context_sources: tuple[ContextSource, ...] = ()
    structured_case_blocks: dict[str, tuple[StructuredContextBlock, ...]] = field(
        default_factory=dict
    )
    structured_prepare_diagnostics: dict[str, dict[str, object]] = field(
        default_factory=dict
    )
    corpus_order_diagnostics: dict[str, object] = field(default_factory=dict)
    retrieval_corpora: dict[str, PreparedRetrievalCorpus] = field(default_factory=dict)
    retrieval_prepare_diagnostics: dict[str, dict[str, object]] = field(
        default_factory=dict
    )
    global_summary_artifacts: dict[str, dict[str, object]] = field(default_factory=dict)
    moderate_noise_ratio: float = DEFAULT_MODERATE_NOISE_RATIO
    provider_context_window_limit: int | None = None
    experiment_context_window_limit: int | None = None
    scenario_context_window_limit: int | None = None
    effective_context_window_limit: int | None = None
    prompt_budget_total: int | None = None
