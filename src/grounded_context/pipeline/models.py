"""Core dataclasses shared by the experiment pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PromptCase:
    """One benchmark case used to generate all scenario variants."""

    case_id: str
    question: str
    context: str | None = None
    benchmark: str = "manual"
    task_type: str | None = None
    source: str | None = None
    source_id: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptRunResult:
    """One generated answer plus metadata for a single case/variant pair."""

    case_id: str
    benchmark: str
    prompt_name: str
    variant_family: str
    model: str
    question: str
    context: str | None
    task_type: str | None
    source: str | None
    source_id: str | None
    metadata: dict[str, object]
    instruction_profile: dict[str, object]
    messages: list[dict[str, str]]
    response: str
    build_latency_s: float
    latency_s: float
    total_latency_s: float
    prompt_eval_count: int | None
    eval_count: int | None
    done_reason: str | None
    variant_diagnostics: dict[str, object]
    runtime_snapshot: dict[str, object]
