from types import SimpleNamespace

from grounded_context.pipeline.models import PromptCase
from grounded_context.pipeline.runner import (
    _resolve_model_context_window,
    _select_distractor_pool_cases,
)
from grounded_context.runtime.config import RuntimeConfig


def test_resolve_model_context_window_respects_configured_cap() -> None:
    client = SimpleNamespace(show_model=lambda _model: SimpleNamespace(context_window=40960))
    config = RuntimeConfig(model_context_window=4096)

    resolved = _resolve_model_context_window(client=client, config=config)

    assert resolved == 4096


def test_select_distractor_pool_cases_stops_after_budget_coverage() -> None:
    cases = [
        PromptCase(
            case_id=f"case-{index}",
            question="Q",
            context="passage 1: " + ("token " * 220),
        )
        for index in range(1, 20)
    ]

    selected = _select_distractor_pool_cases(
        cases=cases,
        prompt_budget_total=3392,
        full_noise_target_tokens=2400,
    )

    assert 12 <= len(selected) < len(cases)
