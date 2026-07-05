"""Load cases and runtime metadata for the experiment entrypoints."""

from __future__ import annotations

from pathlib import Path

from grounded_context.artifacts.io import (
    load_cases,
)
from grounded_context.datasets.prepared_subsets import load_prepared_subset_metadata
from grounded_context.execution.records import Case
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.inference.shared import ChatClient, InferenceError
from grounded_context.config.runtime import RuntimeConfig
from grounded_context.scenarios.catalog import get_scenario_names


def _display_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(path)


def safe_model_info(client: ChatClient, model: str) -> dict[str, object] | None:
    """Return lightweight model metadata when the active backend can provide it."""

    try:
        model_info = client.show_model(model)
    except InferenceError:
        return None
    return {
        "context_window": model_info.context_window,
        "raw": model_info.raw,
    }


def safe_runtime_model_info(
    *,
    runtime_config: RuntimeConfig,
    provider: str,
    model: str,
    reuse_client: ChatClient | None = None,
) -> dict[str, object] | None:
    """Return model metadata for one provider/model pair without leaking backend logic."""

    client = (
        reuse_client
        if reuse_client is not None and provider == runtime_config.llm_provider
        else build_chat_client(
            runtime_config,
            provider=provider,
            timeout_s=runtime_config.request_timeout_s,
        )
    )
    return safe_model_info(client, model)


def resolve_selected_scenario_names(selected_scenarios: list[str] | None) -> list[str]:
    """Return the requested scenarios or the default experiment catalog."""

    return list(selected_scenarios or get_scenario_names())


def load_filtered_experiment_cases(
    *,
    input_file: str,
    rag_refinement_cases_file: str | None,
) -> list[Case]:
    """Load the benchmark cases after removing any refinement-reserved case IDs."""

    cases = load_cases(input_file)
    if rag_refinement_cases_file is not None:
        excluded_case_ids = {
            case.case_id for case in load_cases(rag_refinement_cases_file)
        }
        cases = [case for case in cases if case.case_id not in excluded_case_ids]
    if not cases:
        raise SystemExit("No benchmark cases were loaded.")
    return cases


def describe_rag_refinement_subset(
    rag_refinement_cases_file: str | None,
) -> dict[str, object] | None:
    """Describe the refinement subset consumed by one experiment run."""

    if rag_refinement_cases_file is None:
        return None

    subset_path = Path(rag_refinement_cases_file)
    metadata = load_prepared_subset_metadata(subset_path) or {}
    return {
        "rag_refinement_subset_file": _display_relative_path(subset_path),
        "rag_refinement_subset_selection_seed": metadata.get("selection_seed"),
    }
