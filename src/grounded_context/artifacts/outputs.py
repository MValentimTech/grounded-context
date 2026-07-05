"""Write run manifests, inventories, and summary artifacts."""

from __future__ import annotations

import json
import platform
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

from grounded_context.artifacts.io import (
    write_cases_jsonl,
    write_json,
    write_jsonl,
    write_results_jsonl,
)
from grounded_context.execution.records import Case, CaseScenarioResult
from grounded_context.scenarios.catalog import (
    get_scenario_analysis_catalog,
    get_scenario_names,
)


_EXPERIMENT_ARTIFACT_PATHS = (
    ("resource_preparation", "resource_preparation.json"),
    ("responses_file", "responses.jsonl"),
    ("checkpoint_file", "checkpoint.json"),
    ("run_manifest", "run.json"),
    ("scenario_catalog", "scenario_catalog.json"),
    ("execution_config", "execution_config.json"),
    ("experiment_cases_file", "experiment_cases.jsonl"),
    ("experiment_case_order", "experiment_case_order.json"),
    ("case_scenario_context_validation", "case_scenario_context_validation.jsonl"),
    ("global_summary_artifacts", "global_summary_artifacts.json"),
    ("resource_plan", "resource_plan.json"),
    ("response_intrinsic_metrics_file", "response_intrinsic_metrics.jsonl"),
    ("response_intrinsic_metrics_summary", "response_intrinsic_metrics_summary.json"),
    ("judge_a_file", "evaluation/judges/judge_a.jsonl"),
    ("judge_b_file", "evaluation/judges/judge_b.jsonl"),
    ("judge_consensus_file", "evaluation/judges/judge_consensus.jsonl"),
    ("judge_summary", "evaluation/judges/judge_summary.json"),
    ("human_audit_sample", "evaluation/human_audit/human_audit_sample.jsonl"),
    ("human_audit_sampling", "evaluation/human_audit/human_audit_sampling.json"),
    ("human_audit_workbook", "evaluation/human_audit/human_audit_workbook.xlsx"),
    ("human_audit_filled", "evaluation/human_audit/human_audit_filled.jsonl"),
    (
        "human_audit_vs_judges_summary",
        "evaluation/human_audit/human_audit_vs_judges_summary.json",
    ),
    ("statistical_summary", "analysis/statistical_summary.json"),
    ("statistical_markdown", "analysis/statistical_summary.md"),
    ("statistical_tables_dir", "analysis/tables_statistics"),
    ("statistical_figures_dir", "analysis/figures_statistics"),
)
_EXPERIMENT_SECTION_PATHS = (
    ("resource_preparation", "resource_preparation.json"),
    ("run", "run.json"),
    ("response_intrinsic_metrics", "response_intrinsic_metrics_summary.json"),
    ("judges", "evaluation/judges/judge_summary.json"),
    ("human_audit", "evaluation/human_audit/human_audit_vs_judges_summary.json"),
    ("statistical_analysis", "analysis/statistical_summary.json"),
)


def _resolve_selected_scenario_names(
    selected_scenarios: list[str] | None,
) -> list[str]:
    return selected_scenarios or list(get_scenario_names())


def _read_json_if_exists(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _build_experiment_artifact_index(run_dir: Path) -> dict[str, str]:
    return {
        artifact_name: str(run_dir / relative_path)
        for artifact_name, relative_path in _EXPERIMENT_ARTIFACT_PATHS
    }


def _load_experiment_summary_sections(
    run_dir: Path,
) -> tuple[dict[str, bool], dict[str, dict[str, object] | None]]:
    sections = {
        section_name: _read_json_if_exists(run_dir / relative_path)
        for section_name, relative_path in _EXPERIMENT_SECTION_PATHS
    }
    available_sections = {
        section_name: section_payload is not None
        for section_name, section_payload in sections.items()
    }
    return available_sections, sections


def _parse_model_tag(model_name: str) -> str | None:
    if ":" not in model_name:
        return None
    return model_name.rsplit(":", maxsplit=1)[-1] or None


def _infer_quantization(
    model_name: str,
    model_info: dict[str, object] | None,
) -> str | None:
    model_tag = _parse_model_tag(model_name)
    if model_tag and re.fullmatch(r"Q\d+_[A-Z0-9_]+", model_tag):
        return model_tag
    if model_info:
        raw = model_info.get("raw", model_info)
        details = raw.get("details") if isinstance(raw, dict) else None
        if isinstance(details, dict):
            quantization = details.get("quantization_level") or details.get("quantization")
            if isinstance(quantization, str) and quantization.strip():
                return quantization.strip()
    return None


def _build_model_descriptor(
    *,
    config: dict[str, object],
    model_info: dict[str, object] | None,
) -> dict[str, object]:
    model_name = str(config.get("model") or "")
    resolved_num_ctx = config.get("num_ctx")
    if model_info and model_info.get("context_window") is not None:
        resolved_num_ctx = model_info.get("context_window")
    return {
        "provider": config.get("provider"),
        "model": model_name,
        "model_tag": _parse_model_tag(model_name),
        "quantization": _infer_quantization(model_name, model_info),
        "temperature": config.get("temperature"),
        "top_p": config.get("top_p"),
        "top_k": config.get("top_k"),
        "num_ctx": resolved_num_ctx,
        "num_predict": config.get("num_predict"),
        "seed": config.get("seed"),
        "timeout_s": config.get("timeout_s"),
        "keep_alive": config.get("keep_alive"),
        "disable_thinking": config.get("disable_thinking"),
        "base_url": config.get("base_url"),
        "raw_model_info": model_info,
    }


def _summarize_result_group(group: list[CaseScenarioResult]) -> dict[str, object]:
    return {
        "row_count": len(group),
        "build_latency_s": summarize_metric([result.build_latency_s for result in group]),
        "model_latency_s": summarize_metric([result.latency_s for result in group]),
        "total_latency_s": summarize_metric([result.total_latency_s for result in group]),
    }


def summarize_metric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": min(values), "mean": mean(values), "max": max(values)}


def build_run_manifest(
    *,
    results: list[CaseScenarioResult],
    input_file: str,
    results_file: str | Path,
    selected_scenarios: list[str] | None,
    case_count: int,
    elapsed_s: float,
) -> dict[str, object]:
    selected_scenario_names = _resolve_selected_scenario_names(selected_scenarios)
    by_scenario: dict[str, list[CaseScenarioResult]] = {}
    by_analysis_group: dict[str, list[CaseScenarioResult]] = {}

    for result in results:
        by_scenario.setdefault(result.scenario_name, []).append(result)
        by_analysis_group.setdefault(result.analysis_group, []).append(result)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": input_file,
        "results_file": str(results_file),
        "case_count": case_count,
        "scenario_names": selected_scenario_names,
        "scenario_count": len(selected_scenario_names),
        "row_count": len(results),
        "elapsed_s": elapsed_s,
        "build_latency_s": summarize_metric([result.build_latency_s for result in results]),
        "model_latency_s": summarize_metric([result.latency_s for result in results]),
        "total_case_latency_s": summarize_metric(
            [result.total_latency_s for result in results]
        ),
        "by_scenario": {
            scenario_name: _summarize_result_group(group)
            for scenario_name, group in sorted(by_scenario.items())
        },
        "by_analysis_group": {
            analysis_group: _summarize_result_group(group)
            for analysis_group, group in sorted(by_analysis_group.items())
        },
        "runtime_snapshot": results[0].runtime_snapshot if results else {},
    }


def build_experiment_summary(run_dir: str | Path) -> dict[str, object]:
    """Collect the main run artifacts into one summary payload."""

    run_dir = Path(run_dir)
    available_sections, sections = _load_experiment_summary_sections(run_dir)

    return {
        "run_dir": str(run_dir),
        "artifacts": _build_experiment_artifact_index(run_dir),
        "available_sections": available_sections,
        **sections,
    }


def write_run_artifacts(
    *,
    results: list[CaseScenarioResult],
    run_dir: str | Path,
    output_path: str | Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    case_count: int,
    elapsed_s: float,
) -> dict[str, object]:
    run_dir = Path(run_dir)
    output_path = Path(output_path)
    write_results_jsonl(results, output_path)
    manifest = build_run_manifest(
        results=results,
        input_file=input_file,
        results_file=output_path,
        selected_scenarios=selected_scenarios,
        case_count=case_count,
        elapsed_s=elapsed_s,
    )
    write_json(manifest, run_dir / "run.json")
    return manifest


def write_resource_preparation_summary(
    *,
    run_dir: str | Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    case_count: int,
    elapsed_s: float,
    structured_case_count: int,
    retrieval_corpus_count: int,
    global_summary_artifact_count: int,
) -> Path:
    """Write the summary artifact for one preparation-only execution."""

    run_dir = Path(run_dir)
    output_path = run_dir / "resource_preparation.json"
    selected_scenario_names = _resolve_selected_scenario_names(selected_scenarios)
    write_json(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "stage": "resource_preparation_only",
            "input_file": input_file,
            "case_count": case_count,
            "scenario_names": selected_scenario_names,
            "scenario_count": len(selected_scenario_names),
            "elapsed_s": elapsed_s,
            "structured_case_count": structured_case_count,
            "retrieval_corpus_count": retrieval_corpus_count,
            "global_summary_artifact_count": global_summary_artifact_count,
        },
        output_path,
    )
    return output_path


def write_run_case_inputs(
    *,
    run_dir: str | Path,
    experiment_cases: list[Case],
    experiment_case_selection_seed: int | None,
    case_scenario_validation_rows: list[dict[str, object]] | tuple[dict[str, object], ...],
    global_summary_artifacts: dict[str, dict[str, object]],
    resource_plan: dict[str, object],
) -> None:
    """Persist the frozen case inputs and resource diagnostics for one run."""

    run_dir = Path(run_dir)
    write_cases_jsonl(experiment_cases, run_dir / "experiment_cases.jsonl")
    write_json(
        {
            "selection_seed": experiment_case_selection_seed,
            "case_count": len(experiment_cases),
            "case_ids": [case.case_id for case in experiment_cases],
        },
        run_dir / "experiment_case_order.json",
    )
    write_jsonl(
        list(case_scenario_validation_rows),
        run_dir / "case_scenario_context_validation.jsonl",
    )
    if global_summary_artifacts:
        write_json(
            {"artifacts": global_summary_artifacts},
            run_dir / "global_summary_artifacts.json",
        )
    write_json(resource_plan, run_dir / "resource_plan.json")


def write_scenario_catalog(
    *,
    run_dir: str | Path,
    selected_scenarios: list[str] | None = None,
) -> Path:
    run_dir = Path(run_dir)
    selected = set(_resolve_selected_scenario_names(selected_scenarios))
    catalog = [
        entry
        for entry in get_scenario_analysis_catalog()
        if entry["scenario_name"] in selected
    ]
    output_path = run_dir / "scenario_catalog.json"
    write_json(
        {"scenario_count": len(catalog), "scenarios": catalog},
        output_path,
    )
    return output_path


def write_execution_config(
    *,
    run_dir: str | Path,
    input_file: str,
    selected_scenarios: list[str] | None,
    generator_config: dict[str, object],
    summary_config: dict[str, object] | None = None,
    experiment_settings: dict[str, object] | None = None,
    generator_model_info: dict[str, object] | None = None,
    summary_model_info: dict[str, object] | None = None,
    judge_configs: list[dict[str, object]] | None = None,
    semantic_runtime: dict[str, object] | None = None,
) -> Path:
    run_dir = Path(run_dir)
    output_path = run_dir / "execution_config.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": input_file,
        "selected_scenarios": _resolve_selected_scenario_names(selected_scenarios),
        "experiment": experiment_settings or {},
        "generator": _build_model_descriptor(
            config=generator_config,
            model_info=generator_model_info,
        ),
        "summary": (
            _build_model_descriptor(
                config=summary_config,
                model_info=summary_model_info,
            )
            if summary_config is not None
            else None
        ),
        "judges": [
            _build_model_descriptor(
                config=judge_config,
                model_info=judge_config.get("model_info"),
            )
            for judge_config in (judge_configs or [])
        ],
        "environment": {
            "framework": str(generator_config.get("provider") or "ollama"),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "semantic_runtime": semantic_runtime or {},
        },
    }
    write_json(payload, output_path)
    return output_path


def summarize_experiment_directory(
    run_dir: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Rebuild experiment_summary.json from the current run directory."""

    run_dir = Path(run_dir)
    resolved_output = (
        Path(output_path) if output_path else run_dir / "experiment_summary.json"
    )
    summary = build_experiment_summary(run_dir)
    write_json(summary, resolved_output)
    return resolved_output
