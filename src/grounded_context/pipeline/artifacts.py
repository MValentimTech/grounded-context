"""Helpers for writing and organizing experiment run artifacts."""

from __future__ import annotations

import json
import platform
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean

from grounded_context.prompts.variants import (
    get_prompt_variant_family,
    list_prompt_variant_catalog,
    list_prompt_variants,
)
from grounded_context.pipeline.io import write_results_jsonl
from grounded_context.pipeline.models import PromptRunResult


DEFAULT_RESULTS_DIR = Path("experiment_results")


def resolve_run_paths(
    *,
    output_file: str | None = None,
    output_dir: str | None = None,
) -> tuple[Path, Path]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if output_file:
        output_path = Path(output_file)
        if output_path.parent == DEFAULT_RESULTS_DIR:
            run_dir = DEFAULT_RESULTS_DIR / output_path.stem
            output_path = run_dir / output_path.name
        else:
            run_dir = output_path.parent
    elif output_dir:
        run_dir = Path(output_dir)
        output_path = run_dir / "responses.jsonl"
    else:
        run_dir = DEFAULT_RESULTS_DIR / timestamp
        output_path = run_dir / "responses.jsonl"
    return run_dir, output_path


def write_run_artifacts(
    *,
    results: list[PromptRunResult],
    run_dir: str | Path,
    output_path: str | Path,
    input_file: str,
    selected_variants: list[str] | None,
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
        selected_variants=selected_variants,
        case_count=case_count,
        elapsed_s=elapsed_s,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_checkpoint_payload(
    *,
    run_dir: str | Path,
    input_file: str,
    selected_variants: list[str] | None,
    case_count: int,
    rows_written: int,
    wall_elapsed_s: float,
    status: str,
    last_case_id: str | None = None,
    last_prompt_name: str | None = None,
    started_at: str | None = None,
) -> dict[str, object]:
    return {
        "run_dir": str(Path(run_dir)),
        "input_file": input_file,
        "selected_variants": selected_variants or list(list_prompt_variants()),
        "case_count": case_count,
        "rows_written": rows_written,
        "wall_elapsed_s": wall_elapsed_s,
        "status": status,
        "started_at": started_at,
        "last_write_at": datetime.now().isoformat(timespec="seconds"),
        "last_case_id": last_case_id,
        "last_prompt_name": last_prompt_name,
    }


def write_checkpoint(payload: dict[str, object], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return path


def write_scenario_catalog(
    *,
    run_dir: str | Path,
    selected_variants: list[str] | None = None,
) -> Path:
    run_dir = Path(run_dir)
    selected = set(selected_variants or list_prompt_variants())
    catalog = [
        entry
        for entry in list_prompt_variant_catalog()
        if entry["variant_name"] in selected
    ]
    output_path = run_dir / "scenario_catalog.json"
    output_path.write_text(
        json.dumps({"scenario_count": len(catalog), "scenarios": catalog}, indent=2, ensure_ascii=True)
        + "\n",
        encoding="utf-8",
    )
    return output_path


def write_execution_config(
    *,
    run_dir: str | Path,
    input_file: str,
    selected_variants: list[str] | None,
    generator_config: dict[str, object],
    generator_model_info: dict[str, object] | None = None,
    judge_configs: list[dict[str, object]] | None = None,
    semantic_runtime: dict[str, object] | None = None,
) -> Path:
    run_dir = Path(run_dir)
    output_path = run_dir / "execution_config.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": input_file,
        "selected_variants": selected_variants or list(list_prompt_variants()),
        "generator": _build_model_descriptor(
            config=generator_config,
            model_info=generator_model_info,
        ),
        "judges": [
            _build_model_descriptor(config=judge_config, model_info=judge_config.get("model_info"))
            for judge_config in (judge_configs or [])
        ],
        "environment": {
            "framework": str(generator_config.get("provider") or "ollama"),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "semantic_runtime": semantic_runtime or {},
        },
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def write_canonical_examples(
    *,
    run_dir: str | Path,
    results: list[PromptRunResult],
) -> Path:
    run_dir = Path(run_dir)
    examples_dir = run_dir / "examples"
    examples_dir.mkdir(parents=True, exist_ok=True)

    if not results:
        return examples_dir

    _write_prompt_example_if_present(
        examples_dir / "prompt_base.json",
        _first_result_for_variant(results, "base_no_system"),
    )
    _write_prompt_example_if_present(
        examples_dir / "prompt_system_unstructured.json",
        _first_result_for_variant(results, "system_unstructured"),
    )
    _write_prompt_example_if_present(
        examples_dir / "prompt_system_structured.json",
        _first_result_for_variant(results, "system_structured"),
    )

    first_context = next(
        (result.context for result in results if result.context and result.context.strip()),
        None,
    )
    if first_context:
        (examples_dir / "context_flat.txt").write_text(
            first_context.strip() + "\n",
            encoding="utf-8",
        )

    structured_example = _first_result_for_variant(
        results,
        "system_structured_full_distractors_context_structured_on_mid",
    )
    if structured_example is not None:
        (examples_dir / "context_structured_example.txt").write_text(
            structured_example.messages[-1]["content"].strip() + "\n",
            encoding="utf-8",
        )

    graph_example = _first_result_for_variant(
        results,
        "system_structured_hybrid_semantic_logical_graph_retrieval",
    )
    if graph_example is not None:
        _write_json(
            examples_dir / "graph_retrieval_example.json",
            {
                "case_id": graph_example.case_id,
                "prompt_name": graph_example.prompt_name,
                "variant_family": get_prompt_variant_family(graph_example.prompt_name),
                "messages": graph_example.messages,
                "variant_diagnostics": graph_example.variant_diagnostics,
                "response": graph_example.response,
            },
        )

    return examples_dir


def build_run_manifest(
    *,
    results: list[PromptRunResult],
    input_file: str,
    results_file: str | Path,
    selected_variants: list[str] | None,
    case_count: int,
    elapsed_s: float,
) -> dict[str, object]:
    by_prompt: dict[str, list[PromptRunResult]] = {}
    by_family: dict[str, list[PromptRunResult]] = {}
    for result in results:
        by_prompt.setdefault(result.prompt_name, []).append(result)
        by_family.setdefault(result.variant_family, []).append(result)

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": input_file,
        "results_file": str(results_file),
        "case_count": case_count,
        "variant_names": selected_variants or list(list_prompt_variants()),
        "variant_count": len(selected_variants or list(list_prompt_variants())),
        "row_count": len(results),
        "elapsed_s": elapsed_s,
        "build_latency_s": summarize_metric(
            [result.build_latency_s for result in results]
        ),
        "model_latency_s": summarize_metric(
            [result.latency_s for result in results]
        ),
        "total_case_latency_s": summarize_metric(
            [result.total_latency_s for result in results]
        ),
        "by_prompt": {
            prompt_name: _summarize_result_group(group)
            for prompt_name, group in sorted(by_prompt.items())
        },
        "by_family": {
            family: _summarize_result_group(group)
            for family, group in sorted(by_family.items())
        },
        "runtime_snapshot": results[0].runtime_snapshot if results else {},
    }


def summarize_metric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {"min": min(values), "mean": mean(values), "max": max(values)}


def _summarize_result_group(group: list[PromptRunResult]) -> dict[str, object]:
    return {
        "row_count": len(group),
        "build_latency_s": summarize_metric([result.build_latency_s for result in group]),
        "model_latency_s": summarize_metric([result.latency_s for result in group]),
        "total_latency_s": summarize_metric([result.total_latency_s for result in group]),
    }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def _first_result_for_variant(
    results: list[PromptRunResult],
    variant_name: str,
) -> PromptRunResult | None:
    for result in results:
        if result.prompt_name == variant_name:
            return result
    return None


def _build_prompt_example(result: PromptRunResult | None) -> dict[str, object]:
    if result is None:
        return {}
    return {
        "case_id": result.case_id,
        "prompt_name": result.prompt_name,
        "variant_family": get_prompt_variant_family(result.prompt_name),
        "question": result.question,
        "original_context": result.context,
        "messages": result.messages,
        "variant_diagnostics": result.variant_diagnostics,
    }


def _write_prompt_example_if_present(path: Path, result: PromptRunResult | None) -> None:
    if result is None:
        return
    _write_json(path, _build_prompt_example(result))


def _build_model_descriptor(
    *,
    config: dict[str, object],
    model_info: dict[str, object] | None,
) -> dict[str, object]:
    model_name = str(config.get("model") or "")
    model_tag = _parse_model_tag(model_name)
    resolved_num_ctx = config.get("num_ctx")
    if model_info and model_info.get("context_window") is not None:
        resolved_num_ctx = model_info.get("context_window")
    return {
        "provider": config.get("provider"),
        "model": model_name,
        "model_tag": model_tag,
        "quantization": _infer_quantization(model_name, model_info),
        "temperature": config.get("temperature"),
        "top_p": config.get("top_p"),
        "top_k": config.get("top_k"),
        "num_ctx": resolved_num_ctx,
        "num_predict": config.get("num_predict"),
        "seed": config.get("seed"),
        "timeout_s": config.get("timeout_s"),
        "api_version": config.get("api_version"),
        "keep_alive": config.get("keep_alive"),
        "disable_thinking": config.get("disable_thinking"),
        "base_url": config.get("base_url"),
        "raw_model_info": model_info,
    }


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


