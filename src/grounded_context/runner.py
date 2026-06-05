"""Small runner for local prompt comparison experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

from grounded_context.budgeting import compute_prompt_budget
from grounded_context.config import RuntimeConfig, load_runtime_config
from grounded_context.context_distractors import ContextSource
from grounded_context.ollama_client import OllamaClient
from grounded_context.prompt_variants import (
    VariantResources,
    build_variant_payload,
    is_retrieval_variant,
    list_prompt_variants,
    requires_graph_retrieval,
)
from grounded_context.prompting import PromptInput
from grounded_context.retrieval import load_retrieval_config, prepare_retrieval_corpus
from grounded_context.semantic_runtime import get_runtime_snapshot
from grounded_context.text_blocks import SourceTextBlock, split_source_blocks


@dataclass(frozen=True)
class PromptCase:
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
    case_id: str
    benchmark: str
    prompt_name: str
    model: str
    question: str
    context: str | None
    task_type: str | None
    source: str | None
    source_id: str | None
    metadata: dict[str, object]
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


def load_prompt_cases(path: str | Path) -> list[PromptCase]:
    path = Path(path)
    cases: list[PromptCase] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        payload = json.loads(stripped)
        cases.append(
            PromptCase(
                case_id=payload["case_id"],
                question=payload["question"],
                context=payload.get("context"),
                benchmark=payload.get("benchmark", "manual"),
                task_type=payload.get("task_type"),
                source=payload.get("source"),
                source_id=payload.get("source_id"),
                metadata=payload.get("metadata", {}),
            )
        )

    return cases


def run_prompt_case(
    *,
    client: OllamaClient,
    model: str,
    prompt_name: str,
    case: PromptCase,
    disable_thinking: bool,
    temperature: float,
    num_predict: int,
    resources: VariantResources,
) -> PromptRunResult:
    prompt_input = PromptInput(question=case.question, context=case.context)
    build_start = perf_counter()
    variant_payload = build_variant_payload(
        prompt_name,
        prompt_input,
        disable_thinking=disable_thinking,
        resources=resources,
    )
    build_latency_s = perf_counter() - build_start
    messages = variant_payload.messages
    chat_result = client.chat(
        model=model,
        messages=messages,
        options={
            "temperature": temperature,
            "num_predict": num_predict,
        },
    )
    return PromptRunResult(
        case_id=case.case_id,
        benchmark=case.benchmark,
        prompt_name=prompt_name,
        model=chat_result.model,
        question=case.question,
        context=case.context,
        task_type=case.task_type,
        source=case.source,
        source_id=case.source_id,
        metadata=case.metadata,
        messages=messages,
        response=chat_result.content,
        build_latency_s=build_latency_s,
        latency_s=chat_result.latency_s,
        total_latency_s=build_latency_s + chat_result.latency_s,
        prompt_eval_count=chat_result.prompt_eval_count,
        eval_count=chat_result.eval_count,
        done_reason=chat_result.done_reason,
        variant_diagnostics=variant_payload.diagnostics,
        runtime_snapshot=get_runtime_snapshot(),
    )


def run_prompt_suite(
    cases: list[PromptCase],
    *,
    prompt_names: list[str] | None = None,
) -> list[PromptRunResult]:
    config = load_runtime_config()
    client = OllamaClient(
        base_url=config.ollama_base_url,
        timeout_s=config.request_timeout_s,
    )

    selected_prompts = prompt_names or list(list_prompt_variants())
    results: list[PromptRunResult] = []
    retrieval_config = load_retrieval_config()
    model_context_window = _resolve_model_context_window(client=client, config=config)
    prompt_budget_total = compute_prompt_budget(
        model_context_window=model_context_window,
        output_token_reserve=config.num_predict,
        safety_margin_tokens=config.prompt_safety_margin_tokens,
    )
    global_retrieval_corpus = _prepare_global_retrieval_corpus(
        cases=cases,
        prompt_names=selected_prompts,
        retrieval_config=retrieval_config,
    )

    for case in cases:
        resources = _build_variant_resources(
            case=case,
            all_cases=cases,
            config=config,
            prompt_names=selected_prompts,
            model_context_window=model_context_window,
            prompt_budget_total=prompt_budget_total,
            retrieval_corpus=global_retrieval_corpus,
        )
        for prompt_name in selected_prompts:
            results.append(
                run_prompt_case(
                    client=client,
                    model=config.ollama_model,
                    prompt_name=prompt_name,
                    case=case,
                    disable_thinking=config.disable_thinking,
                    temperature=config.temperature,
                    num_predict=config.num_predict,
                    resources=resources,
                )
            )

    return results


def write_results_jsonl(results: list[PromptRunResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for result in results:
            handle.write(json.dumps(asdict(result), ensure_ascii=True))
            handle.write("\n")


def _build_variant_resources(
    *,
    case: PromptCase,
    all_cases: list[PromptCase],
    config: RuntimeConfig,
    prompt_names: list[str],
    model_context_window: int,
    prompt_budget_total: int,
    retrieval_corpus,
) -> VariantResources:
    distractor_sources = tuple(
        ContextSource(
            case_id=other_case.case_id,
            source_id=other_case.source_id,
            context=other_case.context,
        )
        for other_case in all_cases
        if other_case.context
    )

    retrieval_prepare_diagnostics: dict[str, object] = {}
    if retrieval_corpus is not None and any(
        is_retrieval_variant(prompt_name) for prompt_name in prompt_names
    ):
        retrieval_prepare_diagnostics = retrieval_corpus.diagnostics

    return VariantResources(
        case_id=case.case_id,
        source_id=case.source_id,
        distractor_sources=distractor_sources,
        moderate_noise_target_tokens=config.moderate_noise_target_tokens,
        full_noise_target_tokens=config.full_noise_target_tokens,
        model_context_window=model_context_window,
        prompt_budget_total=prompt_budget_total,
        retrieval_corpus=retrieval_corpus,
        retrieval_prepare_diagnostics=retrieval_prepare_diagnostics,
    )


def _prepare_global_retrieval_corpus(
    *,
    cases: list[PromptCase],
    prompt_names: list[str],
    retrieval_config,
):
    if not any(is_retrieval_variant(prompt_name) for prompt_name in prompt_names):
        return None

    global_blocks: list[SourceTextBlock] = []
    for case in cases:
        if not case.context:
            continue
        for block in split_source_blocks(case.context):
            global_blocks.append(
                SourceTextBlock(
                    title=block.title,
                    text=block.text,
                    case_id=case.case_id,
                    source_id=case.source_id,
                )
            )

    include_graph = any(
        requires_graph_retrieval(prompt_name) for prompt_name in prompt_names
    )
    return prepare_retrieval_corpus(
        tuple(global_blocks),
        retrieval_config,
        include_graph=include_graph,
    )


def _resolve_model_context_window(*, client: OllamaClient, config: RuntimeConfig) -> int:
    try:
        model_info = client.show_model(config.ollama_model)
    except Exception:
        return config.model_context_window

    return model_info.context_window or config.model_context_window
