"""Small runner for local prompt comparison experiments."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from grounded_context.config import RuntimeConfig, load_runtime_config
from grounded_context.ollama_client import ChatResult, OllamaClient
from grounded_context.prompt_variants import (
    VariantResources,
    build_variant_messages,
    list_prompt_variants,
)
from grounded_context.context_distractors import ContextSource
from grounded_context.prompting import PromptInput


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
    latency_s: float
    prompt_eval_count: int | None
    eval_count: int | None
    done_reason: str | None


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
    all_cases: list[PromptCase],
    config: RuntimeConfig,
    disable_thinking: bool,
    temperature: float,
    num_predict: int,
) -> PromptRunResult:
    prompt_input = PromptInput(question=case.question, context=case.context)
    distractor_sources = tuple(
        ContextSource(
            case_id=other_case.case_id,
            source_id=other_case.source_id,
            context=other_case.context,
        )
        for other_case in all_cases
        if other_case.context
    )
    messages = build_variant_messages(
        prompt_name,
        prompt_input,
        disable_thinking=disable_thinking,
        resources=VariantResources(
            case_id=case.case_id,
            source_id=case.source_id,
            distractor_sources=distractor_sources,
            moderate_noise_target_tokens=config.moderate_noise_target_tokens,
            full_noise_target_tokens=config.full_noise_target_tokens,
        ),
    )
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
        latency_s=chat_result.latency_s,
        prompt_eval_count=chat_result.prompt_eval_count,
        eval_count=chat_result.eval_count,
        done_reason=chat_result.done_reason,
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

    for case in cases:
        for prompt_name in selected_prompts:
            results.append(
                run_prompt_case(
                    client=client,
                    model=config.ollama_model,
                    prompt_name=prompt_name,
                    case=case,
                    all_cases=cases,
                    disable_thinking=config.disable_thinking,
                    temperature=config.temperature,
                    num_predict=config.num_predict,
                    config=config,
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
