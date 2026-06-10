"""Execution helpers for the generation stage of the experiment pipeline."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

from grounded_context.context.budgeting import compute_prompt_budget
from grounded_context.context.distractors import ContextSource
from grounded_context.context import summary as context_summary
from grounded_context.inference.common import ChatClient
from grounded_context.inference.factory import build_chat_client
from grounded_context.pipeline.models import PromptCase, PromptRunResult
from grounded_context.prompts.base import PromptInput
from grounded_context.prompts.variants import (
    VariantResources,
    build_variant_payload,
    get_instruction_profile,
    get_prompt_variant_family,
    is_retrieval_variant,
    list_prompt_variants,
    requires_graph_retrieval,
)
from grounded_context.context.retrieval import load_retrieval_config, prepare_retrieval_corpus
from grounded_context.runtime.config import RuntimeConfig, load_runtime_config
from grounded_context.runtime.semantic_runtime import get_runtime_snapshot
from grounded_context.context.text_blocks import (
    SourceTextBlock,
    approximate_token_count,
    split_source_blocks,
)


def run_prompt_case(
    *,
    client: ChatClient,
    model: str,
    prompt_name: str,
    case: PromptCase,
    disable_thinking: bool,
    temperature: float,
    num_predict: int,
    keep_alive: str | None,
    resources: VariantResources,
) -> PromptRunResult:
    """Generate one answer for one case/variant pair."""

    prompt_input = PromptInput(question=case.question, context=case.context)
    build_start = perf_counter()
    variant_payload = build_variant_payload(
        prompt_name,
        prompt_input,
        disable_thinking=disable_thinking,
        resources=resources,
    )
    build_latency_s = perf_counter() - build_start
    chat_result = client.chat(
        model=model,
        messages=variant_payload.messages,
        options={
            "temperature": temperature,
            "num_predict": num_predict,
        },
        keep_alive=keep_alive,
    )
    return PromptRunResult(
        case_id=case.case_id,
        benchmark=case.benchmark,
        prompt_name=prompt_name,
        variant_family=get_prompt_variant_family(prompt_name),
        model=chat_result.model,
        question=case.question,
        context=case.context,
        task_type=case.task_type,
        source=case.source,
        source_id=case.source_id,
        metadata=case.metadata,
        instruction_profile=get_instruction_profile(prompt_name),
        messages=variant_payload.messages,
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
    skip_pairs: set[tuple[str, str]] | None = None,
    on_result: Callable[[PromptRunResult], None] | None = None,
) -> list[PromptRunResult]:
    """Run the configured scenario set over all selected benchmark cases."""

    config = load_runtime_config()
    client = build_chat_client(config)
    if config.llm_prewarm:
        client.warm_model(
            model=config.generator_model,
            keep_alive=config.llm_keep_alive,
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
    distractor_pool_cases = _select_distractor_pool_cases(
        cases=cases,
        prompt_budget_total=prompt_budget_total,
        full_noise_target_tokens=config.full_noise_target_tokens,
    )
    global_structured_summary, global_structured_summary_diagnostics = (
        _prepare_global_structured_distractor_summary(
            cases=distractor_pool_cases,
            prompt_names=selected_prompts,
            full_noise_target_tokens=config.full_noise_target_tokens,
        )
    )
    global_retrieval_corpus = _prepare_global_retrieval_corpus(
        cases=cases,
        prompt_names=selected_prompts,
        retrieval_config=retrieval_config,
    )
    completed_pairs = skip_pairs or set()

    for case in cases:
        resources = _build_variant_resources(
            case=case,
            distractor_pool_cases=distractor_pool_cases,
            config=config,
            prompt_names=selected_prompts,
            model_context_window=model_context_window,
            prompt_budget_total=prompt_budget_total,
            retrieval_corpus=global_retrieval_corpus,
            global_structured_summary=global_structured_summary,
            global_structured_summary_diagnostics=global_structured_summary_diagnostics,
        )
        for prompt_name in selected_prompts:
            key = (case.case_id, prompt_name)
            if key in completed_pairs:
                continue
            result = run_prompt_case(
                client=client,
                model=config.generator_model,
                prompt_name=prompt_name,
                case=case,
                disable_thinking=config.disable_thinking,
                temperature=config.temperature,
                num_predict=config.num_predict,
                keep_alive=config.llm_keep_alive,
                resources=resources,
            )
            results.append(result)
            if on_result is not None:
                on_result(result)

    return results


def _build_variant_resources(
    *,
    case: PromptCase,
    distractor_pool_cases: list[PromptCase],
    config: RuntimeConfig,
    prompt_names: list[str],
    model_context_window: int,
    prompt_budget_total: int,
    retrieval_corpus,
    global_structured_summary: str | None,
    global_structured_summary_diagnostics: dict[str, object],
) -> VariantResources:
    distractor_sources = tuple(
        ContextSource(
            case_id=other_case.case_id,
            source_id=other_case.source_id,
            context=other_case.context,
        )
        for other_case in distractor_pool_cases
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
        window_summary_target_ratio=config.window_summary_target_ratio,
        window_summary_min_target_tokens=config.window_summary_min_target_tokens,
        window_summary_max_target_tokens=config.window_summary_max_target_tokens,
        window_summary_margin_ratio=config.window_summary_margin_ratio,
        model_context_window=model_context_window,
        prompt_budget_total=prompt_budget_total,
        retrieval_corpus=retrieval_corpus,
        retrieval_prepare_diagnostics=retrieval_prepare_diagnostics,
        global_structured_distractor_summary=global_structured_summary,
        global_structured_distractor_summary_diagnostics=global_structured_summary_diagnostics,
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


def _resolve_model_context_window(*, client: ChatClient, config: RuntimeConfig) -> int:
    try:
        model_info = client.show_model(config.generator_model)
    except Exception:
        return config.model_context_window

    reported_context_window = model_info.context_window or config.model_context_window
    return min(reported_context_window, config.model_context_window)


def _select_distractor_pool_cases(
    *,
    cases: list[PromptCase],
    prompt_budget_total: int,
    full_noise_target_tokens: int,
) -> list[PromptCase]:
    coverage_target_tokens = max(
        1,
        int(min(full_noise_target_tokens, prompt_budget_total) * 1.5),
    )
    selected_cases: list[PromptCase] = []
    accumulated_tokens = 0

    for case in cases:
        if not case.context:
            continue
        selected_cases.append(case)
        accumulated_tokens += approximate_token_count(case.context)
        if accumulated_tokens >= coverage_target_tokens and len(selected_cases) >= 12:
            break

    return selected_cases or [case for case in cases if case.context]


def _prepare_global_structured_distractor_summary(
    *,
    cases: list[PromptCase],
    prompt_names: list[str],
    full_noise_target_tokens: int,
) -> tuple[str | None, dict[str, object]]:
    if "system_structured_full_distractors_context_structured_summarized" not in prompt_names:
        return None, {}

    distractor_context = "\n\n".join(
        case.context.strip()
        for case in cases
        if case.context and case.context.strip()
    ).strip()
    if not distractor_context:
        return "", {
            "mode": "global_structured_summary",
            "selected_strategy": "empty_pool",
            "pool_case_count": 0,
            "pool_token_estimate": 0,
        }

    summary_text, diagnostics = context_summary.build_global_structured_summary_with_diagnostics(
        distractor_context,
        target_tokens=full_noise_target_tokens,
    )
    diagnostics = {
        **diagnostics,
        "pool_case_count": len(cases),
        "pool_token_estimate": approximate_token_count(distractor_context),
    }
    return summary_text, diagnostics

