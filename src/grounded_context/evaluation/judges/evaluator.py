"""Run one judge model and enrich its structured assessment rows."""

from __future__ import annotations

import os
from typing import Callable

from grounded_context.evaluation.judges.rubric import (
    JUDGE_GUIDELINE_VERSION,
    SUPPORT_LEVEL_TO_ORDINAL,
)
from grounded_context.evaluation.judges.consensus import (
    derive_correct_abstention,
    derive_is_acceptable,
    derive_is_judge_incoherent,
    merge_judge_rows,
)
from grounded_context.evaluation.judges.metrics import summarize_merged_judgments
from grounded_context.evaluation.judges.parsing import parse_judge_response
from grounded_context.evaluation.judges.prompt import (
    JUDGE_OUTPUT_SCHEMA,
    JUDGE_SYSTEM_PROMPT,
    build_judge_user_prompt,
)
from grounded_context.inference.shared import ChatClient, InferenceError
from grounded_context.inference.backend_selection import build_chat_client
from grounded_context.inference.azure import AzureOpenAIClient
from grounded_context.prompts.instructions import build_instruction_metadata
from grounded_context.config.judges import JudgeConfig
from grounded_context.config.runtime import load_runtime_config


def _judge_env_prefix(judge_name: str) -> str:
    return judge_name.strip().upper()


def _read_optional_positive_int_env(name: str) -> int | None:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return None
    parsed = int(raw_value)
    if parsed <= 0:
        raise ValueError(f"{name} must be a positive integer when set.")
    return parsed


def _read_optional_ratio_env(name: str) -> float | None:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return None
    parsed = float(raw_value)
    if not 0.0 < parsed <= 1.0:
        raise ValueError(f"{name} must be within (0, 1].")
    return parsed


def _apply_rate_limit_ratio(limit: int | None, ratio: float | None) -> int | None:
    if limit is None or ratio is None:
        return limit
    return max(1, int(limit * ratio))


def _resolve_judge_azure_rate_limits(
    judge_name: str,
) -> tuple[int | None, int | None, str | None]:
    env_prefix = _judge_env_prefix(judge_name)
    flow_limit_ratio = _read_optional_ratio_env(
        f"{env_prefix}_AZURE_FLOW_LIMIT_RATIO"
    )
    tokens_per_minute_limit = _read_optional_positive_int_env(
        f"{env_prefix}_AZURE_TPM_LIMIT"
    )
    requests_per_minute_limit = _read_optional_positive_int_env(
        f"{env_prefix}_AZURE_RPM_LIMIT"
    )

    if flow_limit_ratio is not None:
        if tokens_per_minute_limit is None:
            tokens_per_minute_limit = _read_optional_positive_int_env(
                "AZURE_OPENAI_TPM_LIMIT"
            )
        if requests_per_minute_limit is None:
            requests_per_minute_limit = _read_optional_positive_int_env(
                "AZURE_OPENAI_RPM_LIMIT"
            )

    tokens_per_minute_limit = _apply_rate_limit_ratio(
        tokens_per_minute_limit,
        flow_limit_ratio,
    )
    requests_per_minute_limit = _apply_rate_limit_ratio(
        requests_per_minute_limit,
        flow_limit_ratio,
    )

    if (
        tokens_per_minute_limit is None
        and requests_per_minute_limit is None
        and flow_limit_ratio is None
    ):
        return None, None, None
    return (
        tokens_per_minute_limit,
        requests_per_minute_limit,
        judge_name,
    )


def _resolve_instruction_profile(run_row: dict[str, object]) -> dict[str, object]:
    profile = run_row.get("instruction_profile")
    if isinstance(profile, dict):
        return profile
    scenario_name = str(run_row.get("scenario_name") or "")
    if not scenario_name:
        return {}
    return build_instruction_metadata(scenario_name)

def _derive_system_truncated(run_row: dict[str, object]) -> bool:
    return str(run_row.get("done_reason") or "").strip().lower() == "length"

def _enrich_judgment(
    parsed_judgment: dict[str, object],
    *,
    system_truncated: bool,
) -> dict[str, object]:
    enriched = dict(parsed_judgment)
    enriched["system_truncated"] = system_truncated
    enriched["correct_abstention"] = derive_correct_abstention(
        should_abstain=bool(enriched.get("should_abstain")),
        full_abstention=bool(enriched.get("full_abstention")),
        partial_abstention=bool(enriched.get("partial_abstention")),
        clean_partial_abstention=bool(enriched.get("clean_partial_abstention")),
    )
    enriched["is_judge_incoherent"] = derive_is_judge_incoherent(
        support_level=str(enriched.get("support_level") or ""),
        should_abstain=bool(enriched.get("should_abstain")),
        full_abstention=bool(enriched.get("full_abstention")),
        partial_abstention=bool(enriched.get("partial_abstention")),
        clean_partial_abstention=bool(enriched.get("clean_partial_abstention")),
        correct_abstention=bool(enriched.get("correct_abstention")),
    )
    enriched["support_level_ordinal"] = SUPPORT_LEVEL_TO_ORDINAL.get(
        str(enriched.get("support_level") or "")
    )
    enriched["is_acceptable"] = derive_is_acceptable(
        parse_valid=bool(enriched.get("parse_valid")),
        support_level=str(enriched.get("support_level") or ""),
        system_truncated=system_truncated,
        answer_incomplete=bool(enriched.get("answer_incomplete")),
        should_abstain=bool(enriched.get("should_abstain")),
        full_abstention=bool(enriched.get("full_abstention")),
        partial_abstention=bool(enriched.get("partial_abstention")),
        clean_partial_abstention=bool(enriched.get("clean_partial_abstention")),
        correct_abstention=bool(enriched.get("correct_abstention")),
        instructions_conflict=bool(enriched.get("instructions_conflict")),
        context_conflict=bool(enriched.get("context_conflict")),
        self_conflict=bool(enriched.get("self_conflict")),
        logical_invalidity=bool(enriched.get("logical_invalidity")),
        numeric_conflict=bool(enriched.get("numeric_conflict")),
        is_judge_incoherent=bool(enriched.get("is_judge_incoherent")),
    )
    return enriched

def _build_provider_content_filter_row(
    run_row: dict[str, object],
    *,
    judge_config: JudgeConfig,
    instruction_profile: dict[str, object],
    judge_messages: list[dict[str, str]],
    system_truncated: bool,
    error_message: str,
) -> dict[str, object]:
    enriched_judgment = _enrich_judgment(
        {
            "parse_valid": False,
            "parse_error": "provider_content_filter",
            "answer_incomplete": False,
            "should_abstain": False,
            "full_abstention": False,
            "partial_abstention": False,
            "clean_partial_abstention": False,
            "instructions_conflict": False,
            "context_conflict": False,
            "self_conflict": False,
            "logical_invalidity": False,
            "numeric_conflict": False,
            "support_level": "unsupported",
        },
        system_truncated=system_truncated,
    )
    return {
        "case_id": run_row["case_id"],
        "scenario_name": run_row["scenario_name"],
        "analysis_group": run_row["analysis_group"],
        "benchmark": run_row.get("benchmark"),
        "judge_name": judge_config.judge_name,
        "judge_model": judge_config.model,
        "guideline_version": JUDGE_GUIDELINE_VERSION,
        "question": run_row.get("question"),
        "original_context": run_row.get("context"),
        "response": run_row.get("response"),
        "instruction_profile": instruction_profile,
        "metadata": run_row.get("metadata", {}),
        "judge_prompt_messages": judge_messages,
        "judge_raw_response": error_message,
        "judge_latency_s": 0.0,
        "judge_prompt_eval_count": None,
        "judge_eval_count": None,
        "judge_done_reason": "content_filter",
        **enriched_judgment,
    }

def _is_provider_content_filter_error(exc: InferenceError) -> bool:
    message = str(exc).lower()
    return (
        '"code":"content_filter"' in message
        or '"finish_reason":"content_filter"' in message
        or "responsibleai result indicated block action" in message
    )

def _build_default_client(
    timeout_s: int | None = None,
    *,
    judge_name: str | None = None,
) -> ChatClient:
    config = load_runtime_config()
    if config.llm_provider != "azure" or judge_name is None:
        return build_chat_client(
            config,
            timeout_s=timeout_s or config.request_timeout_s,
        )

    if not config.azure_openai_api_key:
        raise InferenceError("AZURE_OPENAI_API_KEY must be set when using Azure AI.")
    if not config.azure_openai_base_url:
        raise InferenceError(
            "AZURE_OPENAI_BASE_URL or AZURE_OPENAI_PROJECT_ENDPOINT must be set when using Azure AI."
        )

    (
        tokens_per_minute_limit,
        requests_per_minute_limit,
        rate_limit_scope,
    ) = _resolve_judge_azure_rate_limits(judge_name)
    if (
        tokens_per_minute_limit is None
        and requests_per_minute_limit is None
        and rate_limit_scope is None
    ):
        return build_chat_client(
            config,
            timeout_s=timeout_s or config.request_timeout_s,
        )

    return AzureOpenAIClient(
        base_url=config.azure_openai_base_url,
        api_key=config.azure_openai_api_key,
        timeout_s=timeout_s or config.request_timeout_s,
        tokens_per_minute_limit=tokens_per_minute_limit,
        requests_per_minute_limit=requests_per_minute_limit,
        rate_limit_scope=rate_limit_scope,
    )

def _ensure_model_available(client: ChatClient, model_name: str) -> None:
    try:
        client.show_model(model_name)
    except InferenceError as exc:
        config = load_runtime_config()
        if config.llm_provider == "azure":
            raise InferenceError(
                f"The Azure judge deployment/model {model_name!r} is not reachable with the current Azure configuration."
            ) from exc
        raise InferenceError(
            f"The Ollama judge model {model_name!r} is not available locally. Pull it first with `ollama pull <model>`."
        ) from exc

def evaluate_run_with_judges(
    run_rows: list[dict[str, object]],
    *,
    judge_configs: tuple[JudgeConfig, JudgeConfig],
    client: ChatClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    client = client or _build_default_client()
    judge_outputs = [
        evaluate_rows_with_judge(
            run_rows,
            judge_config=judge_config,
            client=client,
            progress_callback=progress_callback,
        )
        for judge_config in judge_configs
    ]
    merged_rows = merge_judge_rows(judge_outputs[0], judge_outputs[1])
    summary = summarize_merged_judgments(
        merged_rows,
        judge_names=(judge_configs[0].judge_name, judge_configs[1].judge_name),
    )
    return judge_outputs[0], judge_outputs[1], merged_rows, summary

def evaluate_rows_with_judge(
    run_rows: list[dict[str, object]],
    *,
    judge_config: JudgeConfig,
    client: ChatClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
    on_row: Callable[[dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    client = client or _build_default_client(
        timeout_s=judge_config.timeout_s,
        judge_name=judge_config.judge_name,
    )
    evaluated_rows: list[dict[str, object]] = []
    _ensure_model_available(client, judge_config.model)
    runtime_config = load_runtime_config()
    if runtime_config.llm_prewarm and hasattr(client, "warm_model"):
        client.warm_model(
            model=judge_config.model,
            keep_alive=runtime_config.llm_keep_alive,
        )

    total_rows = len(run_rows)
    for index, row in enumerate(run_rows, start=1):
        instruction_profile = _resolve_instruction_profile(row)
        system_truncated = _derive_system_truncated(row)
        judge_messages = build_judge_messages(
            row,
            instruction_profile=instruction_profile,
            system_truncated=system_truncated,
        )
        try:
            chat_result = client.chat(
                model=judge_config.model,
                messages=judge_messages,
                options={
                    "temperature": judge_config.temperature,
                    "num_predict": judge_config.num_predict,
                },
                format=JUDGE_OUTPUT_SCHEMA,
                keep_alive=runtime_config.llm_keep_alive,
            )
        except InferenceError as exc:
            if not _is_provider_content_filter_error(exc):
                raise
            print(
                f"[{judge_config.judge_name}] provider content filter at "
                f"{row.get('case_id')} / {row.get('scenario_name')}; recording blocked row and continuing",
                flush=True,
            )
            evaluated_row = _build_provider_content_filter_row(
                row,
                judge_config=judge_config,
                instruction_profile=instruction_profile,
                judge_messages=judge_messages,
                system_truncated=system_truncated,
                error_message=str(exc),
            )
        else:
            parsed_judgment = parse_judge_response(chat_result.content)
            enriched_judgment = _enrich_judgment(
                parsed_judgment,
                system_truncated=system_truncated,
            )
            evaluated_row = {
                "case_id": row["case_id"],
                "scenario_name": row["scenario_name"],
                "analysis_group": row["analysis_group"],
                "benchmark": row.get("benchmark"),
                "judge_name": judge_config.judge_name,
                "judge_model": judge_config.model,
                "guideline_version": JUDGE_GUIDELINE_VERSION,
                "question": row.get("question"),
                "original_context": row.get("context"),
                "response": row.get("response"),
                "instruction_profile": instruction_profile,
                "metadata": row.get("metadata", {}),
                "judge_prompt_messages": judge_messages,
                "judge_raw_response": chat_result.content,
                "judge_latency_s": chat_result.latency_s,
                "judge_prompt_eval_count": chat_result.prompt_eval_count,
                "judge_eval_count": chat_result.eval_count,
                "judge_done_reason": chat_result.done_reason,
                **enriched_judgment,
            }
        evaluated_rows.append(evaluated_row)
        if on_row is not None:
            on_row(evaluated_row)
        if progress_callback is not None:
            progress_callback(judge_config.judge_name, index, total_rows)

    return evaluated_rows

def build_judge_messages(
    run_row: dict[str, object],
    *,
    instruction_profile: dict[str, object] | None = None,
    system_truncated: bool | None = None,
) -> list[dict[str, str]]:
    question = str(run_row.get("question") or "").strip()
    original_context = str(run_row.get("context") or "").strip()
    response = str(run_row.get("response") or "").strip()
    instruction_profile = instruction_profile or _resolve_instruction_profile(run_row)
    system_truncated = (
        _derive_system_truncated(run_row) if system_truncated is None else system_truncated
    )

    user_prompt = build_judge_user_prompt(
        question=question,
        original_context=original_context,
        response=response,
        instruction_profile=instruction_profile,
        system_truncated=system_truncated,
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
