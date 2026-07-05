"""Build reusable experiment-level summaries for the selected corpus."""

from __future__ import annotations

import re
from time import perf_counter

from grounded_context.config.structured_context import load_structuring_config
from grounded_context.context.shared.text_blocks import (
    approximate_token_count,
    join_compact_text_blocks,
    split_into_sentences,
)
from grounded_context.inference.shared import ChatClient, ChatResult, InferenceError

_STRUCTURED_BLOCK_SPLIT_PATTERN = re.compile(r"\n\s*\n(?=Block\s+B\d+)")
_SUMMARY_SYSTEM_PROMPT = (
    "You compress evidence for grounded question answering. "
    "Preserve claims, negation, conditions, temporal constraints, numbers, entities, and explicit sources. "
    "Do not invent new facts. Keep the result concise and readable."
)
_BATCH_SUMMARY_CACHE: dict[tuple[str, str, str, int, int], str] = {}


def _build_empty_summary_error_message(result: ChatResult) -> str:
    """Describe one empty summary response with the provider diagnostics we have."""

    usage = result.raw.get("usage")
    prompt_tokens = None
    completion_tokens = None
    total_tokens = None
    reasoning_tokens = None
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        completion_details = usage.get("completion_tokens_details")
        if isinstance(completion_details, dict):
            reasoning_tokens = completion_details.get("reasoning_tokens")
    details = [
        "Summary generation returned empty content.",
        f"model={result.model}",
        f"done_reason={result.done_reason}",
        f"prompt_tokens={prompt_tokens}",
        f"completion_tokens={completion_tokens}",
        f"total_tokens={total_tokens}",
        f"reasoning_tokens={reasoning_tokens}",
    ]
    return " ".join(details)


def _split_structured_summary_units(structured_text: str) -> list[str]:
    return [
        block.strip()
        for block in _STRUCTURED_BLOCK_SPLIT_PATTERN.split(structured_text.strip())
        if block.strip()
    ]


def _split_raw_summary_units(raw_text: str) -> list[str]:
    parser_backend = load_structuring_config().sentence_parser_backend
    sentence_units = [
        sentence.strip()
        for sentence in split_into_sentences(raw_text, parser_backend=parser_backend)
        if sentence.strip()
    ]
    return sentence_units


def _split_summary_units(source_text: str, *, pre_structured: bool) -> list[str]:
    return (
        _split_structured_summary_units(source_text)
        if pre_structured
        else _split_raw_summary_units(source_text)
    )


def _group_units_by_budget(
    units: list[str],
    *,
    batch_budget_tokens: int,
) -> list[str]:
    groups: list[list[str]] = []
    current_group: list[str] = []
    current_token_estimate = 0
    unit_token_estimates = [approximate_token_count(unit) for unit in units]

    for unit, unit_token_estimate in zip(units, unit_token_estimates, strict=False):
        candidate_token_estimate = current_token_estimate + unit_token_estimate
        if current_group and candidate_token_estimate > batch_budget_tokens:
            groups.append(current_group)
            current_group = [unit]
            current_token_estimate = unit_token_estimate
            continue
        current_group.append(unit)
        current_token_estimate = candidate_token_estimate

    if current_group:
        groups.append(current_group)

    return [join_compact_text_blocks(group).strip() for group in groups if group]


def _summarize_batch(
    *,
    client: ChatClient,
    provider: str,
    model: str,
    batch_text: str,
    desired_output_tokens: int,
    output_cap_tokens: int,
    keep_alive: str | None,
) -> str:
    cache_key = (
        provider,
        model,
        batch_text,
        desired_output_tokens,
        output_cap_tokens,
    )
    cached = _BATCH_SUMMARY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    prompt = (
        "Compress the evidence below into a concise faithful summary.\n\n"
        "Requirements:\n"
        "- Preserve claims, negation, conditions, temporal constraints, quantities, entities, and explicit sources.\n"
        "- Keep wording faithful to the evidence.\n"
        f"- Aim for roughly {desired_output_tokens} tokens or less for this batch summary.\n\n"
        "Evidence:\n"
        f"{batch_text}"
    )
    try:
        options = {
            "temperature": 0.0,
            "num_predict": output_cap_tokens,
        }
        if provider == "azure":
            options["reasoning_effort"] = "none"
        result = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            options=options,
            keep_alive=keep_alive,
        )
    except InferenceError:
        raise
    except Exception as error:
        raise InferenceError(f"Summary generation failed: {error}") from error

    summarized = result.content.strip()
    if not summarized:
        raise InferenceError(_build_empty_summary_error_message(result))
    _BATCH_SUMMARY_CACHE[cache_key] = summarized
    return summarized


def _recursive_summary(
    source_text: str,
    *,
    client: ChatClient,
    provider: str,
    model: str,
    pre_structured: bool,
    target_ratio: float,
    keep_alive: str | None,
    source_units: list[str] | None = None,
) -> tuple[str, dict[str, object]]:
    structure_config = load_structuring_config()
    current_units = (
        [unit.strip() for unit in source_units if unit.strip()]
        if source_units is not None
        else _split_summary_units(source_text, pre_structured=pre_structured)
    )
    input_token_estimate = approximate_token_count(source_text)
    target_token_estimate = max(1, round(input_token_estimate * target_ratio))
    best_text = source_text.strip()
    best_token_estimate = input_token_estimate
    effective_summary_depth = 0
    depth_diagnostics: list[dict[str, object]] = []

    if not best_text or input_token_estimate <= 0:
        return best_text, {
            "summary_status": "completed",
            "summary_stop_reason": "passthrough",
            "effective_summary_depth": 0,
            "summary_input_token_estimate": input_token_estimate,
            "summary_output_token_estimate": input_token_estimate,
            "summary_target_ratio": target_ratio,
            "summary_target_token_estimate": target_token_estimate,
            "summary_achieved_ratio": 1.0,
            "summary_provider": provider,
            "summary_model": model,
            "depths": depth_diagnostics,
        }

    if best_token_estimate <= target_token_estimate:
        return best_text, {
            "summary_status": "completed",
            "summary_stop_reason": "passthrough",
            "effective_summary_depth": 0,
            "summary_input_token_estimate": input_token_estimate,
            "summary_output_token_estimate": best_token_estimate,
            "summary_target_ratio": target_ratio,
            "summary_target_token_estimate": target_token_estimate,
            "summary_achieved_ratio": best_token_estimate / input_token_estimate,
            "summary_provider": provider,
            "summary_model": model,
            "depths": depth_diagnostics,
        }

    try:
        for depth in range(structure_config.structured_summary_max_depth):
            current_text = join_compact_text_blocks(current_units).strip()
            current_token_estimate = approximate_token_count(current_text)
            if current_token_estimate <= target_token_estimate:
                return current_text, {
                    "summary_status": "completed",
                    "summary_stop_reason": "target_reached",
                    "effective_summary_depth": effective_summary_depth,
                    "summary_input_token_estimate": input_token_estimate,
                    "summary_output_token_estimate": current_token_estimate,
                    "summary_target_ratio": target_ratio,
                    "summary_target_token_estimate": target_token_estimate,
                    "summary_achieved_ratio": (
                        current_token_estimate / input_token_estimate
                    ),
                    "summary_provider": provider,
                    "summary_model": model,
                    "depths": depth_diagnostics,
                }

            batches = _group_units_by_budget(
                current_units,
                batch_budget_tokens=max(
                    target_token_estimate,
                    structure_config.structured_summary_batch_tokens,
                ),
            )
            batch_target_tokens = max(64, round(target_token_estimate / max(1, len(batches))))
            batch_output_cap_tokens = max(
                structure_config.structured_summary_output_tokens,
                batch_target_tokens,
            )

            batch_summaries: list[str] = []
            batch_timings: list[float] = []
            for batch in batches:
                batch_start = perf_counter()
                batch_summaries.append(
                    _summarize_batch(
                        client=client,
                        provider=provider,
                        model=model,
                        batch_text=batch,
                        desired_output_tokens=batch_target_tokens,
                        output_cap_tokens=batch_output_cap_tokens,
                        keep_alive=keep_alive,
                    )
                )
                batch_timings.append(perf_counter() - batch_start)

            candidate_units = [summary.strip() for summary in batch_summaries if summary.strip()]
            if not candidate_units:
                raise InferenceError("Recursive summary produced no content.")

            candidate_text = join_compact_text_blocks(candidate_units).strip()
            candidate_token_estimate = approximate_token_count(candidate_text)
            depth_diagnostics.append(
                {
                    "depth": depth + 1,
                    "input_unit_count": len(current_units),
                    "input_token_estimate": current_token_estimate,
                    "batch_count": len(batches),
                    "batch_target_tokens": batch_target_tokens,
                    "batch_output_cap_tokens": batch_output_cap_tokens,
                    "output_token_estimate": candidate_token_estimate,
                    "batch_timings_s": batch_timings,
                }
            )

            if candidate_token_estimate >= current_token_estimate:
                return best_text, {
                    "summary_status": "completed",
                    "summary_stop_reason": "non_compressive_step",
                    "effective_summary_depth": effective_summary_depth,
                    "summary_input_token_estimate": input_token_estimate,
                    "summary_output_token_estimate": best_token_estimate,
                    "summary_target_ratio": target_ratio,
                    "summary_target_token_estimate": target_token_estimate,
                    "summary_achieved_ratio": best_token_estimate / input_token_estimate,
                    "summary_provider": provider,
                    "summary_model": model,
                    "depths": depth_diagnostics,
                }

            current_units = candidate_units
            best_text = candidate_text
            best_token_estimate = candidate_token_estimate
            effective_summary_depth = depth + 1

        return best_text, {
            "summary_status": "completed",
            "summary_stop_reason": "max_depth_reached",
            "effective_summary_depth": effective_summary_depth,
            "summary_input_token_estimate": input_token_estimate,
            "summary_output_token_estimate": best_token_estimate,
            "summary_target_ratio": target_ratio,
            "summary_target_token_estimate": target_token_estimate,
            "summary_achieved_ratio": best_token_estimate / input_token_estimate,
            "summary_provider": provider,
            "summary_model": model,
            "depths": depth_diagnostics,
        }
    except InferenceError as error:
        return best_text, {
            "summary_status": (
                "partial_summarization" if effective_summary_depth > 0 else "not_summarized"
            ),
            "summary_stop_reason": "inference_error",
            "effective_summary_depth": effective_summary_depth,
            "summary_input_token_estimate": input_token_estimate,
            "summary_output_token_estimate": best_token_estimate,
            "summary_target_ratio": target_ratio,
            "summary_target_token_estimate": target_token_estimate,
            "summary_achieved_ratio": (
                0.0 if input_token_estimate <= 0 else best_token_estimate / input_token_estimate
            ),
            "summary_provider": provider,
            "summary_model": model,
            "fallback_reason": str(error),
            "depths": depth_diagnostics,
        }


def build_global_summary_with_diagnostics(
    context: str,
    *,
    client: ChatClient,
    provider: str,
    model: str,
    target_ratio: float,
    keep_alive: str | None,
    input_is_structured: bool,
    source_units: list[str] | None = None,
) -> tuple[str, dict[str, object]]:
    """Build one reusable global corpus summary for a given preparation variant."""

    diagnostics: dict[str, object] = {
        "mode": "global_corpus_summary",
        "summary_provider": provider,
        "summary_model": model,
        "summary_target_ratio": target_ratio,
        "summary_input_mode": "pre_structured" if input_is_structured else "raw",
        "timings_s": {},
    }

    summary_start = perf_counter()
    summary_text, summary_diagnostics = _recursive_summary(
        context.strip(),
        client=client,
        provider=provider,
        model=model,
        pre_structured=input_is_structured,
        target_ratio=target_ratio,
        keep_alive=keep_alive,
        source_units=source_units,
    )
    diagnostics["timings_s"]["summary"] = perf_counter() - summary_start
    diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
    diagnostics["selected_strategy"] = "recursive_global_summary"
    diagnostics["summary_status"] = summary_diagnostics.get("summary_status")
    diagnostics["summary_stop_reason"] = summary_diagnostics.get("summary_stop_reason")
    diagnostics["effective_summary_depth"] = summary_diagnostics.get(
        "effective_summary_depth"
    )
    diagnostics["summary_input_token_estimate"] = summary_diagnostics.get(
        "summary_input_token_estimate"
    )
    diagnostics["summary_output_token_estimate"] = summary_diagnostics.get(
        "summary_output_token_estimate"
    )
    diagnostics["summary_target_token_estimate"] = summary_diagnostics.get(
        "summary_target_token_estimate"
    )
    diagnostics["summary_achieved_ratio"] = summary_diagnostics.get(
        "summary_achieved_ratio"
    )
    diagnostics["summary_generation"] = summary_diagnostics
    return summary_text, diagnostics
