"""Structured summary helpers built on top of the semantic context engine."""

from __future__ import annotations

import re
from time import perf_counter

from grounded_context.budgeting import build_budgeted_block, pack_ranked_blocks
from grounded_context.config import load_runtime_config
from grounded_context.context_structure import (
    structure_context_with_diagnostics,
    summarize_context_window_with_diagnostics,
)
from grounded_context.ollama_client import OllamaClient, OllamaError
from grounded_context.text_blocks import approximate_token_count


# Conservative merge size that keeps recursive summary batches well inside the local model window.
STRUCTURED_SUMMARY_BATCH_TOKENS = 1600
# Small output budget for each merge step to keep recursive compression effective.
STRUCTURED_SUMMARY_OUTPUT_TOKENS = 384
# Safety cap to avoid unbounded recursive compression loops.
STRUCTURED_SUMMARY_MAX_DEPTH = 4

_STRUCTURED_BLOCK_SPLIT_PATTERN = re.compile(r"\n\s*\n(?=Block\s+B\d+)")
_SUMMARY_SYSTEM_PROMPT = (
    "You compress structured evidence for grounded question answering. "
    "Preserve claims, negation, conditions, temporal constraints, numbers, entities, and explicit sources. "
    "Do not invent new facts. Keep the result concise and readable."
)


def structured_summarize_context_window(context: str, *, target_tokens: int) -> str:
    """Build a structured summary from a raw context window."""

    summarized, _ = structured_summarize_context_window_with_diagnostics(
        context,
        target_tokens=target_tokens,
    )
    return summarized


def structured_summarize_context_window_with_diagnostics(
    context: str,
    *,
    target_tokens: int,
) -> tuple[str, dict[str, object]]:
    """Structure a context first, then summarize it recursively under a target budget."""

    diagnostics: dict[str, object] = {
        "mode": "structured_recursive_summary",
        "target_tokens": target_tokens,
        "timings_s": {},
    }

    structure_start = perf_counter()
    structured_context, structure_diagnostics = structure_context_with_diagnostics(context)
    diagnostics["timings_s"]["structuring"] = perf_counter() - structure_start
    diagnostics["structuring"] = structure_diagnostics

    if not structured_context.strip() or target_tokens <= 0:
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return structured_context, diagnostics

    if approximate_token_count(structured_context) <= target_tokens:
        diagnostics["selected_strategy"] = "structured_passthrough"
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return structured_context, diagnostics

    summary_start = perf_counter()
    try:
        summarized_text, recursion_diagnostics = _recursive_structured_summary(
            structured_context,
            target_tokens=target_tokens,
        )
        diagnostics["selected_strategy"] = "structured_recursive_summary"
        diagnostics["recursive_summary"] = recursion_diagnostics
    except OllamaError as error:
        summarized_text, fallback_diagnostics = summarize_context_window_with_diagnostics(
            context,
            target_tokens=target_tokens,
        )
        diagnostics["selected_strategy"] = "extractive_fallback"
        diagnostics["fallback_reason"] = str(error)
        diagnostics["fallback_summary"] = fallback_diagnostics
    diagnostics["timings_s"]["summary"] = perf_counter() - summary_start
    diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
    return summarized_text, diagnostics


def _recursive_structured_summary(
    structured_context: str,
    *,
    target_tokens: int,
) -> tuple[str, dict[str, object]]:
    config = load_runtime_config()
    client = OllamaClient(
        base_url=config.ollama_base_url,
        timeout_s=config.request_timeout_s,
    )
    current_units = _split_structured_blocks(structured_context)
    depth_diagnostics: list[dict[str, object]] = []
    summary_model = config.ollama_model
    summary_output_tokens = min(config.num_predict, STRUCTURED_SUMMARY_OUTPUT_TOKENS)

    for depth in range(STRUCTURED_SUMMARY_MAX_DEPTH):
        combined_text = "\n\n".join(current_units).strip()
        combined_tokens = approximate_token_count(combined_text)
        if combined_tokens <= target_tokens or len(current_units) <= 1:
            return combined_text, {
                "depths": depth_diagnostics,
                "final_token_estimate": combined_tokens,
                "summary_model": summary_model,
            }

        batches = _group_units_by_budget(
            current_units,
            batch_budget_tokens=max(target_tokens, STRUCTURED_SUMMARY_BATCH_TOKENS),
        )
        batch_summaries: list[str] = []
        batch_timings: list[float] = []
        for batch in batches:
            batch_start = perf_counter()
            batch_summaries.append(
                _summarize_batch(
                    client=client,
                    model=summary_model,
                    batch_text=batch,
                    target_tokens=target_tokens,
                    output_tokens=summary_output_tokens,
                )
            )
            batch_timings.append(perf_counter() - batch_start)

        depth_diagnostics.append(
            {
                "depth": depth,
                "input_units": len(current_units),
                "input_token_estimate": combined_tokens,
                "batch_count": len(batches),
                "batch_timings_s": batch_timings,
            }
        )

        current_units = [summary.strip() for summary in batch_summaries if summary.strip()]
        if not current_units:
            raise OllamaError("Structured recursive summary produced no content.")

    final_text = "\n\n".join(current_units).strip()
    final_summary = _summarize_batch(
        client=client,
        model=summary_model,
        batch_text=final_text,
        target_tokens=target_tokens,
        output_tokens=summary_output_tokens,
    )
    if approximate_token_count(final_summary) <= target_tokens:
        return final_summary, {
            "depths": depth_diagnostics,
            "final_token_estimate": approximate_token_count(final_summary),
            "summary_model": summary_model,
        }

    packed_summary = _pack_structured_summary(final_summary, budget_tokens=target_tokens)
    return packed_summary, {
        "depths": depth_diagnostics,
        "final_token_estimate": approximate_token_count(packed_summary),
        "summary_model": summary_model,
        "post_processing": "budget_packed_summary",
    }


def _split_structured_blocks(structured_context: str) -> list[str]:
    return [
        block.strip()
        for block in _STRUCTURED_BLOCK_SPLIT_PATTERN.split(structured_context.strip())
        if block.strip()
    ]


def _group_units_by_budget(
    units: list[str],
    *,
    batch_budget_tokens: int,
) -> list[str]:
    groups: list[list[str]] = []
    current_group: list[str] = []

    for unit in units:
        candidate = "\n\n".join([*current_group, unit]).strip()
        if current_group and approximate_token_count(candidate) > batch_budget_tokens:
            groups.append(current_group)
            current_group = [unit]
            continue
        current_group.append(unit)

    if current_group:
        groups.append(current_group)

    return ["\n\n".join(group).strip() for group in groups if group]


def _summarize_batch(
    *,
    client: OllamaClient,
    model: str,
    batch_text: str,
    target_tokens: int,
    output_tokens: int,
) -> str:
    prompt = (
        "Compress the structured evidence below into a concise structured summary.\n\n"
        "Requirements:\n"
        "- Preserve claims, negation, conditions, temporal constraints, quantities, entities, and explicit sources.\n"
        "- Prefer short prose plus compact bullet points when useful.\n"
        "- Keep wording faithful to the evidence.\n"
        f"- Aim to stay within about {target_tokens} tokens if this were the final summary.\n\n"
        "Structured evidence:\n"
        f"{batch_text}"
    )
    result = client.chat(
        model=model,
        messages=[
            {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        options={
            "temperature": 0.0,
            "num_predict": output_tokens,
        },
    )
    return result.content.strip()


def _pack_structured_summary(summary_text: str, *, budget_tokens: int) -> str:
    lines = [line.strip() for line in summary_text.splitlines() if line.strip()]
    ranked_blocks = [
        build_budgeted_block(
            block_id=f"L{index:02d}",
            text=line,
            rendered_text=line,
        )
        for index, line in enumerate(lines, start=1)
    ]
    selected = pack_ranked_blocks(ranked_blocks, budget_tokens=budget_tokens)
    if not selected:
        return ""
    return "\n".join(block.text for block in selected)
