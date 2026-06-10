"""Structured summary helpers built on top of the semantic context engine."""

from __future__ import annotations

import re
from time import perf_counter

from grounded_context.context.budgeting import build_budgeted_block, pack_ranked_blocks
from grounded_context.runtime.config import load_runtime_config
from grounded_context.context.structure import (
    structure_context_with_diagnostics,
    summarize_context_window_with_diagnostics,
)
from grounded_context.inference.common import ChatClient, InferenceError
from grounded_context.inference.factory import build_chat_client
from grounded_context.context.text_blocks import approximate_token_count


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
_BATCH_SUMMARY_CACHE: dict[tuple[str, str, int, int], str] = {}


def structured_summarize_context_window(context: str, *, target_tokens: int) -> str:
    """Build a structured summary from a raw context window."""

    summarized, _ = structured_summarize_context_window_with_diagnostics(
        context,
        target_tokens=target_tokens,
    )
    return summarized


def build_global_structured_summary(context: str, *, target_tokens: int) -> str:
    """Build one reusable structured summary for a shared distractor pool."""

    summarized, _ = build_global_structured_summary_with_diagnostics(
        context,
        target_tokens=target_tokens,
    )
    return summarized


def build_global_structured_summary_with_diagnostics(
    context: str,
    *,
    target_tokens: int,
) -> tuple[str, dict[str, object]]:
    """Structure a shared distractor pool once and deterministically pack it to budget."""

    diagnostics: dict[str, object] = {
        "mode": "global_structured_summary",
        "target_tokens": target_tokens,
        "timings_s": {},
    }

    structure_start = perf_counter()
    structured_context, structure_diagnostics = structure_context_with_diagnostics(context)
    diagnostics["timings_s"]["structuring"] = perf_counter() - structure_start
    diagnostics["structuring"] = structure_diagnostics

    structured_token_estimate = approximate_token_count(structured_context)
    diagnostics["structured_token_estimate"] = structured_token_estimate
    if target_tokens <= 0 or structured_token_estimate <= target_tokens:
        diagnostics["selected_strategy"] = "structured_passthrough"
        diagnostics["final_token_estimate"] = structured_token_estimate
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return structured_context, diagnostics

    packing_start = perf_counter()
    packed_summary = _pack_structured_blocks_in_order(
        structured_context,
        budget_tokens=target_tokens,
    )
    diagnostics["timings_s"]["packing"] = perf_counter() - packing_start
    diagnostics["selected_strategy"] = "structured_budget_packing"
    diagnostics["final_token_estimate"] = approximate_token_count(packed_summary)
    diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
    return packed_summary, diagnostics


def structured_summarize_context_window_with_diagnostics(
    context: str,
    *,
    target_tokens: int,
    hard_cap_tokens: int | None = None,
) -> tuple[str, dict[str, object]]:
    """Structure a context first, then summarize it recursively under a target budget."""

    hard_cap_tokens = max(target_tokens, hard_cap_tokens or target_tokens)
    diagnostics: dict[str, object] = {
        "mode": "structured_recursive_summary",
        "target_tokens": target_tokens,
        "hard_cap_tokens": hard_cap_tokens,
        "packing_applied": False,
        "timings_s": {},
    }

    structure_start = perf_counter()
    structured_context, structure_diagnostics = structure_context_with_diagnostics(context)
    diagnostics["timings_s"]["structuring"] = perf_counter() - structure_start
    diagnostics["structuring"] = structure_diagnostics

    if not structured_context.strip() or target_tokens <= 0:
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return structured_context, diagnostics

    structured_token_estimate = approximate_token_count(structured_context)
    diagnostics["structured_token_estimate"] = structured_token_estimate
    if structured_token_estimate <= hard_cap_tokens:
        diagnostics["selected_strategy"] = "structured_passthrough"
        diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
        return structured_context, diagnostics

    summary_start = perf_counter()
    try:
        summarized_text, recursion_diagnostics = _recursive_structured_summary(
            structured_context,
            target_tokens=target_tokens,
            hard_cap_tokens=hard_cap_tokens,
        )
        diagnostics["selected_strategy"] = "structured_recursive_summary"
        diagnostics["recursive_summary"] = recursion_diagnostics
    except InferenceError as error:
        summarized_text, fallback_diagnostics = summarize_context_window_with_diagnostics(
            context,
            target_tokens=target_tokens,
        )
        diagnostics["selected_strategy"] = "extractive_fallback"
        diagnostics["fallback_reason"] = str(error)
        diagnostics["fallback_summary"] = fallback_diagnostics
    diagnostics["final_token_estimate"] = approximate_token_count(summarized_text)
    diagnostics["packing_applied"] = bool(
        diagnostics.get("recursive_summary", {}).get("packing_applied")
    )
    diagnostics["timings_s"]["summary"] = perf_counter() - summary_start
    diagnostics["timings_s"]["total"] = sum(diagnostics["timings_s"].values())
    return summarized_text, diagnostics


def _recursive_structured_summary(
    structured_context: str,
    *,
    target_tokens: int,
    hard_cap_tokens: int,
) -> tuple[str, dict[str, object]]:
    config = load_runtime_config()
    client = build_chat_client(config)
    if config.llm_prewarm:
        client.warm_model(
            model=config.generator_model,
            keep_alive=config.llm_keep_alive,
        )
    current_units = _split_structured_blocks(structured_context)
    depth_diagnostics: list[dict[str, object]] = []
    summary_model = config.generator_model
    summary_output_tokens = min(config.num_predict, STRUCTURED_SUMMARY_OUTPUT_TOKENS)
    summary_keep_alive = config.llm_keep_alive

    for depth in range(STRUCTURED_SUMMARY_MAX_DEPTH):
        combined_text = "\n\n".join(current_units).strip()
        combined_tokens = approximate_token_count(combined_text)
        if combined_tokens <= hard_cap_tokens:
            return combined_text, {
                "depths": depth_diagnostics,
                "final_token_estimate": combined_tokens,
                "summary_model": summary_model,
                "packing_applied": False,
            }
        if len(current_units) <= 1:
            break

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
                    hard_cap_tokens=hard_cap_tokens,
                    output_tokens=summary_output_tokens,
                    keep_alive=summary_keep_alive,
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
            raise InferenceError("Structured recursive summary produced no content.")

    final_text = "\n\n".join(current_units).strip()
    final_summary = _summarize_batch(
        client=client,
        model=summary_model,
        batch_text=final_text,
        target_tokens=target_tokens,
        hard_cap_tokens=hard_cap_tokens,
        output_tokens=summary_output_tokens,
        keep_alive=summary_keep_alive,
    )
    final_summary_tokens = approximate_token_count(final_summary)
    if final_summary_tokens <= hard_cap_tokens:
        return final_summary, {
            "depths": depth_diagnostics,
            "final_token_estimate": final_summary_tokens,
            "summary_model": summary_model,
            "packing_applied": False,
        }

    packed_summary = _pack_structured_summary(final_summary, budget_tokens=target_tokens)
    packed_summary_tokens = approximate_token_count(packed_summary)
    return packed_summary, {
        "depths": depth_diagnostics,
        "final_token_estimate": packed_summary_tokens,
        "summary_model": summary_model,
        "post_processing": "budget_packed_summary",
        "packing_applied": True,
        "pre_packing_token_estimate": final_summary_tokens,
        "post_packing_token_estimate": packed_summary_tokens,
        "summary_overflow_margin": max(0, final_summary_tokens - hard_cap_tokens),
        "estimated_trim_ratio": (
            0.0
            if final_summary_tokens <= 0
            else max(0.0, 1.0 - (packed_summary_tokens / final_summary_tokens))
        ),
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
    client: ChatClient,
    model: str,
    batch_text: str,
    target_tokens: int,
    hard_cap_tokens: int,
    output_tokens: int,
    keep_alive: str | None,
) -> str:
    cache_key = (model, batch_text, target_tokens, output_tokens)
    cached = _BATCH_SUMMARY_CACHE.get(cache_key)
    if cached is not None:
        return cached
    prompt = (
        "Compress the structured evidence below into a concise structured summary.\n\n"
        "Requirements:\n"
        "- Preserve claims, negation, conditions, temporal constraints, quantities, entities, and explicit sources.\n"
        "- Prefer short prose plus compact bullet points when useful.\n"
        "- Keep wording faithful to the evidence.\n"
        f"- Aim to stay near {target_tokens} tokens and do not exceed about {hard_cap_tokens} tokens if this were the final summary.\n\n"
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
        keep_alive=keep_alive,
    )
    summarized = result.content.strip()
    _BATCH_SUMMARY_CACHE[cache_key] = summarized
    return summarized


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


def _pack_structured_blocks_in_order(structured_context: str, *, budget_tokens: int) -> str:
    ordered_blocks = [
        build_budgeted_block(
            block_id=f"B{index:02d}",
            text=block,
            rendered_text=block,
        )
        for index, block in enumerate(_split_structured_blocks(structured_context), start=1)
    ]
    if not ordered_blocks:
        return ""

    selected_blocks: list[str] = []
    for block in ordered_blocks:
        candidate_blocks = [*selected_blocks, block.text]
        candidate_text = "\n\n".join(candidate_blocks)
        if approximate_token_count(candidate_text) > budget_tokens:
            break
        selected_blocks.append(block.text)

    if selected_blocks:
        return "\n\n".join(selected_blocks)

    fallback = pack_ranked_blocks(ordered_blocks, budget_tokens=budget_tokens)
    return "\n\n".join(block.text for block in fallback)

