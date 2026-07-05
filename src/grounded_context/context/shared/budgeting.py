"""Estimate how much room remains for model-facing context blocks."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from typing import Any, Iterable

from grounded_context.config.experiment import DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS
from .text_blocks import approximate_token_count, render_titled_block


# Small separator overhead applied when blocks are joined with blank lines.
DEFAULT_BLOCK_SEPARATOR_TOKENS = 2
DEFAULT_CONTEXT_PLACEHOLDER = "__CONTEXT_PLACEHOLDER__"


@dataclass(frozen=True)
class BudgetedTextBlock:
    """Reusable text unit with precomputed budgeting information."""

    block_id: str
    text: str
    token_count: int
    render_cost: int
    metadata: dict[str, Any] = field(default_factory=dict)


def compute_context_block_wrapper_cost(
    *,
    title: str = "Context",
    placeholder: str = DEFAULT_CONTEXT_PLACEHOLDER,
) -> int:
    """Return the prompt-token overhead added by the rendered context wrapper alone."""

    rendered_placeholder = render_titled_block(title, placeholder)
    return max(
        0,
        approximate_token_count(rendered_placeholder)
        - approximate_token_count(placeholder),
    )


def resolve_context_copy_budget_tokens(
    *,
    prompt_budget_total: int | None,
    system_message: str | None,
    user_prompt_block: str,
    reiterated_instruction: str | None,
    disable_thinking: bool,
    user_prompt_repeat_count: int,
    context_repeat_count: int,
    context_wrapper_token_cost: int | None = None,
) -> int | None:
    """Compute how many prompt tokens remain for copied context evidence."""

    if prompt_budget_total is None:
        return None

    reserved_tokens = 0
    if system_message:
        reserved_tokens += approximate_token_count(system_message)

    reserved_tokens += (
        approximate_token_count(user_prompt_block) * user_prompt_repeat_count
    )

    if disable_thinking:
        reserved_tokens += approximate_token_count("/no_think")

    if reiterated_instruction:
        reserved_tokens += approximate_token_count(reiterated_instruction)

    reserved_tokens += (
        (context_wrapper_token_cost or compute_context_block_wrapper_cost())
        * context_repeat_count
    )

    remaining_budget = max(0, prompt_budget_total - reserved_tokens)
    return remaining_budget // max(1, context_repeat_count)


def build_budgeted_block(
    *,
    block_id: str,
    text: str,
    rendered_text: str | None = None,
    separator_token_cost: int = DEFAULT_BLOCK_SEPARATOR_TOKENS,
    metadata: dict[str, Any] | None = None,
) -> BudgetedTextBlock:
    """Build one budget-aware block using either raw or rendered text."""

    normalized_text = text.strip()
    normalized_rendered = (
        rendered_text.strip() if rendered_text is not None else normalized_text
    )
    token_count = approximate_token_count(normalized_text)
    render_cost = approximate_token_count(normalized_rendered) + separator_token_cost
    return BudgetedTextBlock(
        block_id=block_id,
        text=normalized_text,
        token_count=token_count,
        render_cost=render_cost,
        metadata=metadata or {},
    )


def pack_ranked_blocks(
    ranked_blocks: Iterable[BudgetedTextBlock],
    *,
    budget_tokens: int | None,
) -> tuple[BudgetedTextBlock, ...]:
    """Greedily keep ranked blocks while respecting the remaining budget."""

    ranked = tuple(ranked_blocks)
    if budget_tokens is None:
        return ranked
    if budget_tokens <= 0:
        return ()

    selected: list[BudgetedTextBlock] = []
    remaining_budget = budget_tokens
    remaining_costs = sorted(block.render_cost for block in ranked)

    for block in ranked:
        removal_index = bisect_left(remaining_costs, block.render_cost)
        if removal_index < len(remaining_costs):
            remaining_costs.pop(removal_index)

        if block.render_cost <= remaining_budget:
            selected.append(block)
            remaining_budget -= block.render_cost

        if remaining_budget <= 0:
            break
        if remaining_costs and remaining_budget < remaining_costs[0]:
            break

    return tuple(selected)
