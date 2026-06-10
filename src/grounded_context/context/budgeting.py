"""Shared prompt-budget helpers used across context assembly paths."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from typing import Any, Iterable

from grounded_context.context.text_blocks import approximate_token_count


# Small separator overhead applied when blocks are joined with blank lines.
DEFAULT_BLOCK_SEPARATOR_TOKENS = 2
# Buffer reserved to absorb approximation error between local counting and model tokenization.
DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS = 512


@dataclass(frozen=True)
class BudgetedTextBlock:
    """Reusable text unit with precomputed budgeting information."""

    block_id: str
    text: str
    token_count: int
    render_cost: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BudgetedBlockPool:
    """Collection plus a cost-sorted view for efficient eligibility checks."""

    blocks: tuple[BudgetedTextBlock, ...]
    sorted_indices_by_cost: tuple[int, ...]
    sorted_costs: tuple[int, ...]


def compute_prompt_budget(
    *,
    model_context_window: int,
    output_token_reserve: int,
    safety_margin_tokens: int = DEFAULT_PROMPT_SAFETY_MARGIN_TOKENS,
) -> int:
    """Compute the maximum prompt budget available for assembly."""

    budget = model_context_window - output_token_reserve - safety_margin_tokens
    return max(0, budget)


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
    normalized_rendered = rendered_text.strip() if rendered_text is not None else normalized_text
    token_count = approximate_token_count(normalized_text)
    render_cost = approximate_token_count(normalized_rendered) + separator_token_cost
    return BudgetedTextBlock(
        block_id=block_id,
        text=normalized_text,
        token_count=token_count,
        render_cost=render_cost,
        metadata=metadata or {},
    )


def build_block_pool(blocks: Iterable[BudgetedTextBlock]) -> BudgetedBlockPool:
    """Build a reusable block pool plus a cost-sorted view."""

    block_tuple = tuple(blocks)
    sorted_indices = tuple(
        sorted(
            range(len(block_tuple)),
            key=lambda index: (block_tuple[index].render_cost, block_tuple[index].block_id),
        )
    )
    sorted_costs = tuple(block_tuple[index].render_cost for index in sorted_indices)
    return BudgetedBlockPool(
        blocks=block_tuple,
        sorted_indices_by_cost=sorted_indices,
        sorted_costs=sorted_costs,
    )


def eligible_indices(
    pool: BudgetedBlockPool,
    *,
    remaining_budget: int,
    excluded_indices: set[int] | None = None,
) -> tuple[int, ...]:
    """Return indices whose render cost fits the remaining budget."""

    if remaining_budget <= 0 or not pool.blocks:
        return ()

    upper_bound = bisect_right(pool.sorted_costs, remaining_budget)
    blocked = excluded_indices or set()
    return tuple(
        index
        for index in pool.sorted_indices_by_cost[:upper_bound]
        if index not in blocked
    )


def min_remaining_cost(
    blocks: Iterable[BudgetedTextBlock],
    *,
    excluded_ids: set[str] | None = None,
) -> int | None:
    """Return the cheapest remaining render cost, if any."""

    blocked = excluded_ids or set()
    remaining_costs = [
        block.render_cost for block in blocks if block.block_id not in blocked
    ]
    if not remaining_costs:
        return None
    return min(remaining_costs)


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

