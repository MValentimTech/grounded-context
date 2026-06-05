"""Helpers for building distractor-heavy benchmark-derived contexts."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from grounded_context.budgeting import (
    BudgetedBlockPool,
    BudgetedTextBlock,
    build_block_pool,
    build_budgeted_block,
    eligible_indices,
)
from grounded_context.prompting import build_titled_block
from grounded_context.text_blocks import approximate_token_count


DEFAULT_MODERATE_NOISE_TARGET_TOKENS = 3000
DEFAULT_FULL_NOISE_TARGET_TOKENS = 32000


@dataclass(frozen=True)
class ContextSource:
    """Single source context available as distractor material."""

    case_id: str
    source_id: str | None
    context: str


def split_context_blocks(context: str) -> list[str]:
    """Split a context into complete passage-sized blocks."""

    return [block.strip() for block in re.split(r"\n\s*\n", context.strip()) if block.strip()]


def build_distractor_context(
    *,
    useful_context: str,
    distractor_sources: tuple[ContextSource, ...],
    case_id: str | None,
    source_id: str | None,
    distractor_level: str,
    context_layout: str,
    moderate_target_tokens: int = DEFAULT_MODERATE_NOISE_TARGET_TOKENS,
    full_target_tokens: int = DEFAULT_FULL_NOISE_TARGET_TOKENS,
    total_context_budget_tokens: int | None = None,
) -> str:
    """Build a benchmark-derived context window with budget-aware distractors."""

    distractor_budget = _resolve_budget(
        distractor_level,
        moderate_target_tokens=moderate_target_tokens,
        full_target_tokens=full_target_tokens,
    )
    seed_material = "|".join(
        [
            case_id or "",
            source_id or "",
            distractor_level,
            context_layout,
        ]
    )
    distractor_pool = _build_distractor_pool(
        distractor_sources=distractor_sources,
        case_id=case_id,
        source_id=source_id,
    )

    if context_layout == "mid":
        return _build_mid_layout(
            useful_context=useful_context,
            distractor_pool=distractor_pool,
            distractor_budget_tokens=distractor_budget,
            total_context_budget_tokens=total_context_budget_tokens,
            seed_material=seed_material,
        )
    if context_layout == "top_and_mid":
        return _build_top_and_mid_layout(
            useful_context=useful_context,
            distractor_pool=distractor_pool,
            distractor_budget_tokens=distractor_budget,
            total_context_budget_tokens=total_context_budget_tokens,
            seed_material=seed_material,
        )

    raise ValueError(f"Unsupported context layout: {context_layout}")


def _build_mid_layout(
    *,
    useful_context: str,
    distractor_pool: BudgetedBlockPool,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    seed_material: str,
) -> str:
    useful_cost = _section_cost("Relevant Context (Middle)", useful_context)
    prefix_title_cost = _title_cost("Distractor Context (Prefix)")
    suffix_title_cost = _title_cost("Distractor Context (Suffix)")
    available_distractor_budget = _cap_distractor_budget(
        distractor_budget_tokens=distractor_budget_tokens,
        total_context_budget_tokens=total_context_budget_tokens,
        reserved_cost=useful_cost + prefix_title_cost + suffix_title_cost,
    )

    left_budget = available_distractor_budget // 2
    right_budget = available_distractor_budget - left_budget
    left_blocks, used_indices = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=left_budget,
        seed_material=f"{seed_material}|prefix",
        title_cost=prefix_title_cost,
    )
    right_blocks, _ = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=right_budget,
        seed_material=f"{seed_material}|suffix",
        title_cost=suffix_title_cost,
        excluded_indices=used_indices,
    )

    return _render_layout(
        prefix_title="Distractor Context (Prefix)",
        prefix_blocks=left_blocks,
        top_context=None,
        middle_context=useful_context,
        suffix_title="Distractor Context (Suffix)",
        suffix_blocks=right_blocks,
    )


def _build_top_and_mid_layout(
    *,
    useful_context: str,
    distractor_pool: BudgetedBlockPool,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    seed_material: str,
) -> str:
    top_cost = _section_cost("Relevant Context (Top)", useful_context)
    middle_cost = _section_cost("Relevant Context (Middle)", useful_context)
    prefix_title_cost = _title_cost("Distractor Context (Prefix)")
    suffix_title_cost = _title_cost("Distractor Context (Suffix)")
    available_distractor_budget = _cap_distractor_budget(
        distractor_budget_tokens=distractor_budget_tokens,
        total_context_budget_tokens=total_context_budget_tokens,
        reserved_cost=top_cost + middle_cost + prefix_title_cost + suffix_title_cost,
    )

    left_budget = available_distractor_budget // 2
    right_budget = available_distractor_budget - left_budget
    left_blocks, used_indices = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=left_budget,
        seed_material=f"{seed_material}|prefix",
        title_cost=prefix_title_cost,
    )
    right_blocks, _ = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=right_budget,
        seed_material=f"{seed_material}|suffix",
        title_cost=suffix_title_cost,
        excluded_indices=used_indices,
    )

    return _render_layout(
        prefix_title="Distractor Context (Prefix)",
        prefix_blocks=left_blocks,
        top_context=useful_context,
        middle_context=useful_context,
        suffix_title="Distractor Context (Suffix)",
        suffix_blocks=right_blocks,
    )


def _build_distractor_pool(
    *,
    distractor_sources: tuple[ContextSource, ...],
    case_id: str | None,
    source_id: str | None,
) -> BudgetedBlockPool:
    blocks: list[BudgetedTextBlock] = []
    for source in distractor_sources:
        if case_id and source.case_id == case_id:
            continue
        if source_id and source.source_id == source_id:
            continue

        for block_index, block_text in enumerate(split_context_blocks(source.context), start=1):
            blocks.append(
                build_budgeted_block(
                    block_id=f"{source.case_id}:{source.source_id or 'na'}:{block_index}",
                    text=block_text,
                    metadata={
                        "case_id": source.case_id,
                        "source_id": source.source_id,
                    },
                )
            )

    return build_block_pool(blocks)


def _draw_budgeted_blocks(
    pool: BudgetedBlockPool,
    *,
    budget_tokens: int,
    seed_material: str,
    title_cost: int,
    excluded_indices: set[int] | None = None,
) -> tuple[list[BudgetedTextBlock], set[int]]:
    if budget_tokens <= title_cost or not pool.blocks:
        return [], set(excluded_indices or set())

    rng = random.Random(_stable_seed(seed_material))
    used_indices = set(excluded_indices or set())
    remaining_budget = budget_tokens - title_cost
    selected: list[BudgetedTextBlock] = []

    while True:
        eligible = list(
            eligible_indices(
                pool,
                remaining_budget=remaining_budget,
                excluded_indices=used_indices,
            )
        )
        if not eligible:
            break

        chosen_index = eligible[rng.randrange(len(eligible))]
        chosen_block = pool.blocks[chosen_index]
        selected.append(chosen_block)
        used_indices.add(chosen_index)
        remaining_budget -= chosen_block.render_cost

    return selected, used_indices


def _render_layout(
    *,
    prefix_title: str,
    prefix_blocks: list[BudgetedTextBlock],
    top_context: str | None,
    middle_context: str,
    suffix_title: str,
    suffix_blocks: list[BudgetedTextBlock],
) -> str:
    sections: list[str] = []

    if top_context:
        sections.append(build_titled_block("Relevant Context (Top)", top_context))

    if prefix_blocks:
        sections.append(
            build_titled_block(
                prefix_title,
                "\n\n".join(block.text for block in prefix_blocks),
            )
        )

    sections.append(build_titled_block("Relevant Context (Middle)", middle_context))

    if suffix_blocks:
        sections.append(
            build_titled_block(
                suffix_title,
                "\n\n".join(block.text for block in suffix_blocks),
            )
        )

    return "\n\n".join(sections)


def _resolve_budget(
    distractor_level: str,
    *,
    moderate_target_tokens: int,
    full_target_tokens: int,
) -> int:
    if distractor_level == "moderate":
        return moderate_target_tokens
    if distractor_level == "full":
        return full_target_tokens
    raise ValueError(f"Unsupported distractor level: {distractor_level}")


def _cap_distractor_budget(
    *,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    reserved_cost: int,
) -> int:
    if total_context_budget_tokens is None:
        return distractor_budget_tokens
    return max(0, min(distractor_budget_tokens, total_context_budget_tokens - reserved_cost))


def _section_cost(title: str, content: str) -> int:
    return approximate_token_count(build_titled_block(title, content))


def _title_cost(title: str) -> int:
    underline = "-" * len(title)
    return approximate_token_count(f"{title}\n{underline}")


def _stable_seed(seed_material: str) -> int:
    digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)
