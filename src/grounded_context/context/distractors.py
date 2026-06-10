"""Helpers for building distractor-heavy benchmark-derived contexts."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from grounded_context.context.budgeting import (
    BudgetedBlockPool,
    BudgetedTextBlock,
    build_block_pool,
    build_budgeted_block,
    eligible_indices,
)
from grounded_context.prompts.base import build_titled_block
from grounded_context.context.text_blocks import approximate_token_count
from grounded_context.runtime.config import (
    DEFAULT_FULL_NOISE_TARGET_TOKENS as DEFAULT_RUNTIME_FULL_NOISE_TARGET_TOKENS,
    DEFAULT_MODERATE_NOISE_TARGET_TOKENS as DEFAULT_RUNTIME_MODERATE_NOISE_TARGET_TOKENS,
)


DEFAULT_MODERATE_NOISE_TARGET_TOKENS = DEFAULT_RUNTIME_MODERATE_NOISE_TARGET_TOKENS
DEFAULT_FULL_NOISE_TARGET_TOKENS = DEFAULT_RUNTIME_FULL_NOISE_TARGET_TOKENS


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
    if context_layout == "top":
        return _build_top_layout(
            useful_context=useful_context,
            distractor_pool=distractor_pool,
            distractor_budget_tokens=distractor_budget,
            total_context_budget_tokens=total_context_budget_tokens,
            seed_material=seed_material,
        )
    if context_layout == "bottom":
        return _build_bottom_layout(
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
    if context_layout == "mid_and_bottom":
        return _build_mid_and_bottom_layout(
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

    return _render_sections(
        [
            _render_distractor_section("Distractor Context (Prefix)", left_blocks),
            build_titled_block("Relevant Context (Middle)", useful_context),
            _render_distractor_section("Distractor Context (Suffix)", right_blocks),
        ]
    )


def _build_top_layout(
    *,
    useful_context: str,
    distractor_pool: BudgetedBlockPool,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    seed_material: str,
) -> str:
    top_cost = _section_cost("Relevant Context (Top)", useful_context)
    suffix_title_cost = _title_cost("Distractor Context (Suffix)")
    available_distractor_budget = _cap_distractor_budget(
        distractor_budget_tokens=distractor_budget_tokens,
        total_context_budget_tokens=total_context_budget_tokens,
        reserved_cost=top_cost + suffix_title_cost,
    )

    suffix_blocks, _ = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=available_distractor_budget,
        seed_material=f"{seed_material}|suffix",
        title_cost=suffix_title_cost,
    )

    return _render_sections(
        [
            build_titled_block("Relevant Context (Top)", useful_context),
            _render_distractor_section("Distractor Context (Suffix)", suffix_blocks),
        ]
    )


def _build_bottom_layout(
    *,
    useful_context: str,
    distractor_pool: BudgetedBlockPool,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    seed_material: str,
) -> str:
    bottom_cost = _section_cost("Relevant Context (Bottom)", useful_context)
    prefix_title_cost = _title_cost("Distractor Context (Prefix)")
    available_distractor_budget = _cap_distractor_budget(
        distractor_budget_tokens=distractor_budget_tokens,
        total_context_budget_tokens=total_context_budget_tokens,
        reserved_cost=bottom_cost + prefix_title_cost,
    )

    prefix_blocks, _ = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=available_distractor_budget,
        seed_material=f"{seed_material}|prefix",
        title_cost=prefix_title_cost,
    )

    return _render_sections(
        [
            _render_distractor_section("Distractor Context (Prefix)", prefix_blocks),
            build_titled_block("Relevant Context (Bottom)", useful_context),
        ]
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

    return _render_sections(
        [
            build_titled_block("Relevant Context (Top)", useful_context),
            _render_distractor_section("Distractor Context (Prefix)", left_blocks),
            build_titled_block("Relevant Context (Middle)", useful_context),
            _render_distractor_section("Distractor Context (Suffix)", right_blocks),
        ]
    )


def _build_mid_and_bottom_layout(
    *,
    useful_context: str,
    distractor_pool: BudgetedBlockPool,
    distractor_budget_tokens: int,
    total_context_budget_tokens: int | None,
    seed_material: str,
) -> str:
    middle_cost = _section_cost("Relevant Context (Middle)", useful_context)
    bottom_cost = _section_cost("Relevant Context (Bottom)", useful_context)
    prefix_title_cost = _title_cost("Distractor Context (Prefix)")
    bridge_title_cost = _title_cost("Distractor Context (Bridge)")
    available_distractor_budget = _cap_distractor_budget(
        distractor_budget_tokens=distractor_budget_tokens,
        total_context_budget_tokens=total_context_budget_tokens,
        reserved_cost=middle_cost + bottom_cost + prefix_title_cost + bridge_title_cost,
    )

    prefix_budget = available_distractor_budget // 2
    bridge_budget = available_distractor_budget - prefix_budget
    prefix_blocks, used_indices = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=prefix_budget,
        seed_material=f"{seed_material}|prefix",
        title_cost=prefix_title_cost,
    )
    bridge_blocks, _ = _draw_budgeted_blocks(
        distractor_pool,
        budget_tokens=bridge_budget,
        seed_material=f"{seed_material}|bridge",
        title_cost=bridge_title_cost,
        excluded_indices=used_indices,
    )

    return _render_sections(
        [
            _render_distractor_section("Distractor Context (Prefix)", prefix_blocks),
            build_titled_block("Relevant Context (Middle)", useful_context),
            _render_distractor_section("Distractor Context (Bridge)", bridge_blocks),
            build_titled_block("Relevant Context (Bottom)", useful_context),
        ]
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


def _render_distractor_section(
    title: str,
    blocks: list[BudgetedTextBlock],
) -> str | None:
    if not blocks:
        return None
    return build_titled_block(title, "\n\n".join(block.text for block in blocks))


def _render_sections(sections: list[str | None]) -> str:
    return "\n\n".join(section for section in sections if section)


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


