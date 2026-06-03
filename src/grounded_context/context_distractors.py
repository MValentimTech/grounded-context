"""Helpers for building distractor-heavy benchmark-derived contexts."""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from grounded_context.prompting import build_titled_block


DEFAULT_MODERATE_NOISE_TARGET_TOKENS = 3000
DEFAULT_FULL_NOISE_TARGET_TOKENS = 32000


@dataclass(frozen=True)
class ContextSource:
    """Single source context available as distractor material."""

    case_id: str
    source_id: str | None
    context: str


def approximate_token_count(text: str) -> int:
    """Estimate token count using a simple word and punctuation split."""

    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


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
) -> str:
    """Build a benchmark-derived context window with distractors."""

    budget_tokens = _resolve_budget(
        distractor_level,
        moderate_target_tokens=moderate_target_tokens,
        full_target_tokens=full_target_tokens,
    )
    distractor_blocks = _select_distractor_blocks(
        distractor_sources=distractor_sources,
        case_id=case_id,
        source_id=source_id,
        budget_tokens=budget_tokens,
        seed_material="|".join(
            [
                case_id or "",
                source_id or "",
                distractor_level,
                context_layout,
            ]
        ),
    )

    if context_layout == "mid":
        return _build_mid_layout(useful_context, distractor_blocks)
    if context_layout == "top_and_mid":
        return _build_top_and_mid_layout(useful_context, distractor_blocks)

    raise ValueError(f"Unsupported context layout: {context_layout}")


def _build_mid_layout(useful_context: str, distractor_blocks: list[str]) -> str:
    split_index = len(distractor_blocks) // 2
    prefix_blocks = distractor_blocks[:split_index]
    suffix_blocks = distractor_blocks[split_index:]

    sections: list[str] = []
    if prefix_blocks:
        sections.append(
            build_titled_block(
                "Distractor Context (Prefix)",
                "\n\n".join(prefix_blocks),
            )
        )

    sections.append(build_titled_block("Relevant Context (Middle)", useful_context))

    if suffix_blocks:
        sections.append(
            build_titled_block(
                "Distractor Context (Suffix)",
                "\n\n".join(suffix_blocks),
            )
        )

    return "\n\n".join(sections)


def _build_top_and_mid_layout(useful_context: str, distractor_blocks: list[str]) -> str:
    split_index = len(distractor_blocks) // 2
    prefix_blocks = distractor_blocks[:split_index]
    suffix_blocks = distractor_blocks[split_index:]

    sections = [build_titled_block("Relevant Context (Top)", useful_context)]

    if prefix_blocks:
        sections.append(
            build_titled_block(
                "Distractor Context (Prefix)",
                "\n\n".join(prefix_blocks),
            )
        )

    sections.append(build_titled_block("Relevant Context (Middle)", useful_context))

    if suffix_blocks:
        sections.append(
            build_titled_block(
                "Distractor Context (Suffix)",
                "\n\n".join(suffix_blocks),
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


def _select_distractor_blocks(
    *,
    distractor_sources: tuple[ContextSource, ...],
    case_id: str | None,
    source_id: str | None,
    budget_tokens: int,
    seed_material: str,
) -> list[str]:
    blocks: list[str] = []
    for source in distractor_sources:
        if case_id and source.case_id == case_id:
            continue
        if source_id and source.source_id == source_id:
            continue
        blocks.extend(split_context_blocks(source.context))

    if not blocks:
        return []

    rng = random.Random(_stable_seed(seed_material))
    rng.shuffle(blocks)

    selected: list[str] = []
    current_budget = 0
    for block in blocks:
        selected.append(block)
        current_budget += approximate_token_count(block)
        if current_budget >= budget_tokens:
            break

    return selected


def _stable_seed(seed_material: str) -> int:
    digest = hashlib.sha256(seed_material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)
