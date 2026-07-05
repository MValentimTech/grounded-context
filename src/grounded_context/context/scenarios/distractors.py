"""Helpers for building distractor-heavy contexts from the ordered experiment corpus."""

from __future__ import annotations

from dataclasses import dataclass

from grounded_context.config.experiment import DEFAULT_MODERATE_NOISE_RATIO
from grounded_context.context.shared.text_blocks import (
    join_compact_text_blocks,
    sanitize_model_facing_context,
)
from grounded_context.context.structure import (
    StructuredContextBlock,
    reindex_structured_block_groups,
    render_structured_blocks,
)


_LAYOUT_SECTIONS = {
    "mid": ("noise", "useful", "noise"),
    "top": ("useful", "noise"),
    "bottom": ("noise", "useful"),
    "top_and_mid": ("useful", "noise", "useful", "noise"),
    "mid_and_bottom": ("noise", "useful", "noise", "useful"),
}


@dataclass(frozen=True)
class ContextSource:
    """Single case context available as ordered distractor material."""

    case_id: str
    context: str


def _select_ordered_distractor_sources(
    ordered_context_sources: tuple[ContextSource, ...],
    *,
    case_id: str | None,
    distractor_level: str,
    moderate_noise_ratio: float,
) -> list[ContextSource]:
    available_sources = [
        source
        for source in ordered_context_sources
        if source.context.strip() and source.case_id != case_id
    ]
    if distractor_level == "full":
        return available_sources
    if distractor_level == "moderate":
        if not available_sources:
            return []
        selected_count = max(
            1,
            int(round(len(available_sources) * moderate_noise_ratio)),
        )
        return available_sources[:selected_count]
    raise ValueError(f"Unsupported distractor level: {distractor_level}")


def _split_sources_evenly(
    sources: list[ContextSource],
    *,
    part_count: int,
) -> list[list[ContextSource]]:
    if part_count <= 0:
        return []
    if not sources:
        return [[] for _ in range(part_count)]

    base_size = len(sources) // part_count
    remainder = len(sources) % part_count
    partitions: list[list[ContextSource]] = []
    cursor = 0
    for index in range(part_count):
        current_size = base_size + (1 if index < remainder else 0)
        partitions.append(sources[cursor : cursor + current_size])
        cursor += current_size
    return partitions


def _render_noise_section(
    sources: list[ContextSource],
) -> str | None:
    if not sources:
        return None

    rendered_cases: list[str] = []
    for source in sources:
        sanitized = sanitize_model_facing_context(source.context)
        if sanitized:
            rendered_cases.append(sanitized)
    if not rendered_cases:
        return None
    return join_compact_text_blocks(rendered_cases)


def _render_structured_distractor_context(
    *,
    section_specs: tuple[str, ...],
    noise_sections: list[list[ContextSource]],
    case_id: str | None,
    structured_case_blocks: dict[str, tuple[StructuredContextBlock, ...]],
    section_case_ids: dict[str, list[str]],
) -> str:
    if case_id is None or case_id not in structured_case_blocks:
        raise ValueError(
            "Structured distractor scenarios require precomputed structured blocks for the focal case."
        )

    ordered_block_groups: list[tuple[StructuredContextBlock, ...]] = []
    noise_index = 0
    for section_kind in section_specs:
        if section_kind == "useful":
            ordered_block_groups.append(structured_case_blocks[case_id])
            continue

        section_sources = noise_sections[noise_index]
        noise_index += 1
        section_case_ids[f"noise_section_{noise_index}"] = [
            source.case_id for source in section_sources
        ]
        for source in section_sources:
            block_group = structured_case_blocks.get(source.case_id)
            if block_group:
                ordered_block_groups.append(block_group)

    if not ordered_block_groups:
        return ""
    return render_structured_blocks(
        reindex_structured_block_groups(tuple(ordered_block_groups))
    )


def build_distractor_context(
    *,
    useful_context: str,
    ordered_context_sources: tuple[ContextSource, ...],
    case_id: str | None,
    structured_case_blocks: dict[str, tuple[StructuredContextBlock, ...]] | None = None,
    distractor_level: str,
    context_layout: str,
    moderate_noise_ratio: float = DEFAULT_MODERATE_NOISE_RATIO,
) -> tuple[str, dict[str, object]]:
    """Build one distractor context from the ordered experiment corpus."""

    section_specs = _LAYOUT_SECTIONS.get(context_layout)
    if section_specs is None:
        raise ValueError(f"Unsupported context layout: {context_layout}")

    selected_sources = _select_ordered_distractor_sources(
        ordered_context_sources,
        case_id=case_id,
        distractor_level=distractor_level,
        moderate_noise_ratio=moderate_noise_ratio,
    )
    noise_section_count = sum(1 for section_kind in section_specs if section_kind == "noise")
    noise_sections = _split_sources_evenly(
        selected_sources,
        part_count=noise_section_count,
    )

    section_case_ids: dict[str, list[str]] = {}
    noise_index = 0
    if structured_case_blocks is None:
        rendered_sections: list[str] = []
        for section_kind in section_specs:
            if section_kind == "useful":
                rendered_sections.append(useful_context.strip())
                continue

            section_sources = noise_sections[noise_index]
            noise_index += 1
            section_case_ids[f"noise_section_{noise_index}"] = [
                source.case_id for source in section_sources
            ]
            rendered_section = _render_noise_section(section_sources)
            if rendered_section is not None:
                rendered_sections.append(rendered_section)
        rendered_context = join_compact_text_blocks(rendered_sections)
    else:
        rendered_context = _render_structured_distractor_context(
            section_specs=section_specs,
            noise_sections=noise_sections,
            case_id=case_id,
            structured_case_blocks=structured_case_blocks,
            section_case_ids=section_case_ids,
        )

    diagnostics = {
        "distractor_level": distractor_level,
        "context_layout": context_layout,
        "selected_case_count": len(selected_sources),
        "selected_case_ids": [source.case_id for source in selected_sources],
        "section_case_ids": section_case_ids,
    }
    return rendered_context, diagnostics
