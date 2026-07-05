"""Helpers for metadata sidecars attached to prepared benchmark subsets."""

from __future__ import annotations

from pathlib import Path

from grounded_context.artifacts.io import load_json, write_json


def resolve_subset_metadata_path(path: str | Path) -> Path:
    """Return the metadata sidecar path stored alongside one prepared subset."""

    path = Path(path)
    return path.with_name(f"{path.stem}_metadata.json")


def write_prepared_subset_metadata(
    subset_path: str | Path,
    payload: dict[str, object],
) -> Path:
    """Write the metadata sidecar paired with one prepared subset."""

    metadata_path = resolve_subset_metadata_path(subset_path)
    write_json(payload, metadata_path)
    return metadata_path


def load_prepared_subset_metadata(
    subset_path: str | Path,
) -> dict[str, object] | None:
    """Load the metadata sidecar paired with one prepared subset when it exists."""

    metadata_path = resolve_subset_metadata_path(subset_path)
    if not metadata_path.exists():
        return None
    return load_json(metadata_path)
