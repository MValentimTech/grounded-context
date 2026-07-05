"""Persist checkpoints and phase summaries for retrieval-refinement runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from grounded_context.artifacts.io import (
    load_json,
    load_jsonl_tolerant,
    write_json,
    write_jsonl,
)

from .candidates import RefinementCandidate
from .summaries import build_phase_summary

__all__ = [
    "PhaseCheckpointState",
    "candidate_checkpoint_paths",
    "load_phase_checkpoint",
    "reset_partial_candidate_checkpoint",
    "write_candidate_checkpoint",
    "write_candidate_progress",
    "write_phase_checkpoint",
]


@dataclass(frozen=True)
class CandidateCheckpointPaths:
    """All checkpoint paths associated with one candidate."""

    rows_path: Path
    summary_path: Path
    progress_path: Path


@dataclass
class PhaseCheckpointState:
    """In-memory checkpoint state for one refinement phase."""

    rows_by_candidate: dict[str, list[dict[str, object]]]
    summaries_by_candidate: dict[str, dict[str, object]]
    failures_by_candidate: dict[str, dict[str, object]]


def candidate_checkpoint_paths(
    *,
    phase_dir: Path,
    candidate_id: str,
) -> CandidateCheckpointPaths:
    """Resolve the three files used to resume one refinement candidate."""

    candidate_dir = phase_dir / "candidates"
    return CandidateCheckpointPaths(
        rows_path=candidate_dir / f"{candidate_id}.rows.jsonl",
        summary_path=candidate_dir / f"{candidate_id}.summary.json",
        progress_path=candidate_dir / f"{candidate_id}.progress.json",
    )


def reset_partial_candidate_checkpoint(
    *,
    phase_dir: Path,
    candidate_id: str,
) -> None:
    """Clear orphan partial files when a candidate must restart from scratch."""

    paths = candidate_checkpoint_paths(
        phase_dir=phase_dir,
        candidate_id=candidate_id,
    )
    if paths.summary_path.exists():
        return
    for path in (paths.rows_path, paths.progress_path):
        if path.exists():
            path.unlink()


def load_phase_checkpoint(
    *,
    phase_dir: Path,
    candidates: tuple[RefinementCandidate, ...],
) -> PhaseCheckpointState:
    """Load per-candidate checkpoint state for one phase."""

    rows_by_candidate: dict[str, list[dict[str, object]]] = {}
    summaries_by_candidate: dict[str, dict[str, object]] = {}

    for candidate in candidates:
        paths = candidate_checkpoint_paths(
            phase_dir=phase_dir,
            candidate_id=candidate.candidate_id,
        )
        if not paths.rows_path.exists() or not paths.summary_path.exists():
            continue
        candidate_rows, _ = load_jsonl_tolerant(paths.rows_path)
        rows_by_candidate[candidate.candidate_id] = candidate_rows
        summaries_by_candidate[candidate.candidate_id] = load_json(paths.summary_path)

    phase_summary_path = phase_dir / "retrieval_refinement_summary.json"
    failures_by_candidate: dict[str, dict[str, object]] = {}
    if phase_summary_path.exists():
        summary_payload = load_json(phase_summary_path)
        for failure_row in summary_payload.get("failures") or []:
            candidate_id = failure_row.get("candidate_id")
            if isinstance(candidate_id, str) and candidate_id not in summaries_by_candidate:
                failures_by_candidate[candidate_id] = failure_row

    return PhaseCheckpointState(
        rows_by_candidate=rows_by_candidate,
        summaries_by_candidate=summaries_by_candidate,
        failures_by_candidate=failures_by_candidate,
    )


def write_candidate_progress(
    *,
    phase_dir: Path,
    candidate: RefinementCandidate,
    status: str,
    completed_case_count: int,
    total_case_count: int,
    completed_row_count: int,
    total_row_count: int,
    last_case_id: str | None = None,
) -> None:
    """Write the current per-candidate progress payload."""

    paths = candidate_checkpoint_paths(
        phase_dir=phase_dir,
        candidate_id=candidate.candidate_id,
    )
    payload = {
        "candidate_id": candidate.candidate_id,
        "phase": candidate.phase,
        "status": status,
        "completed_case_count": completed_case_count,
        "total_case_count": total_case_count,
        "completed_row_count": completed_row_count,
        "total_row_count": total_row_count,
        "scenario_names": list(candidate.scenario_names),
    }
    if last_case_id is not None:
        payload["last_case_id"] = last_case_id
    write_json(payload, paths.progress_path)


def write_candidate_checkpoint(
    *,
    phase_dir: Path,
    candidate: RefinementCandidate,
    rows: list[dict[str, object]],
    candidate_summary: dict[str, object],
) -> None:
    """Write the final per-candidate checkpoint artifacts."""

    paths = candidate_checkpoint_paths(
        phase_dir=phase_dir,
        candidate_id=candidate.candidate_id,
    )
    write_jsonl(rows, paths.rows_path)
    write_json(candidate_summary, paths.summary_path)
    if paths.progress_path.exists():
        paths.progress_path.unlink()


def write_phase_checkpoint(
    *,
    phase_dir: Path,
    candidates: tuple[RefinementCandidate, ...],
    checkpoint_state: PhaseCheckpointState,
) -> dict[str, object]:
    """Write the phase summary plus the flattened row file used for review and resume."""

    phase_summary, all_rows = build_phase_summary(
        candidates=candidates,
        rows_by_candidate=checkpoint_state.rows_by_candidate,
        summaries_by_candidate=checkpoint_state.summaries_by_candidate,
        failures_by_candidate=checkpoint_state.failures_by_candidate,
    )
    write_jsonl(all_rows, phase_dir / "retrieval_refinement_rows.jsonl")
    write_json(phase_summary, phase_dir / "retrieval_refinement_summary.json")
    return phase_summary
