"""Create incremental response snapshots from one experiment directory."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


SNAPSHOT_DIR_NAME = "responses_snapshots_for_judges"
SNAPSHOT_FILE_PATTERN = re.compile(r"responses_judge_snapshot_part_(\d+)\.jsonl$")


def _load_jsonl_snapshot(path: Path) -> list[dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    rows: list[dict[str, object]] = []
    lines = text.splitlines()
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _next_part_number(snapshot_dir: Path) -> int:
    highest = 0
    for path in snapshot_dir.glob("responses_judge_snapshot_part_*.jsonl"):
        match = SNAPSHOT_FILE_PATTERN.fullmatch(path.name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def _load_already_exported_case_ids(snapshot_dir: Path) -> set[str]:
    exported_case_ids: set[str] = set()
    for path in sorted(snapshot_dir.glob("responses_judge_snapshot_part_*.jsonl")):
        for row in _load_jsonl_snapshot(path):
            exported_case_ids.add(str(row["case_id"]))
    return exported_case_ids


def _collect_completed_cases(
    run_rows: list[dict[str, object]],
    *,
    expected_variants: int,
) -> tuple[list[str], dict[str, list[dict[str, object]]]]:
    by_case: dict[str, list[dict[str, object]]] = defaultdict(list)
    case_order: list[str] = []
    for row in run_rows:
        case_id = str(row["case_id"])
        if case_id not in by_case:
            case_order.append(case_id)
        by_case[case_id].append(row)

    completed_case_ids = [
        case_id for case_id in case_order if len(by_case[case_id]) == expected_variants
    ]
    return completed_case_ids, dict(by_case)


def _resolve_expected_variants(run_dir: Path, run_rows: list[dict[str, object]]) -> int:
    checkpoint_path = run_dir / "checkpoint.json"
    if checkpoint_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        selected_variants = checkpoint.get("selected_variants")
        if isinstance(selected_variants, list) and selected_variants:
            return len(selected_variants)

    by_case: dict[str, int] = defaultdict(int)
    highest = 0
    for row in run_rows:
        case_id = str(row["case_id"])
        by_case[case_id] += 1
        highest = max(highest, by_case[case_id])
    if highest > 0:
        return highest

    raise FileNotFoundError(
        "Could not determine the expected variant count from checkpoint.json "
        "or responses.jsonl."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export the next snapshot batch of completed experiment responses."
        )
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to experiment_results/<run_dir>.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional maximum number of newly completed cases to export in this snapshot.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    responses_path = run_dir / "responses.jsonl"
    snapshot_dir = run_dir / SNAPSHOT_DIR_NAME
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    run_rows = _load_jsonl_snapshot(responses_path)
    expected_variants = _resolve_expected_variants(run_dir, run_rows)
    completed_case_ids, by_case = _collect_completed_cases(
        run_rows,
        expected_variants=expected_variants,
    )
    exported_case_ids = _load_already_exported_case_ids(snapshot_dir)
    pending_case_ids = [
        case_id
        for case_id in completed_case_ids
        if case_id not in exported_case_ids
    ]
    if args.max_cases is not None:
        pending_case_ids = pending_case_ids[: args.max_cases]

    print(f"Completed cases seen: {len(completed_case_ids)}")
    print(f"Already exported cases: {len(exported_case_ids)}")
    print(f"Pending completed cases: {len(pending_case_ids)}")
    if not pending_case_ids:
        print("No new completed cases were exported.")
        return

    snapshot_rows: list[dict[str, object]] = []
    for case_id in pending_case_ids:
        snapshot_rows.extend(by_case[case_id])

    part_number = _next_part_number(snapshot_dir)
    snapshot_path = snapshot_dir / f"responses_judge_snapshot_part_{part_number}.jsonl"
    snapshot_path.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in snapshot_rows),
        encoding="utf-8",
    )

    manifest_path = snapshot_dir / f"responses_judge_snapshot_part_{part_number}.json"
    manifest_path.write_text(
        json.dumps(
            {
                "snapshot_part": part_number,
                "expected_variants": expected_variants,
                "completed_cases_seen": len(completed_case_ids),
                "already_exported_cases": len(exported_case_ids),
                "exported_case_count": len(pending_case_ids),
                "exported_row_count": len(snapshot_rows),
                "exported_case_ids": pending_case_ids,
                "snapshot_file": str(snapshot_path),
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Snapshot part: {part_number}")
    print(f"Exported cases: {len(pending_case_ids)}")
    print(f"Exported rows: {len(snapshot_rows)}")
    print(f"Snapshot file: {snapshot_path}")


if __name__ == "__main__":
    main()
