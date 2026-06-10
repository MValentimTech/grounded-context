"""Package one experiment run and optional memory files into a ZIP bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def _add_path(bundle: ZipFile, path: Path, *, arc_prefix: str = "") -> None:
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                arcname = Path(arc_prefix) / path.name / child.relative_to(path)
                bundle.write(child, arcname.as_posix())
        return
    arcname = Path(arc_prefix) / path.name
    bundle.write(path, arcname.as_posix())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package one experiment run and optional deliverables into a ZIP file."
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to experiment_results/<timestamp>.",
    )
    parser.add_argument(
        "--memory-file",
        action="append",
        default=[],
        help="Optional DOCX or PDF to include in the bundle. Repeat for more files.",
    )
    parser.add_argument(
        "--extra-file",
        action="append",
        default=[],
        help="Optional extra file to include in the bundle. Repeat for more files.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Destination ZIP file. Defaults to <run-dir-name>-bundle.zip next to the run directory.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists() or not run_dir.is_dir():
        raise SystemExit(f"Run directory not found: {run_dir}")

    output_file = (
        Path(args.output_file)
        if args.output_file
        else run_dir.parent / f"{run_dir.name}-bundle.zip"
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(output_file, "w", compression=ZIP_DEFLATED) as bundle:
        _add_path(bundle, run_dir, arc_prefix="experiment")
        for raw_path in args.memory_file:
            memory_path = Path(raw_path)
            if memory_path.exists():
                _add_path(bundle, memory_path, arc_prefix="memory")
        for raw_path in args.extra_file:
            extra_path = Path(raw_path)
            if extra_path.exists():
                _add_path(bundle, extra_path, arc_prefix="extras")

    print(output_file)


if __name__ == "__main__":
    main()
