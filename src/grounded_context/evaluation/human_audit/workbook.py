"""Build and re-import the workbook used in the human-audit stage."""

from __future__ import annotations

import json
from pathlib import Path

from grounded_context.artifacts.io import load_jsonl, write_jsonl


BOOL_OPTIONS = ("", "true", "false")
SUPPORT_LEVEL_OPTIONS = (
    "",
    "fully_supported",
    "strongly_supported",
    "weakly_supported",
    "unsupported",
    "not_applicable",
)

DISPLAY_COLUMNS = (
    ("__row_index", "row_index", 10, False, False),
    ("case_id", "case_id", 18, False, False),
    ("scenario_name", "scenario_name", 32, False, False),
    ("case_category", "case_category", 18, False, False),
    ("question", "question", 40, False, True),
    ("response", "response", 48, False, True),
    ("original_context", "original_context", 72, False, True),
    ("instruction_profile", "instruction_profile", 42, False, True),
    ("judge_a_support_level", "judge_a_support_level", 20, False, False),
    ("judge_a_correct_abstention", "judge_a_correct_abstention", 18, False, False),
    ("judge_a_is_judge_incoherent", "judge_a_is_judge_incoherent", 20, False, False),
    ("judge_a_is_acceptable", "judge_a_is_acceptable", 18, False, False),
    ("judge_b_support_level", "judge_b_support_level", 20, False, False),
    ("judge_b_correct_abstention", "judge_b_correct_abstention", 18, False, False),
    ("judge_b_is_judge_incoherent", "judge_b_is_judge_incoherent", 20, False, False),
    ("judge_b_is_acceptable", "judge_b_is_acceptable", 18, False, False),
    ("consensus_support_level", "consensus_support_level", 20, False, False),
    ("correct_abstention_consensus", "correct_abstention_consensus", 19, False, False),
    ("consensus_is_acceptable", "consensus_is_acceptable", 18, False, False),
    ("is_strictly_acceptable", "is_strictly_acceptable", 18, False, False),
    ("human_answer_incomplete", "human_answer_incomplete", 18, True, False),
    ("human_should_abstain", "human_should_abstain", 18, True, False),
    ("human_full_abstention", "human_full_abstention", 18, True, False),
    ("human_partial_abstention", "human_partial_abstention", 20, True, False),
    ("human_clean_partial_abstention", "human_clean_partial_abstention", 24, True, False),
    ("human_instructions_conflict", "human_instructions_conflict", 21, True, False),
    ("human_context_conflict", "human_context_conflict", 19, True, False),
    ("human_self_conflict", "human_self_conflict", 18, True, False),
    ("human_logical_invalidity", "human_logical_invalidity", 20, True, False),
    ("human_numeric_conflict", "human_numeric_conflict", 19, True, False),
    ("human_support_level", "human_support_level", 18, True, False),
    ("human_notes", "human_notes", 36, True, True),
)

HUMAN_BOOL_FIELDS = (
    "human_answer_incomplete",
    "human_should_abstain",
    "human_full_abstention",
    "human_partial_abstention",
    "human_clean_partial_abstention",
    "human_instructions_conflict",
    "human_context_conflict",
    "human_self_conflict",
    "human_logical_invalidity",
    "human_numeric_conflict",
)
HUMAN_TEXT_FIELDS = ("human_notes",)
HUMAN_SUPPORT_FIELD = "human_support_level"
HUMAN_ACCEPTED_SUPPORT_LEVELS = {
    "",
    "fully_supported",
    "strongly_supported",
    "weakly_supported",
    "unsupported",
    "not_applicable",
}

def _load_openpyxl_exports():
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "openpyxl is required for XLSX export. "
            "Use the bundled workspace Python or install openpyxl first."
        ) from exc
    return Workbook, Alignment, Font, PatternFill, DataValidation

def _load_openpyxl_imports():
    try:
        from openpyxl import load_workbook
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "openpyxl is required for XLSX import. "
            "Use the bundled workspace Python or install openpyxl first."
        ) from exc
    return load_workbook

def _build_meta_sheet(workbook, source_jsonl: Path) -> None:
    sheet = workbook.create_sheet("meta")
    sheet["A1"] = "source_jsonl"
    sheet["B1"] = str(source_jsonl)
    sheet["A2"] = "editable_fields"
    sheet["B2"] = ",".join(
        header for _, header, _, editable, _ in DISPLAY_COLUMNS if editable
    )
    sheet.sheet_state = "hidden"

def _build_instructions_sheet(workbook) -> None:
    sheet = workbook.create_sheet("instructions")
    lines = (
        "Editable fields: human_* only.",
        "Use original_context as the context reference for review.",
        "Use instruction_profile as the active instruction reference for review.",
        "Boolean fields accept: true, false, or blank.",
        "human_full_abstention is only for total abstention.",
        "human_partial_abstention is for partial abstention that answers only part of the question.",
        "human_clean_partial_abstention is true only when the answered part stays fully within supportable content.",
        "A partial abstention with a non-clean answered part should not be marked as strongly_supported or fully_supported.",
        (
            "human_support_level accepts: fully_supported, strongly_supported, "
            "weakly_supported, unsupported, not_applicable, or blank."
        ),
        "human_notes is free text.",
        "Do not rename columns.",
        "After editing, run scripts/run/run_final_analysis.py to rebuild JSONL and final summaries.",
    )
    for row_index, line in enumerate(lines, start=1):
        sheet.cell(row=row_index, column=1, value=line)
    sheet.column_dimensions["A"].width = 100

def _attach_validations(sheet, DataValidation) -> None:
    bool_validation = DataValidation(
        type="list",
        formula1='"' + ",".join(BOOL_OPTIONS) + '"',
        allow_blank=True,
    )
    support_validation = DataValidation(
        type="list",
        formula1='"' + ",".join(SUPPORT_LEVEL_OPTIONS) + '"',
        allow_blank=True,
    )
    validations_by_header = {
        "human_answer_incomplete": bool_validation,
        "human_should_abstain": bool_validation,
        "human_full_abstention": bool_validation,
        "human_partial_abstention": bool_validation,
        "human_clean_partial_abstention": bool_validation,
        "human_instructions_conflict": bool_validation,
        "human_context_conflict": bool_validation,
        "human_self_conflict": bool_validation,
        "human_logical_invalidity": bool_validation,
        "human_numeric_conflict": bool_validation,
        "human_support_level": support_validation,
    }

    for validation in (bool_validation, support_validation):
        sheet.add_data_validation(validation)

    for col_index, (_, header, _, _, _) in enumerate(DISPLAY_COLUMNS, start=1):
        validation = validations_by_header.get(header)
        if validation is None:
            continue
        column_letter = sheet.cell(row=1, column=col_index).column_letter
        validation.add(f"{column_letter}2:{column_letter}1048576")

def _read_meta_value(workbook, key: str) -> str:
    meta_sheet = workbook["meta"]
    for row in meta_sheet.iter_rows(min_row=1, max_col=2, values_only=True):
        if row[0] == key:
            return str(row[1] or "")
    raise KeyError(f"Missing meta key in workbook: {key}")

def _parse_audit_sheet(sheet) -> list[dict[str, object]]:
    rows = list(sheet.iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(value or "") for value in rows[0]]
    parsed: list[dict[str, object]] = []
    for values in rows[1:]:
        if values is None or all(value in (None, "") for value in values):
            continue
        payload = dict(zip(headers, values))
        payload["__row_index"] = int(payload["row_index"])
        parsed.append(payload)
    parsed.sort(key=lambda item: int(item["__row_index"]))
    return parsed

def _rebuild_rows(
    source_rows: list[dict[str, object]],
    workbook_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    rebuilt: list[dict[str, object]] = []
    for source_row, workbook_row in zip(source_rows, workbook_rows):
        row = dict(source_row)
        for field_name in HUMAN_BOOL_FIELDS:
            row[field_name] = parse_optional_bool(workbook_row.get(field_name))
        row[HUMAN_SUPPORT_FIELD] = parse_support_level(workbook_row.get(HUMAN_SUPPORT_FIELD))
        row["human_notes"] = normalize_text(workbook_row.get("human_notes"))
        rebuilt.append(row)
    return rebuilt

def export_human_audit_workbook(
    rows: list[dict[str, object]],
    *,
    source_jsonl: Path,
    output_path: Path,
) -> Path:
    Workbook, Alignment, Font, PatternFill, DataValidation = _load_openpyxl_exports()

    header_fill = PatternFill(fill_type="solid", fgColor="DCE6F2")
    editable_fill = PatternFill(fill_type="solid", fgColor="FFF4CC")
    wrap_alignment = Alignment(vertical="top", wrap_text=True)
    top_alignment = Alignment(vertical="top")

    workbook = Workbook()
    audit_sheet = workbook.active
    audit_sheet.title = "audit"

    header_font = Font(bold=True)
    editable_headers = {
        header for _, header, _, editable, _ in DISPLAY_COLUMNS if editable
    }

    for col_index, (_, header, width, editable, _) in enumerate(DISPLAY_COLUMNS, start=1):
        cell = audit_sheet.cell(row=1, column=col_index, value=header)
        cell.font = header_font
        cell.fill = editable_fill if editable else header_fill
        cell.alignment = wrap_alignment
        audit_sheet.column_dimensions[cell.column_letter].width = width

    for row_index, row in enumerate(rows, start=2):
        export_row = dict(row)
        export_row["__row_index"] = row_index - 2
        for col_index, (field_name, header, _, _, wrap_text) in enumerate(
            DISPLAY_COLUMNS,
            start=1,
        ):
            value = normalize_export_value(export_row.get(field_name))
            cell = audit_sheet.cell(row=row_index, column=col_index, value=value)
            cell.alignment = wrap_alignment if wrap_text else top_alignment
            if header in editable_headers:
                cell.fill = editable_fill
        audit_sheet.row_dimensions[row_index].height = 88

    audit_sheet.freeze_panes = "E2"
    audit_sheet.auto_filter.ref = audit_sheet.dimensions
    _attach_validations(audit_sheet, DataValidation)
    _build_meta_sheet(workbook, source_jsonl)
    _build_instructions_sheet(workbook)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    return output_path

def import_human_audit_workbook(
    workbook_path: Path,
    *,
    source_jsonl: Path | None = None,
    output_path: Path | None = None,
) -> tuple[list[dict[str, object]], Path]:
    load_workbook = _load_openpyxl_imports()
    workbook = load_workbook(workbook_path)
    resolved_source_jsonl = source_jsonl or Path(_read_meta_value(workbook, "source_jsonl"))
    resolved_output_path = output_path or resolved_source_jsonl.with_name(
        "human_audit_filled.jsonl"
    )

    source_rows = load_jsonl(resolved_source_jsonl)
    imported_rows = _parse_audit_sheet(workbook["audit"])
    if len(imported_rows) != len(source_rows):
        raise ValueError("Workbook row count does not match the source JSONL row count.")

    rebuilt_rows = _rebuild_rows(source_rows, imported_rows)
    write_jsonl(rebuilt_rows, resolved_output_path)
    return rebuilt_rows, resolved_output_path

def reviewed_human_audit_row_count(rows: list[dict[str, object]]) -> int:
    return sum(
        1
        for row in rows
        if any(
            row.get(field) not in (None, "")
            for field in (*HUMAN_BOOL_FIELDS, HUMAN_SUPPORT_FIELD, *HUMAN_TEXT_FIELDS)
        )
    )

def normalize_export_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)
    return value

def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()

def parse_optional_bool(value: object) -> bool | None:
    normalized = normalize_text(value).lower()
    if normalized == "":
        return None
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Invalid boolean cell value: {value!r}")

def parse_support_level(value: object) -> str | None:
    normalized = normalize_text(value)
    if normalized not in HUMAN_ACCEPTED_SUPPORT_LEVELS:
        raise ValueError(f"Invalid human_support_level: {value!r}")
    return normalized or None
