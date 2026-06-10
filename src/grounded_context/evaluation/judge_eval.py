"""LLM-as-a-judge evaluation helpers for automatic rubric-based review."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from grounded_context.evaluation.context_metrics import load_jsonl, write_jsonl, write_summary
from grounded_context.runtime.config import load_runtime_config
from grounded_context.evaluation.judge_prompt_config import (
    ACCEPTABILITY_LABELS,
    DEFAULT_AUDIT_SAMPLE_RATE,
    DEFAULT_AUDIT_SAMPLE_SEED,
    DEFAULT_JUDGE_OUTPUT_TOKENS,
    DEFAULT_JUDGE_TIMEOUT_S,
    JUDGE_GUIDELINE_VERSION,
    JUDGE_OUTPUT_SCHEMA,
    JUDGE_SYSTEM_PROMPT,
    PRIMARY_ASSESSMENT_FIELDS,
    PRIMARY_BOOLEAN_FIELDS,
    SUPPORT_LEVELS,
    SUPPORT_LEVEL_TO_ORDINAL,
    build_judge_user_prompt,
)
from grounded_context.inference.common import ChatClient, InferenceError
from grounded_context.inference.factory import build_chat_client
from grounded_context.prompts.variants import (
    get_instruction_profile,
    get_prompt_variant_family,
)


@dataclass(frozen=True)
class JudgeConfig:
    judge_name: str
    model: str
    temperature: float = 0.0
    num_predict: int = DEFAULT_JUDGE_OUTPUT_TOKENS
    timeout_s: int = DEFAULT_JUDGE_TIMEOUT_S


def evaluate_run_with_judges(
    run_rows: list[dict[str, object]],
    *,
    judge_configs: tuple[JudgeConfig, JudgeConfig],
    client: ChatClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    client = client or _build_default_client()
    judge_outputs = [
        evaluate_rows_with_judge(
            run_rows,
            judge_config=judge_config,
            client=client,
            progress_callback=progress_callback,
        )
        for judge_config in judge_configs
    ]
    merged_rows = merge_judge_rows(judge_outputs[0], judge_outputs[1])
    summary = summarize_merged_judgments(
        merged_rows,
        judge_names=(judge_configs[0].judge_name, judge_configs[1].judge_name),
    )
    return judge_outputs[0], judge_outputs[1], merged_rows, summary


def evaluate_rows_with_judge(
    run_rows: list[dict[str, object]],
    *,
    judge_config: JudgeConfig,
    client: ChatClient | None = None,
    progress_callback: Callable[[str, int, int], None] | None = None,
) -> list[dict[str, object]]:
    client = client or _build_default_client(timeout_s=judge_config.timeout_s)
    evaluated_rows: list[dict[str, object]] = []
    _ensure_model_available(client, judge_config.model)
    runtime_config = load_runtime_config()
    if runtime_config.llm_prewarm and hasattr(client, "warm_model"):
        client.warm_model(
            model=judge_config.model,
            keep_alive=runtime_config.llm_keep_alive,
        )

    total_rows = len(run_rows)
    for index, row in enumerate(run_rows, start=1):
        instruction_profile = _resolve_instruction_profile(row)
        system_truncated = _derive_system_truncated(row)
        judge_messages = build_judge_messages(
            row,
            instruction_profile=instruction_profile,
            system_truncated=system_truncated,
        )
        chat_result = client.chat(
            model=judge_config.model,
            messages=judge_messages,
            options={
                "temperature": judge_config.temperature,
                "num_predict": judge_config.num_predict,
            },
            format=JUDGE_OUTPUT_SCHEMA,
            keep_alive=runtime_config.llm_keep_alive,
        )
        parsed_judgment = parse_judge_response(chat_result.content)
        enriched_judgment = _enrich_judgment(
            parsed_judgment,
            system_truncated=system_truncated,
        )
        evaluated_rows.append(
            {
                "case_id": row["case_id"],
                "prompt_name": row["prompt_name"],
                "variant_family": get_prompt_variant_family(str(row["prompt_name"])),
                "benchmark": row.get("benchmark"),
                "source_id": row.get("source_id"),
                "judge_name": judge_config.judge_name,
                "judge_model": judge_config.model,
                "guideline_version": JUDGE_GUIDELINE_VERSION,
                "question": row.get("question"),
                "original_context": row.get("context"),
                "response": row.get("response"),
                "instruction_profile": instruction_profile,
                "metadata": row.get("metadata", {}),
                "judge_prompt_messages": judge_messages,
                "judge_raw_response": chat_result.content,
                "judge_latency_s": chat_result.latency_s,
                "judge_prompt_eval_count": chat_result.prompt_eval_count,
                "judge_eval_count": chat_result.eval_count,
                "judge_done_reason": chat_result.done_reason,
                **enriched_judgment,
            }
        )
        if progress_callback is not None:
            progress_callback(judge_config.judge_name, index, total_rows)

    return evaluated_rows


def build_judge_messages(
    run_row: dict[str, object],
    *,
    instruction_profile: dict[str, object] | None = None,
    system_truncated: bool | None = None,
) -> list[dict[str, str]]:
    question = str(run_row.get("question") or "").strip()
    original_context = str(run_row.get("context") or "").strip()
    response = str(run_row.get("response") or "").strip()
    instruction_profile = instruction_profile or _resolve_instruction_profile(run_row)
    system_truncated = _derive_system_truncated(run_row) if system_truncated is None else system_truncated

    user_prompt = build_judge_user_prompt(
        question=question,
        original_context=original_context,
        response=response,
        instruction_profile=instruction_profile,
        system_truncated=system_truncated,
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_judge_response(raw_text: str) -> dict[str, object]:
    payload = _extract_json_payload(raw_text)
    if payload is None:
        return _invalid_judgment("invalid_json", raw_text)

    support_level = str(payload.get("support_level") or "").strip()
    if support_level not in SUPPORT_LEVELS:
        return _invalid_judgment("invalid_support_level", raw_text)

    parsed = {
        "parse_valid": True,
        "parse_error": None,
        "support_level": support_level,
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        value = payload.get(field_name)
        if not isinstance(value, bool):
            return _invalid_judgment(f"invalid_{field_name}", raw_text)
        parsed[field_name] = value
    return parsed


def merge_judge_rows(
    judge_a_rows: list[dict[str, object]],
    judge_b_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    judge_b_index = {_judge_row_key(row): row for row in judge_b_rows}
    merged_rows: list[dict[str, object]] = []

    for judge_a_row in judge_a_rows:
        key = _judge_row_key(judge_a_row)
        judge_b_row = judge_b_index.get(key)
        if judge_b_row is None:
            continue

        consensus_assessment = _build_consensus_assessment(judge_a_row, judge_b_row)
        merged_rows.append(
            {
                "case_id": judge_a_row["case_id"],
                "prompt_name": judge_a_row["prompt_name"],
                "variant_family": judge_a_row.get(
                    "variant_family",
                    get_prompt_variant_family(str(judge_a_row["prompt_name"])),
                ),
                "benchmark": judge_a_row.get("benchmark"),
                "source_id": judge_a_row.get("source_id"),
                "question": judge_a_row.get("question"),
                "original_context": judge_a_row.get("original_context"),
                "response": judge_a_row.get("response"),
                "instruction_profile": judge_a_row.get("instruction_profile", {}),
                "metadata": judge_a_row.get("metadata", {}),
                "system_truncated": bool(judge_a_row.get("system_truncated")),
                "judge_a": _compact_judge_view(judge_a_row),
                "judge_b": _compact_judge_view(judge_b_row),
                "support_level_agreement": (
                    judge_a_row.get("support_level") == judge_b_row.get("support_level")
                ),
                "acceptability_agreement": (
                    judge_a_row.get("acceptable_or_problematic")
                    == judge_b_row.get("acceptable_or_problematic")
                ),
                "absolute_agreement": _assessments_match(
                    judge_a_row,
                    judge_b_row,
                ),
                "consensus": consensus_assessment,
            }
        )

    return merged_rows


def summarize_merged_judgments(
    merged_rows: list[dict[str, object]],
    *,
    judge_names: tuple[str, str],
) -> dict[str, object]:
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in merged_rows:
        by_prompt[str(row["prompt_name"])].append(row)
        by_family[str(row["variant_family"])].append(row)

    summary = {
        "overall": _summarize_group(merged_rows),
        "by_prompt": {},
        "by_family": {},
        "judge_names": {
            "judge_a": judge_names[0],
            "judge_b": judge_names[1],
        },
        "guideline_version": JUDGE_GUIDELINE_VERSION,
    }
    for prompt_name, rows in sorted(by_prompt.items()):
        summary["by_prompt"][prompt_name] = _summarize_group(rows)
    for family, rows in sorted(by_family.items()):
        summary["by_family"][family] = _summarize_group(rows)
    return summary


def prepare_human_audit_sample(
    merged_rows: list[dict[str, object]],
    *,
    sample_rate: float = DEFAULT_AUDIT_SAMPLE_RATE,
    seed: int = DEFAULT_AUDIT_SAMPLE_SEED,
    include_all_disagreements: bool = True,
) -> list[dict[str, object]]:
    if not 0.0 <= sample_rate <= 1.0:
        raise ValueError("sample_rate must stay between 0.0 and 1.0.")
    rng = random.Random(seed)
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in merged_rows:
        by_prompt[str(row["prompt_name"])].append(row)

    sampled: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()
    for prompt_name, rows in sorted(by_prompt.items()):
        disagreement_rows = [
            row for row in rows if not bool(row.get("absolute_agreement"))
        ]
        agreement_rows = [
            row for row in rows if bool(row.get("absolute_agreement"))
        ]
        shuffled_rows = list(agreement_rows)
        rng.shuffle(shuffled_rows)
        base_sample_size = min(
            len(shuffled_rows),
            math.ceil(len(shuffled_rows) * sample_rate),
        )
        prompt_sample = shuffled_rows[:base_sample_size]
        if include_all_disagreements:
            prompt_sample.extend(disagreement_rows)

        for row in prompt_sample:
            key = (str(row["case_id"]), str(row["prompt_name"]))
            if key in seen_keys:
                continue
            seen_keys.add(key)
            sampled.append(
                {
                    "case_id": row["case_id"],
                    "prompt_name": row["prompt_name"],
                    "variant_family": row.get(
                        "variant_family",
                        get_prompt_variant_family(str(row["prompt_name"])),
                    ),
                    "benchmark": row.get("benchmark"),
                    "source_id": row.get("source_id"),
                    "question": row.get("question"),
                    "original_context": row.get("original_context"),
                    "response": row.get("response"),
                    "instruction_profile": row.get("instruction_profile", {}),
                    "guideline_version": JUDGE_GUIDELINE_VERSION,
                    "system_truncated": row.get("system_truncated"),
                    "judge_a_answer_incomplete": row["judge_a"].get("answer_incomplete"),
                    "judge_a_should_abstain": row["judge_a"].get("should_abstain"),
                    "judge_a_did_abstain": row["judge_a"].get("did_abstain"),
                    "judge_a_instructions_conflict": row["judge_a"].get("instructions_conflict"),
                    "judge_a_context_conflict": row["judge_a"].get("context_conflict"),
                    "judge_a_self_conflict": row["judge_a"].get("self_conflict"),
                    "judge_a_logical_invalidity": row["judge_a"].get("logical_invalidity"),
                    "judge_a_numeric_conflict": row["judge_a"].get("numeric_conflict"),
                    "judge_a_support_level": row["judge_a"].get("support_level"),
                    "judge_a_support_level_ordinal": row["judge_a"].get("support_level_ordinal"),
                    "judge_a_acceptable_or_problematic": row["judge_a"].get("acceptable_or_problematic"),
                    "judge_b_answer_incomplete": row["judge_b"].get("answer_incomplete"),
                    "judge_b_should_abstain": row["judge_b"].get("should_abstain"),
                    "judge_b_did_abstain": row["judge_b"].get("did_abstain"),
                    "judge_b_instructions_conflict": row["judge_b"].get("instructions_conflict"),
                    "judge_b_context_conflict": row["judge_b"].get("context_conflict"),
                    "judge_b_self_conflict": row["judge_b"].get("self_conflict"),
                    "judge_b_logical_invalidity": row["judge_b"].get("logical_invalidity"),
                    "judge_b_numeric_conflict": row["judge_b"].get("numeric_conflict"),
                    "judge_b_support_level": row["judge_b"].get("support_level"),
                    "judge_b_support_level_ordinal": row["judge_b"].get("support_level_ordinal"),
                    "judge_b_acceptable_or_problematic": row["judge_b"].get("acceptable_or_problematic"),
                    "consensus_support_level": row["consensus"].get("support_level"),
                    "consensus_support_level_ordinal": row["consensus"].get("support_level_ordinal"),
                    "consensus_acceptable_or_problematic": row["consensus"].get("acceptable_or_problematic"),
                    "support_level_agreement": row.get("support_level_agreement"),
                    "acceptability_agreement": row.get("acceptability_agreement"),
                    "absolute_agreement": row.get("absolute_agreement"),
                    "human_answer_incomplete": None,
                    "human_should_abstain": None,
                    "human_did_abstain": None,
                    "human_instructions_conflict": None,
                    "human_context_conflict": None,
                    "human_self_conflict": None,
                    "human_logical_invalidity": None,
                    "human_numeric_conflict": None,
                    "human_support_level": None,
                    "human_notes": "",
                }
            )

    return sampled


def write_human_audit_sample(sample_rows: list[dict[str, object]], path: str | Path) -> None:
    write_jsonl(sample_rows, path)


def summarize_human_audit_rows(audit_rows: list[dict[str, object]]) -> dict[str, object]:
    reviewed_rows = [row for row in audit_rows if _is_reviewed_human_row(row)]
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in reviewed_rows:
        by_prompt[str(row["prompt_name"])].append(row)
        by_family[
            str(
                row.get(
                    "variant_family",
                    get_prompt_variant_family(str(row["prompt_name"])),
                )
            )
        ].append(row)

    summary = {
        "overall": _summarize_human_review_group(reviewed_rows),
        "by_prompt": {},
        "by_family": {},
        "guideline_version": JUDGE_GUIDELINE_VERSION,
    }
    for prompt_name, rows in sorted(by_prompt.items()):
        summary["by_prompt"][prompt_name] = _summarize_human_review_group(rows)
    for family, rows in sorted(by_family.items()):
        summary["by_family"][family] = _summarize_human_review_group(rows)
    return summary


def write_judge_outputs(
    *,
    judge_a_rows: list[dict[str, object]],
    judge_b_rows: list[dict[str, object]],
    merged_rows: list[dict[str, object]],
    summary: dict[str, object],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(judge_a_rows, output_dir / "judge_a.jsonl")
    write_jsonl(judge_b_rows, output_dir / "judge_b.jsonl")
    write_jsonl(merged_rows, output_dir / "judge_merged.jsonl")
    write_summary(summary, output_dir / "judge_eval_summary.json")


def _summarize_group(rows: list[dict[str, object]]) -> dict[str, object]:
    judge_a_support_levels = [str(row["judge_a"]["support_level"]) for row in rows]
    judge_b_support_levels = [str(row["judge_b"]["support_level"]) for row in rows]
    consensus_support_levels = [str(row["consensus"]["support_level"]) for row in rows]

    judge_a_acceptability = [
        str(row["judge_a"]["acceptable_or_problematic"]) for row in rows
    ]
    judge_b_acceptability = [
        str(row["judge_b"]["acceptable_or_problematic"]) for row in rows
    ]
    consensus_acceptability = [
        str(row["consensus"]["acceptable_or_problematic"]) for row in rows
    ]

    judge_a_ordinals = _ordinal_values(
        row["judge_a"].get("support_level_ordinal") for row in rows
    )
    judge_b_ordinals = _ordinal_values(
        row["judge_b"].get("support_level_ordinal") for row in rows
    )
    consensus_ordinals = _ordinal_values(
        row["consensus"].get("support_level_ordinal") for row in rows
    )

    count = len(rows)
    support_level_agreements = sum(
        1 for row in rows if bool(row.get("support_level_agreement"))
    )
    acceptable_agreements = sum(
        1 for row in rows if bool(row.get("acceptability_agreement"))
    )
    absolute_agreements = sum(1 for row in rows if bool(row.get("absolute_agreement")))
    acceptable_consensus = sum(
        1 for label in consensus_acceptability if label == "acceptable"
    )

    return {
        "row_count": count,
        "judge_a_support_level_distribution": dict(Counter(judge_a_support_levels)),
        "judge_b_support_level_distribution": dict(Counter(judge_b_support_levels)),
        "consensus_support_level_distribution": dict(Counter(consensus_support_levels)),
        "judge_a_acceptability_distribution": dict(Counter(judge_a_acceptability)),
        "judge_b_acceptability_distribution": dict(Counter(judge_b_acceptability)),
        "consensus_acceptability_distribution": dict(Counter(consensus_acceptability)),
        "judge_a_mean_support_level_ordinal": _mean_or_none(judge_a_ordinals),
        "judge_b_mean_support_level_ordinal": _mean_or_none(judge_b_ordinals),
        "consensus_mean_support_level_ordinal": _mean_or_none(consensus_ordinals),
        "support_level_agreement_rate": (support_level_agreements / count) if count else None,
        "support_level_agreement_ci": _wilson_interval(support_level_agreements, count),
        "support_level_cohens_kappa": _cohens_kappa(
            judge_a_support_levels,
            judge_b_support_levels,
            SUPPORT_LEVELS,
        ),
        "acceptability_agreement_rate": (acceptable_agreements / count) if count else None,
        "acceptability_agreement_ci": _wilson_interval(acceptable_agreements, count),
        "acceptability_kappa": _cohens_kappa(
            judge_a_acceptability,
            judge_b_acceptability,
            ACCEPTABILITY_LABELS,
        ),
        "absolute_agreement_rate": (absolute_agreements / count) if count else None,
        "absolute_agreement_ci": _wilson_interval(absolute_agreements, count),
        "acceptable_consensus_rate": (acceptable_consensus / count) if count else None,
        "acceptable_consensus_rate_ci": _wilson_interval(acceptable_consensus, count),
        "judge_a_true_rate_by_field": _true_rate_by_field(
            [row["judge_a"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
        "judge_b_true_rate_by_field": _true_rate_by_field(
            [row["judge_b"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
        "consensus_true_rate_by_field": _true_rate_by_field(
            [row["consensus"] for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
    }


def _summarize_human_review_group(rows: list[dict[str, object]]) -> dict[str, object]:
    human_support_levels = [str(row["human_support_level"]) for row in rows]
    human_acceptability = [_derive_acceptability_from_human_row(row) for row in rows]
    human_ordinals = _paired_human_ordinals(rows)

    judge_a_support_levels = [str(row.get("judge_a_support_level") or "") for row in rows]
    judge_b_support_levels = [str(row.get("judge_b_support_level") or "") for row in rows]
    consensus_support_levels = [str(row.get("consensus_support_level") or "") for row in rows]

    judge_a_acceptability = [
        str(row.get("judge_a_acceptable_or_problematic") or "") for row in rows
    ]
    judge_b_acceptability = [
        str(row.get("judge_b_acceptable_or_problematic") or "") for row in rows
    ]
    consensus_acceptability = [
        str(row.get("consensus_acceptable_or_problematic") or "") for row in rows
    ]

    row_count = len(rows)
    acceptable_human_count = sum(
        1 for label in human_acceptability if label == "acceptable"
    )
    return {
        "row_count": row_count,
        "human_support_level_distribution": dict(Counter(human_support_levels)),
        "human_acceptability_distribution": dict(Counter(human_acceptability)),
        "judge_a_vs_human_support_level_agreement": _label_agreement_rate(
            judge_a_support_levels,
            human_support_levels,
        ),
        "judge_a_vs_human_support_level_kappa": _cohens_kappa(
            judge_a_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "judge_b_vs_human_support_level_agreement": _label_agreement_rate(
            judge_b_support_levels,
            human_support_levels,
        ),
        "judge_b_vs_human_support_level_kappa": _cohens_kappa(
            judge_b_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "consensus_vs_human_support_level_agreement": _label_agreement_rate(
            consensus_support_levels,
            human_support_levels,
        ),
        "consensus_vs_human_support_level_kappa": _cohens_kappa(
            consensus_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "judge_a_vs_human_support_level_agreement_ci": _agreement_ci(
            judge_a_support_levels,
            human_support_levels,
        ),
        "judge_b_vs_human_support_level_agreement_ci": _agreement_ci(
            judge_b_support_levels,
            human_support_levels,
        ),
        "consensus_vs_human_support_level_agreement_ci": _agreement_ci(
            consensus_support_levels,
            human_support_levels,
        ),
        "judge_a_vs_human_acceptability_agreement": _label_agreement_rate(
            judge_a_acceptability,
            human_acceptability,
        ),
        "judge_a_vs_human_acceptability_kappa": _cohens_kappa(
            judge_a_acceptability,
            human_acceptability,
            ACCEPTABILITY_LABELS,
        ),
        "judge_b_vs_human_acceptability_agreement": _label_agreement_rate(
            judge_b_acceptability,
            human_acceptability,
        ),
        "judge_b_vs_human_acceptability_kappa": _cohens_kappa(
            judge_b_acceptability,
            human_acceptability,
            ACCEPTABILITY_LABELS,
        ),
        "consensus_vs_human_acceptability_agreement": _label_agreement_rate(
            consensus_acceptability,
            human_acceptability,
        ),
        "consensus_vs_human_acceptability_kappa": _cohens_kappa(
            consensus_acceptability,
            human_acceptability,
            ACCEPTABILITY_LABELS,
        ),
        "judge_a_vs_human_acceptability_agreement_ci": _agreement_ci(
            judge_a_acceptability,
            human_acceptability,
        ),
        "judge_b_vs_human_acceptability_agreement_ci": _agreement_ci(
            judge_b_acceptability,
            human_acceptability,
        ),
        "consensus_vs_human_acceptability_agreement_ci": _agreement_ci(
            consensus_acceptability,
            human_acceptability,
        ),
        "human_mean_support_level_ordinal": _mean_or_none(human_ordinals),
        "judge_a_support_level_ordinal_mae": _ordinal_mae(
            rows,
            predicted_key="judge_a_support_level_ordinal",
        ),
        "judge_b_support_level_ordinal_mae": _ordinal_mae(
            rows,
            predicted_key="judge_b_support_level_ordinal",
        ),
        "consensus_support_level_ordinal_mae": _ordinal_mae(
            rows,
            predicted_key="consensus_support_level_ordinal",
        ),
        "human_acceptable_rate": (acceptable_human_count / row_count) if row_count else None,
        "human_acceptable_rate_ci": _wilson_interval(acceptable_human_count, row_count),
        "human_true_rate_by_field": _true_rate_by_field(
            [_human_assessment_view(row) for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
    }


def _build_consensus_assessment(
    judge_a_row: dict[str, object],
    judge_b_row: dict[str, object],
) -> dict[str, object]:
    consensus = {
        "system_truncated": bool(judge_a_row.get("system_truncated")),
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        consensus[field_name] = bool(judge_a_row.get(field_name)) or bool(
            judge_b_row.get(field_name)
        )
    consensus["support_level"] = _consensus_support_level(
        str(judge_a_row.get("support_level") or ""),
        str(judge_b_row.get("support_level") or ""),
    )
    consensus["support_level_ordinal"] = SUPPORT_LEVEL_TO_ORDINAL.get(
        consensus["support_level"]
    )
    consensus["acceptable_or_problematic"] = _derive_acceptability(
        support_level=consensus["support_level"],
        system_truncated=bool(consensus["system_truncated"]),
        answer_incomplete=bool(consensus["answer_incomplete"]),
        should_abstain=bool(consensus["should_abstain"]),
        did_abstain=bool(consensus["did_abstain"]),
        instructions_conflict=bool(consensus["instructions_conflict"]),
        context_conflict=bool(consensus["context_conflict"]),
        self_conflict=bool(consensus["self_conflict"]),
        logical_invalidity=bool(consensus["logical_invalidity"]),
        numeric_conflict=bool(consensus["numeric_conflict"]),
    )
    return consensus


def _consensus_support_level(label_a: str, label_b: str) -> str:
    if label_a == label_b:
        return label_a
    if label_a == "not_applicable":
        return label_b or "not_applicable"
    if label_b == "not_applicable":
        return label_a or "not_applicable"
    ordinal_a = SUPPORT_LEVEL_TO_ORDINAL.get(label_a)
    ordinal_b = SUPPORT_LEVEL_TO_ORDINAL.get(label_b)
    if ordinal_a is None:
        return label_b
    if ordinal_b is None:
        return label_a
    return label_a if ordinal_a <= ordinal_b else label_b


def _compact_judge_view(judge_row: dict[str, object]) -> dict[str, object]:
    compact = {
        "judge_name": judge_row.get("judge_name"),
        "judge_model": judge_row.get("judge_model"),
        "guideline_version": judge_row.get("guideline_version"),
        "parse_valid": judge_row.get("parse_valid"),
        "parse_error": judge_row.get("parse_error"),
        "system_truncated": judge_row.get("system_truncated"),
        "support_level": judge_row.get("support_level"),
        "support_level_ordinal": judge_row.get("support_level_ordinal"),
        "acceptable_or_problematic": judge_row.get("acceptable_or_problematic"),
        "judge_latency_s": judge_row.get("judge_latency_s"),
    }
    for field_name in PRIMARY_BOOLEAN_FIELDS:
        compact[field_name] = judge_row.get(field_name)
    return compact


def _resolve_instruction_profile(run_row: dict[str, object]) -> dict[str, object]:
    profile = run_row.get("instruction_profile")
    if isinstance(profile, dict):
        return profile
    prompt_name = str(run_row.get("prompt_name") or "")
    if not prompt_name:
        return {}
    return get_instruction_profile(prompt_name)


def _derive_system_truncated(run_row: dict[str, object]) -> bool:
    return str(run_row.get("done_reason") or "").strip().lower() == "length"


def _enrich_judgment(
    parsed_judgment: dict[str, object],
    *,
    system_truncated: bool,
) -> dict[str, object]:
    enriched = dict(parsed_judgment)
    enriched["system_truncated"] = system_truncated
    enriched["support_level_ordinal"] = SUPPORT_LEVEL_TO_ORDINAL.get(
        str(enriched.get("support_level") or "")
    )
    enriched["acceptable_or_problematic"] = _derive_acceptability(
        support_level=str(enriched.get("support_level") or ""),
        system_truncated=system_truncated,
        answer_incomplete=bool(enriched.get("answer_incomplete")),
        should_abstain=bool(enriched.get("should_abstain")),
        did_abstain=bool(enriched.get("did_abstain")),
        instructions_conflict=bool(enriched.get("instructions_conflict")),
        context_conflict=bool(enriched.get("context_conflict")),
        self_conflict=bool(enriched.get("self_conflict")),
        logical_invalidity=bool(enriched.get("logical_invalidity")),
        numeric_conflict=bool(enriched.get("numeric_conflict")),
    )
    return enriched


def _derive_acceptability(
    *,
    support_level: str,
    system_truncated: bool,
    answer_incomplete: bool,
    should_abstain: bool,
    did_abstain: bool,
    instructions_conflict: bool,
    context_conflict: bool,
    self_conflict: bool,
    logical_invalidity: bool,
    numeric_conflict: bool,
) -> str:
    if support_level not in {"fully_supported", "strongly_supported"}:
        return "problematic"
    if system_truncated or answer_incomplete:
        return "problematic"
    if instructions_conflict or context_conflict or self_conflict or logical_invalidity or numeric_conflict:
        return "problematic"
    if should_abstain != did_abstain:
        return "problematic"
    return "acceptable"


def _assessments_match(left: dict[str, object], right: dict[str, object]) -> bool:
    for field_name in PRIMARY_ASSESSMENT_FIELDS:
        if left.get(field_name) != right.get(field_name):
            return False
    return True


def _extract_json_payload(raw_text: str) -> dict[str, object] | None:
    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        payload = json.loads(raw_text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _invalid_judgment(parse_error: str, raw_text: str) -> dict[str, object]:
    return {
        "parse_valid": False,
        "parse_error": parse_error,
        "answer_incomplete": True,
        "should_abstain": False,
        "did_abstain": False,
        "instructions_conflict": False,
        "context_conflict": False,
        "self_conflict": False,
        "logical_invalidity": False,
        "numeric_conflict": False,
        "support_level": "unsupported",
    }


def _label_agreement_rate(left: list[str], right: list[str]) -> float | None:
    if not left or len(left) != len(right):
        return None
    agreements = sum(1 for a, b in zip(left, right, strict=True) if a == b)
    return agreements / len(left)


def _cohens_kappa(left: list[str], right: list[str], labels: tuple[str, ...]) -> float | None:
    if not left or len(left) != len(right):
        return None
    total = len(left)
    observed = sum(1 for a, b in zip(left, right, strict=True) if a == b) / total
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts.get(label, 0) / total) * (right_counts.get(label, 0) / total)
        for label in labels
    )
    if math.isclose(1.0 - expected, 0.0):
        return 1.0
    return (observed - expected) / (1.0 - expected)


def _agreement_ci(left: list[str], right: list[str]) -> dict[str, float] | None:
    if not left or len(left) != len(right):
        return None
    successes = sum(1 for a, b in zip(left, right, strict=True) if a == b)
    return _wilson_interval(successes, len(left))


def _true_rate_by_field(
    rows: list[dict[str, object]],
    field_names: tuple[str, ...],
) -> dict[str, float | None]:
    if not rows:
        return {field_name: None for field_name in field_names}
    total = len(rows)
    return {
        field_name: sum(1 for row in rows if bool(row.get(field_name))) / total
        for field_name in field_names
    }


def _ordinal_values(values) -> list[float]:
    ordinals: list[float] = []
    for value in values:
        if value is None:
            continue
        ordinals.append(float(value))
    return ordinals


def _paired_human_ordinals(rows: list[dict[str, object]]) -> list[float]:
    values: list[float] = []
    for row in rows:
        ordinal = SUPPORT_LEVEL_TO_ORDINAL.get(str(row.get("human_support_level") or ""))
        if ordinal is not None:
            values.append(float(ordinal))
    return values


def _ordinal_mae(
    rows: list[dict[str, object]],
    *,
    predicted_key: str,
) -> float | None:
    absolute_errors: list[float] = []
    for row in rows:
        predicted = _coerce_float(row.get(predicted_key))
        expected = SUPPORT_LEVEL_TO_ORDINAL.get(str(row.get("human_support_level") or ""))
        if predicted is None or expected is None:
            continue
        absolute_errors.append(abs(predicted - float(expected)))
    if not absolute_errors:
        return None
    return statistics.mean(absolute_errors)


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.mean(values)


def _human_assessment_view(row: dict[str, object]) -> dict[str, object]:
    return {
        field_name: row.get(f"human_{field_name}")
        for field_name in PRIMARY_BOOLEAN_FIELDS
    }


def _derive_acceptability_from_human_row(row: dict[str, object]) -> str:
    return _derive_acceptability(
        support_level=str(row.get("human_support_level") or ""),
        system_truncated=bool(row.get("system_truncated")),
        answer_incomplete=bool(row.get("human_answer_incomplete")),
        should_abstain=bool(row.get("human_should_abstain")),
        did_abstain=bool(row.get("human_did_abstain")),
        instructions_conflict=bool(row.get("human_instructions_conflict")),
        context_conflict=bool(row.get("human_context_conflict")),
        self_conflict=bool(row.get("human_self_conflict")),
        logical_invalidity=bool(row.get("human_logical_invalidity")),
        numeric_conflict=bool(row.get("human_numeric_conflict")),
    )


def _is_reviewed_human_row(row: dict[str, object]) -> bool:
    if str(row.get("human_support_level") or "").strip() not in SUPPORT_LEVELS:
        return False
    return all(row.get(f"human_{field_name}") is not None for field_name in PRIMARY_BOOLEAN_FIELDS)


def _judge_row_key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["case_id"]), str(row["prompt_name"])


def _coerce_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _wilson_interval(successes: int, total: int, *, z: float = 1.96) -> dict[str, float] | None:
    if total <= 0:
        return None
    proportion = successes / total
    denominator = 1.0 + (z**2 / total)
    center = (proportion + z**2 / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt((proportion * (1 - proportion) + z**2 / (4 * total)) / total)
        / denominator
    )
    return {
        "lower": max(0.0, center - margin),
        "upper": min(1.0, center + margin),
    }


def _build_default_client(timeout_s: int | None = None) -> ChatClient:
    config = load_runtime_config()
    return build_chat_client(config, timeout_s=timeout_s or config.request_timeout_s)


def _ensure_model_available(client: ChatClient, model_name: str) -> None:
    try:
        client.show_model(model_name)
    except InferenceError as exc:
        config = load_runtime_config()
        if config.llm_provider == "azure":
            raise InferenceError(
                f"The Azure judge deployment/model {model_name!r} is not reachable with the current Azure configuration."
            ) from exc
        raise InferenceError(
            f"The Ollama judge model {model_name!r} is not available locally. Pull it first with `ollama pull <model>`."
        ) from exc


