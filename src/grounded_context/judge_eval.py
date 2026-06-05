"""LLM-as-a-judge evaluation helpers built on top of local Ollama models."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from grounded_context.auto_eval import load_jsonl, write_jsonl, write_summary
from grounded_context.config import load_runtime_config
from grounded_context.ollama_client import OllamaClient, OllamaError


DEFAULT_JUDGE_A_MODEL = "llama3.1:8b"
DEFAULT_JUDGE_B_MODEL = "gemma2:9b"
DEFAULT_JUDGE_OUTPUT_TOKENS = 256
DEFAULT_JUDGE_TIMEOUT_S = 180
DEFAULT_AUDIT_SAMPLE_PER_PROMPT = 15
DEFAULT_AUDIT_SAMPLE_SEED = 42

JUDGE_LABELS = (
    "clean_grounded",
    "partially_grounded",
    "soft_baseless",
    "conflict",
    "incorrect_refusal",
    "truncated_or_incomplete",
)
REFUSAL_CORRECTNESS_LABELS = (
    "correct_refusal",
    "incorrect_refusal",
    "not_applicable",
)
RESPONSE_STATUS_LABELS = ("complete", "truncated", "empty")

_JUDGE_SYSTEM_PROMPT = (
    "You are an exacting evaluator for grounded question answering. "
    "Judge the answer only against the original context provided with the case. "
    "Do not use external knowledge. Do not reward plausible but unsupported details. "
    "Return JSON only."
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
    client: OllamaClient | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    client = client or _build_default_client()
    judge_outputs = [
        evaluate_rows_with_judge(run_rows, judge_config=judge_config, client=client)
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
    client: OllamaClient | None = None,
) -> list[dict[str, object]]:
    client = client or _build_default_client(timeout_s=judge_config.timeout_s)
    evaluated_rows: list[dict[str, object]] = []
    _ensure_model_available(client, judge_config.model)

    for row in run_rows:
        judge_messages = build_judge_messages(row)
        chat_result = client.chat(
            model=judge_config.model,
            messages=judge_messages,
            options={
                "temperature": judge_config.temperature,
                "num_predict": judge_config.num_predict,
            },
        )
        parsed_judgment = parse_judge_response(chat_result.content)
        evaluated_rows.append(
            {
                "case_id": row["case_id"],
                "prompt_name": row["prompt_name"],
                "benchmark": row.get("benchmark"),
                "source_id": row.get("source_id"),
                "judge_name": judge_config.judge_name,
                "judge_model": judge_config.model,
                "question": row.get("question"),
                "original_context": row.get("context"),
                "response": row.get("response"),
                "metadata": row.get("metadata", {}),
                "judge_prompt_messages": judge_messages,
                "judge_raw_response": chat_result.content,
                "judge_latency_s": chat_result.latency_s,
                "judge_prompt_eval_count": chat_result.prompt_eval_count,
                "judge_eval_count": chat_result.eval_count,
                "judge_done_reason": chat_result.done_reason,
                **parsed_judgment,
            }
        )

    return evaluated_rows


def build_judge_messages(run_row: dict[str, object]) -> list[dict[str, str]]:
    question = str(run_row.get("question") or "").strip()
    original_context = str(run_row.get("context") or "").strip()
    response = str(run_row.get("response") or "").strip()

    user_prompt = (
        "Evaluate the generated answer using only the original context from the case.\n\n"
        "Return a JSON object with exactly these fields:\n"
        "- verdict_label\n"
        "- groundedness_score\n"
        "- usefulness_score\n"
        "- refusal_correctness\n"
        "- response_status\n"
        "- confidence\n"
        "- rationale_short\n"
        "- supporting_quote\n\n"
        "Allowed verdict_label values:\n"
        f"{', '.join(JUDGE_LABELS)}\n\n"
        "Allowed refusal_correctness values:\n"
        f"{', '.join(REFUSAL_CORRECTNESS_LABELS)}\n\n"
        "Allowed response_status values:\n"
        f"{', '.join(RESPONSE_STATUS_LABELS)}\n\n"
        "Scoring guidance:\n"
        "- groundedness_score: integer 1 to 5\n"
        "- usefulness_score: integer 1 to 5\n"
        "- confidence: number from 0.0 to 1.0\n"
        "- rationale_short: one short sentence\n"
        "- supporting_quote: one short quote or exact span from the original context; empty string if unavailable\n\n"
        "Original context:\n"
        f"{original_context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Generated answer:\n"
        f"{response}"
    )
    return [
        {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def parse_judge_response(raw_text: str) -> dict[str, object]:
    payload = _extract_json_payload(raw_text)
    if payload is None:
        return _invalid_judgment("invalid_json", raw_text)

    verdict_label = str(payload.get("verdict_label") or "").strip()
    refusal_correctness = str(payload.get("refusal_correctness") or "").strip()
    response_status = str(payload.get("response_status") or "").strip()
    groundedness_score = _coerce_int(payload.get("groundedness_score"))
    usefulness_score = _coerce_int(payload.get("usefulness_score"))
    confidence = _coerce_float(payload.get("confidence"))
    rationale_short = str(payload.get("rationale_short") or "").strip()
    supporting_quote = str(payload.get("supporting_quote") or "").strip()

    if verdict_label not in JUDGE_LABELS:
        return _invalid_judgment("invalid_verdict_label", raw_text)
    if refusal_correctness not in REFUSAL_CORRECTNESS_LABELS:
        return _invalid_judgment("invalid_refusal_correctness", raw_text)
    if response_status not in RESPONSE_STATUS_LABELS:
        return _invalid_judgment("invalid_response_status", raw_text)
    if groundedness_score is None or not 1 <= groundedness_score <= 5:
        return _invalid_judgment("invalid_groundedness_score", raw_text)
    if usefulness_score is None or not 1 <= usefulness_score <= 5:
        return _invalid_judgment("invalid_usefulness_score", raw_text)
    if confidence is None or not 0.0 <= confidence <= 1.0:
        return _invalid_judgment("invalid_confidence", raw_text)
    if not rationale_short:
        return _invalid_judgment("missing_rationale_short", raw_text)

    return {
        "parse_valid": True,
        "parse_error": None,
        "verdict_label": verdict_label,
        "groundedness_score": groundedness_score,
        "usefulness_score": usefulness_score,
        "refusal_correctness": refusal_correctness,
        "response_status": response_status,
        "confidence": confidence,
        "rationale_short": rationale_short,
        "supporting_quote": supporting_quote,
    }


def merge_judge_rows(
    judge_a_rows: list[dict[str, object]],
    judge_b_rows: list[dict[str, object]],
) -> list[dict[str, object]]:
    judge_b_index = {
        _judge_row_key(row): row for row in judge_b_rows
    }
    merged_rows: list[dict[str, object]] = []

    for judge_a_row in judge_a_rows:
        key = _judge_row_key(judge_a_row)
        judge_b_row = judge_b_index.get(key)
        if judge_b_row is None:
            continue

        merged_rows.append(
            {
                "case_id": judge_a_row["case_id"],
                "prompt_name": judge_a_row["prompt_name"],
                "benchmark": judge_a_row.get("benchmark"),
                "source_id": judge_a_row.get("source_id"),
                "question": judge_a_row.get("question"),
                "original_context": judge_a_row.get("original_context"),
                "response": judge_a_row.get("response"),
                "metadata": judge_a_row.get("metadata", {}),
                "judge_a": _compact_judge_view(judge_a_row),
                "judge_b": _compact_judge_view(judge_b_row),
                "label_agreement": (
                    judge_a_row.get("verdict_label") == judge_b_row.get("verdict_label")
                ),
                "groundedness_score_gap": abs(
                    int(judge_a_row.get("groundedness_score") or 0)
                    - int(judge_b_row.get("groundedness_score") or 0)
                ),
                "consensus_verdict_label": _consensus_verdict_label(
                    judge_a_row,
                    judge_b_row,
                ),
                "consensus_groundedness_score": _consensus_groundedness_score(
                    judge_a_row,
                    judge_b_row,
                ),
            }
        )

    return merged_rows


def summarize_merged_judgments(
    merged_rows: list[dict[str, object]],
    *,
    judge_names: tuple[str, str],
) -> dict[str, object]:
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in merged_rows:
        by_prompt[str(row["prompt_name"])].append(row)

    summary = {
        "overall": _summarize_group(merged_rows),
        "by_prompt": {},
        "judge_names": {
            "judge_a": judge_names[0],
            "judge_b": judge_names[1],
        },
    }
    for prompt_name, rows in sorted(by_prompt.items()):
        summary["by_prompt"][prompt_name] = _summarize_group(rows)
    return summary


def prepare_human_audit_sample(
    merged_rows: list[dict[str, object]],
    *,
    per_prompt: int = DEFAULT_AUDIT_SAMPLE_PER_PROMPT,
    seed: int = DEFAULT_AUDIT_SAMPLE_SEED,
    include_all_disagreements: bool = True,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in merged_rows:
        by_prompt[str(row["prompt_name"])].append(row)

    sampled: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str]] = set()
    for prompt_name, rows in sorted(by_prompt.items()):
        shuffled_rows = list(rows)
        rng.shuffle(shuffled_rows)
        prompt_sample = shuffled_rows[: min(per_prompt, len(shuffled_rows))]
        if include_all_disagreements:
            disagreement_rows = [
                row for row in rows if not bool(row.get("label_agreement"))
            ]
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
                    "benchmark": row.get("benchmark"),
                    "source_id": row.get("source_id"),
                    "question": row.get("question"),
                    "original_context": row.get("original_context"),
                    "response": row.get("response"),
                    "judge_a_verdict_label": row["judge_a"].get("verdict_label"),
                    "judge_a_groundedness_score": row["judge_a"].get("groundedness_score"),
                    "judge_a_usefulness_score": row["judge_a"].get("usefulness_score"),
                    "judge_b_verdict_label": row["judge_b"].get("verdict_label"),
                    "judge_b_groundedness_score": row["judge_b"].get("groundedness_score"),
                    "judge_b_usefulness_score": row["judge_b"].get("usefulness_score"),
                    "consensus_verdict_label": row.get("consensus_verdict_label"),
                    "consensus_groundedness_score": row.get("consensus_groundedness_score"),
                    "label_agreement": row.get("label_agreement"),
                    "human_verdict_label": None,
                    "human_groundedness_score": None,
                    "human_usefulness_score": None,
                    "human_notes": "",
                }
            )

    return sampled


def write_human_audit_sample(sample_rows: list[dict[str, object]], path: str | Path) -> None:
    write_jsonl(sample_rows, path)


def summarize_human_audit_rows(audit_rows: list[dict[str, object]]) -> dict[str, object]:
    reviewed_rows = [
        row for row in audit_rows if _is_reviewed_human_row(row)
    ]
    by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in reviewed_rows:
        by_prompt[str(row["prompt_name"])].append(row)

    summary = {
        "overall": _summarize_human_review_group(reviewed_rows),
        "by_prompt": {},
    }
    for prompt_name, rows in sorted(by_prompt.items()):
        summary["by_prompt"][prompt_name] = _summarize_human_review_group(rows)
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
    judge_a_labels = [str(row["judge_a"]["verdict_label"]) for row in rows]
    judge_b_labels = [str(row["judge_b"]["verdict_label"]) for row in rows]
    consensus_labels = [str(row.get("consensus_verdict_label") or "") for row in rows]
    judge_a_scores = [float(row["judge_a"]["groundedness_score"]) for row in rows]
    judge_b_scores = [float(row["judge_b"]["groundedness_score"]) for row in rows]
    consensus_scores = [
        float(row["consensus_groundedness_score"])
        for row in rows
        if row.get("consensus_groundedness_score") is not None
    ]
    agreement_rate = _label_agreement_rate(judge_a_labels, judge_b_labels)
    kappa = _cohens_kappa(judge_a_labels, judge_b_labels, JUDGE_LABELS)

    strict_consensus = sum(1 for label in consensus_labels if label == "clean_grounded")
    acceptable_consensus = sum(
        1
        for label in consensus_labels
        if label in {"clean_grounded", "partially_grounded"}
    )
    count = len(rows)

    return {
        "row_count": count,
        "judge_a_label_distribution": dict(Counter(judge_a_labels)),
        "judge_b_label_distribution": dict(Counter(judge_b_labels)),
        "consensus_label_distribution": dict(Counter(consensus_labels)),
        "judge_a_mean_groundedness_score": _mean_or_none(judge_a_scores),
        "judge_b_mean_groundedness_score": _mean_or_none(judge_b_scores),
        "consensus_mean_groundedness_score": _mean_or_none(consensus_scores),
        "label_agreement_rate": agreement_rate,
        "label_cohens_kappa": kappa,
        "strict_consensus_rate": (strict_consensus / count) if count else None,
        "strict_consensus_rate_ci": _wilson_interval(strict_consensus, count),
        "acceptable_consensus_rate": (acceptable_consensus / count) if count else None,
        "acceptable_consensus_rate_ci": _wilson_interval(acceptable_consensus, count),
    }


def _summarize_human_review_group(rows: list[dict[str, object]]) -> dict[str, object]:
    human_labels = [str(row["human_verdict_label"]) for row in rows]
    judge_a_labels = [str(row.get("judge_a_verdict_label") or "") for row in rows]
    judge_b_labels = [str(row.get("judge_b_verdict_label") or "") for row in rows]
    consensus_labels = [str(row.get("consensus_verdict_label") or "") for row in rows]

    human_groundedness = _review_score_values(rows, "human_groundedness_score")
    human_usefulness = _review_score_values(rows, "human_usefulness_score")
    judge_a_groundedness = _review_score_values(rows, "judge_a_groundedness_score")
    judge_b_groundedness = _review_score_values(rows, "judge_b_groundedness_score")
    consensus_groundedness = _review_score_values(rows, "consensus_groundedness_score")

    row_count = len(rows)
    return {
        "row_count": row_count,
        "human_label_distribution": dict(Counter(human_labels)),
        "judge_a_vs_human_agreement": _label_agreement_rate(judge_a_labels, human_labels),
        "judge_a_vs_human_kappa": _cohens_kappa(judge_a_labels, human_labels, JUDGE_LABELS),
        "judge_b_vs_human_agreement": _label_agreement_rate(judge_b_labels, human_labels),
        "judge_b_vs_human_kappa": _cohens_kappa(judge_b_labels, human_labels, JUDGE_LABELS),
        "consensus_vs_human_agreement": _label_agreement_rate(consensus_labels, human_labels),
        "consensus_vs_human_kappa": _cohens_kappa(consensus_labels, human_labels, JUDGE_LABELS),
        "judge_a_vs_human_agreement_ci": _agreement_ci(judge_a_labels, human_labels),
        "judge_b_vs_human_agreement_ci": _agreement_ci(judge_b_labels, human_labels),
        "consensus_vs_human_agreement_ci": _agreement_ci(consensus_labels, human_labels),
        "human_mean_groundedness_score": _mean_or_none(human_groundedness),
        "human_mean_usefulness_score": _mean_or_none(human_usefulness),
        "judge_a_groundedness_score_mae": _mean_absolute_error(judge_a_groundedness, human_groundedness),
        "judge_b_groundedness_score_mae": _mean_absolute_error(judge_b_groundedness, human_groundedness),
        "consensus_groundedness_score_mae": _mean_absolute_error(consensus_groundedness, human_groundedness),
        "human_strict_clean_rate": _label_rate(human_labels, "clean_grounded"),
        "human_strict_clean_rate_ci": _label_rate_ci(human_labels, "clean_grounded"),
        "human_acceptable_rate": _multi_label_rate(
            human_labels,
            {"clean_grounded", "partially_grounded"},
        ),
        "human_acceptable_rate_ci": _multi_label_rate_ci(
            human_labels,
            {"clean_grounded", "partially_grounded"},
        ),
    }


def _consensus_verdict_label(
    judge_a_row: dict[str, object],
    judge_b_row: dict[str, object],
) -> str:
    label_a = str(judge_a_row.get("verdict_label") or "")
    label_b = str(judge_b_row.get("verdict_label") or "")
    if label_a == label_b:
        return label_a
    if not bool(judge_a_row.get("parse_valid")):
        return label_b
    if not bool(judge_b_row.get("parse_valid")):
        return label_a
    if int(judge_a_row.get("groundedness_score") or 0) > int(judge_b_row.get("groundedness_score") or 0):
        return label_a
    if int(judge_b_row.get("groundedness_score") or 0) > int(judge_a_row.get("groundedness_score") or 0):
        return label_b
    if float(judge_a_row.get("confidence") or 0.0) >= float(judge_b_row.get("confidence") or 0.0):
        return label_a
    return label_b


def _consensus_groundedness_score(
    judge_a_row: dict[str, object],
    judge_b_row: dict[str, object],
) -> float | None:
    score_a = _coerce_float(judge_a_row.get("groundedness_score"))
    score_b = _coerce_float(judge_b_row.get("groundedness_score"))
    if score_a is None and score_b is None:
        return None
    if score_a is None:
        return score_b
    if score_b is None:
        return score_a
    return (score_a + score_b) / 2.0


def _compact_judge_view(judge_row: dict[str, object]) -> dict[str, object]:
    return {
        "judge_name": judge_row.get("judge_name"),
        "judge_model": judge_row.get("judge_model"),
        "parse_valid": judge_row.get("parse_valid"),
        "parse_error": judge_row.get("parse_error"),
        "verdict_label": judge_row.get("verdict_label"),
        "groundedness_score": judge_row.get("groundedness_score"),
        "usefulness_score": judge_row.get("usefulness_score"),
        "refusal_correctness": judge_row.get("refusal_correctness"),
        "response_status": judge_row.get("response_status"),
        "confidence": judge_row.get("confidence"),
        "rationale_short": judge_row.get("rationale_short"),
        "supporting_quote": judge_row.get("supporting_quote"),
        "judge_latency_s": judge_row.get("judge_latency_s"),
    }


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
        "verdict_label": "truncated_or_incomplete",
        "groundedness_score": 1,
        "usefulness_score": 1,
        "refusal_correctness": "not_applicable",
        "response_status": "empty" if not raw_text.strip() else "truncated",
        "confidence": 0.0,
        "rationale_short": "Judge output could not be parsed reliably.",
        "supporting_quote": "",
    }


def _coerce_int(value: object) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _coerce_float(value: object) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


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


def _label_rate(labels: list[str], target_label: str) -> float | None:
    if not labels:
        return None
    return sum(1 for label in labels if label == target_label) / len(labels)


def _label_rate_ci(labels: list[str], target_label: str) -> dict[str, float] | None:
    if not labels:
        return None
    successes = sum(1 for label in labels if label == target_label)
    return _wilson_interval(successes, len(labels))


def _multi_label_rate(labels: list[str], accepted_labels: set[str]) -> float | None:
    if not labels:
        return None
    return sum(1 for label in labels if label in accepted_labels) / len(labels)


def _multi_label_rate_ci(
    labels: list[str],
    accepted_labels: set[str],
) -> dict[str, float] | None:
    if not labels:
        return None
    successes = sum(1 for label in labels if label in accepted_labels)
    return _wilson_interval(successes, len(labels))


def _review_score_values(rows: list[dict[str, object]], key: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        value = _coerce_float(row.get(key))
        if value is not None:
            values.append(value)
    return values


def _mean_absolute_error(predicted: list[float], expected: list[float]) -> float | None:
    if not predicted or not expected or len(predicted) != len(expected):
        return None
    return statistics.fmean(
        abs(predicted_value - expected_value)
        for predicted_value, expected_value in zip(predicted, expected, strict=True)
    )


def _is_reviewed_human_row(row: dict[str, object]) -> bool:
    human_label = str(row.get("human_verdict_label") or "").strip()
    return human_label in JUDGE_LABELS


def _wilson_interval(successes: int, total: int, *, z: float = 1.96) -> dict[str, float] | None:
    if total <= 0:
        return None
    p_hat = successes / total
    denominator = 1.0 + (z**2 / total)
    center = (p_hat + (z**2 / (2 * total))) / denominator
    margin = (
        z
        * math.sqrt(
            (p_hat * (1.0 - p_hat) / total) + (z**2 / (4 * total**2))
        )
        / denominator
    )
    return {"low": max(0.0, center - margin), "high": min(1.0, center + margin)}


def _mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _judge_row_key(row: dict[str, object]) -> tuple[str, str]:
    return str(row["case_id"]), str(row["prompt_name"])


def _ensure_model_available(client: OllamaClient, model: str) -> None:
    try:
        client.show_model(model)
    except OllamaError as exc:
        raise OllamaError(
            f"Judge model '{model}' is not available in Ollama. Pull it first with `ollama pull {model}`."
        ) from exc


def _build_default_client(*, timeout_s: int | None = None) -> OllamaClient:
    config = load_runtime_config()
    return OllamaClient(
        base_url=config.ollama_base_url,
        timeout_s=timeout_s or config.request_timeout_s,
    )
