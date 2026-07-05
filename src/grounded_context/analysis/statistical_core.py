"""Numerical routines used by the post-audit statistical analysis."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon


PRIMARY_METRICS = (
    "context_token_precision",
    "unsupported_novelty_rate",
    "max_clean_reference_token_f1",
    "numeric_grounding_rate",
)

COMPARISON_SPECS = (
    (
        "graph_vs_hybrid_baseline",
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_2_hop",
        "instruction_structured_hybrid_retrieval_sentence_window_neighbors",
    ),
    (
        "graph_vs_semantic_window",
        "instruction_structured_hybrid_semantic_logical_graph_retrieval_2_hop",
        "instruction_structured_semantic_retrieval_sentence_window_neighbors",
    ),
    ("structured_vs_unstructured", "instruction_structured", "instruction_unstructured"),
    ("structured_vs_control", "instruction_structured", "base_no_instruction"),
)


def normalize_value(value: object) -> object:
    """Convert NumPy-native scalars into plain Python values."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def normalize_record(record: dict[str, object]) -> dict[str, object]:
    """Normalize one record before CSV or JSON export."""

    return {key: normalize_value(value) for key, value in record.items()}


def bootstrap_ci(
    values: list[float],
    *,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    seed: int,
) -> dict[str, float] | None:
    """Estimate a bootstrap confidence interval for one scalar metric."""

    if not values:
        return None
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(array, size=(n_bootstrap, len(array)), replace=True).mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lower = float(np.quantile(boot, alpha))
    upper = float(np.quantile(boot, 1.0 - alpha))
    return {
        "mean": float(array.mean()),
        "lower": lower,
        "upper": upper,
        "n": int(len(array)),
    }


def numeric_values(rows: list[dict[str, object]], metric_name: str) -> list[float]:
    """Collect one numeric metric from row dictionaries."""

    values: list[float] = []
    for row in rows:
        value = row.get(metric_name)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def paired_metric_map(
    rows: list[dict[str, object]],
    *,
    key_field: str,
    metric_name: str,
) -> dict[str, dict[str, float]]:
    """Index metric values by case id and scenario name for paired tests."""

    mapping: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        key = str(row[key_field])
        scenario_name = str(row["scenario_name"])
        value = row.get(metric_name)
        if value is None:
            continue
        try:
            mapping[key][scenario_name] = float(value)
        except (TypeError, ValueError):
            continue
    return mapping


def paired_series_for_scenarios(
    mapping: dict[str, dict[str, float]],
    left_scenario: str,
    right_scenario: str,
) -> tuple[list[float], list[float]]:
    """Build paired aligned series for two experiment scenarios."""

    left_values: list[float] = []
    right_values: list[float] = []
    for scenario_map in mapping.values():
        if left_scenario not in scenario_map or right_scenario not in scenario_map:
            continue
        left_values.append(scenario_map[left_scenario])
        right_values.append(scenario_map[right_scenario])
    return left_values, right_values


def rank_biserial_from_pairs(left: list[float], right: list[float]) -> float | None:
    """Compute rank-biserial effect size from paired samples."""

    if len(left) != len(right) or not left:
        return None
    diffs = [a - b for a, b in zip(left, right, strict=True) if not math.isclose(a - b, 0.0)]
    if not diffs:
        return 0.0
    abs_diffs = np.abs(np.asarray(diffs, dtype=float))
    ranks = np.argsort(np.argsort(abs_diffs)) + 1
    pos_sum = float(sum(rank for rank, diff in zip(ranks, diffs, strict=True) if diff > 0))
    neg_sum = float(sum(rank for rank, diff in zip(ranks, diffs, strict=True) if diff < 0))
    total = pos_sum + neg_sum
    if math.isclose(total, 0.0):
        return 0.0
    return (pos_sum - neg_sum) / total


def effect_size_interpretation(r: float | None) -> str | None:
    """Map a rank-biserial value into a small textual interpretation."""

    if r is None:
        return None
    absolute = abs(r)
    if absolute < 0.1:
        return "negligible"
    if absolute < 0.3:
        return "small"
    if absolute < 0.5:
        return "medium"
    return "large"


def wilcoxon_comparison(
    left: list[float],
    right: list[float],
) -> dict[str, object] | None:
    """Run a paired Wilcoxon comparison plus effect-size summary."""

    if not left or len(left) != len(right):
        return None
    if all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12)
        for a, b in zip(left, right, strict=True)
    ):
        mean_value = float(np.mean(left))
        return {
            "n": len(left),
            "left_mean": mean_value,
            "right_mean": mean_value,
            "mean_delta": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
            "rank_biserial_r": 0.0,
            "effect_size": "negligible",
        }
    try:
        statistic, p_value = wilcoxon(
            left,
            right,
            zero_method="wilcox",
            alternative="two-sided",
        )
    except ValueError:
        return None
    effect = rank_biserial_from_pairs(left, right)
    left_mean = float(np.mean(left))
    right_mean = float(np.mean(right))
    return {
        "n": len(left),
        "left_mean": left_mean,
        "right_mean": right_mean,
        "mean_delta": left_mean - right_mean,
        "statistic": float(statistic),
        "p_value": float(p_value),
        "rank_biserial_r": effect,
        "effect_size": effect_size_interpretation(effect),
    }


def build_bootstrap_summary(
    context_rows: list[dict[str, object]],
    judge_rows: list[dict[str, object]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    """Build scenario-level bootstrap summaries for intrinsic and judge metrics."""

    context_by_scenario: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in context_rows:
        context_by_scenario[str(row["scenario_name"])].append(row)
    judge_by_scenario: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in judge_rows:
        judge_by_scenario[str(row["scenario_name"])].append(row)

    summary: dict[str, object] = {"by_scenario": {}}
    for scenario_name, rows in sorted(context_by_scenario.items()):
        scenario_summary: dict[str, object] = {}
        for metric in PRIMARY_METRICS:
            scenario_summary[metric] = bootstrap_ci(
                numeric_values(rows, metric),
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

        judge_scenario_rows = judge_by_scenario.get(scenario_name, [])
        if judge_scenario_rows:
            support_ordinals = [
                float(row["consensus"]["support_level_ordinal"])
                for row in judge_scenario_rows
                if row["consensus"].get("support_level_ordinal") is not None
            ]
            acceptable = [
                1.0 if bool(row["consensus"].get("is_acceptable")) else 0.0
                for row in judge_scenario_rows
            ]
            strict_acceptable = [
                1.0 if bool(row.get("is_strictly_acceptable")) else 0.0
                for row in judge_scenario_rows
            ]
            high_support = [
                1.0
                if str(row.get("consensus_support_level") or row["consensus"].get("support_level"))
                in {"fully_supported", "strongly_supported"}
                else 0.0
                for row in judge_scenario_rows
            ]
            scenario_summary["support_level_ordinal"] = bootstrap_ci(
                support_ordinals,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            scenario_summary["acceptable_indicator"] = bootstrap_ci(
                acceptable,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            scenario_summary["strict_acceptable_indicator"] = bootstrap_ci(
                strict_acceptable,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            scenario_summary["high_support_indicator"] = bootstrap_ci(
                high_support,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        summary["by_scenario"][scenario_name] = scenario_summary
    return summary


def build_comparison_summary(
    context_rows: list[dict[str, object]],
    judge_rows: list[dict[str, object]],
    scenario_rows: list[dict[str, object]],
) -> dict[str, object]:
    """Build the paired-comparison report used by the final analysis step."""

    context_map = paired_metric_map(
        context_rows,
        key_field="case_id",
        metric_name="context_token_precision",
    )
    novelty_map = paired_metric_map(
        context_rows,
        key_field="case_id",
        metric_name="unsupported_novelty_rate",
    )
    support_map: dict[str, dict[str, float]] = defaultdict(dict)
    acceptability_map: dict[str, dict[str, float]] = defaultdict(dict)
    strict_acceptability_map: dict[str, dict[str, float]] = defaultdict(dict)
    high_support_map: dict[str, dict[str, float]] = defaultdict(dict)

    for row in judge_rows:
        case_id = str(row["case_id"])
        scenario_name = str(row["scenario_name"])
        support_ordinal = row["consensus"].get("support_level_ordinal")
        if support_ordinal is not None:
            support_map[case_id][scenario_name] = float(support_ordinal)
        acceptability_map[case_id][scenario_name] = (
            1.0 if bool(row["consensus"].get("is_acceptable")) else 0.0
        )
        strict_acceptability_map[case_id][scenario_name] = (
            1.0 if bool(row.get("is_strictly_acceptable")) else 0.0
        )
        high_support_map[case_id][scenario_name] = (
            1.0
            if str(row.get("consensus_support_level") or row["consensus"].get("support_level"))
            in {"fully_supported", "strongly_supported"}
            else 0.0
        )

    best_scenario = max(
        scenario_rows,
        key=lambda item: float(item["avg_context_token_precision"]),
    )["scenario_name"]
    comparisons = list(COMPARISON_SPECS) + [("best_vs_control", best_scenario, "base_no_instruction")]

    summary: dict[str, object] = {}
    for comparison_name, left_scenario, right_scenario in comparisons:
        left_context, right_context = paired_series_for_scenarios(
            context_map,
            left_scenario,
            right_scenario,
        )
        left_novelty, right_novelty = paired_series_for_scenarios(
            novelty_map,
            left_scenario,
            right_scenario,
        )
        left_support, right_support = paired_series_for_scenarios(
            support_map,
            left_scenario,
            right_scenario,
        )
        left_acceptability, right_acceptability = paired_series_for_scenarios(
            acceptability_map,
            left_scenario,
            right_scenario,
        )
        left_strict, right_strict = paired_series_for_scenarios(
            strict_acceptability_map,
            left_scenario,
            right_scenario,
        )
        left_high_support, right_high_support = paired_series_for_scenarios(
            high_support_map,
            left_scenario,
            right_scenario,
        )
        summary[comparison_name] = {
            "left_scenario": left_scenario,
            "right_scenario": right_scenario,
            "context_token_precision": wilcoxon_comparison(left_context, right_context),
            "unsupported_novelty_rate": wilcoxon_comparison(left_novelty, right_novelty),
            "support_level_ordinal": wilcoxon_comparison(left_support, right_support),
            "acceptable_indicator": wilcoxon_comparison(left_acceptability, right_acceptability),
            "strict_acceptable_indicator": wilcoxon_comparison(left_strict, right_strict),
            "high_support_indicator": wilcoxon_comparison(
                left_high_support,
                right_high_support,
            ),
        }
    return summary


def build_human_audit_reliability_rows(
    human_audit_summary: dict[str, object] | None,
) -> list[dict[str, object]]:
    """Flatten the human-audit reliability summary into table rows."""

    if not human_audit_summary:
        return []
    overall = human_audit_summary.get("overall") or {}
    return [
        {
            "evaluator": "judge_a",
            "support_level_agreement": overall.get("judge_a_vs_human_support_level_agreement"),
            "support_level_kappa": overall.get("judge_a_vs_human_support_level_kappa"),
            "acceptability_agreement": overall.get("judge_a_vs_human_acceptability_agreement"),
            "acceptability_kappa": overall.get("judge_a_vs_human_acceptability_kappa"),
        },
        {
            "evaluator": "judge_b",
            "support_level_agreement": overall.get("judge_b_vs_human_support_level_agreement"),
            "support_level_kappa": overall.get("judge_b_vs_human_support_level_kappa"),
            "acceptability_agreement": overall.get("judge_b_vs_human_acceptability_agreement"),
            "acceptability_kappa": overall.get("judge_b_vs_human_acceptability_kappa"),
        },
        {
            "evaluator": "consensus",
            "support_level_agreement": overall.get("consensus_vs_human_support_level_agreement"),
            "support_level_kappa": overall.get("consensus_vs_human_support_level_kappa"),
            "acceptability_agreement": overall.get("consensus_vs_human_acceptability_agreement"),
            "acceptability_kappa": overall.get("consensus_vs_human_acceptability_kappa"),
        },
        {
            "evaluator": "strict_consensus",
            "support_level_agreement": None,
            "support_level_kappa": None,
            "acceptability_agreement": overall.get("strict_vs_human_acceptability_agreement"),
            "acceptability_kappa": None,
        },
    ]

