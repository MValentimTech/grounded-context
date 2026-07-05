"""Agreement and validation metrics for filled human-audit rows."""

from __future__ import annotations

from collections import Counter, defaultdict

from grounded_context.evaluation.judges.metrics import (
    agreement_ci,
    cohens_kappa,
    derive_human_is_acceptable,
    human_assessment_view,
    is_reviewed_human_row,
    label_agreement_rate,
    mean_or_none,
    ordinal_mae,
    ordinal_values,
    true_rate_by_field,
    wilson_interval,
)
from grounded_context.evaluation.judges.rubric import (
    JUDGE_GUIDELINE_VERSION,
    PRIMARY_BOOLEAN_FIELDS,
    SUPPORT_LEVELS,
    SUPPORT_LEVEL_TO_ORDINAL,
)

def _summarize_human_review_group(rows: list[dict[str, object]]) -> dict[str, object]:
    human_support_levels = [str(row["human_support_level"]) for row in rows]
    human_acceptability = [derive_human_is_acceptable(row) for row in rows]
    human_ordinals = _paired_human_ordinals(rows)

    judge_a_support_levels = [str(row.get("judge_a_support_level") or "") for row in rows]
    judge_b_support_levels = [str(row.get("judge_b_support_level") or "") for row in rows]
    consensus_support_levels = [str(row.get("consensus_support_level") or "") for row in rows]

    judge_a_acceptability = [bool(row.get("judge_a_is_acceptable")) for row in rows]
    judge_b_acceptability = [bool(row.get("judge_b_is_acceptable")) for row in rows]
    consensus_acceptability = [bool(row.get("consensus_is_acceptable")) for row in rows]
    strict_acceptability = [bool(row.get("is_strictly_acceptable")) for row in rows]

    row_count = len(rows)
    acceptable_human_count = sum(1 for value in human_acceptability if value)
    return {
        "row_count": row_count,
        "human_support_level_distribution": dict(Counter(human_support_levels)),
        "human_acceptability_distribution": dict(Counter(human_acceptability)),
        "judge_a_vs_human_support_level_agreement": label_agreement_rate(
            judge_a_support_levels,
            human_support_levels,
        ),
        "judge_a_vs_human_support_level_kappa": cohens_kappa(
            judge_a_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "judge_b_vs_human_support_level_agreement": label_agreement_rate(
            judge_b_support_levels,
            human_support_levels,
        ),
        "judge_b_vs_human_support_level_kappa": cohens_kappa(
            judge_b_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "consensus_vs_human_support_level_agreement": label_agreement_rate(
            consensus_support_levels,
            human_support_levels,
        ),
        "consensus_vs_human_support_level_kappa": cohens_kappa(
            consensus_support_levels,
            human_support_levels,
            SUPPORT_LEVELS,
        ),
        "judge_a_vs_human_support_level_agreement_ci": agreement_ci(
            judge_a_support_levels,
            human_support_levels,
        ),
        "judge_b_vs_human_support_level_agreement_ci": agreement_ci(
            judge_b_support_levels,
            human_support_levels,
        ),
        "consensus_vs_human_support_level_agreement_ci": agreement_ci(
            consensus_support_levels,
            human_support_levels,
        ),
        "judge_a_vs_human_acceptability_agreement": label_agreement_rate(
            judge_a_acceptability,
            human_acceptability,
        ),
        "judge_a_vs_human_acceptability_kappa": cohens_kappa(
            judge_a_acceptability,
            human_acceptability,
            (True, False),
        ),
        "judge_b_vs_human_acceptability_agreement": label_agreement_rate(
            judge_b_acceptability,
            human_acceptability,
        ),
        "judge_b_vs_human_acceptability_kappa": cohens_kappa(
            judge_b_acceptability,
            human_acceptability,
            (True, False),
        ),
        "consensus_vs_human_acceptability_agreement": label_agreement_rate(
            consensus_acceptability,
            human_acceptability,
        ),
        "consensus_vs_human_acceptability_kappa": cohens_kappa(
            consensus_acceptability,
            human_acceptability,
            (True, False),
        ),
        "strict_vs_human_acceptability_agreement": label_agreement_rate(
            strict_acceptability,
            human_acceptability,
        ),
        "judge_a_vs_human_acceptability_agreement_ci": agreement_ci(
            judge_a_acceptability,
            human_acceptability,
        ),
        "judge_b_vs_human_acceptability_agreement_ci": agreement_ci(
            judge_b_acceptability,
            human_acceptability,
        ),
        "consensus_vs_human_acceptability_agreement_ci": agreement_ci(
            consensus_acceptability,
            human_acceptability,
        ),
        "strict_vs_human_acceptability_agreement_ci": agreement_ci(
            strict_acceptability,
            human_acceptability,
        ),
        "human_mean_support_level_ordinal": mean_or_none(human_ordinals),
        "judge_a_support_level_ordinal_mae": ordinal_mae(
            rows,
            predicted_key="judge_a_support_level_ordinal",
        ),
        "judge_b_support_level_ordinal_mae": ordinal_mae(
            rows,
            predicted_key="judge_b_support_level_ordinal",
        ),
        "consensus_support_level_ordinal_mae": ordinal_mae(
            rows,
            predicted_key="consensus_support_level_ordinal",
        ),
        "human_acceptable_rate": (acceptable_human_count / row_count) if row_count else None,
        "human_acceptable_rate_ci": wilson_interval(acceptable_human_count, row_count),
        "human_true_rate_by_field": true_rate_by_field(
            [human_assessment_view(row) for row in rows],
            PRIMARY_BOOLEAN_FIELDS,
        ),
    }

def _paired_human_ordinals(rows: list[dict[str, object]]) -> list[float]:
    values: list[float] = []
    for row in rows:
        ordinal = SUPPORT_LEVEL_TO_ORDINAL.get(str(row.get("human_support_level") or ""))
        if ordinal is not None:
            values.append(float(ordinal))
    return values

def summarize_human_audit_rows(audit_rows: list[dict[str, object]]) -> dict[str, object]:
    reviewed_rows = [row for row in audit_rows if is_reviewed_human_row(row)]
    by_scenario: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_analysis_group: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in reviewed_rows:
        by_scenario[str(row["scenario_name"])].append(row)
        by_analysis_group[str(row["analysis_group"])].append(row)

    summary = {
        "overall": _summarize_human_review_group(reviewed_rows),
        "by_scenario": {},
        "by_analysis_group": {},
        "guideline_version": JUDGE_GUIDELINE_VERSION,
    }
    for scenario_name, rows in sorted(by_scenario.items()):
        summary["by_scenario"][scenario_name] = _summarize_human_review_group(rows)
    for analysis_group, rows in sorted(by_analysis_group.items()):
        summary["by_analysis_group"][analysis_group] = _summarize_human_review_group(rows)
    return summary
