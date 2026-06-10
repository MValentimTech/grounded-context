from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from scipy.stats import wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PRIMARY_METRICS = (
    "context_token_precision",
    "unsupported_novelty_rate",
    "max_clean_reference_token_f1",
    "numeric_grounding_rate",
)
JUDGE_METRICS = (
    "support_level_ordinal",
    "acceptable_indicator",
    "support_level_agreement",
    "acceptability_agreement",
    "absolute_agreement",
)
COMPARISON_SPECS = (
    (
        "graph_vs_hybrid_baseline",
        "system_structured_hybrid_semantic_logical_graph_retrieval",
        "system_structured_hybrid_retrieval_sentence_window_neighbors",
    ),
    (
        "graph_vs_semantic_window",
        "system_structured_hybrid_semantic_logical_graph_retrieval",
        "system_structured_semantic_retrieval_sentence_window_neighbors",
    ),
    ("structured_vs_unstructured", "system_structured", "system_unstructured"),
    ("structured_vs_control", "system_structured", "base_no_system"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute bootstrap confidence intervals, paired Wilcoxon tests, "
            "and publication-ready figures from one experiment_results/<timestamp> directory."
        )
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Path to experiment_results/<timestamp>.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for analysis outputs. Defaults to <run-dir>/analysis.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Number of bootstrap resamples for confidence intervals.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for bootstrap resampling.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def bootstrap_ci(
    values: list[float],
    *,
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float] | None:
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


def mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def paired_metric_map(
    rows: list[dict[str, object]],
    *,
    key_field: str,
    metric_name: str,
) -> dict[str, dict[str, float]]:
    mapping: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        key = str(row[key_field])
        prompt_name = str(row["prompt_name"])
        value = row.get(metric_name)
        if value is None:
            continue
        try:
            mapping[key][prompt_name] = float(value)
        except (TypeError, ValueError):
            continue
    return mapping


def paired_series_for_prompts(
    mapping: dict[str, dict[str, float]],
    left_prompt: str,
    right_prompt: str,
) -> tuple[list[float], list[float]]:
    left_values: list[float] = []
    right_values: list[float] = []
    for prompt_map in mapping.values():
        if left_prompt not in prompt_map or right_prompt not in prompt_map:
            continue
        left_values.append(prompt_map[left_prompt])
        right_values.append(prompt_map[right_prompt])
    return left_values, right_values


def rank_biserial_from_pairs(left: list[float], right: list[float]) -> float | None:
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
    if not left or len(left) != len(right):
        return None
    if all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12) for a, b in zip(left, right, strict=True)):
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
        statistic, p_value = wilcoxon(left, right, zero_method="wilcox", alternative="two-sided")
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


def build_prompt_metric_rows(
    context_rows: list[dict[str, object]],
    judge_rows: list[dict[str, object]],
    run_summary: dict[str, object],
) -> list[dict[str, object]]:
    context_by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in context_rows:
        context_by_prompt[str(row["prompt_name"])].append(row)
    judge_by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in judge_rows:
        judge_by_prompt[str(row["prompt_name"])].append(row)

    run_by_prompt = run_summary.get("by_prompt", {})
    rows: list[dict[str, object]] = []
    for prompt_name, prompt_rows in sorted(context_by_prompt.items()):
        judge_prompt_rows = judge_by_prompt.get(prompt_name, [])
        variant_family = str(prompt_rows[0]["variant_family"])
        row = {
            "prompt_name": prompt_name,
            "variant_family": variant_family,
            "row_count": len(prompt_rows),
            "avg_context_token_precision": mean(numeric_values(prompt_rows, "context_token_precision")),
            "avg_unsupported_novelty_rate": mean(numeric_values(prompt_rows, "unsupported_novelty_rate")),
            "avg_max_clean_reference_token_f1": mean(numeric_values(prompt_rows, "max_clean_reference_token_f1")),
            "avg_numeric_grounding_rate": mean_or_none(numeric_values(prompt_rows, "numeric_grounding_rate")),
            "avg_prompt_tokens": mean(numeric_values(prompt_rows, "prompt_tokens")),
            "avg_response_tokens": mean(numeric_values(prompt_rows, "response_tokens")),
            "avg_model_latency_s": mean(numeric_values(prompt_rows, "latency_s")),
            "avg_total_latency_s": None,
            "acceptable_consensus_rate": None,
            "support_level_agreement_rate": None,
            "acceptability_agreement_rate": None,
            "absolute_agreement_rate": None,
            "consensus_mean_support_level_ordinal": None,
        }
        if isinstance(run_by_prompt, dict) and prompt_name in run_by_prompt:
            run_prompt = run_by_prompt[prompt_name]
            try:
                row["avg_total_latency_s"] = float(run_prompt["total_latency_s"]) / float(
                    run_prompt["row_count"]
                )
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                row["avg_total_latency_s"] = None
        if judge_prompt_rows:
            row["acceptable_consensus_rate"] = mean(
                1.0
                if str(item["consensus"]["acceptable_or_problematic"]) == "acceptable"
                else 0.0
                for item in judge_prompt_rows
            )
            row["support_level_agreement_rate"] = mean(
                1.0 if bool(item["support_level_agreement"]) else 0.0
                for item in judge_prompt_rows
            )
            row["acceptability_agreement_rate"] = mean(
                1.0 if bool(item["acceptability_agreement"]) else 0.0
                for item in judge_prompt_rows
            )
            row["absolute_agreement_rate"] = mean(
                1.0 if bool(item["absolute_agreement"]) else 0.0
                for item in judge_prompt_rows
            )
            ordinal_values = [
                float(item["consensus"]["support_level_ordinal"])
                for item in judge_prompt_rows
                if item["consensus"].get("support_level_ordinal") is not None
            ]
            row["consensus_mean_support_level_ordinal"] = (
                mean(ordinal_values) if ordinal_values else None
            )
        rows.append(row)
    return rows


def aggregate_family_metric_rows(prompt_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in prompt_rows:
        grouped[str(row["variant_family"])].append(row)
    family_rows: list[dict[str, object]] = []
    for family, rows in sorted(grouped.items()):
        family_rows.append(
            {
                "variant_family": family,
                "scenario_count": len(rows),
                "avg_context_token_precision": mean(
                    row["avg_context_token_precision"] for row in rows
                ),
                "avg_unsupported_novelty_rate": mean(
                    row["avg_unsupported_novelty_rate"] for row in rows
                ),
                "avg_max_clean_reference_token_f1": mean(
                    row["avg_max_clean_reference_token_f1"] for row in rows
                ),
                "avg_numeric_grounding_rate": mean_or_none(
                    [
                        row["avg_numeric_grounding_rate"]
                        for row in rows
                        if row["avg_numeric_grounding_rate"] is not None
                    ]
                ),
                "avg_total_latency_s": mean(
                    row["avg_total_latency_s"] for row in rows if row["avg_total_latency_s"] is not None
                )
                if any(row["avg_total_latency_s"] is not None for row in rows)
                else None,
                "acceptable_consensus_rate": mean(
                    row["acceptable_consensus_rate"]
                    for row in rows
                    if row["acceptable_consensus_rate"] is not None
                )
                if any(row["acceptable_consensus_rate"] is not None for row in rows)
                else None,
            }
        )
    return family_rows


def build_bootstrap_summary(
    context_rows: list[dict[str, object]],
    judge_rows: list[dict[str, object]],
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, object]:
    context_by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in context_rows:
        context_by_prompt[str(row["prompt_name"])].append(row)
    judge_by_prompt: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in judge_rows:
        judge_by_prompt[str(row["prompt_name"])].append(row)

    summary: dict[str, object] = {"by_prompt": {}}
    for prompt_name, rows in sorted(context_by_prompt.items()):
        prompt_summary: dict[str, object] = {}
        for metric in PRIMARY_METRICS:
            values = numeric_values(rows, metric)
            prompt_summary[metric] = bootstrap_ci(
                values,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        judge_prompt_rows = judge_by_prompt.get(prompt_name, [])
        if judge_prompt_rows:
            support_ordinals = [
                float(item["consensus"]["support_level_ordinal"])
                for item in judge_prompt_rows
                if item["consensus"].get("support_level_ordinal") is not None
            ]
            acceptable = [
                1.0
                if str(item["consensus"]["acceptable_or_problematic"]) == "acceptable"
                else 0.0
                for item in judge_prompt_rows
            ]
            prompt_summary["support_level_ordinal"] = bootstrap_ci(
                support_ordinals,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            prompt_summary["acceptable_indicator"] = bootstrap_ci(
                acceptable,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
        summary["by_prompt"][prompt_name] = prompt_summary
    return summary


def build_comparison_summary(
    context_rows: list[dict[str, object]],
    judge_rows: list[dict[str, object]],
    prompt_metric_rows: list[dict[str, object]],
) -> dict[str, object]:
    context_map = paired_metric_map(context_rows, key_field="case_id", metric_name="context_token_precision")
    novelty_map = paired_metric_map(context_rows, key_field="case_id", metric_name="unsupported_novelty_rate")
    support_map: dict[str, dict[str, float]] = defaultdict(dict)
    acceptability_map: dict[str, dict[str, float]] = defaultdict(dict)
    for row in judge_rows:
        case_id = str(row["case_id"])
        prompt_name = str(row["prompt_name"])
        support_ordinal = row["consensus"].get("support_level_ordinal")
        if support_ordinal is not None:
            support_map[case_id][prompt_name] = float(support_ordinal)
        acceptability_map[case_id][prompt_name] = (
            1.0 if str(row["consensus"]["acceptable_or_problematic"]) == "acceptable" else 0.0
        )

    best_prompt = max(prompt_metric_rows, key=lambda item: item["avg_context_token_precision"])["prompt_name"]
    comparisons = list(COMPARISON_SPECS) + [("best_vs_control", best_prompt, "base_no_system")]

    summary: dict[str, object] = {}
    for comparison_name, left_prompt, right_prompt in comparisons:
        left_context, right_context = paired_series_for_prompts(context_map, left_prompt, right_prompt)
        left_novelty, right_novelty = paired_series_for_prompts(novelty_map, left_prompt, right_prompt)
        left_support, right_support = paired_series_for_prompts(support_map, left_prompt, right_prompt)
        left_acceptability, right_acceptability = paired_series_for_prompts(
            acceptability_map,
            left_prompt,
            right_prompt,
        )
        summary[comparison_name] = {
            "left_prompt": left_prompt,
            "right_prompt": right_prompt,
            "context_token_precision": wilcoxon_comparison(left_context, right_context),
            "unsupported_novelty_rate": wilcoxon_comparison(left_novelty, right_novelty),
            "support_level_ordinal": wilcoxon_comparison(left_support, right_support),
            "acceptable_indicator": wilcoxon_comparison(left_acceptability, right_acceptability),
        }
    return summary


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_top_context_precision(
    prompt_rows: list[dict[str, object]],
    bootstrap_summary: dict[str, object],
    output_path: Path,
) -> None:
    top_rows = sorted(
        prompt_rows,
        key=lambda row: row["avg_context_token_precision"],
        reverse=True,
    )[:12]
    labels = [row["prompt_name"] for row in top_rows][::-1]
    means = []
    errors_low = []
    errors_high = []
    for row in top_rows[::-1]:
        ci = bootstrap_summary["by_prompt"][row["prompt_name"]]["context_token_precision"]
        means.append(ci["mean"])
        errors_low.append(ci["mean"] - ci["lower"])
        errors_high.append(ci["upper"] - ci["mean"])

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(
        labels,
        means,
        xerr=np.asarray([errors_low, errors_high]),
        color="#2E5BFF",
        alpha=0.85,
        error_kw={"ecolor": "#1B1F24", "lw": 1.0, "capsize": 3},
    )
    ax.set_xlabel("Context token precision (bootstrap mean, 95% CI)")
    ax.set_title("Top escenarios por precisión contextual automática")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_quality_latency_frontier(prompt_rows: list[dict[str, object]], output_path: Path) -> None:
    x = [row["avg_total_latency_s"] for row in prompt_rows if row["avg_total_latency_s"] is not None]
    y = [row["avg_context_token_precision"] for row in prompt_rows if row["avg_total_latency_s"] is not None]
    labels = [row["prompt_name"] for row in prompt_rows if row["avg_total_latency_s"] is not None]
    colors = [
        "#1D4ED8"
        if "graph" in label
        else "#0F766E"
        if "retrieval" in label
        else "#A16207"
        if "distractors" in label
        else "#6B7280"
        for label in labels
    ]
    sizes = []
    for row in prompt_rows:
        if row["avg_total_latency_s"] is None:
            continue
        acceptable = row["acceptable_consensus_rate"] or 0.0
        sizes.append(90 + acceptable * 260)

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.scatter(x, y, s=sizes, c=colors, alpha=0.8, edgecolors="#111827")
    for x_value, y_value, label in zip(x, y, labels, strict=True):
        if label in {
            "system_structured_hybrid_semantic_logical_graph_retrieval",
            "system_structured",
            "system_unstructured",
            "system_structured_full_distractors_context_on_mid_window_structured_summarized",
        }:
            ax.annotate(label, (x_value, y_value), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Latencia total media por respuesta (s)")
    ax.set_ylabel("Precisión contextual media")
    ax.set_title("Frontera calidad-latencia por escenario")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_family_overview(family_rows: list[dict[str, object]], output_path: Path) -> None:
    labels = [row["variant_family"] for row in family_rows]
    context_values = [row["avg_context_token_precision"] for row in family_rows]
    novelty_values = [1.0 - row["avg_unsupported_novelty_rate"] for row in family_rows]
    acceptable_values = [
        row["acceptable_consensus_rate"] if row["acceptable_consensus_rate"] is not None else 0.0
        for row in family_rows
    ]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, context_values, width, label="Precisión contextual", color="#1D4ED8")
    ax.bar(x, novelty_values, width, label="1 - novedad no soportada", color="#0F766E")
    ax.bar(x + width, acceptable_values, width, label="Tasa acceptable", color="#B45309")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Comparación resumida por familia de escenarios")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_token_profile(prompt_rows: list[dict[str, object]], output_path: Path) -> None:
    top_rows = sorted(prompt_rows, key=lambda row: row["avg_prompt_tokens"], reverse=True)[:12]
    labels = [row["prompt_name"] for row in top_rows][::-1]
    prompt_tokens = [row["avg_prompt_tokens"] for row in top_rows][::-1]
    response_tokens = [row["avg_response_tokens"] for row in top_rows][::-1]

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(labels, prompt_tokens, color="#4F46E5", alpha=0.85, label="Input tokens")
    ax.barh(labels, response_tokens, left=prompt_tokens, color="#A855F7", alpha=0.85, label="Output tokens")
    ax.set_xlabel("Tokens medios por respuesta")
    ax.set_title("Perfil de tokens en los escenarios más costosos")
    ax.grid(axis="x", alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def render_markdown_summary(
    *,
    prompt_rows: list[dict[str, object]],
    family_rows: list[dict[str, object]],
    comparison_summary: dict[str, object],
    output_path: Path,
) -> None:
    top_quality = sorted(prompt_rows, key=lambda row: row["avg_context_token_precision"], reverse=True)[:5]
    fastest = sorted(
        [row for row in prompt_rows if row["avg_total_latency_s"] is not None],
        key=lambda row: row["avg_total_latency_s"],
    )[:5]
    lines = [
        "# Statistical analysis summary",
        "",
        "## Top escenarios por precisión contextual",
        "",
    ]
    for row in top_quality:
        lines.append(
            f"- `{row['prompt_name']}`: precisión contextual media = {row['avg_context_token_precision']:.3f}, "
            f"tasa acceptable = {row['acceptable_consensus_rate'] if row['acceptable_consensus_rate'] is not None else float('nan'):.3f}"
        )
    lines.extend(["", "## Escenarios más rápidos", ""])
    for row in fastest:
        lines.append(
            f"- `{row['prompt_name']}`: latencia total media = {row['avg_total_latency_s']:.2f} s, "
            f"precisión contextual media = {row['avg_context_token_precision']:.3f}"
        )
    lines.extend(["", "## Comparaciones pareadas relevantes", ""])
    for name, metrics in comparison_summary.items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(f"- izquierda: `{metrics['left_prompt']}`")
        lines.append(f"- derecha: `{metrics['right_prompt']}`")
        for metric_name in (
            "context_token_precision",
            "unsupported_novelty_rate",
            "support_level_ordinal",
            "acceptable_indicator",
        ):
            result = metrics.get(metric_name)
            if not result:
                lines.append(f"- {metric_name}: no disponible")
                continue
            lines.append(
                f"- {metric_name}: p={result['p_value']:.4g}, Δ medias={result['mean_delta']:.4f}, "
                f"r={result['rank_biserial_r'] if result['rank_biserial_r'] is not None else float('nan'):.4f} "
                f"({result['effect_size']})"
            )
        lines.append("")
    lines.extend(["## Resumen por familia", ""])
    for row in family_rows:
        acceptable = row["acceptable_consensus_rate"]
        acceptable_text = f"{acceptable:.3f}" if acceptable is not None else "N/D"
        lines.append(
            f"- `{row['variant_family']}`: precisión contextual media = {row['avg_context_token_precision']:.3f}, "
            f"1 - novedad no soportada = {1.0 - row['avg_unsupported_novelty_rate']:.3f}, "
            f"tasa acceptable = {acceptable_text}."
        )
    output_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else run_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    context_rows = load_jsonl(run_dir / "context_metrics.jsonl")
    judge_rows = load_jsonl(run_dir / "judge_eval" / "judge_merged.jsonl")
    run_summary = load_json(run_dir / "run.json")

    prompt_rows = build_prompt_metric_rows(context_rows, judge_rows, run_summary)
    family_rows = aggregate_family_metric_rows(prompt_rows)
    bootstrap_summary = build_bootstrap_summary(
        context_rows,
        judge_rows,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    comparison_summary = build_comparison_summary(context_rows, judge_rows, prompt_rows)

    write_csv(output_dir / "prompt_metric_rows.csv", prompt_rows)
    write_csv(output_dir / "family_metric_rows.csv", family_rows)
    write_csv(
        output_dir / "token_usage_by_scenario.csv",
        [
            {
                "prompt_name": row["prompt_name"],
                "variant_family": row["variant_family"],
                "avg_prompt_tokens": row["avg_prompt_tokens"],
                "avg_response_tokens": row["avg_response_tokens"],
                "avg_total_tokens": row["avg_prompt_tokens"] + row["avg_response_tokens"],
            }
            for row in prompt_rows
        ],
    )

    plot_top_context_precision(
        prompt_rows,
        bootstrap_summary,
        figures_dir / "top_context_precision.png",
    )
    plot_quality_latency_frontier(
        prompt_rows,
        figures_dir / "quality_latency_frontier.png",
    )
    plot_family_overview(
        family_rows,
        figures_dir / "family_overview.png",
    )
    plot_token_profile(
        prompt_rows,
        figures_dir / "token_profile.png",
    )

    result_payload = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "bootstrap_summary": bootstrap_summary,
        "comparison_summary": comparison_summary,
        "prompt_metric_rows": prompt_rows,
        "family_metric_rows": family_rows,
        "generated_figures": {
            "top_context_precision": str(figures_dir / "top_context_precision.png"),
            "quality_latency_frontier": str(figures_dir / "quality_latency_frontier.png"),
            "family_overview": str(figures_dir / "family_overview.png"),
            "token_profile": str(figures_dir / "token_profile.png"),
        },
    }
    (output_dir / "statistical_summary.json").write_text(
        json.dumps(result_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    render_markdown_summary(
        prompt_rows=prompt_rows,
        family_rows=family_rows,
        comparison_summary=comparison_summary,
        output_path=output_dir / "statistical_summary.md",
    )
    print(output_dir)


if __name__ == "__main__":
    main()
