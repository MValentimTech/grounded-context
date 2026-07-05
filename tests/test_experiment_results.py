import json
from pathlib import Path

import pytest

import grounded_context.analysis.campaign as campaign
import grounded_context.evaluation.response.intrinsic_metrics as intrinsic_metrics
from grounded_context.analysis.campaign import RunAnalysisSnapshot
from grounded_context.artifacts.outputs import (
    build_experiment_summary,
    summarize_experiment_directory,
)
from grounded_context.evaluation.response.intrinsic_metrics import (
    analyze_context_metric_rows,
    build_reference_index,
    derive_reference_category,
    summarize_context_metric_rows,
)


def test_derive_reference_category_uses_expected_precedence() -> None:
    assert derive_reference_category("good", set()) == "clean_reference"
    assert (
        derive_reference_category("good", {"Subtle Baseless Info"})
        == "soft_baseless_reference"
    )
    assert (
        derive_reference_category("good", {"Evident Baseless Info"})
        == "evident_baseless_reference"
    )
    assert (
        derive_reference_category("good", {"Subtle Conflict"})
        == "conflict_reference"
    )
    assert (
        derive_reference_category("incorrect_refusal", set())
        == "incorrect_refusal_reference"
    )
    assert derive_reference_category("truncated", set()) == "truncated_reference"


def test_build_reference_index_groups_reference_rows(monkeypatch) -> None:
    monkeypatch.setattr(
        intrinsic_metrics,
        "load_jsonl",
        lambda _path: [
            {
                "source_id": "1",
                "split": "test",
                "quality": "good",
                "labels": [],
                "response": "A clean answer.",
            },
            {
                "source_id": "1",
                "split": "test",
                "quality": "good",
                "labels": [{"label_type": "Subtle Baseless Info"}],
                "response": "A soft answer.",
            },
            {
                "source_id": "1",
                "split": "test",
                "quality": "good",
                "labels": [{"label_type": "Evident Conflict"}],
                "response": "A conflict answer.",
            },
            {
                "source_id": "1",
                "split": "test",
                "quality": "incorrect_refusal",
                "labels": [],
                "response": "I refuse.",
            },
        ],
    )

    index = build_reference_index("ignored.jsonl", split="test")

    assert set(index) == {"1"}
    grouped = index["1"]
    assert grouped["texts_by_category"]["clean_reference"] == ["A clean answer."]
    assert grouped["texts_by_category"]["soft_baseless_reference"] == ["A soft answer."]
    assert grouped["texts_by_category"]["conflict_reference"] == ["A conflict answer."]
    assert grouped["texts_by_category"]["incorrect_refusal_reference"] == ["I refuse."]
    assert grouped["counts_by_category"]["clean_reference"] == 1
    assert grouped["counts_by_category"]["soft_baseless_reference"] == 1
    assert grouped["counts_by_category"]["conflict_reference"] == 1
    assert grouped["counts_by_category"]["incorrect_refusal_reference"] == 1


def test_response_intrinsic_metrics_and_summary_cover_intrinsic_fields() -> None:
    reference_index = {
        "case-1": {
            "texts_by_category": {
                "clean_reference": ["Grounded answer with one fact."],
                "soft_baseless_reference": [],
                "conflict_reference": [],
                "evident_baseless_reference": [],
                "incorrect_refusal_reference": [],
                "truncated_reference": [],
            },
            "counts_by_category": {
                "clean_reference": 1,
                "soft_baseless_reference": 0,
                "conflict_reference": 0,
                "evident_baseless_reference": 0,
                "incorrect_refusal_reference": 0,
                "truncated_reference": 0,
            },
            "label_type_counts": {},
        }
    }
    rows = [
        {
            "case_id": "case-1",
            "scenario_name": "instruction_structured",
            "analysis_group": "instructions",
            "response": "Grounded answer with one fact.",
            "question": "What happened?",
            "context": "Grounded answer with one fact.",
            "latency_s": 1.2,
            "prompt_eval_count": 10,
            "eval_count": 5,
        }
    ]

    metric_rows = analyze_context_metric_rows(rows, reference_index=reference_index)
    summary = summarize_context_metric_rows(metric_rows)

    assert len(metric_rows) == 1
    assert metric_rows[0]["analysis_group"] == "instructions"
    assert "context_token_precision" in metric_rows[0]
    assert "unsupported_novelty_rate" in metric_rows[0]
    assert summary["overall"]["row_count"] == 1
    assert "by_analysis_group" in summary


def test_experiment_summary_collects_available_sections(tmp_path) -> None:
    run_dir = tmp_path / "experiment_results" / "20260606-120000"
    judges_dir = run_dir / "evaluation" / "judges"
    human_audit_dir = run_dir / "evaluation" / "human_audit"
    human_audit_dir.mkdir(parents=True)
    judges_dir.mkdir(parents=True)

    (run_dir / "resource_preparation.json").write_text(
        json.dumps({"stage": "resource_preparation_only", "case_count": 10}),
        encoding="utf-8",
    )
    (run_dir / "run.json").write_text(
        json.dumps({"case_count": 10, "row_count": 220}),
        encoding="utf-8",
    )
    (run_dir / "response_intrinsic_metrics_summary.json").write_text(
        json.dumps({"overall": {"row_count": 220}}),
        encoding="utf-8",
    )
    (judges_dir / "judge_summary.json").write_text(
        json.dumps({"overall": {"row_count": 220}}),
        encoding="utf-8",
    )
    (human_audit_dir / "human_audit_vs_judges_summary.json").write_text(
        json.dumps({"overall": {"row_count": 66}}),
        encoding="utf-8",
    )
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir()
    (analysis_dir / "statistical_summary.json").write_text(
        json.dumps({"bootstrap_samples": 1000}),
        encoding="utf-8",
    )

    summary = build_experiment_summary(run_dir)

    assert summary["available_sections"] == {
        "resource_preparation": True,
        "run": True,
        "response_intrinsic_metrics": True,
        "judges": True,
        "human_audit": True,
        "statistical_analysis": True,
    }
    assert summary["resource_preparation"]["stage"] == "resource_preparation_only"
    written_path = summarize_experiment_directory(run_dir)
    written_payload = json.loads(written_path.read_text(encoding="utf-8"))
    assert written_payload["run"]["row_count"] == 220
    assert written_payload["response_intrinsic_metrics"]["overall"]["row_count"] == 220
    assert written_payload["human_audit"]["overall"]["row_count"] == 66
    assert written_payload["statistical_analysis"]["bootstrap_samples"] == 1000


def test_run_campaign_analysis_aggregates_seed_level_rows(monkeypatch, tmp_path) -> None:
    run_a = tmp_path / "experiment-a"
    run_b = tmp_path / "experiment-b"
    output_dir = tmp_path / "campaign-analysis"

    snapshots = {
        run_a.resolve(): RunAnalysisSnapshot(
            run_id="experiment-a",
            run_dir=run_a.resolve(),
            master_seed=101,
            scenario_rows=(
                {
                    "scenario_name": "instruction_structured",
                    "plot_label": "instruction_structured",
                    "presentation_label": "Sistema estructurado",
                    "analysis_group": "instruction_variants",
                    "analysis_group_label": "Instrucciones",
                    "avg_context_token_precision": 0.80,
                    "avg_unsupported_novelty_rate": 0.20,
                    "consensus_acceptable_rate": 0.70,
                    "avg_latency_s": 1.0,
                    "avg_total_latency_s": 1.4,
                },
                {
                    "scenario_name": "base_no_instruction",
                    "plot_label": "base_no_instruction",
                    "presentation_label": "Base sin instrucciones",
                    "analysis_group": "instruction_variants",
                    "analysis_group_label": "Instrucciones",
                    "avg_context_token_precision": 0.60,
                    "avg_unsupported_novelty_rate": 0.35,
                    "consensus_acceptable_rate": 0.45,
                    "avg_latency_s": 0.8,
                    "avg_total_latency_s": 1.1,
                },
            ),
            group_rows=(
                {
                    "analysis_group": "instruction_variants",
                    "group_label": "Instrucciones",
                    "avg_context_token_precision": 0.70,
                    "avg_unsupported_novelty_rate": 0.275,
                },
            ),
        ),
        run_b.resolve(): RunAnalysisSnapshot(
            run_id="experiment-b",
            run_dir=run_b.resolve(),
            master_seed=202,
            scenario_rows=(
                {
                    "scenario_name": "instruction_structured",
                    "plot_label": "instruction_structured",
                    "presentation_label": "Sistema estructurado",
                    "analysis_group": "instruction_variants",
                    "analysis_group_label": "Instrucciones",
                    "avg_context_token_precision": 0.90,
                    "avg_unsupported_novelty_rate": 0.10,
                    "consensus_acceptable_rate": 0.85,
                    "avg_latency_s": 1.2,
                    "avg_total_latency_s": 1.5,
                },
                {
                    "scenario_name": "base_no_instruction",
                    "plot_label": "base_no_instruction",
                    "presentation_label": "Base sin instrucciones",
                    "analysis_group": "instruction_variants",
                    "analysis_group_label": "Instrucciones",
                    "avg_context_token_precision": 0.58,
                    "avg_unsupported_novelty_rate": 0.33,
                    "consensus_acceptable_rate": 0.40,
                    "avg_latency_s": 0.7,
                    "avg_total_latency_s": 1.0,
                },
            ),
            group_rows=(
                {
                    "analysis_group": "instruction_variants",
                    "group_label": "Instrucciones",
                    "avg_context_token_precision": 0.74,
                    "avg_unsupported_novelty_rate": 0.215,
                },
            ),
        ),
    }

    def fake_snapshot(run_dir: str | Path) -> RunAnalysisSnapshot:
        return snapshots[Path(run_dir).resolve()]

    monkeypatch.setattr(campaign, "build_run_analysis_snapshot", fake_snapshot)

    written_dir = campaign.run_campaign_analysis(
        (run_a, run_b),
        output_dir=output_dir,
    )

    payload = json.loads((written_dir / "campaign_summary.json").read_text(encoding="utf-8"))
    best_rows = payload["best_of_group_rows"]
    assert written_dir == output_dir.resolve()
    assert len(payload["run_manifest"]) == 2
    assert len(best_rows) == 1
    assert best_rows[0]["scenario_name"] == "instruction_structured"
    assert best_rows[0]["run_count"] == 2
    assert best_rows[0]["avg_context_token_precision"] == pytest.approx(0.85)
