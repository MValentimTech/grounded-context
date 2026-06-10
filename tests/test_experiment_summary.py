import json

from grounded_context.pipeline.summary import (
    build_experiment_summary,
    summarize_experiment_directory,
)


def test_experiment_summary_collects_available_sections(tmp_path) -> None:
    run_dir = tmp_path / "experiment_results" / "20260606-120000"
    judge_dir = run_dir / "judge_eval"
    judge_dir.mkdir(parents=True)

    (run_dir / "run.json").write_text(
        json.dumps({"case_count": 10, "row_count": 220}),
        encoding="utf-8",
    )
    (run_dir / "context_metrics_summary.json").write_text(
        json.dumps({"overall": {"row_count": 220}}),
        encoding="utf-8",
    )
    (judge_dir / "judge_eval_summary.json").write_text(
        json.dumps({"overall": {"row_count": 220}}),
        encoding="utf-8",
    )
    (judge_dir / "human_audit_vs_judges_summary.json").write_text(
        json.dumps({"overall": {"row_count": 66}}),
        encoding="utf-8",
    )

    summary = build_experiment_summary(run_dir)

    assert summary["available_sections"] == {
        "run": True,
        "context_metrics": True,
        "judge_eval": True,
        "human_audit": True,
    }
    written_path = summarize_experiment_directory(run_dir)
    written_payload = json.loads(written_path.read_text(encoding="utf-8"))
    assert written_payload["run"]["row_count"] == 220
    assert written_payload["context_metrics"]["overall"]["row_count"] == 220
    assert written_payload["human_audit"]["overall"]["row_count"] == 66

