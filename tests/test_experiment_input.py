import json

from grounded_context.artifacts.io import load_cases
from grounded_context.datasets.prepared_subsets import load_prepared_subset_metadata
from grounded_context.datasets.prepared_subsets import write_prepared_subset_metadata
from grounded_context.datasets.ragtruth import build_ragtruth_qa_cases
from grounded_context.datasets.ragtruth import write_benchmark_cases_jsonl
from grounded_context.execution.run_inputs import describe_rag_refinement_subset


def test_build_ragtruth_qa_cases_from_minimal_input(tmp_path) -> None:
    source_info_path = tmp_path / "source_info.jsonl"
    response_path = tmp_path / "response.jsonl"

    source_rows = [
        {
            "source_id": "100",
            "task_type": "QA",
            "source": "MARCO",
            "source_info": {
                "question": "What is retrieval-augmented generation?",
                "passages": "passage 1: It combines retrieval and generation.",
            },
            "prompt": "unused",
        },
        {
            "source_id": "200",
            "task_type": "Summary",
            "source": "CNN/DM",
            "source_info": "summary source",
            "prompt": "unused",
        },
    ]
    response_rows = [
        {
            "id": "1",
            "source_id": "100",
            "split": "test",
            "quality": "good",
            "labels": [],
            "response": "It combines retrieval and generation.",
        },
        {
            "id": "2",
            "source_id": "100",
            "split": "test",
            "quality": "good",
            "labels": [{"start": 0, "end": 5, "text": "extra"}],
            "response": "It adds extra claims.",
        },
        {
            "id": "3",
            "source_id": "200",
            "split": "test",
            "quality": "good",
            "labels": [],
            "response": "ignored",
        },
    ]

    source_info_path.write_text(
        "\n".join(json.dumps(row) for row in source_rows) + "\n", encoding="utf-8"
    )
    response_path.write_text(
        "\n".join(json.dumps(row) for row in response_rows) + "\n", encoding="utf-8"
    )

    cases = build_ragtruth_qa_cases(
        response_path=response_path,
        source_info_path=source_info_path,
        split="test",
        limit=10,
    )

    assert len(cases) == 1
    assert cases[0]["case_id"] == "100"
    assert cases[0]["benchmark"] == "ragtruth"
    assert cases[0]["task_type"] == "qa"
    assert cases[0]["question"] == "What is retrieval-augmented generation?"
    assert cases[0]["metadata"]["benchmark_response_count"] == 2
    assert cases[0]["metadata"]["benchmark_hallucinated_response_count"] == 1
    assert cases[0]["metadata"]["benchmark_hallucination_span_count"] == 1


def test_load_cases_preserves_optional_benchmark_metadata(tmp_path) -> None:
    input_path = tmp_path / "cases.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "case_id": "100",
                "benchmark": "ragtruth",
                "task_type": "qa",
                "source": "MARCO",
                "question": "What is retrieval-augmented generation?",
                "context": "passage 1: It combines retrieval and generation.",
                "metadata": {"split": "test"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_cases(input_path)

    assert len(cases) == 1
    assert cases[0].benchmark == "ragtruth"
    assert cases[0].task_type == "qa"
    assert cases[0].source == "MARCO"
    assert cases[0].metadata == {"split": "test"}


def test_rag_refinement_subset_metadata_round_trip(tmp_path) -> None:
    subset_path = tmp_path / "rag_refinement_subset.jsonl"
    write_benchmark_cases_jsonl(
        [
            {
                "case_id": "1",
                "benchmark": "ragtruth",
                "task_type": "qa",
                "question": "Q1",
                "context": "C1",
            },
            {
                "case_id": "2",
                "benchmark": "ragtruth",
                "task_type": "qa",
                "question": "Q2",
                "context": "C2",
            },
        ],
        subset_path,
    )
    write_prepared_subset_metadata(
        subset_path,
        {
            "source_split": "train",
            "selection_seed": 123456,
            "available_case_count": 100,
            "requested_sample_size": 2,
            "selected_case_count": 2,
            "selected_case_ids": ["1", "2"],
        },
    )

    metadata = load_prepared_subset_metadata(subset_path)

    assert metadata is not None
    assert metadata["source_split"] == "train"
    assert metadata["selection_seed"] == 123456
    assert metadata["available_case_count"] == 100
    assert metadata["requested_sample_size"] == 2
    assert metadata["selected_case_count"] == 2
    assert metadata["selected_case_ids"] == ["1", "2"]


def test_describe_rag_refinement_subset_uses_relative_path_and_selection_seed(
    tmp_path,
    monkeypatch,
) -> None:
    repo_like_root = tmp_path / "repo"
    subset_path = (
        repo_like_root
        / "data"
        / "ready"
        / "ragtruth"
        / "datasets"
        / "rag_refinement_subset.jsonl"
    )
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    write_benchmark_cases_jsonl(
        [
            {
                "case_id": "1",
                "benchmark": "ragtruth",
                "task_type": "qa",
                "question": "Q1",
                "context": "C1",
            }
        ],
        subset_path,
    )
    write_prepared_subset_metadata(
        subset_path,
        {
            "source_split": "train",
            "selection_seed": 98765,
            "available_case_count": 50,
            "requested_sample_size": 1,
            "selected_case_count": 1,
            "selected_case_ids": ["1"],
        },
    )
    monkeypatch.chdir(repo_like_root)

    description = describe_rag_refinement_subset(
        "data/ready/ragtruth/datasets/rag_refinement_subset.jsonl"
    )

    assert description == {
        "rag_refinement_subset_file": "data\\ready\\ragtruth\\datasets\\rag_refinement_subset.jsonl",
        "rag_refinement_subset_selection_seed": 98765,
    }
