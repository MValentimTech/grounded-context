import json

from grounded_context.datasets.ragtruth import build_ragtruth_qa_cases
from grounded_context.pipeline.io import load_prompt_cases


def test_build_ragtruth_qa_cases_from_small_sample(tmp_path) -> None:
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
    assert cases[0]["case_id"] == "ragtruth-qa-100"
    assert cases[0]["benchmark"] == "ragtruth"
    assert cases[0]["task_type"] == "qa"
    assert cases[0]["question"] == "What is retrieval-augmented generation?"
    assert cases[0]["metadata"]["benchmark_response_count"] == 2
    assert cases[0]["metadata"]["benchmark_hallucinated_response_count"] == 1
    assert cases[0]["metadata"]["benchmark_hallucination_span_count"] == 1


def test_load_prompt_cases_preserves_optional_benchmark_metadata(tmp_path) -> None:
    input_path = tmp_path / "cases.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "case_id": "ragtruth-qa-100",
                "benchmark": "ragtruth",
                "task_type": "qa",
                "source": "MARCO",
                "source_id": "100",
                "question": "What is retrieval-augmented generation?",
                "context": "passage 1: It combines retrieval and generation.",
                "metadata": {"split": "test"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_prompt_cases(input_path)

    assert len(cases) == 1
    assert cases[0].benchmark == "ragtruth"
    assert cases[0].task_type == "qa"
    assert cases[0].source == "MARCO"
    assert cases[0].source_id == "100"
    assert cases[0].metadata == {"split": "test"}


