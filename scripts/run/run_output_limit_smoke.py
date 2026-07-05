"""Rerun empty length-terminated pairs with larger output-token limits."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter

from grounded_context.artifacts.io import (
    load_frozen_experiment_cases,
    load_json,
    load_results_jsonl,
    write_json,
    write_jsonl,
)
from grounded_context.config.experiment import load_experiment_config
from grounded_context.execution.backend_profiles import (
    add_backend_profile_arguments,
    apply_backend_profile,
)
from grounded_context.execution.experiment import run_case_scenario
from grounded_context.execution.resources import prepare_experiment_resources
from grounded_context.execution.run_inputs import safe_model_info
from grounded_context.inference.backend_selection import build_chat_client


_DEFAULT_MAX_OUTPUT_TOKENS = (512, 768, 1024)


@dataclass(frozen=True)
class TargetPair:
    """One case-scenario pair selected from a partial run for smoke retesting."""

    case_id: str
    scenario_name: str
    source_done_reason: str | None
    source_eval_count: int | None
    source_prompt_eval_count: int | None


@dataclass(frozen=True)
class LimitAttempt:
    """One rerun attempt for one target pair under one output-token limit."""

    case_id: str
    scenario_name: str
    max_output_tokens: int
    response_char_count: int
    response_word_count: int
    response_is_empty: bool
    done_reason: str | None
    prompt_eval_count: int | None
    eval_count: int | None
    total_latency_s: float
    build_latency_s: float
    model_latency_s: float
    produced_text: bool
    completed_without_length: bool


def _is_empty_length_result(result) -> bool:
    return (
        result.done_reason == "length"
        and not (result.response or "").strip()
    )


def _load_target_pairs(
    *,
    source_run_dir: Path,
    case_limit: int | None,
    pair_limit: int | None,
    selected_case_ids: set[str] | None,
    selected_scenarios: set[str] | None,
) -> list[TargetPair]:
    """Load the length-empty pairs from one partial generation run."""

    results = load_results_jsonl(source_run_dir / "responses.jsonl")
    target_pairs: list[TargetPair] = []

    for result in results:
        if not _is_empty_length_result(result):
            continue
        if selected_case_ids is not None and result.case_id not in selected_case_ids:
            continue
        if selected_scenarios is not None and result.scenario_name not in selected_scenarios:
            continue
        target_pairs.append(
            TargetPair(
                case_id=result.case_id,
                scenario_name=result.scenario_name,
                source_done_reason=result.done_reason,
                source_eval_count=result.eval_count,
                source_prompt_eval_count=result.prompt_eval_count,
            )
        )

    if case_limit is not None:
        allowed_case_ids: set[str] = set()
        limited_pairs: list[TargetPair] = []
        for pair in target_pairs:
            if pair.case_id not in allowed_case_ids and len(allowed_case_ids) >= case_limit:
                continue
            allowed_case_ids.add(pair.case_id)
            limited_pairs.append(pair)
        target_pairs = limited_pairs

    if pair_limit is not None:
        target_pairs = target_pairs[:pair_limit]

    if not target_pairs:
        raise SystemExit("No empty length-terminated pairs matched the requested filters.")
    return target_pairs


def _load_smoke_cases(
    *,
    source_run_dir: Path,
    target_pairs: list[TargetPair],
) -> tuple[list, int | None]:
    """Load the frozen run cases and keep only the cases needed for smoke reruns."""

    frozen_cases = load_frozen_experiment_cases(source_run_dir)
    if frozen_cases is None:
        raise SystemExit(
            f"Cannot run the smoke test because {source_run_dir} has no frozen experiment_cases.jsonl."
        )

    experiment_cases, experiment_case_selection_seed = frozen_cases
    selected_case_ids = {pair.case_id for pair in target_pairs}
    smoke_cases = [case for case in experiment_cases if case.case_id in selected_case_ids]
    if not smoke_cases:
        raise SystemExit("None of the target pairs matched the frozen experiment cases.")
    return smoke_cases, experiment_case_selection_seed


def _run_attempts(
    *,
    source_run_dir: Path,
    output_dir: Path,
    target_pairs: list[TargetPair],
    max_output_tokens_values: tuple[int, ...],
    runtime_config,
) -> None:
    """Run the selected target pairs under progressively larger output-token limits."""

    experiment_config = load_experiment_config()
    smoke_cases, experiment_case_selection_seed = _load_smoke_cases(
        source_run_dir=source_run_dir,
        target_pairs=target_pairs,
    )
    runtime_for_preparation = replace(
        runtime_config,
        num_predict=max(max_output_tokens_values),
    )
    target_scenario_names = list(dict.fromkeys(pair.scenario_name for pair in target_pairs))
    client = build_chat_client(runtime_config)

    print(
        "[output_limit_smoke] preparing_resources "
        f"cases={len(smoke_cases)} scenarios={len(target_scenario_names)}",
        flush=True,
    )
    shared_resources = prepare_experiment_resources(
        cases=smoke_cases,
        scenario_names=target_scenario_names,
        client=client,
        runtime_config=runtime_for_preparation,
        experiment_config=experiment_config,
        experiment_case_selection_seed=experiment_case_selection_seed,
    )
    print("[output_limit_smoke] resource_preparation_done", flush=True)

    cases_by_id = {case.case_id: case for case in smoke_cases}
    attempts: list[LimitAttempt] = []
    pair_summaries: list[dict[str, object]] = []
    started_at = perf_counter()

    for index, pair in enumerate(target_pairs, start=1):
        case = cases_by_id[pair.case_id]
        resources = shared_resources.build_case_resources(case=case)
        resolved_limit: int | None = None
        pair_attempts: list[LimitAttempt] = []

        print(
            "[output_limit_smoke] pair "
            f"{index}/{len(target_pairs)} case={pair.case_id} scenario={pair.scenario_name}",
            flush=True,
        )
        for max_output_tokens in max_output_tokens_values:
            print(
                "[output_limit_smoke] attempt "
                f"case={pair.case_id} scenario={pair.scenario_name} "
                f"max_output_tokens={max_output_tokens}",
                flush=True,
            )
            result = run_case_scenario(
                client=client,
                model=runtime_config.generator_model,
                scenario_name=pair.scenario_name,
                case=case,
                disable_thinking=runtime_config.disable_thinking,
                temperature=runtime_config.temperature,
                num_predict=max_output_tokens,
                keep_alive=runtime_config.llm_keep_alive,
                resources=resources,
            )
            attempt = LimitAttempt(
                case_id=pair.case_id,
                scenario_name=pair.scenario_name,
                max_output_tokens=max_output_tokens,
                response_char_count=len(result.response or ""),
                response_word_count=len((result.response or "").split()),
                response_is_empty=not (result.response or "").strip(),
                done_reason=result.done_reason,
                prompt_eval_count=result.prompt_eval_count,
                eval_count=result.eval_count,
                total_latency_s=result.total_latency_s,
                build_latency_s=result.build_latency_s,
                model_latency_s=result.latency_s,
                produced_text=bool((result.response or "").strip()),
                completed_without_length=result.done_reason != "length",
            )
            attempts.append(attempt)
            pair_attempts.append(attempt)
            if attempt.produced_text:
                resolved_limit = max_output_tokens
                break

        pair_summaries.append(
            {
                **asdict(pair),
                "resolved_limit": resolved_limit,
                "resolved": resolved_limit is not None,
                "attempt_count": len(pair_attempts),
                "attempts": [asdict(attempt) for attempt in pair_attempts],
            }
        )

    write_jsonl([asdict(pair) for pair in target_pairs], output_dir / "target_pairs.jsonl")
    write_jsonl([asdict(attempt) for attempt in attempts], output_dir / "attempts.jsonl")

    resolved_count = sum(
        1 for summary in pair_summaries if summary["resolved"]
    )
    resolved_by_limit = {
        str(limit): sum(
            1 for summary in pair_summaries if summary["resolved_limit"] == limit
        )
        for limit in max_output_tokens_values
    }
    summary_payload = {
        "source_run_dir": str(source_run_dir),
        "pair_count": len(target_pairs),
        "case_count": len({pair.case_id for pair in target_pairs}),
        "scenario_count": len({pair.scenario_name for pair in target_pairs}),
        "max_output_tokens_values": list(max_output_tokens_values),
        "generator_provider": runtime_config.llm_provider,
        "generator_model": runtime_config.generator_model,
        "generator_model_info": safe_model_info(client, runtime_config.generator_model),
        "elapsed_s": perf_counter() - started_at,
        "resolved_count": resolved_count,
        "unresolved_count": len(target_pairs) - resolved_count,
        "resolved_share": resolved_count / len(target_pairs),
        "resolved_by_limit": resolved_by_limit,
        "pair_summaries": pair_summaries,
    }
    write_json(summary_payload, output_dir / "summary.json")

    print(f"Pairs: {len(target_pairs)}")
    print(f"Resolved: {resolved_count}")
    print(f"Unresolved: {len(target_pairs) - resolved_count}")
    print(f"Output directory: {output_dir}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rerun the empty length-terminated pairs from one partial run under "
            "larger output-token limits."
        )
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--source-run-dir",
        required=True,
        help="Run directory that contains the partial responses.jsonl to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the smoke-test artifacts will be written.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        nargs="+",
        default=list(_DEFAULT_MAX_OUTPUT_TOKENS),
        help="Progressive output-token limits to test for each truncated pair.",
    )
    parser.add_argument(
        "--case-limit",
        type=int,
        default=None,
        help="Optional limit on the number of distinct affected cases to retest.",
    )
    parser.add_argument(
        "--pair-limit",
        type=int,
        default=None,
        help="Optional limit on the number of affected pairs to retest.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="Optional case ID filter. Repeat the flag to select multiple cases.",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="Optional scenario filter. Repeat the flag to select multiple scenarios.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    runtime_config = apply_backend_profile(args)
    source_run_dir = Path(args.source_run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_checkpoint_path = source_run_dir / "checkpoint.json"
    if not source_checkpoint_path.exists():
        raise SystemExit(
            f"Cannot inspect {source_run_dir}: checkpoint.json is missing."
        )
    load_json(source_checkpoint_path)

    target_pairs = _load_target_pairs(
        source_run_dir=source_run_dir,
        case_limit=args.case_limit,
        pair_limit=args.pair_limit,
        selected_case_ids=set(args.case_id) if args.case_id else None,
        selected_scenarios=set(args.scenario) if args.scenario else None,
    )
    _run_attempts(
        source_run_dir=source_run_dir,
        output_dir=output_dir,
        target_pairs=target_pairs,
        max_output_tokens_values=tuple(args.max_output_tokens),
        runtime_config=runtime_config,
    )


if __name__ == "__main__":
    main()
