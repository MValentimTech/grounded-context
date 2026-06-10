"""Minimal backend connectivity check for one structured prompt request."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from grounded_context.runtime.cli_profiles import add_backend_profile_arguments, apply_backend_profile
from grounded_context.runtime.config import load_runtime_config
from grounded_context.inference.common import ChatResult
from grounded_context.inference.factory import build_chat_client
from grounded_context.prompts.base import PromptInput, build_chat_messages


DEFAULT_SMOKE_QUESTION = "What is grounded generation?"


def run_smoke_test(question: str, context: str | None = None) -> ChatResult:
    config = load_runtime_config()
    client = build_chat_client(config)
    if config.llm_prewarm:
        client.warm_model(
            model=config.generator_model,
            keep_alive=config.llm_keep_alive,
        )
    prompt_input = PromptInput(question=question, context=context)
    messages = build_chat_messages(
        prompt_input, disable_thinking=config.disable_thinking
    )

    options = {
        "temperature": config.temperature,
        "num_predict": config.num_predict,
    }

    return client.chat(
        model=config.generator_model,
        messages=messages,
        options=options,
        keep_alive=config.llm_keep_alive,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a minimal smoke test against the configured inference backend."
    )
    add_backend_profile_arguments(parser)
    parser.add_argument(
        "--question",
        default=DEFAULT_SMOKE_QUESTION,
        help="Question sent to the model.",
    )
    parser.add_argument(
        "--context",
        default=None,
        help="Inline context passed to the structured prompt.",
    )
    parser.add_argument(
        "--context-file",
        default=None,
        help="Path to a UTF-8 text file used as context.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the exact chat payload before sending the request.",
    )
    args = parser.parse_args()
    apply_backend_profile(args)

    if args.context and args.context_file:
        raise SystemExit("Use either --context or --context-file, not both.")

    if args.context_file:
        context = Path(args.context_file).read_text(encoding="utf-8")
    else:
        context = args.context
    prompt_input = PromptInput(question=args.question, context=context)
    config = load_runtime_config()
    messages = build_chat_messages(
        prompt_input, disable_thinking=config.disable_thinking
    )

    if args.show_prompt:
        print(json.dumps(messages, indent=2, ensure_ascii=True))

    result = run_smoke_test(question=args.question, context=context)

    print(f"Provider: {config.llm_provider}")
    print(f"Model: {result.model}")
    print(f"Latency (s): {result.latency_s:.2f}")
    if result.prompt_eval_count is not None:
        print(f"Prompt tokens: {result.prompt_eval_count}")
    if result.eval_count is not None:
        print(f"Completion tokens: {result.eval_count}")
    print("\nResponse\n--------")
    print(result.content)


if __name__ == "__main__":
    main()


