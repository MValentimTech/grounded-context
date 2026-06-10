"""Shared types and helpers for inference backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


class InferenceError(RuntimeError):
    """Raised when an inference request fails."""


@dataclass(frozen=True)
class ChatResult:
    """Structured response for a single chat request."""

    model: str
    content: str
    latency_s: float
    prompt_eval_count: int | None
    eval_count: int | None
    done_reason: str | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class ModelInfo:
    """Lightweight model metadata resolved from the active backend."""

    model: str
    context_window: int | None
    raw: dict[str, Any]


class ChatClient(Protocol):
    """Minimal protocol shared by both inference backends."""

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        format: str | dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> ChatResult: ...

    def warm_model(self, *, model: str, keep_alive: str | None = None) -> None: ...

    def show_model(self, model: str) -> ModelInfo: ...


def parse_context_window(payload: dict[str, Any]) -> int | None:
    modelfile = str(payload.get("modelfile", ""))
    for line in modelfile.splitlines():
        stripped = line.strip()
        if not stripped.lower().startswith("parameter num_ctx"):
            continue
        parts = stripped.split()
        if len(parts) >= 3:
            try:
                return int(parts[2])
            except ValueError:
                return None

    model_info = payload.get("model_info")
    if isinstance(model_info, dict):
        for key, value in model_info.items():
            if not isinstance(key, str):
                continue
            if not key.lower().endswith("context_length"):
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def extract_usage_count(payload: dict[str, Any], field_name: str) -> int | None:
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None
    value = usage.get(field_name)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_finish_reason(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    choice = choices[0]
    if not isinstance(choice, dict):
        return None
    finish_reason = choice.get("finish_reason")
    return str(finish_reason) if finish_reason is not None else None


def extract_openai_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0]
    if not isinstance(choice, dict):
        return ""
    message = choice.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "text":
                text_value = item.get("text")
                if isinstance(text_value, str):
                    text_parts.append(text_value)
        return "\n".join(part.strip() for part in text_parts if part.strip()).strip()
    return str(content).strip()

