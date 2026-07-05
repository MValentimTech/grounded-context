"""Shared inference contracts and response models."""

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
