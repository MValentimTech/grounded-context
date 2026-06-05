"""Small local client for the Ollama chat API."""

from __future__ import annotations

import json
from dataclasses import dataclass
from time import perf_counter
from typing import Any
from urllib import error, request


class OllamaError(RuntimeError):
    """Raised when the local Ollama request fails."""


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
    """Lightweight model metadata resolved from Ollama."""

    model: str
    context_window: int | None
    raw: dict[str, Any]


class OllamaClient:
    """Minimal chat client around the local Ollama HTTP API."""

    def __init__(self, base_url: str, timeout_s: int = 120) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
    ) -> ChatResult:
        """Send a non-streaming chat request to Ollama."""

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if options:
            payload["options"] = options

        started_at = perf_counter()
        raw_response = self._post_json("/api/chat", payload)

        latency_s = perf_counter() - started_at
        message = raw_response.get("message", {})

        return ChatResult(
            model=raw_response.get("model", model),
            content=message.get("content", "").strip(),
            latency_s=latency_s,
            prompt_eval_count=raw_response.get("prompt_eval_count"),
            eval_count=raw_response.get("eval_count"),
            done_reason=raw_response.get("done_reason"),
            raw=raw_response,
        )

    def show_model(self, model: str) -> ModelInfo:
        """Fetch model metadata and resolve the configured context window."""

        raw_response = self._post_json("/api/show", {"model": model})
        context_window = _parse_context_window(raw_response)
        return ModelInfo(
            model=model,
            context_window=context_window,
            raw=raw_response,
        )

    def _post_json(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        api_request = request.Request(
            f"{self._base_url}{endpoint}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with request.urlopen(api_request, timeout=self._timeout_s) as response:
                return json.load(response)
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {details}") from exc
        except error.URLError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self._base_url}: {exc.reason}"
            ) from exc


def _parse_context_window(payload: dict[str, Any]) -> int | None:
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
    return None
