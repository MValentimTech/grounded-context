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

        body = json.dumps(payload).encode("utf-8")
        api_request = request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        started_at = perf_counter()
        try:
            with request.urlopen(api_request, timeout=self._timeout_s) as response:
                raw_response = json.load(response)
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise OllamaError(f"Ollama returned HTTP {exc.code}: {details}") from exc
        except error.URLError as exc:
            raise OllamaError(
                f"Could not reach Ollama at {self._base_url}: {exc.reason}"
            ) from exc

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
