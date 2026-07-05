"""Local Ollama inference client."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any
from urllib import error, request

from grounded_context.inference.shared import (
    ChatResult,
    InferenceError,
    ModelInfo,
)

# Process-local cache that avoids repeated zero-token warmup requests.
_WARMED_MODELS: set[tuple[str, str, str | None]] = set()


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
        options: dict[str, object] | None = None,
        format: str | dict[str, object] | None = None,
        keep_alive: str | None = None,
    ) -> ChatResult:
        """Run one local Ollama chat request and normalize the response."""

        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if format is not None:
            payload["format"] = format
        if options:
            payload["options"] = options

        started_at = perf_counter()
        raw_response = self._post_json("/api/chat", payload)
        latency_s = perf_counter() - started_at
        message = raw_response.get("message", {})

        return ChatResult(
            model=raw_response.get("model", model),
            content=str(message.get("content", "")).strip(),
            latency_s=latency_s,
            prompt_eval_count=raw_response.get("prompt_eval_count"),
            eval_count=raw_response.get("eval_count"),
            done_reason=raw_response.get("done_reason"),
            raw=raw_response,
        )

    def warm_model(self, *, model: str, keep_alive: str | None = None) -> None:
        """Prewarm one local model once per process for repeated calls."""

        warm_key = (self._base_url, model, keep_alive)
        if warm_key in _WARMED_MODELS:
            return
        payload: dict[str, object] = {
            "model": model,
            "prompt": "",
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 0,
            },
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        self._post_json("/api/generate", payload)
        _WARMED_MODELS.add(warm_key)

    def show_model(self, model: str) -> ModelInfo:
        """Return lightweight metadata reported by the local Ollama runtime."""

        raw_response = self._post_json("/api/show", {"model": model})
        context_window = _parse_context_window(raw_response)
        return ModelInfo(
            model=model,
            context_window=context_window,
            raw=raw_response,
        )

    def _post_json(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        """POST one JSON payload to the local Ollama HTTP API."""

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
        except TimeoutError as exc:
            raise InferenceError(
                f"Ollama request to {self._base_url}{endpoint} timed out after {self._timeout_s}s. "
                "Increase LLM_REQUEST_TIMEOUT_S for long local runs with heavy structured-context variants."
            ) from exc
        except error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise InferenceError(f"Ollama returned HTTP {exc.code}: {details}") from exc
        except error.URLError as exc:
            raise InferenceError(
                f"Could not reach Ollama at {self._base_url}: {exc.reason}"
            ) from exc


def _parse_context_window(payload: dict[str, Any]) -> int | None:
    """Extract the provider-reported context window when available."""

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
