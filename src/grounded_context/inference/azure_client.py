"""Azure OpenAI-compatible inference client."""

from __future__ import annotations

import json
import os
from time import perf_counter, sleep
from urllib import error, request

from grounded_context.inference.common import (
    ChatResult,
    InferenceError,
    ModelInfo,
    extract_finish_reason,
    extract_openai_content,
    extract_usage_count,
)

_AZURE_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_AZURE_DEFAULT_MAX_RETRIES = 8
_AZURE_DEFAULT_INITIAL_BACKOFF_S = 2.0
_AZURE_DEFAULT_MAX_BACKOFF_S = 60.0


class AzureOpenAIClient:
    """Small client for Azure OpenAI-compatible chat completions in Foundry."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout_s: int = 120,
        api_version: str = "v1",
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._api_version = api_version

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, object] | None = None,
        format: str | dict[str, object] | None = None,
        keep_alive: str | None = None,
    ) -> ChatResult:
        del keep_alive
        payload: dict[str, object] = {
            "model": model,
            "messages": messages,
        }
        if options:
            if "temperature" in options and options["temperature"] is not None:
                payload["temperature"] = options["temperature"]
            if "num_predict" in options and options["num_predict"] is not None:
                payload["max_tokens"] = options["num_predict"]
        used_response_format = False
        if format is not None:
            if isinstance(format, dict):
                payload["response_format"] = {"type": "json_object"}
                used_response_format = True
            elif isinstance(format, str):
                payload["response_format"] = {"type": format}
                used_response_format = True

        started_at = perf_counter()
        try:
            raw_response = self._post_json("/chat/completions", payload)
        except InferenceError as exc:
            if not used_response_format:
                raise
            retry_payload = dict(payload)
            retry_payload.pop("response_format", None)
            raw_response = self._post_json("/chat/completions", retry_payload)
        latency_s = perf_counter() - started_at
        return ChatResult(
            model=str(raw_response.get("model") or model),
            content=extract_openai_content(raw_response),
            latency_s=latency_s,
            prompt_eval_count=extract_usage_count(raw_response, "prompt_tokens"),
            eval_count=extract_usage_count(raw_response, "completion_tokens"),
            done_reason=extract_finish_reason(raw_response),
            raw=raw_response,
        )

    def warm_model(self, *, model: str, keep_alive: str | None = None) -> None:
        del model, keep_alive
        return None

    def show_model(self, model: str) -> ModelInfo:
        return ModelInfo(
            model=model,
            context_window=None,
            raw={
                "provider": "azure",
                "base_url": self._base_url,
                "api_version": self._api_version,
            },
        )

    def _post_json(self, endpoint: str, payload: dict[str, object]) -> dict[str, object]:
        body = json.dumps(payload).encode("utf-8")
        api_request = request.Request(
            f"{self._base_url}{endpoint}",
            data=body,
            headers={
                "Content-Type": "application/json",
                "api-key": self._api_key,
            },
            method="POST",
        )
        max_retries = int(
            os.getenv("AZURE_OPENAI_MAX_RETRIES", str(_AZURE_DEFAULT_MAX_RETRIES))
        )
        initial_backoff_s = float(
            os.getenv(
                "AZURE_OPENAI_INITIAL_BACKOFF_S",
                str(_AZURE_DEFAULT_INITIAL_BACKOFF_S),
            )
        )
        max_backoff_s = float(
            os.getenv("AZURE_OPENAI_MAX_BACKOFF_S", str(_AZURE_DEFAULT_MAX_BACKOFF_S))
        )

        attempt = 0
        backoff_s = max(0.1, initial_backoff_s)
        while True:
            attempt += 1
            try:
                with request.urlopen(api_request, timeout=self._timeout_s) as response:
                    return json.load(response)
            except error.HTTPError as exc:
                details = exc.read().decode("utf-8", errors="replace")
                if (
                    exc.code in _AZURE_RETRYABLE_STATUS_CODES
                    and attempt <= max_retries
                ):
                    retry_after_s = _parse_retry_after_seconds(exc)
                    sleep_s = min(
                        retry_after_s if retry_after_s is not None else backoff_s,
                        max_backoff_s,
                    )
                    print(
                        f"[azure] retryable HTTP {exc.code} on attempt {attempt}/{max_retries + 1}; "
                        f"sleeping {sleep_s:.1f}s",
                        flush=True,
                    )
                    sleep(sleep_s)
                    backoff_s = min(backoff_s * 2.0, max_backoff_s)
                    continue
                raise InferenceError(f"Azure returned HTTP {exc.code}: {details}") from exc
            except error.URLError as exc:
                if attempt <= max_retries:
                    sleep_s = min(backoff_s, max_backoff_s)
                    print(
                        f"[azure] transient connection error on attempt {attempt}/{max_retries + 1}: "
                        f"{exc.reason}; sleeping {sleep_s:.1f}s",
                        flush=True,
                    )
                    sleep(sleep_s)
                    backoff_s = min(backoff_s * 2.0, max_backoff_s)
                    continue
                raise InferenceError(
                    f"Could not reach Azure endpoint at {self._base_url}: {exc.reason}"
                ) from exc


def _parse_retry_after_seconds(exc: error.HTTPError) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        return None

    retry_after = headers.get("Retry-After")
    if retry_after:
        try:
            return max(0.0, float(retry_after))
        except ValueError:
            return None

    for header_name in ("x-ratelimit-reset-ms", "retry-after-ms"):
        value = headers.get(header_name)
        if not value:
            continue
        try:
            return max(0.0, float(value) / 1000.0)
        except ValueError:
            continue

    return None

