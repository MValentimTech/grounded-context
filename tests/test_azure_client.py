import json

from grounded_context.inference.azure import AzureOpenAIClient


class _FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self, *_args, **_kwargs) -> bytes:
        return self._payload


def test_azure_client_uses_max_tokens_for_gpt_4_1(monkeypatch) -> None:
    captured_request_bodies: list[dict[str, object]] = []

    def fake_urlopen(api_request, timeout=None):  # type: ignore[no-untyped-def]
        del timeout
        captured_request_bodies.append(json.loads(api_request.data.decode("utf-8")))
        return _FakeResponse(
            {
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "message": {"content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                },
            }
        )

    monkeypatch.setattr("grounded_context.inference.azure.request.urlopen", fake_urlopen)

    client = AzureOpenAIClient(
        base_url="https://example.services.ai.azure.com/openai/v1",
        api_key="secret",
    )
    client.chat(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "hello"}],
        options={"temperature": 0.0, "num_predict": 256},
    )

    body = captured_request_bodies[0]
    assert body["max_tokens"] == 256
    assert "max_completion_tokens" not in body
    assert body["temperature"] == 0.0


def test_azure_client_uses_max_completion_tokens_for_gpt_5(monkeypatch) -> None:
    captured_request_bodies: list[dict[str, object]] = []

    def fake_urlopen(api_request, timeout=None):  # type: ignore[no-untyped-def]
        del timeout
        captured_request_bodies.append(json.loads(api_request.data.decode("utf-8")))
        return _FakeResponse(
            {
                "model": "gpt-5-mini",
                "choices": [
                    {
                        "message": {"content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                },
            }
        )

    monkeypatch.setattr("grounded_context.inference.azure.request.urlopen", fake_urlopen)

    client = AzureOpenAIClient(
        base_url="https://example.services.ai.azure.com/openai/v1",
        api_key="secret",
    )
    client.chat(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hello"}],
        options={"temperature": 0.0, "num_predict": 256},
    )

    body = captured_request_bodies[0]
    assert body["max_completion_tokens"] == 256
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert body["reasoning_effort"] == "minimal"


def test_azure_client_uses_none_reasoning_for_gpt_5_1(monkeypatch) -> None:
    captured_request_bodies: list[dict[str, object]] = []

    def fake_urlopen(api_request, timeout=None):  # type: ignore[no-untyped-def]
        del timeout
        captured_request_bodies.append(json.loads(api_request.data.decode("utf-8")))
        return _FakeResponse(
            {
                "model": "gpt-5.1-mini",
                "choices": [
                    {
                        "message": {"content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                },
            }
        )

    monkeypatch.setattr("grounded_context.inference.azure.request.urlopen", fake_urlopen)

    client = AzureOpenAIClient(
        base_url="https://example.services.ai.azure.com/openai/v1",
        api_key="secret",
    )
    client.chat(
        model="gpt-5.1-mini",
        messages=[{"role": "user", "content": "hello"}],
        options={"temperature": 0.0, "num_predict": 256},
    )

    body = captured_request_bodies[0]
    assert body["max_completion_tokens"] == 256
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert body["reasoning_effort"] == "none"
