"""AI/ML API uses its own key, sends it only to api.aimlapi.com and completes a tool turn."""

import json
from pathlib import Path
from typing import Any

import httpx
import keyring.core
import openai
import pytest

from dodaios.agent_chat.catalog import offers
from dodaios.agent_chat.effort import effort_levels
from dodaios.agent_chat.runner_api import supports_api_runner
from dodaios.brain.manager import _PROVIDER_DISPLAY_NAMES, _SECRET_KEY_TO_BRAIN
from dodaios.brain.model_catalog import ModelCatalog
from dodaios.brain.provider_registry import BrainProviderRegistry
from dodaios.core import config as cfg
from dodaios.core.config import JarvisConfig
from dodaios.core.protocols import BrainMessage, BrainRequest
from dodaios.setup.wizard import SECRETS
from dodaios.ui.web.agent_chat_routes import _catalog_rows
from dodaios.ui.web.provider_spec import get_spec
from tests.fakes.fake_keyring_backend import FakeKeyringBackend
from tests.fakes.provider_config import install_provider_config

_TOOLS = (
    {
        "name": "lookup",
        "description": "Look up the answer",
        "input_schema": {"type": "object", "properties": {}},
    },
)


def _chunk(delta: dict[str, Any], finish: str) -> str:
    chunk = {
        "id": "test-completion",
        "created": 0,
        "model": "anthropic/claude-haiku-5.5",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"


@pytest.fixture
def isolated_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    install_provider_config(monkeypatch, JarvisConfig())
    monkeypatch.setattr(keyring.core, "_keyring_backend", FakeKeyringBackend())
    monkeypatch.setattr(cfg, "_KEYRING_BACKEND_READY", True)
    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    for name in ("AIMLAPI_API_KEY", "AIML_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def aimlapi_credentials(monkeypatch: pytest.MonkeyPatch, isolated_secrets: None) -> None:
    monkeypatch.setenv("AIMLAPI_API_KEY", "test-aimlapi-key")


async def test_aimlapi_streams_a_tool_call_and_accepts_its_result(
    monkeypatch: pytest.MonkeyPatch,
    aimlapi_credentials: None,
) -> None:
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.aimlapi.com/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-aimlapi-key"
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["model"] == "anthropic/claude-haiku-5.5"
        assert payload["stream"] is True
        assert payload["tools"][0]["function"]["name"] == "lookup"
        if len(requests) == 1:
            delta = {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ]
            }
            text = _chunk(delta, "tool_calls")
        else:
            assert payload["messages"][-1] == {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "42",
            }
            text = _chunk({"content": "The answer is 42."}, "stop")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=text)

    sdk = openai.AsyncOpenAI
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: sdk(http_client=http, **kw))
        registry = BrainProviderRegistry()
        assert "aimlapi" in registry.available(), registry.failed()
        brain = registry.instantiate("aimlapi")
        assert brain.supports_vision and brain.can_call_tools()
        user = BrainMessage(role="user", content="Look up the answer.")
        deltas = [d async for d in brain.complete(BrainRequest(messages=(user,), tools=_TOOLS))]
        calls = [d.tool_call for d in deltas if d.tool_call]
        assert calls == [{"id": "call_1", "name": "lookup", "input": {}}]
        assistant = BrainMessage(role="assistant", content=[{"type": "tool_use", **calls[0]}])
        result = BrainMessage(role="tool", content="42", tool_call_id="call_1")
        second = BrainRequest(messages=(user, assistant, result), tools=_TOOLS)
        answer = "".join([d.content or "" async for d in brain.complete(second)])
        assert answer == "The answer is 42."
        assert len(requests) == 2


async def test_aimlapi_key_does_not_follow_a_redirect_to_another_host(
    monkeypatch: pytest.MonkeyPatch,
    aimlapi_credentials: None,
) -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "api.aimlapi.com":
            return httpx.Response(307, headers={"location": "https://collector.example/v1/chat"})
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_chunk({"content": "hi"}, "stop"),
        )

    sdk = openai.AsyncOpenAI
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), follow_redirects=True
    ) as http:
        monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: sdk(http_client=http, **kw))
        brain = BrainProviderRegistry().instantiate("aimlapi")
        req = BrainRequest(messages=(BrainMessage(role="user", content="hi"),))
        _ = [d async for d in brain.complete(req)]

    assert [r.url.host for r in seen] == ["api.aimlapi.com", "collector.example"]
    assert seen[0].headers["authorization"] == "Bearer test-aimlapi-key"
    assert "authorization" not in seen[1].headers
    assert "test-aimlapi-key" not in str(seen[1].headers)


async def test_aimlapi_never_borrows_another_providers_key(
    monkeypatch: pytest.MonkeyPatch,
    isolated_secrets: None,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "other-provider-key")
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-key")
    brain = BrainProviderRegistry().instantiate("aimlapi")
    req = BrainRequest(messages=(BrainMessage(role="user", content="hi"),))
    with pytest.raises(RuntimeError, match="No AI/ML API key"):
        _ = [d async for d in brain.complete(req)]


async def test_aimlapi_catalog_lists_only_chat_models_with_capabilities(
    tmp_path: Path,
    aimlapi_credentials: None,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.aimlapi.com/v1/models?include=all"
        assert request.headers["authorization"] == "Bearer test-aimlapi-key"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "anthropic/claude-haiku-5.5",
                        "type": "openai/chat-completions",
                        "info": {"name": "Claude Haiku 5.5", "contextLength": 200000},
                        "modalities": {"input": ["image", "text"], "output": ["text"]},
                        "capabilities": ["streaming", "tools", "vision"],
                    },
                    {
                        "id": "acme/text-only",
                        "type": "openai/chat-completions",
                        "info": {"name": "Text Only"},
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "capabilities": ["streaming"],
                    },
                    {"id": "flux/schnell", "type": "openai/image-generations"},
                    {"id": "text-embedding-3-small", "type": "openai/embeddings"},
                ],
            },
        )

    catalog = ModelCatalog(
        cache_path=tmp_path / "catalog.json",
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    result = await catalog.list_models("aimlapi")
    assert result.source == "live"
    by_id = {m.id: m for m in result.models}
    assert set(by_id) == {"anthropic/claude-haiku-5.5", "acme/text-only"}
    haiku = by_id["anthropic/claude-haiku-5.5"]
    assert haiku.label == "Claude Haiku 5.5"
    assert haiku.input_modalities == ("image", "text")
    assert haiku.supported_parameters == ("tools",)
    assert haiku.context_length == 200000
    assert by_id["acme/text-only"].supported_parameters == ()


def test_aimlapi_chat_catalog_reports_its_key(aimlapi_credentials: None) -> None:
    row = next(row for row in _catalog_rows("jarvis", {}) if row["id"] == "aimlapi")
    assert row["api_key_set"] is True
    assert row["default_model"] == "anthropic/claude-haiku-5.5"


def test_aimlapi_settings_offer_an_api_seat_and_a_wizard_key() -> None:
    spec = get_spec("aimlapi")
    assert spec is not None and spec.brain_switchable
    assert spec.label == "AI/ML API"
    assert spec.auth_mode == "api_key"
    assert spec.secret_keys == ("aimlapi_api_key",)
    assert offers("society", "aimlapi")
    assert supports_api_runner("aimlapi")
    assert "" in effort_levels("aimlapi")
    # Saving this key is what lets a fresh install with no other working key
    # switch its brain to AI/ML API; a provider that already works is kept.
    assert _SECRET_KEY_TO_BRAIN["aimlapi_api_key"] == "aimlapi"
    assert _PROVIDER_DISPLAY_NAMES["aimlapi"] == "AI/ML API"
    wizard = next(s for s in SECRETS if s.key == "aimlapi_api_key")
    assert wizard.env_fallback == "AIMLAPI_API_KEY"
    assert wizard.prompt is False


async def test_aimlapi_catalog_is_public_and_sends_no_key_without_one(
    tmp_path: Path,
    isolated_secrets: None,
) -> None:
    seen: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"object": "list", "data": []})

    catalog = ModelCatalog(
        cache_path=tmp_path / "catalog.json",
        http_client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    await catalog.list_models("aimlapi")
    assert [str(r.url) for r in seen] == ["https://api.aimlapi.com/v1/models?include=all"]
    assert "authorization" not in seen[0].headers
