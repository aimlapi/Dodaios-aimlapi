"""AI/ML API: one OpenAI-compatible endpoint for many vendors' chat models.

Model ids are namespaced like OpenRouter ("anthropic/claude-haiku-5.5",
"openai/gpt-5.6-luna"). Usage is billed to the user's AI/ML API account.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from dodaios.core import config as cfg
from dodaios.core.protocols import BrainDelta, BrainRequest

from ._openai_base import CLIENT_TIMEOUT, stream_complete

if TYPE_CHECKING:
    from openai import AsyncOpenAI

BASE_URL = "https://api.aimlapi.com/v1"
# Fast tier default: streams, calls tools and reads images (live catalog,
# type=openai/chat-completions, checked 2026-12-17).
DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
_KEYRING_SLOT = "aimlapi_api_key"


class AimlApiBrain:
    """Stream text and tool calls using the user's AI/ML API key."""

    name: str = "aimlapi"
    context_window: int = 200_000
    # The defaults above both read images and call tools. The picker carries
    # each model's declared capabilities from the live catalog.
    supports_tools: bool = True
    supports_vision: bool = True

    def __init__(self, model: str | None = None) -> None:
        self._model = model or DEFAULT_MODEL
        self._cached_client: tuple[int, AsyncOpenAI] | None = None

    def can_call_tools(self) -> bool:
        return self.supports_tools

    def _create_client(self) -> AsyncOpenAI:
        revision = cfg.secret_revision(_KEYRING_SLOT)
        endpoint = cfg.resolve_provider_endpoint(self.name, vendor_default_base_url=BASE_URL)
        if not endpoint.credential:
            raise RuntimeError("No AI/ML API key found (aimlapi_api_key / AIMLAPI_API_KEY).")
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            api_key=endpoint.credential,
            base_url=endpoint.base_url,
            timeout=CLIENT_TIMEOUT,
            max_retries=0,
        )
        self._cached_client = revision, client
        return client

    async def complete(self, req: BrainRequest) -> AsyncIterator[BrainDelta]:
        cached = self._cached_client
        if cached is None or cached[0] != cfg.secret_revision(_KEYRING_SLOT):
            client = await asyncio.to_thread(self._create_client)
        else:
            _, client = cached
        async for delta in stream_complete(
            client,
            self._model,
            req,
            supports_vision=self.supports_vision,
        ):
            yield delta

    def estimate_cost(self, req: BrainRequest) -> float:
        """Rough estimate at the default model's listed price ($0.10 in, $0.50 out
        per 1M tokens, live catalog 2026-12-17); other models bill at their own rates."""
        input_tokens = sum(len(str(message.content)) for message in req.messages) // 4
        return (input_tokens * 0.10 + req.max_tokens * 0.50) / 1_000_000
