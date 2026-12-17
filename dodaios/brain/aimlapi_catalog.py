"""Shape the AI/ML API model list like the OpenRouter catalog the parser reads.

``GET https://api.aimlapi.com/v1/models?include=all`` lists image, video,
audio and embedding models next to chat ones. Only ``openai/chat-completions``
rows can back the brain. Their capabilities arrive as a flat list ("tools",
"vision", "streaming") and their modalities under ``modalities``; this maps
them onto ``architecture`` and ``supported_parameters`` so the shared parser,
the brain filter and the per-model vision/tool hints work unchanged.
"""

from __future__ import annotations

from typing import Any

CHAT_TYPE = "openai/chat-completions"


def _row(entry: dict[str, Any]) -> dict[str, Any]:
    raw_info, raw_mods = entry.get("info"), entry.get("modalities")
    info: dict[str, Any] = raw_info if isinstance(raw_info, dict) else {}
    mods: dict[str, Any] = raw_mods if isinstance(raw_mods, dict) else {}
    row: dict[str, Any] = {"id": entry.get("id"), "name": info.get("name") or ""}
    architecture = {
        f"{side}_modalities": mods[side]
        for side in ("input", "output")
        if isinstance(mods.get(side), list)
    }
    if architecture:
        row["architecture"] = architecture
    caps = entry.get("capabilities")
    if isinstance(caps, list):
        row["supported_parameters"] = ["tools"] if "tools" in caps else []
    if info.get("contextLength"):
        row["context_length"] = info["contextLength"]
    if info.get("outputMax"):
        row["max_output_tokens"] = info["outputMax"]
    return row


def normalize_catalog(provider: str, payload: Any) -> Any:
    """Return ``payload`` unchanged for every provider except AI/ML API."""
    if provider != "aimlapi" or not isinstance(payload, dict):
        return payload
    rows = payload.get("data") or []
    return {
        "data": [
            _row(entry)
            for entry in rows
            if isinstance(entry, dict) and entry.get("type") == CHAT_TYPE and entry.get("id")
        ]
    }
