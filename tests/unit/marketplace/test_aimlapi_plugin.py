"""The AI/ML API connector draft reaches mcp.aimlapi.com only, and only with its own token."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from dodaios.marketplace.catalog import PluginSpec
from dodaios.marketplace.plugin_mcp import plugin_to_mcp_server_spec
from dodaios.marketplace.token_store import Tokens

ROOT = Path(__file__).resolve().parents[3]
DRAFT = ROOT / "dodaios" / "marketplace" / "drafts" / "aimlapi"
_HOST = "mcp.aimlapi.com"


@pytest.fixture
def plugin() -> PluginSpec:
    manifest = json.loads((DRAFT / "plugin.json").read_text(encoding="utf-8"))
    return PluginSpec.model_validate(
        {
            "id": manifest["name"],
            "description": manifest["description"],
            **manifest["extensions"]["io.github.personaljarvis"],
        }
    )


def test_every_address_of_the_draft_is_the_aimlapi_mcp_host(plugin: PluginSpec) -> None:
    assert plugin.id == "aimlapi"
    assert plugin.display_name == "AI/ML API"
    assert plugin.auth.mode == "hosted_mcp_oauth_dcr"
    for url in (plugin.auth.mcp_url, plugin.auth.discovery_url, plugin.mcp_server["url"]):
        parts = urlsplit(url)
        assert (parts.scheme, parts.hostname) == ("https", _HOST), url
    # Paid tools stay opt-in: not promoted, and every call asks first.
    assert plugin.featured is False
    assert plugin.mcp_server["risk_tier"] == "ask"


def test_connected_server_carries_only_its_own_token_to_its_own_host(
    plugin: PluginSpec,
) -> None:
    result = plugin_to_mcp_server_spec(plugin, Tokens(access="test-aimlapi-token"))
    assert result is not None
    spec, env = result
    assert env == {}
    assert spec.transport == "http"
    assert spec.url == "https://mcp.aimlapi.com/mcp"
    assert spec.headers == {"Authorization": "Bearer test-aimlapi-token"}
    assert spec.resolve_header_secrets is False

