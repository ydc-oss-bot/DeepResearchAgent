"""Tests for You.com search and research API integration.

These tests mock the heavy framework dependencies (src.tool.types, src.registry,
src.logger) so the YoucomSearch provider can be tested in isolation without
the full DeepResearchAgent runtime.
"""
import json
import os
import sys
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Mock heavy framework modules before importing the search provider.
# The real src/tool/__init__.py pulls in browser/fallback deps that aren't
# installed in this environment. We mock only the problematic packages and
# let the lightweight search/ submodules import naturally.
# ---------------------------------------------------------------------------
from pydantic import BaseModel, ConfigDict, Field
from typing import Any, Dict, List, Optional, Union


class ToolExtra(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    file_path: Optional[Union[str, List[str]]] = Field(default=None)
    data: Optional[Dict[str, Any]] = Field(default=None)


class ToolResponse(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    success: bool
    message: str
    extra: Optional[ToolExtra] = Field(default=None)


class Tool(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")
    name: str = ""
    description: str = ""
    metadata: Optional[Dict[str, Any]] = Field(default={})

    async def __call__(self, **kwargs) -> ToolResponse:
        raise NotImplementedError


def _make_mock_pkg(name, path=None):
    """Create a mock package module with __path__ so submodules import."""
    mod = types.ModuleType(name)
    if path:
        mod.__path__ = [path]
    sys.modules[name] = mod
    return mod


# Real path to the search directory
_search_dir = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "src", "tool", "default_tools", "search"
)

# Mock packages (with __path__) so submodules resolve without running __init__.py
_make_mock_pkg("src")
_make_mock_pkg("src.tool")
_make_mock_pkg("src.tool.default_tools")
_make_mock_pkg("src.tool.default_tools.search", path=_search_dir)

# Mock the heavy modules that search providers import from
_mock_types = types.ModuleType("src.tool.types")
_mock_types.Tool = Tool
_mock_types.ToolResponse = ToolResponse
_mock_types.ToolExtra = ToolExtra
sys.modules["src.tool.types"] = _mock_types

_mock_registry = types.ModuleType("src.registry")
class _FakeRegistry:
    def register_module(self, **kwargs):
        def decorator(cls):
            return cls
        return decorator
_mock_registry.TOOL = _FakeRegistry()
sys.modules["src.registry"] = _mock_registry

_mock_src_logger = types.ModuleType("src.logger")
_mock_src_logger.logger = MagicMock()
sys.modules["src.logger"] = _mock_src_logger

# Now safe to import the search types and the YoucomSearch provider
from src.tool.default_tools.search.types import SearchItem  # noqa: E402


# ---------------------------------------------------------------------------
# Helper: build a YoucomSearch instance without touching the network.
# ---------------------------------------------------------------------------
def _make_youcom_search(api_key="test-key"):
    """Import and instantiate YoucomSearch with a given API key."""
    from src.tool.default_tools.search.youcom_search import YoucomSearch
    return YoucomSearch(api_key=api_key)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_youcom_search_returns_search_items():
    """YoucomSearch should call the You.com API and return formatted SearchItems."""
    search = _make_youcom_search()

    fake_response = MagicMock()
    fake_response.status = 200
    fake_response.ok = True
    fake_response.json = AsyncMock(return_value={
        "results": [
            {"title": "Python Guide", "url": "https://example.com/python",
             "snippet": "Python is a programming language."},
            {"title": "Async IO", "url": "https://example.com/async",
             "snippet": "asyncio is a library."},
        ]
    })
    fake_response.text = AsyncMock(return_value="{}")
    fake_response.raise_for_status = MagicMock()

    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=fake_response)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.post = MagicMock(return_value=mock_ctx)

    with patch("src.tool.default_tools.search.youcom_search.aiohttp.ClientSession",
               return_value=mock_session):
        result = await search(query="python tutorial", num_results=5)

    assert result.success is True
    items = result.extra.data["search_items"]
    assert len(items) == 2
    assert isinstance(items[0], SearchItem)
    assert items[0].title == "Python Guide"
    assert items[0].url == "https://example.com/python"
    assert items[0].description == "Python is a programming language."
    assert result.extra.data["engine"] == "youcom"


@pytest.mark.asyncio
async def test_youcom_search_missing_api_key_returns_error():
    """Without an API key, YoucomSearch should return an error ToolResponse."""
    from src.tool.default_tools.search.youcom_search import YoucomSearch
    with patch.dict(os.environ, {}, clear=True):
        search = YoucomSearch(api_key=None)
        result = await search(query="test", num_results=5)
    assert result.success is False
    assert "YDC_API_KEY" in result.message


@pytest.mark.asyncio
async def test_youcom_search_empty_results():
    """Empty results list should still produce a successful empty response."""
    search = _make_youcom_search()

    fake_response = MagicMock()
    fake_response.status = 200
    fake_response.ok = True
    fake_response.json = AsyncMock(return_value={"results": []})
    fake_response.text = AsyncMock(return_value="{}")
    fake_response.raise_for_status = MagicMock()

    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=fake_response)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.post = MagicMock(return_value=mock_ctx)

    with patch("src.tool.default_tools.search.youcom_search.aiohttp.ClientSession",
               return_value=mock_session):
        result = await search(query="nonexistent xyz123", num_results=5)

    assert result.success is True
    assert len(result.extra.data["search_items"]) == 0


@pytest.mark.asyncio
async def test_youcom_search_api_error_returns_empty():
    """API errors are caught internally; the tool returns success with 0 results.

    This matches the BraveSearch pattern where _search_* catches exceptions
    and returns empty results, and __call__ returns success=True.
    """
    search = _make_youcom_search()

    fake_response = MagicMock()
    fake_response.ok = False
    fake_response.status = 401
    fake_response.text = AsyncMock(return_value="Unauthorized")
    fake_response.json = AsyncMock(return_value={})
    fake_response.raise_for_status = MagicMock(
        side_effect=Exception("HTTP error 401: Unauthorized"))

    mock_ctx = AsyncMock()
    mock_ctx.__aenter__ = AsyncMock(return_value=fake_response)
    mock_ctx.__aexit__ = AsyncMock(return_value=None)

    mock_session = MagicMock()
    mock_session.__aenter__ = AsyncMock(return_value=mock_session)
    mock_session.__aexit__ = AsyncMock(return_value=None)
    mock_session.post = MagicMock(return_value=mock_ctx)

    with patch("src.tool.default_tools.search.youcom_search.aiohttp.ClientSession",
               return_value=mock_session):
        result = await search(query="test", num_results=5)

    # Errors are caught; tool returns success with 0 results (BraveSearch pattern)
    assert result.success is True
    assert len(result.extra.data["search_items"]) == 0
