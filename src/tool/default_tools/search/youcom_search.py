from __future__ import annotations
from typing import Any, Optional, Dict, List
import json
import os
from pydantic import ConfigDict, Field
import aiohttp
from dotenv import load_dotenv
load_dotenv()

from src.tool.default_tools.search.types import SearchItem
from src.tool.types import Tool, ToolResponse, ToolExtra
from src.logger import logger
from src.registry import TOOL


@TOOL.register_module(force=True)
class YoucomSearch(Tool):
    """Tool that queries the You.com Search API.

    You.com provides 100 free searches/day (IP-based, no livecrawl).
    Set the YDC_API_KEY environment variable to enable.

    Example usages:
    .. code-block:: python
        # basic usage
        tool = YoucomSearch()

    .. code-block:: python
        # with custom API key
        tool = YoucomSearch(api_key="your-key")
    """
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    name: str = "youcom_search"
    description: str = (
        "a search engine using the You.com Search API. "
        "useful for when you need to answer questions about current events."
        " input should be a search query."
    )
    metadata: Dict[str, Any] = Field(default={}, description="The metadata of the tool")
    api_key: Optional[str] = Field(default=None, description="You.com Search API key")
    base_url: str = "https://api.you.com/v1/agents/search"

    def __init__(self, **kwargs):
        """Initialize the YoucomSearch tool."""
        super().__init__(**kwargs)
        self.api_key = self.api_key or os.getenv("YDC_API_KEY")

    @classmethod
    def from_search_kwargs(cls, search_kwargs: dict, **kwargs: Any) -> YoucomSearch:
        """Create a tool from search kwargs."""
        return cls(search_kwargs=search_kwargs, **kwargs)

    async def _search_youcom(
        self,
        query: str,
        num_results: int = 10,
        country: str = "us",
        lang: str = "en",
        filter_year: Optional[int] = None,
    ) -> List[SearchItem]:
        """Perform a You.com search. Returns a list of SearchItem objects."""
        if not self.api_key:
            raise ValueError("YDC_API_KEY environment variable is required")

        results: List[SearchItem] = []

        headers = {
            "X-API-Key": self.api_key,
            "Content-Type": "application/json",
        }

        payload: Dict[str, Any] = {
            "query": query,
            "max_results": num_results,
        }

        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(self.base_url, headers=headers, json=payload) as response:
                    if not response.ok:
                        error_text = await response.text()
                        raise Exception(f"HTTP error {response.status}: {error_text}")

                    data = await response.json()
                    raw_results = data.get("results", [])

                    for item in raw_results:
                        if item is None:
                            continue

                        title = item.get("title", "") or ""
                        url = item.get("url", "") or ""
                        description = item.get("snippet", "") or item.get("content", "") or ""

                        if url:
                            results.append(SearchItem(
                                title=title,
                                url=url,
                                description=description,
                            ))
        except Exception as e:
            logger.error(f"You.com API call failed: {e}")
            return results

        return results

    async def __call__(
        self,
        query: str,
        num_results: Optional[int] = 5,
        country: Optional[str] = "us",
        lang: Optional[str] = "en",
        filter_year: Optional[int] = None,
        **kwargs,
    ) -> ToolResponse:
        """You.com search tool.

        Args:
            query (str): The query to search for.
            num_results (Optional[int]): The number of search results to return.
            country (Optional[str]): The country to search in (passed to API if supported).
            lang (Optional[str]): The language to search in.
            filter_year (Optional[int]): The year to filter results by (not used by You.com, kept for compatibility).
        """
        if not self.api_key:
            return ToolResponse(
                success=False,
                message="YDC_API_KEY environment variable is required for You.com search.",
            )

        try:
            search_items = await self._search_youcom(
                query,
                num_results=num_results,
                country=country,
                lang=lang,
                filter_year=filter_year,
            )

            results_json = json.dumps([{
                "title": item.title,
                "url": item.url,
                "description": item.description or "",
            } for item in search_items], ensure_ascii=False, indent=4)

            message = f"You.com search results for query: {query}\n\n{results_json}"

            return ToolResponse(
                success=True,
                message=message,
                extra=ToolExtra(
                    data={
                        "query": query,
                        "num_results": len(search_items),
                        "search_items": search_items,
                        "engine": "youcom",
                    }
                ),
            )

        except Exception as e:
            logger.error(f"Error in You.com search: {e}")
            return ToolResponse(
                success=False,
                message=f"Error in You.com search: {str(e)}",
            )
