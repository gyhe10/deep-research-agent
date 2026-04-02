"""Search dispatch helpers using DuckDuckGo or Tavily."""

from __future__ import annotations

import logging
from typing import Any

from config import Configuration
from utils import (
    deduplicate_and_format_sources,
    format_sources,
    get_config_value,
)

logger = logging.getLogger(__name__)

MAX_TOKENS_PER_SOURCE = 2000


def _search_duckduckgo(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Execute a DuckDuckGo search and return structured results."""
    from ddgs import DDGS

    results: list[dict[str, Any]] = []
    try:
        with DDGS() as client:
            raw = client.text(query, max_results=max_results)
            for item in raw:
                results.append(
                    {
                        "title": item.get("title", ""),
                        "url": item.get("href", ""),
                        "content": item.get("body", ""),
                    }
                )
    except Exception:
        logger.exception("DuckDuckGo search failed for query: %s", query)
    return results


def _search_tavily(
    query: str,
    max_results: int = 5,
    fetch_full_page: bool = False,
) -> tuple[list[dict[str, Any]], str | None]:
    """Execute a Tavily search and return structured results + direct answer."""
    import os

    from tavily import TavilyClient

    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        logger.warning("TAVILY_API_KEY not set")
        return [], None

    client = TavilyClient(api_key=api_key)
    response = client.search(
        query=query,
        max_results=max_results,
        include_raw_content=fetch_full_page,
        search_depth="advanced",
    )

    results: list[dict[str, Any]] = []
    for item in response.get("results", []):
        entry: dict[str, Any] = {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
        }
        if fetch_full_page and item.get("raw_content"):
            entry["raw_content"] = item["raw_content"]
        results.append(entry)

    answer = response.get("answer")
    return results, answer


def dispatch_search(
    query: str,
    config: Configuration,
    loop_count: int,
) -> tuple[dict[str, Any] | None, list[str], str | None, str]:
    """Execute configured search backend and normalise response payload."""
    search_api = get_config_value(config.search_api)
    notices: list[str] = []

    if search_api == "tavily":
        results, answer = _search_tavily(
            query,
            max_results=5,
            fetch_full_page=config.fetch_full_page,
        )
        backend_label = "tavily"
    else:
        results = _search_duckduckgo(query, max_results=5)
        answer = None
        backend_label = "duckduckgo"

    payload: dict[str, Any] = {
        "results": results,
        "backend": backend_label,
        "answer": answer,
        "notices": notices,
    }

    logger.info(
        "Search backend=%s results=%s answer=%s",
        backend_label,
        len(results),
        bool(answer),
    )

    return payload, notices, answer, backend_label


def prepare_research_context(
    search_result: dict[str, Any] | None,
    answer_text: str | None,
    config: Configuration,
) -> tuple[str, str]:
    """Build structured context and source summary for downstream agents."""
    sources_summary = format_sources(search_result)
    context = deduplicate_and_format_sources(
        search_result or {"results": []},
        max_tokens_per_source=MAX_TOKENS_PER_SOURCE,
        fetch_full_page=config.fetch_full_page,
    )

    if answer_text:
        context = f"AI直接答案：\n{answer_text}\n\n{context}"

    return sources_summary, context
