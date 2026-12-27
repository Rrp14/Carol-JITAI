"""Bounded, asynchronous web search for the local tool registry."""

from __future__ import annotations

import asyncio

from ddgs import DDGS


def _search(query: str) -> str:
    results = DDGS().text(query, max_results=3)
    if not results:
        return "No web results found."
    return "Web results: " + " | ".join(
        f"{item.get('title', 'Untitled')}: {item.get('body', '')[:220]} "
        f"Source: {item.get('href', '')}"
        for item in results[:3]
    )


async def search_web(query: str) -> str:
    try:
        return await asyncio.wait_for(asyncio.to_thread(_search, query), timeout=15)
    except Exception as exc:
        return f"Web search is unavailable right now: {exc}."
