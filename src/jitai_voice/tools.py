"""Minimal JSON-schema tool registry; Phase 2 will add device tools."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


class ToolRegistry:
    def __init__(self) -> None:
        self._items: dict[str, tuple[dict[str, Any], Callable[..., Any]]] = {}

    def register(self, name: str, description: str, parameters: dict[str, Any]):
        def decorator(function: Callable[..., Any]):
            self._items[name] = ({
                "type": "function",
                "function": {
                    "name": name,
                    "description": description,
                    "parameters": parameters,
                },
            }, function)
            return function
        return decorator

    @property
    def schemas(self) -> list[dict[str, Any]]:
        return [item[0] for item in self._items.values()]

    async def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._items:
            return f"Unknown tool: {name}"
        function = self._items[name][1]
        result = function(**arguments)
        if asyncio.iscoroutine(result):
            result = await result
        return str(result)

    @property
    def is_empty(self) -> bool:
        return not self._items
