"""Serialized tool registry with strict validation for model-supplied arguments."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


class ToolRegistry:
    def __init__(self) -> None:
        self._items: dict[str, tuple[dict[str, Any], Callable[..., Any]]] = {}
        self._lock = asyncio.Lock()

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
        schema, function = self._items[name]
        error = self._validate(arguments, schema["function"]["parameters"])
        if error:
            return f"Tool call rejected: {error}"
        async with self._lock:
            try:
                print(f"[tool: {name}]", flush=True)
                result = function(**arguments)
                if asyncio.iscoroutine(result):
                    result = await result
                return str(result)
            except (TypeError, ValueError) as exc:
                return f"Tool call rejected: {exc}"
            except Exception as exc:
                return f"Tool {name} failed: {exc}"

    @staticmethod
    def _validate(arguments: Any, parameters: dict[str, Any]) -> str:
        if not isinstance(arguments, dict):
            return "arguments must be an object"
        properties = parameters.get("properties", {})
        for name in parameters.get("required", []):
            if name not in arguments:
                return f"missing {name}"
        if parameters.get("additionalProperties") is False:
            extra = set(arguments) - set(properties)
            if extra:
                return f"unknown argument {sorted(extra)[0]}"
        types = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
        for name, value in arguments.items():
            rule = properties.get(name, {})
            expected = rule.get("type")
            if expected in types:
                if not isinstance(value, types[expected]) or (
                    expected in {"integer", "number"} and isinstance(value, bool)
                ):
                    return f"{name} must be {expected}"
            if "enum" in rule and value not in rule["enum"]:
                return f"{name} must be one of {rule['enum']}"
            if isinstance(value, str):
                if len(value) < rule.get("minLength", 0):
                    return f"{name} is too short"
                if len(value) > rule.get("maxLength", 10000):
                    return f"{name} is too long"
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if "minimum" in rule and value < rule["minimum"]:
                    return f"{name} is too small"
                if "maximum" in rule and value > rule["maximum"]:
                    return f"{name} is too large"
        return ""

    @property
    def is_empty(self) -> bool:
        return not self._items
