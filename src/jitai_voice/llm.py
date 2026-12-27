"""Streaming OpenAI-compatible chat client with Ollama function calling."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit, urlunsplit


def local_ollama_url(base_url: str) -> str:
    """Avoid Windows IPv6 connection fallback when Ollama binds IPv4 only."""
    parts = urlsplit(base_url)
    if parts.hostname == 'localhost' and parts.port == 11434 and not parts.username:
        return urlunsplit((parts.scheme, '127.0.0.1:11434', parts.path, parts.query, parts.fragment))
    return base_url


class LLMUnavailable(RuntimeError):
    pass


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 30) -> None:
        self.url = f"{local_ollama_url(base_url).rstrip('/')}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def stream(self, messages: list[dict], tools: list[dict] | None = None,
                     max_tokens: int = 160) -> AsyncIterator[dict]:
        """Yield decoded SSE deltas without buffering the full model response."""
        import asyncio
        import threading
        import time

        chunks: asyncio.Queue[object] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        stop = object()
        closed = threading.Event()
        started_at = time.monotonic()
        first_delta = True

        def publish(item: object) -> None:
            if not closed.is_set():
                try:
                    loop.call_soon_threadsafe(chunks.put_nowait, item)
                except RuntimeError:
                    pass  # Event loop shut down while the network reader exited.

        def read_stream() -> None:
            payload = {"model": self.model, "messages": messages, "stream": True,
                       "think": False, "temperature": 0.3, "max_tokens": max_tokens}
            if tools:
                payload["tools"] = tools
            request = Request(
                self.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                method="POST",
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    for raw in response:
                        if closed.is_set():
                            break
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        publish(json.loads(data))
            except HTTPError as exc:
                detail = exc.read(500).decode("utf-8", errors="replace")
                publish(LLMUnavailable(f"HTTP {exc.code}: {detail}"))
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                publish(LLMUnavailable(str(exc)))
            finally:
                publish(stop)

        threading.Thread(target=read_stream, daemon=True).start()
        try:
            while True:
                item = await chunks.get()
                if item is stop:
                    break
                if isinstance(item, LLMUnavailable):
                    raise item
                if first_delta and any(choice.get("delta", {}).get("content") or
                                       choice.get("delta", {}).get("tool_calls")
                                       for choice in item.get("choices", [])):
                    print(f"[latency: LLM first delta {time.monotonic()-started_at:.2f}s]", flush=True)
                    first_delta = False
                yield item
        finally:
            closed.set()
