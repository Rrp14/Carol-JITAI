"""Streaming OpenAI-compatible chat client with Ollama function calling."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMUnavailable(RuntimeError):
    pass


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 30) -> None:
        self.url = f"{base_url}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    async def stream(self, messages: list[dict], tools: list[dict] | None = None,
                     max_tokens: int = 160) -> AsyncIterator[dict]:
        """Yield decoded SSE deltas without buffering the full model response."""
        import asyncio
        import queue
        import threading

        chunks: queue.Queue[object] = queue.Queue()
        stop = object()
        closed = threading.Event()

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
                        chunks.put(json.loads(data))
            except HTTPError as exc:
                detail = exc.read(500).decode("utf-8", errors="replace")
                chunks.put(LLMUnavailable(f"HTTP {exc.code}: {detail}"))
            except (URLError, TimeoutError, OSError, ValueError) as exc:
                chunks.put(LLMUnavailable(str(exc)))
            finally:
                chunks.put(stop)

        threading.Thread(target=read_stream, daemon=True).start()
        try:
            while True:
                item = await asyncio.to_thread(chunks.get)
                if item is stop:
                    break
                if isinstance(item, LLMUnavailable):
                    raise item
                yield item
        finally:
            closed.set()
