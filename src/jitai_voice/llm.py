"""Streaming OpenAI-compatible chat client with Ollama function calling."""

from __future__ import annotations

import json
import time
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
    def __init__(self, message: str, *, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 30,
                 think: bool | None = False) -> None:
        self.url = f"{local_ollama_url(base_url).rstrip('/')}/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.think = think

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
                       "temperature": 0.3, "max_tokens": max_tokens}
            # `think` is an Ollama extension, not part of the OpenAI-compatible
            # request. Omit it for providers such as Groq.
            if self.think is not None:
                payload["think"] = self.think
            if tools:
                payload["tools"] = tools
            request = Request(
                self.url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "jitai-voice/0.1.0",
                },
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
                retryable = exc.code in {408, 425, 429, 500, 502, 503, 504}
                publish(LLMUnavailable(f"HTTP {exc.code}: {detail}", retryable=retryable))
            except (URLError, TimeoutError, OSError) as exc:
                publish(LLMUnavailable(str(exc)))
            except ValueError as exc:
                publish(LLMUnavailable(str(exc), retryable=False))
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


class FallbackLLM:
    """Try a local primary and use a remote endpoint after eligible failures.

    Both clients receive the exact same messages and tool schemas. Failover is
    limited to failures before a meaningful streamed delta, so partial text or
    tool-call fragments can never be mixed between providers.
    """

    def __init__(self, primary: OpenAICompatibleLLM,
                 fallback: OpenAICompatibleLLM | None,
                 cooldown_seconds: float = 60,
                 missing_key_env: str | None = None) -> None:
        self.primary = primary
        self.fallback = fallback
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self.missing_key_env = missing_key_env
        self.primary_retry_after = 0.0

    async def stream(self, messages: list[dict], tools: list[dict] | None = None,
                     max_tokens: int = 160) -> AsyncIterator[dict]:
        now = time.monotonic()
        if self.fallback is None and not self.missing_key_env:
            async for event in self.primary.stream(messages, tools, max_tokens):
                yield event
            return

        if now < self.primary_retry_after:
            if self.fallback is None:
                print(f"[LLM fallback unavailable: {self.missing_key_env} is not set]", flush=True)
                raise LLMUnavailable(
                    f"Local LLM is unavailable and {self.missing_key_env} is not set; "
                    "configure the API key to enable fallback.", retryable=False
                )
            print("[LLM fallback: local endpoint cooling down; using configured API]", flush=True)
            async for event in self.fallback.stream(messages, tools, max_tokens):
                yield event
            return

        meaningful_delta = False
        try:
            async for event in self.primary.stream(messages, tools, max_tokens):
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    if delta.get("content") or delta.get("tool_calls"):
                        meaningful_delta = True
                yield event
        except LLMUnavailable as exc:
            if not exc.retryable:
                raise
            if meaningful_delta:
                # The caller may already have spoken text or collected part of
                # a tool call. Switching providers here could duplicate or mix it.
                self.primary_retry_after = time.monotonic() + self.cooldown_seconds
                raise
            if self.fallback is None:
                print(f"[LLM fallback unavailable: {self.missing_key_env} is not set]", flush=True)
                raise LLMUnavailable(
                    f"Local LLM failed and {self.missing_key_env} is not set; "
                    "configure the API key to enable fallback.", retryable=False
                ) from exc
            self.primary_retry_after = time.monotonic() + self.cooldown_seconds
            print(f"[LLM fallback: local endpoint failed ({exc}); using configured API]", flush=True)
            async for event in self.fallback.stream(messages, tools, max_tokens):
                yield event
        else:
            self.primary_retry_after = 0.0


def build_llm(settings) -> FallbackLLM:
    """Build configured local and optional remote OpenAI-compatible clients."""
    primary = OpenAICompatibleLLM(
        settings.base_url, settings.model, settings.api_key,
        settings.response_timeout, think=settings.think,
    )
    fallback = None
    missing_key_env = None
    if settings.fallback_enabled:
        if not settings.fallback_base_url or not settings.fallback_model:
            raise ValueError("Enabled LLM fallback requires base_url and model")
        if settings.fallback_api_key:
            fallback = OpenAICompatibleLLM(
                settings.fallback_base_url, settings.fallback_model,
                settings.fallback_api_key, settings.fallback_timeout, think=None,
            )
        else:
            missing_key_env = settings.fallback_api_key_env or "GROQ_API_KEY"
    return FallbackLLM(primary, fallback, settings.fallback_cooldown, missing_key_env)
