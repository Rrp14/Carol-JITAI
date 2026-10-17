"""Inspect the selected model's streamed text and tool-call behavior."""

import asyncio
import sys

from jitai_voice.builtin_tools import build_registry
from jitai_voice.llm import OpenAICompatibleLLM
from jitai_voice.settings import Settings


async def main() -> None:
    config = Settings.load("config.yaml")
    model = sys.argv[1] if len(sys.argv) > 1 else config.model
    llm = OpenAICompatibleLLM(config.base_url, model, config.api_key, 60)
    messages = [
        {"role": "system", "content": "Answer briefly and use the time tool when asked for time."},
        {"role": "user", "content": "What time is it now?"},
    ]
    async for event in llm.stream(messages, build_registry().schemas):
        delta = event.get("choices", [{}])[0].get("delta", {})
        if delta.get("content"):
            print("TEXT", repr(delta["content"]))
        if delta.get("tool_calls"):
            print("TOOL", repr(delta["tool_calls"]))


asyncio.run(main())
