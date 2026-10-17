"""Text-input development shell for exercising the conversation core."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .agent import VoiceAgent
from .builtin_tools import build_registry
from .llm import OpenAICompatibleLLM
from .memory import ConversationMemory
from .settings import Settings


async def run(config_path: str) -> None:
    settings = Settings.load(config_path)
    memory = ConversationMemory(settings.database, settings.memory_turns)
    llm = OpenAICompatibleLLM(settings.base_url, settings.model,
                              settings.api_key, settings.response_timeout)
    agent = VoiceAgent(llm, memory, build_registry(),
                       on_sentence=lambda text: print(f"Jitai: {text}"))
    print(f"Jitai text bridge ready ({settings.model}). Type 'exit' to quit.")
    try:
        while True:
            try:
                utterance = await asyncio.to_thread(input, "You: ")
            except EOFError:
                break
            if utterance.strip().casefold() in {"exit", "quit"}:
                break
            await agent.turn(utterance)
            if agent.offline:
                print("[LLM offline; will retry on your next message]")
    finally:
        memory.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Jitai voice agent development shell")
    parser.add_argument("--config", default="config.yaml", help="path to YAML config")
    parser.add_argument("--voice", action="store_true", help="run the microphone and speaker loop")
    args = parser.parse_args()
    if not Path(args.config).exists():
        parser.error(f"configuration not found: {args.config} (copy config.example.yaml first)")
    if args.voice:
        from .voice import VoiceRuntime
        try:
            asyncio.run(VoiceRuntime(args.config).run())
        except KeyboardInterrupt:
            pass
    else:
        asyncio.run(run(args.config))
