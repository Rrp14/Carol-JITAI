"""Text-input development shell for exercising the conversation core."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from .agent import VoiceAgent
from .builtin_tools import build_registry
from .llm import OpenAICompatibleLLM
from .local_intent import is_alarm_dismissal
from .memory import ConversationMemory
from .organizer import OrganizerStore
from .manager import AgentManager
from .profile import ProfileStore
from .settings import Settings


async def run(config_path: str) -> None:
    settings = Settings.load(config_path)
    memory = ConversationMemory(settings.database, settings.memory_turns)
    organizer = OrganizerStore(settings.database)
    manager = AgentManager(organizer)
    profile = ProfileStore(settings.database)
    llm = OpenAICompatibleLLM(settings.base_url, settings.model,
                              settings.api_key, settings.response_timeout)
    agent = VoiceAgent(llm, memory, build_registry(organizer, profile),
                       on_sentence=lambda text: print(f"Jitai: {text}"), profile=profile)
    async def show_due_events() -> None:
        next_supervisor = 0.0
        while True:
            import time
            if time.monotonic() >= next_supervisor:
                next_supervisor = time.monotonic()+10
                for message in agent.tools.routines.tick(dnd=manager.mode=='dnd'):
                    print(f'Jitai: {message}',flush=True)
                for message in manager.task_followups():
                    print(f'Jitai: {message}',flush=True)
            for kind, event_id, label in organizer.due_events():
                if manager.mode == 'dnd' and manager.hold((kind, event_id, label)):
                    continue
                print(f"[{kind} {event_id} due: {label}]", flush=True)
                if kind == "task":
                    organizer.mark_task_announced(event_id)
            await asyncio.sleep(0.5)

    scheduler = asyncio.create_task(show_due_events())
    print(f"Jitai text bridge ready ({settings.model}). Type 'exit' to quit.")
    onboarding = agent.startup_prompt()
    if onboarding:
        print(f"Jitai: {onboarding}")
    try:
        while True:
            try:
                utterance = await asyncio.to_thread(input, "You: ")
            except EOFError:
                break
            if utterance.strip().casefold() in {"exit", "quit"}:
                break
            if is_alarm_dismissal(utterance):
                alarm_id = organizer.ringing_alarm_id()
                if alarm_id is not None:
                    print(f"Jitai: {organizer.delete_alarm(alarm_id)}")
                    continue
            await agent.turn(utterance)
            if agent.offline:
                print("[LLM offline; will retry on your next message]")
    finally:
        scheduler.cancel()
        await asyncio.gather(scheduler, return_exceptions=True)
        organizer.close()
        profile.close()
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
