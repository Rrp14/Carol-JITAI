"""Conversation turn orchestration, streaming, tool loop, and local fallback."""

from __future__ import annotations

import json
import asyncio
import re
import time
from collections.abc import Callable

from .llm import LLMUnavailable, OpenAICompatibleLLM
from .memory import ConversationMemory
from .tools import ToolRegistry

SYSTEM_PROMPT = (
    "You are Jitai, a voice assistant. Respond as spoken conversation in plain text. "
    "Answer the user's request directly in one to three short sentences, usually under 60 words, "
    "unless the user explicitly requests a longer format such as a five-line poem. "
    "For teaching questions, give one clear explanation and one small example in words. "
    "Do not use Markdown, code blocks, bullets, emoji, decorative symbols, signatures, or a name sign-off. "
    "Your name is Jitai. Never sign as Carol or adopt names from earlier assistant messages. "
    "Do not invent a different user request from a possibly imperfect transcript. "
    "Do not add an invitation to continue unless clarification is necessary. "
    "Your current capabilities are conversation, brief explanations, poems, and the local date/time tool. "
    "Do not claim you can set reminders, check weather, access files, or take other actions without a matching tool. "
    "Use available tools when they are needed. For any request about the current date, "
    "day, or time, call get_local_time during this turn; previous conversation answers "
    "are stale. Never claim a tool action succeeded unless its result confirms it."
)
OFFLINE_LINE = "I'm having trouble reaching my language model right now. Please try again shortly."
LINE_NUMBERS = {word: number for number, word in enumerate(
    ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
)}


def requested_poem_lines(utterance: str) -> int | None:
    """Use an explicit poem length, or four lines for an open-ended poem request."""
    number = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    patterns = (
        rf"\b{number}[ -]?line\s+poem\b",
        rf"\bpoem\s+(?:in|of|with)\s+{number}\s+lines?\b",
        rf"\bpoem\s+that\s+is\s+{number}\s+lines?\b",
    )
    for pattern in patterns:
        match = re.search(pattern, utterance, re.I)
        if match:
            value = match.group(1).casefold()
            count = int(value) if value.isdigit() else LINE_NUMBERS[value]
            return count if 2 <= count <= 12 else None
    if re.search(r"\b(?:say|write|recite|compose|create|make|give|tell)\b.{0,70}\bpoem\b|\bpoem\s+about\b",
                 utterance, re.I):
        return 4
    return None


def clean_poem(text: str) -> str:
    """Keep the verse and remove common model framing before speech."""
    lines = [re.sub(r"^\s*(?:[-*•]\s+|\d+[.)]\s*)", "", line).strip()
             for line in text.splitlines()]
    lines = [line for line in lines if line and line != "```"]
    while lines and re.fullmatch(r"(?:here(?:'s| is) (?:a|your) )?(?:\d+[ -]line )?poem:?", lines[0], re.I):
        lines.pop(0)
    return "\n".join(lines)


def sentence_chunks(text: str):
    """Yield complete sentence-sized chunks while preserving any unfinished tail."""
    start = 0
    for i, char in enumerate(text):
        if char in ".!?" and (i + 1 == len(text) or text[i + 1].isspace()):
            part = text[start:i + 1].strip()
            if part:
                yield part
            start = i + 1
    return text[start:].strip()


def speech_boundary(pending: str) -> int | None:
    """Start speaking at a sentence, or at a natural pause in a long sentence."""
    sentence = next((i + 1 for i, char in enumerate(pending)
                     if char in ".!?" and (i + 1 == len(pending) or pending[i + 1].isspace())), None)
    if sentence is not None:
        return sentence
    if len(pending) < 90:
        return None
    for mark in (",", ";", ":"):
        boundary = pending.rfind(mark, 45, 105)
        if boundary >= 0:
            return boundary + 1
    boundary = pending.rfind(" ", 60, 105)
    return boundary if boundary >= 0 else None


class VoiceAgent:
    def __init__(self, llm: OpenAICompatibleLLM, memory: ConversationMemory,
                 tools: ToolRegistry | None = None,
                 on_sentence: Callable[[str], None] | None = None) -> None:
        self.llm = llm
        self.memory = memory
        self.tools = tools or ToolRegistry()
        self.on_sentence = on_sentence or print
        self.last_response = ""
        self.parked_response = memory.get_state("parked_response")
        self.parked_turns = int(memory.get_state("parked_turns", "0"))
        self.offline = False
        self.current_response = ""
        self.retry_at = 0.0
        self.failure_count = 0

    def park_current(self) -> None:
        self.parked_response = self.current_response.strip() or self.last_response
        self.parked_turns = 0
        self.memory.set_state("parked_response", self.parked_response)
        self.memory.set_state("parked_turns", "0")

    async def turn(self, user_text: str) -> str:
        utterance = user_text.strip()
        if not utterance:
            return "Could you repeat that?"
        command = utterance.casefold().strip(" .!?")
        if command in {"repeat", "repeat that", "say that again", "can you repeat it",
                       "can you repeat again", "could you repeat that"} and self.last_response:
            self.on_sentence(self.last_response)
            return self.last_response
        if command == "stop":
            if not self.parked_response:
                self.park_current()
            return "Okay, I'll stop here."
        if command in {"continue", "go on", "resume"} and self.parked_response:
            response = self.parked_response
            self.parked_response = ""
            self.memory.set_state("parked_response", "")
            self.memory.set_state("parked_turns", "")
            self.on_sentence(response)
            return response
        if self.parked_response:
            self.parked_turns += 1
            if self.parked_turns >= 3:
                self.parked_response = ""
                self.memory.set_state("parked_response", "")
                self.memory.set_state("parked_turns", "")
            else:
                self.memory.set_state("parked_turns", str(self.parked_turns))
        # Current clock requests need fresh device data. A small local model can
        # copy an old time answer from memory even when given a tool schema.
        clock_request = re.search(
            r"\b(?:what(?:'s| is) the (?:current )?(?:time|date|day)|"
            r"what time (?:is it|it is)|current (?:time|date|day)|today's date|"
            r"date and time|am or pm)\b",
            command,
        )
        if clock_request and any(
            item["function"]["name"] == "get_local_time" for item in self.tools.schemas
        ):
            wants_time = "time" in command or "am or pm" in command
            wants_date = "date" in command or "day" in command
            spoken_format = ("spoken_datetime" if wants_time and wants_date else
                             "spoken_date" if wants_date else "spoken_time")
            value = await self.tools.call("get_local_time", {"format": spoken_format})
            response = f"It's {value}."
            self.on_sentence(response)
            self.memory.add_turn(utterance, response)
            self.last_response = response
            return response
        if time.monotonic() < self.retry_at:
            self.on_sentence(OFFLINE_LINE)
            return OFFLINE_LINE

        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *self.memory.recent(),
                    {"role": "user", "content": utterance}]
        poem_count = requested_poem_lines(utterance)
        full_response = ""
        self.current_response = ""
        pending = ""
        accumulated_calls: dict[int, dict] = {}
        tool_rounds = 0
        malformed_calls = 0
        try:
            if poem_count is not None:
                instruction = (
                    f"Write exactly {poem_count} short lines of poetry for the user's request. "
                    "Each line must be on its own line. No title, numbering, preface, "
                    "blank lines, commentary, or sign-off. Keep the lines natural to speak."
                )
                poem_messages = [messages[0], {"role": "system", "content": instruction}, *messages[1:]]
                for attempt in range(3):
                    parts: list[str] = []
                    async for event in self.llm.stream(poem_messages, max_tokens=220):
                        content = event.get("choices", [{}])[0].get("delta", {}).get("content") or ""
                        if content:
                            parts.append(content)
                            self.current_response = "".join(parts)
                    candidate = clean_poem("".join(parts))
                    lines = candidate.splitlines()
                    if len(lines) == poem_count:
                        full_response = candidate
                        break
                    if len(lines) > poem_count:
                        full_response = "\n".join(lines[:poem_count])
                        break
                    poem_messages = [messages[0], {"role": "system", "content": instruction},
                                     {"role": "user", "content": utterance},
                                     {"role": "assistant", "content": candidate},
                                     {"role": "user", "content":
                                      f"That had {len(lines)} lines. Rewrite it as exactly {poem_count} "
                                      "lines. Return only the poem, one line per line."}]
                    full_response = candidate
                response = full_response.strip() or "I couldn't make the poem just yet."
                self.current_response = response
                self.on_sentence(response)
                self.offline = False
                self.failure_count = 0
                self.retry_at = 0.0
                self.memory.add_turn(utterance, response)
                self.last_response = response
                self.current_response = ""
                return response
            while True:
                accumulated_calls.clear()
                pending = ""
                async for event in self.llm.stream(messages, self.tools.schemas or None):
                    delta = event.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content") or ""
                    if content:
                        full_response += content
                        self.current_response = full_response
                        pending += content
                        while True:
                            boundary = speech_boundary(pending)
                            if boundary is None:
                                break
                            sentence, pending = pending[:boundary].strip(), pending[boundary:].lstrip()
                            if sentence:
                                self.on_sentence(sentence)
                    for call in delta.get("tool_calls", []) or []:
                        index = call.get("index", 0)
                        target = accumulated_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                        target["id"] += call.get("id", "")
                        target["name"] += call.get("function", {}).get("name", "")
                        target["arguments"] += call.get("function", {}).get("arguments", "")
                calls = [accumulated_calls[i] for i in sorted(accumulated_calls)]
                if not calls:
                    break
                tool_rounds += 1
                if tool_rounds > 3:
                    full_response = "I couldn't complete that tool request. Please try again."
                    self.on_sentence(full_response)
                    pending = ""
                    break
                messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": c["arguments"]}} for c in calls
                ]})
                for call in calls:
                    try:
                        args = json.loads(call["arguments"] or "{}")
                        result = await self.tools.call(call["name"], args)
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        result = f"Tool call rejected: invalid arguments ({exc})"
                        malformed_calls += 1
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
                if malformed_calls > 1:
                    full_response = "I couldn't understand the tool request. Please try again."
                    self.on_sentence(full_response)
                    pending = ""
                    break
            if pending.strip():
                self.on_sentence(pending.strip())
            response = full_response.strip() or "Done."
            self.offline = False
            self.failure_count = 0
            self.retry_at = 0.0
            self.memory.add_turn(utterance, response)
            self.last_response = response
            self.current_response = ""
            return response
        except asyncio.CancelledError:
            self.park_current()
            raise
        except (LLMUnavailable, TimeoutError, OSError) as exc:
            self.offline = True
            self.failure_count += 1
            self.retry_at = time.monotonic() + min(2 ** self.failure_count, 60)
            self.on_sentence(OFFLINE_LINE)
            return OFFLINE_LINE
