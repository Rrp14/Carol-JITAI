"""Always-listening local voice loop and interruption coordinator."""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
from collections import deque
from pathlib import Path

import yaml

from .agent import VoiceAgent
from .builtin_tools import build_registry, number_words
from .llm import OpenAICompatibleLLM
from .memory import ConversationMemory
from .settings import Settings
from .speech import Microphone, MoonshineRecognizer, MoonshineSpeaker, WakeDetector, WhisperRecognizer

WAKE_PATTERN = re.compile(r"\b(?:hey|hair|hi|hay)\s+(?:jarvis|jervis|jarvish)\b|\bjarvis\b", re.I)


def echo_key(text: str) -> str:
    text = re.sub(
        r"\b(\d{1,2})[:.](\d{2})\b",
        lambda match: f"{number_words(int(match[1]))} {number_words(int(match[2]))}",
        text,
    )
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def device_index(value: str | int | None) -> int | None:
    if value is None or str(value).casefold() == "default":
        return None
    return int(value)


class VoiceRuntime:
    def __init__(self, config_path: str | Path) -> None:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        settings = Settings.load(config_path)
        audio = raw["audio"]
        conversation = raw["conversation"]
        speech = raw["speech"]
        self.input_device = device_index(audio.get("input_device"))
        self.capture_rate = int(audio.get("sample_rate", 16000))
        self.wake_phrase = conversation.get("wake_word", "hey jarvis").casefold()
        self.wake_stt_fallback = bool(conversation.get("wake_stt_fallback", False))
        self.idle_seconds = float(conversation.get("wake_timeout_minutes", 15)) * 60
        self.max_retries = int(conversation.get("max_retries", 2))
        self.stt_provider = speech.get("stt_provider", "whisper")
        if self.stt_provider == "whisper":
            self.recognizer = WhisperRecognizer(
                speech.get("whisper_model", "small.en"),
                speech.get("whisper_model_root", "models/whisper"),
                float(speech.get("end_silence_seconds", 0.7)),
            )
        elif self.stt_provider == "moonshine":
            self.recognizer = MoonshineRecognizer(
                Path(speech["stt_model"]),
                float(speech.get("stt_update_interval_seconds", 0.2)),
            )
        else:
            raise ValueError(f"Unsupported STT provider: {self.stt_provider}")
        self.wake = WakeDetector(
            Path(speech.get("wake_model", "models/wake")),
            float(conversation.get("wake_threshold", 0.45)),
        )
        self.speaker = MoonshineSpeaker(
            Path(speech.get("tts_model", "models/moonshine")),
            speech.get("tts_voice", "piper_en_US-lessac-low"),
            device_index(audio.get("output_device")),
            float(speech.get("tts_speed", 0.85)),
        )
        self.memory = ConversationMemory(settings.database, settings.memory_turns)
        self.tts_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self.audio_queue: asyncio.Queue[tuple[int, object]] = asyncio.Queue()
        self.speech_epoch = 0
        self.speech_pending = 0
        self.agent = VoiceAgent(
            OpenAICompatibleLLM(settings.base_url, settings.model,
                                settings.api_key, settings.response_timeout),
            self.memory, build_registry(), on_sentence=self.queue_speech,
        )
        self.active = False
        self.pending_wake_utterance = False
        self.barge_in_capture = False
        self.tts_active = False
        self.echo_guard_until = 0.0
        self.echo_guard_seconds = float(speech.get("echo_guard_seconds", 1.2))
        self.last_tts_end = 0.0
        self.last_spoken_text = ""
        self.wake_guard_until = 0.0
        self.last_activity = time.monotonic()
        self.retries = 0
        self.agent_task: asyncio.Task | None = None
        self.speech_task: asyncio.Task | None = None
        self.playback_task: asyncio.Task | None = None
        self.stt_tasks: set[asyncio.Task] = set()
        self.stt_lock = asyncio.Lock()
        self.wake_preroll = deque(maxlen=48)

    def queue_speech(self, text: str) -> None:
        self.barge_in_capture = False
        text = re.sub(r"[`*_#]+", "", text).strip()
        text = "".join(ch for ch in text if unicodedata.category(ch) not in {"So", "Sk", "Cf"}).strip()
        if re.match(r"^(?:let me know|i'm here to help|feel free to|just ask|want to go deeper|[—-]+\s*carol\b)", text, re.I):
            return
        if text:
            print(f"Jitai: {text}", flush=True)
            self.last_spoken_text = (self.last_spoken_text + " " + text)[-1000:]
            self.speech_pending += 1
            self.tts_active = True
            self.tts_queue.put_nowait((self.speech_epoch, text))

    def finish_speech(self, epoch: int) -> None:
        if epoch != self.speech_epoch:
            return
        self.speech_pending = max(0, self.speech_pending - 1)
        if self.speech_pending == 0:
            self.tts_active = False
            self.last_tts_end = time.monotonic()
            self.echo_guard_until = max(self.echo_guard_until,
                                        self.last_tts_end + self.echo_guard_seconds)

    def interrupt(self) -> None:
        self.speaker.stop()
        self.speech_epoch += 1
        while not self.tts_queue.empty():
            self.tts_queue.get_nowait()
        while not self.audio_queue.empty():
            self.audio_queue.get_nowait()
        self.speech_pending = 0
        self.tts_active = False
        self.last_tts_end = time.monotonic()
        self.echo_guard_until = max(self.echo_guard_until,
                                    self.last_tts_end + self.echo_guard_seconds)
        if self.agent_task is not None and not self.agent_task.done():
            self.agent.park_current()
            self.agent_task.cancel()
        print("[interrupted]", flush=True)

    async def speech_worker(self) -> None:
        while True:
            epoch, text = await self.tts_queue.get()
            if epoch != self.speech_epoch:
                continue
            try:
                # Keep printed verse line breaks, but feed TTS one continuous passage.
                audio = await self.speaker.synthesize(re.sub(r"\s*\n\s*", " ", text))
                if epoch == self.speech_epoch and audio is not None:
                    self.audio_queue.put_nowait((epoch, audio))
                else:
                    self.finish_speech(epoch)
            except Exception as exc:
                print(f"[TTS error: {exc}; response remains in text]", flush=True)
                self.finish_speech(epoch)

    async def playback_worker(self) -> None:
        while True:
            epoch, audio = await self.audio_queue.get()
            if epoch != self.speech_epoch:
                continue
            try:
                await self.speaker.play(audio)
            except Exception as exc:
                print(f"[TTS playback error: {exc}; response remains in text]", flush=True)
            finally:
                self.finish_speech(epoch)

    async def _answer(self, text: str) -> None:
        try:
            await self.agent.turn(text)
            if self.agent.offline:
                print("[LLM offline; retry on next request after backoff]", flush=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"[conversation error: {exc}]", flush=True)
            self.queue_speech("Sorry, something went wrong. Please try again.")

    def on_speech_start(self) -> None:
        self.last_activity = time.monotonic()

    async def transcribe_utterance(self, audio) -> None:
        async with self.stt_lock:
            try:
                text = await asyncio.to_thread(self.recognizer.transcribe, audio)
                if text and self.active:
                    self.on_transcript(text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[STT error: {exc}]", flush=True)

    def on_transcript(self, transcript: str) -> None:
        self.barge_in_capture = False
        text = transcript.strip()
        if self.pending_wake_utterance:
            self.pending_wake_utterance = False
            match = WAKE_PATTERN.search(text)
            if match:
                text = text[match.end():].strip(" ,.!?")
            if not text:
                print("[wake utterance completed; awaiting request]", flush=True)
                return
        if not text:
            if self.active:
                self.retries += 1
                if self.retries <= self.max_retries:
                    self.queue_speech("Sorry, I didn't catch that. Could you repeat it?")
                else:
                    self.queue_speech("Please try saying it another way.")
                    self.retries = 0
            return
        text = re.sub(
            r"\b(\d{1,2})([0-5]\d)\s*([ap])\.?m\.?\b",
            lambda match: f"{int(match[1])}:{match[2]} {match[3].upper()}M",
            text, flags=re.I,
        )
        if (time.monotonic() - self.last_tts_end < 4.0 and
                len(echo_key(text)) >= 5 and
                echo_key(text) in echo_key(self.last_spoken_text)):
            print("[echo ignored]", flush=True)
            return
        self.last_activity = time.monotonic()
        print(f"You: {text}", flush=True)
        if not self.active:
            if not self.wake_stt_fallback:
                return
            match = WAKE_PATTERN.search(text)
            if not match:
                match = re.search(re.escape(self.wake_phrase), text.casefold())
            if not match:
                return
            self.active = True
            print("[wake detected; listening]", flush=True)
            remainder = text[match.end():].strip(" ,.!?")
            if not remainder:
                return
            text = remainder

        self.retries = 0
        command = text.casefold().strip(" .!?")
        if command == "stop":
            self.interrupt()
            self.agent.park_current()
            print("[response parked]", flush=True)
            return
        if command == "repeat":
            if self.agent.last_response:
                self.queue_speech(self.agent.last_response)
            else:
                self.queue_speech("There is nothing to repeat yet.")
            return
        if self.agent_task is not None and not self.agent_task.done():
            self.interrupt()
        self.agent_task = asyncio.create_task(self._answer(text))

    async def run(self) -> None:
        self.speech_task = asyncio.create_task(self.speech_worker())
        self.playback_task = asyncio.create_task(self.playback_worker())
        if self.stt_provider == "moonshine":
            self.recognizer.start()
        print(f"[wake-word mode: say '{self.wake_phrase}']", flush=True)
        retry_delay = 1
        try:
            while True:
                microphone = Microphone(self.input_device, self.capture_rate)
                frames = microphone.frames()
                try:
                    while True:
                        frame = await asyncio.wait_for(frames.__anext__(), timeout=10)
                        retry_delay = 1
                        now = time.monotonic()
                        if self.active and now - self.last_activity > self.idle_seconds:
                            self.active = False
                            print("[idle timeout; wake-word mode]", flush=True)
                        speaking = self.tts_active or self.speaker.playing
                        if speaking:
                            self.echo_guard_until = now + self.echo_guard_seconds
                        wake_detected = self.wake.accept(frame)
                        self.wake_preroll.append(frame.copy())
                        if wake_detected and (not self.active or speaking):
                            if speaking:
                                self.interrupt()
                                print("[wake barge-in]", flush=True)
                            self.active = True
                            self.pending_wake_utterance = True
                            self.last_activity = now
                            self.wake_guard_until = now + 0.25 if self.stt_provider == "moonshine" else 0.0
                            if self.stt_provider == "whisper":
                                self.recognizer.reset()
                                if not speaking:
                                    for prior in self.wake_preroll:
                                        self.recognizer.accept(prior)
                            if speaking:
                                # Capture the command immediately after wake barge-in.
                                self.barge_in_capture = True
                                self.echo_guard_until = now
                            print("[wake detected; listening]", flush=True)
                        muted = (speaking or now < self.echo_guard_until) and not self.barge_in_capture
                        listening = self.active or (self.wake_stt_fallback and self.stt_provider == "moonshine")
                        if self.stt_provider == "whisper":
                            if muted or not listening:
                                self.recognizer.reset()
                            elif not wake_detected:
                                started, completed = self.recognizer.accept(frame)
                                if started:
                                    self.on_speech_start()
                                for audio in completed:
                                    task = asyncio.create_task(self.transcribe_utterance(audio))
                                    self.stt_tasks.add(task)
                                    task.add_done_callback(self.stt_tasks.discard)
                        else:
                            if not muted and listening and now >= self.wake_guard_until:
                                self.recognizer.submit(frame)
                            for kind, value in self.recognizer.poll():
                                if (muted or not listening or now < self.wake_guard_until) and kind != "error":
                                    continue
                                if kind == "start":
                                    self.on_speech_start()
                                elif kind == "partial":
                                    print(f"[STT partial: {value}]", flush=True)
                                elif kind == "final":
                                    self.on_transcript(value)
                                elif kind == "error":
                                    print(f"[STT error: {value}]", flush=True)
                except (TimeoutError, OSError) as exc:
                    print(f"[microphone unavailable: {exc}; retry in {retry_delay}s]", flush=True)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 30)
                finally:
                    await frames.aclose()
        finally:
            self.speaker.stop()
            if self.agent_task:
                self.agent_task.cancel()
            if self.speech_task:
                self.speech_task.cancel()
            if self.playback_task:
                self.playback_task.cancel()
            for task in self.stt_tasks:
                task.cancel()
            await asyncio.gather(
                *(task for task in (self.agent_task, self.speech_task,
                                    self.playback_task, *self.stt_tasks) if task),
                return_exceptions=True,
            )
            if self.stt_provider == "moonshine":
                self.recognizer.close()
            self.speaker.close()
            self.memory.close()
