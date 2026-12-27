"""Always-listening local voice loop and interruption coordinator."""

from __future__ import annotations

import asyncio
import re
import time
import unicodedata
import winsound
from collections import deque
from pathlib import Path

import yaml

from .agent import VoiceAgent
from .builtin_tools import build_registry, number_words
from .llm import OpenAICompatibleLLM
from .local_intent import is_alarm_dismissal
from .memory import ConversationMemory
from .organizer import OrganizerStore
from .manager import AgentManager
from .profile import ProfileStore
from .settings import Settings
from .speech_text import speech_text
from .speech import (EchoCancelledMicrophone, Microphone, MoonshineRecognizer,
                     MoonshineSpeaker, WakeDetector, WhisperRecognizer)

WAKE_PATTERN = re.compile(r"\b(?:hey|hair|hi|hay)[,\s]+(?:jarvis|jervis|jarvish|jarith|jaramis)\b|\bjarvis\b", re.I)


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


def play_alert(kind: str) -> None:
    try:
        for frequency in ((880, 1100, 880) if kind == "alarm" else (880,)):
            winsound.Beep(frequency, 320)
    except (RuntimeError, OSError):
        winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)


def task_speech_label(description: str) -> str:
    """Avoid speaking an obsolete clock time embedded in a task title."""
    short = re.sub(
        r"\s+at\s+\d{1,2}(?:[:.]\d{2})?\s*[ap]\.?(?:m)\.?.*$",
        "", description, flags=re.I,
    ).strip()
    return short or description


class VoiceRuntime:
    def __init__(self, config_path: str | Path) -> None:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        settings = Settings.load(config_path)
        audio = raw["audio"]
        conversation = raw["conversation"]
        speech = raw["speech"]
        self.speech_settings = speech
        self.input_device = device_index(audio.get("input_device"))
        self.output_device = device_index(audio.get("output_device"))
        self.capture_rate = int(audio.get("sample_rate", 16000))
        self.aec_enabled = bool(audio.get("aec_enabled", True))
        self.aec_delay_ms = int(audio.get("aec_delay_ms", 50))
        self.wake_phrase = conversation.get("wake_word", "hey jarvis").casefold()
        self.wake_stt_fallback = bool(conversation.get("wake_stt_fallback", False))
        self.idle_seconds = float(conversation.get("wake_timeout_minutes", 15)) * 60
        self.max_retries = int(conversation.get("max_retries", 2))
        self.stt_provider = speech.get("stt_provider", "whisper")
        self.recognizer = self.new_recognizer()
        self.wake_args = (Path(speech.get("wake_model", "models/wake")),
                          float(conversation.get("wake_threshold", 0.45)))
        self.wake = WakeDetector(*self.wake_args)
        self.speaker_args = (
            Path(speech.get("tts_model", "models/moonshine")),
            speech.get("tts_voice", "piper_en_US-lessac-low"),
            device_index(audio.get("output_device")),
            float(speech.get("tts_speed", 0.85)),
        )
        self.speaker = MoonshineSpeaker(*self.speaker_args)
        self.memory = ConversationMemory(settings.database, settings.memory_turns)
        self.organizer = OrganizerStore(settings.database)
        self.manager = AgentManager(self.organizer)
        self.profile = ProfileStore(settings.database)
        self.organizer.rearm_due_alarms()
        self.tts_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self.audio_queue: asyncio.Queue[tuple[int, object]] = asyncio.Queue()
        self.speech_epoch = 0
        self.speech_pending = 0
        self.agent = VoiceAgent(
            OpenAICompatibleLLM(settings.base_url, settings.model,
                                settings.api_key, settings.response_timeout),
            self.memory, build_registry(self.organizer, self.profile),
            on_sentence=self.queue_speech, profile=self.profile,
        )
        self.active = False
        self.pending_wake_utterance = False
        self.profile_prompt_interrupted = False
        self.barge_in_capture = False
        self.tts_active = False
        self.echo_guard_until = 0.0
        self.echo_guard_seconds = float(speech.get("echo_guard_seconds", 0.25))
        self.last_tts_end = 0.0
        self.last_spoken_text = ""
        self.wake_guard_until = 0.0
        self.last_activity = time.monotonic()
        self.retries = 0
        self.agent_task: asyncio.Task | None = None
        self.pending_user_text = ""
        self.pending_user_at = 0.0
        self.pending_turns: deque[str] = deque()
        self.pending_turn_worker: asyncio.Task | None = None
        self.speech_task: asyncio.Task | None = None
        self.playback_task: asyncio.Task | None = None
        self.scheduler_task: asyncio.Task | None = None
        self.due_announcements: deque[tuple[str, int, str]] = deque()
        self.stt_tasks: set[asyncio.Task] = set()
        self.moonshine_speaking = False
        self.stt_lock = asyncio.Lock()
        self.tts_recovery_lock = asyncio.Lock()
        self.stt_needs_recovery = False
        self.wake_preroll = deque(maxlen=48)
        self.guard_frames = deque(maxlen=32)

    def new_recognizer(self):
        speech = self.speech_settings
        if self.stt_provider == "whisper":
            return WhisperRecognizer(
                speech.get("whisper_model", "small.en"),
                speech.get("whisper_model_root", "models/whisper"),
                float(speech.get("end_silence_seconds", 0.7)),
                int(speech.get("whisper_beam_size", 2)),
            )
        if self.stt_provider == "moonshine":
            return MoonshineRecognizer(
                Path(speech["stt_model"]),
                float(speech.get("stt_update_interval_seconds", 0.2)),
            )
        raise ValueError(f"Unsupported STT provider: {self.stt_provider}")

    async def recover_speaker(self, failed_speaker) -> None:
        async with self.tts_recovery_lock:
            if self.speaker is not failed_speaker:
                return
            try:
                await asyncio.to_thread(failed_speaker.close)
                self.speaker = MoonshineSpeaker(*self.speaker_args)
                self.queue_speech("My speech output recovered.")
            except Exception as exc:
                print(f"[TTS recovery failed: {exc}]", flush=True)

    async def recover_recognizer(self) -> None:
        if not self.stt_needs_recovery:
            return
        old = self.recognizer
        if self.stt_provider == "moonshine":
            await asyncio.to_thread(old.close)
        self.recognizer = self.new_recognizer()
        if self.stt_provider == "moonshine":
            self.recognizer.start()
        self.moonshine_speaking = False
        self.stt_needs_recovery = False
        self.queue_speech("My speech recognition recovered. Please repeat that.")

    def queue_speech(self, text: str) -> None:
        self.barge_in_capture = False
        text = re.sub(r"[`*_#]+", "", text).strip()
        text = "".join(ch for ch in text if unicodedata.category(ch) not in {"So", "Sk", "Cf"}).strip()
        if re.match(r"^(?:let me know|i'm here to help|feel free to|just ask|want to go deeper|[—-]+\s*carol\b)", text, re.I):
            return
        if text:
            print(f"Jitai: {text}", flush=True)
            self.last_spoken_text = (self.last_spoken_text + " " + text + " " + speech_text(text))[-1000:]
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
            if self.pending_turns and (self.pending_turn_worker is None or self.pending_turn_worker.done()):
                self.pending_turn_worker = asyncio.create_task(self._start_queued_turn())

    async def _start_queued_turn(self) -> None:
        # Let the current turn's task unwind before starting its follow-up.
        await asyncio.sleep(0)
        while self.pending_turns and not self.tts_active:
            if self.agent_task is not None and not self.agent_task.done():
                return
            text = self.pending_turns.popleft()
            self.agent_task = asyncio.create_task(self._answer(text))
            return

    def interrupt(self) -> None:
        self.pending_turns.clear()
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
            speaker = self.speaker
            try:
                synthesis_start = time.monotonic()
                # Keep printed verse line breaks, but feed TTS one continuous passage.
                audio = await speaker.synthesize(speech_text(re.sub(r"\s*\n\s*", " ", text)))
                print(f"[latency: TTS synthesis {time.monotonic()-synthesis_start:.2f}s]", flush=True)
                if epoch == self.speech_epoch and audio is not None:
                    self.audio_queue.put_nowait((epoch, audio))
                else:
                    self.finish_speech(epoch)
            except Exception as exc:
                print(f"[TTS error: {exc}; response remains in text]", flush=True)
                self.finish_speech(epoch)
                await self.recover_speaker(speaker)

    async def playback_worker(self) -> None:
        while True:
            epoch, audio = await self.audio_queue.get()
            if epoch != self.speech_epoch:
                continue
            speaker = self.speaker
            try:
                await speaker.play(audio)
            except Exception as exc:
                print(f"[TTS playback error: {exc}; response remains in text]", flush=True)
                await self.recover_speaker(speaker)
            finally:
                self.finish_speech(epoch)

    async def scheduler_worker(self) -> None:
        next_supervisor = 0.0
        while True:
            try:
                if time.monotonic() >= next_supervisor:
                    next_supervisor = time.monotonic() + 10
                    available = (not self.tts_active and not self.stt_tasks
                        and not (self.agent_task and not self.agent_task.done())
                        and not getattr(self.recognizer,'active',False)
                        and time.monotonic()-self.last_activity > 20)
                    routines = getattr(self.agent.tools,'routines',None)
                    if routines:
                        messages = routines.tick(available=available,dnd=self.manager.mode=='dnd')
                        if messages:
                            self.active = True
                            self.last_activity = time.monotonic()
                            self.queue_speech(' '.join(messages))
                    if available and not self.tts_active:
                        messages = self.manager.task_followups(available=True)
                        if messages:
                            self.active = True
                            self.last_activity = time.monotonic()
                            self.queue_speech(' '.join(messages))
                for event in self.organizer.due_events():
                    if self.manager.mode == 'dnd' and self.manager.hold(event):
                        continue
                    if not any(item[:2] == event[:2] for item in self.due_announcements):
                        self.due_announcements.append(event)
                turn_busy = self.agent_task is not None and not self.agent_task.done()
                if self.manager.mode == 'dnd':
                    remaining = deque()
                    while self.due_announcements:
                        event = self.due_announcements.popleft()
                        if not self.manager.hold(event):
                            remaining.append(event)
                    self.due_announcements = remaining
                input_busy = (bool(self.stt_tasks) or self.moonshine_speaking
                              or bool(getattr(self.recognizer, "active", False)))
                alarm_due = any(item[0] == "alarm" for item in self.due_announcements)
                if self.due_announcements and (alarm_due or
                        (not turn_busy and not input_busy and not self.tts_active)):
                    if alarm_due:
                        # An alarm takes priority over a long answer or continuous input.
                        index = next(i for i, item in enumerate(self.due_announcements)
                                     if item[0] == "alarm")
                        self.due_announcements.rotate(-index)
                    kind, event_id, label = self.due_announcements.popleft()
                    if alarm_due:
                        self.due_announcements.rotate(index)
                    if kind == "alarm":
                        row = self.organizer.db.execute(
                            "SELECT label, due_at FROM alarms WHERE id = ?", (event_id,)
                        ).fetchone()
                        if row is None or row["due_at"] > time.time():
                            continue
                        label = row["label"]
                        if turn_busy or self.tts_active:
                            if self.agent.awaiting_profile_field and self.tts_active:
                                self.profile_prompt_interrupted = True
                            self.interrupt()
                        self.active = True
                        self.last_activity = time.monotonic()
                    elif kind == "task":
                        row = self.organizer.db.execute(
                            "SELECT id, due_at, reminded_at, description FROM tasks WHERE id = ?", (event_id,)
                        ).fetchone()
                        if (row is None or row["reminded_at"] is not None
                                or row["due_at"] is None or row["due_at"] > time.time()):
                            continue
                        label = task_speech_label(row["description"])
                    try:
                        await asyncio.to_thread(play_alert, kind)
                    except Exception:
                        pass
                    if kind == "alarm" and self.organizer.db.execute(
                        "SELECT id FROM alarms WHERE id = ?", (event_id,)
                    ).fetchone() is None:
                        continue
                    announcement = (f"Alarm: {label}."
                                    if kind == "alarm" else
                                    f"Task reminder now: {label}." if kind == "task" else
                                    f"Timer finished: {label}.")
                    self.queue_speech(announcement)
                    if kind == "task":
                        self.organizer.mark_task_announced(event_id)
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[scheduler error: {exc}]", flush=True)
                await asyncio.sleep(2)

    async def _answer(self, text: str) -> None:
        try:
            await self.agent.turn(text)
            if self.manager.mode == 'dnd':
                self.active = False
            if self.agent.offline:
                print("[LLM offline; retry on next request after backoff]", flush=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"[conversation error: {exc}]", flush=True)
            self.queue_speech("Sorry, something went wrong. Please try again.")
        finally:
            # The previous worker can wake while the model task is still
            # unwinding. Recheck here so queued turns cannot get stranded.
            if (self.pending_turns and not self.tts_active and
                    (self.pending_turn_worker is None or self.pending_turn_worker.done())):
                self.pending_turn_worker = asyncio.create_task(self._start_queued_turn())

    def on_speech_start(self) -> None:
        self.last_activity = time.monotonic()

    async def transcribe_utterance(self, audio) -> None:
        async with self.stt_lock:
            try:
                decode_start = time.monotonic()
                text = await asyncio.to_thread(self.recognizer.transcribe, audio)
                print(f"[latency: STT decode {time.monotonic()-decode_start:.2f}s]", flush=True)
                if text and self.active:
                    self.on_transcript(text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print(f"[STT error: {exc}]", flush=True)
                self.stt_needs_recovery = True

    def on_transcript(self, transcript: str) -> None:
        self.moonshine_speaking = False
        self.barge_in_capture = False
        text = transcript.strip()
        wake_triggered = self.pending_wake_utterance
        if self.pending_wake_utterance:
            self.pending_wake_utterance = False
            match = WAKE_PATTERN.search(text)
            if match:
                text = text[match.end():].strip(" ,.!?")
            elif re.match(r"^(?:hey|hi|hay|hair)\b", text, re.I) and len(text.split()) <= 3:
                text = ""
            if not text:
                print("[wake utterance completed; awaiting request]", flush=True)
                return
        if text.casefold().strip(" ,.!?") in {"you", "uh", "um", "the", "a", "and"}:
            print("[low-information transcript ignored]", flush=True)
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
        if ((self.tts_active or time.monotonic() - self.last_tts_end < 10.0) and
                len(echo_key(text)) <= 4 and
                text.casefold().strip(" .!?") not in {
                    "yes", "no", "stop", "repeat", "ok", "okay", "hi", "hey", "yeah",
                }):
            print("[short post-playback transcript ignored]", flush=True)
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
        alarm_id = self.organizer.ringing_alarm_id()
        if alarm_id is not None and is_alarm_dismissal(command):
            self.interrupt()
            result = self.organizer.delete_alarm(alarm_id)
            self.due_announcements = deque(
                item for item in self.due_announcements
                if not (item[0] == "alarm" and item[1] == alarm_id)
            )
            self.queue_speech(result)
            if self.profile_prompt_interrupted and self.organizer.ringing_alarm_id() is None:
                self.profile_prompt_interrupted = False
                prompt = self.agent.startup_prompt()
                if prompt:
                    self.queue_speech(prompt)
            return
        if command in {"stop", "dismiss", "stop alarm", "dismiss alarm"}:
            self.interrupt()
            self.pending_turns.clear()
            self.agent.park_current()
            print("[response parked]", flush=True)
            return
        if command == "repeat":
            if self.agent_task is not None and not self.agent_task.done():
                self.pending_turns.append(text)
                print("[turn queued until current answer finishes]", flush=True)
                return
            if self.agent.last_response:
                self.queue_speech(self.agent.last_response)
            else:
                self.queue_speech("There is nothing to repeat yet.")
            return
        if self.agent_task is not None and not self.agent_task.done():
            if command in {"stop", "stop answering", "stop talking", "that's enough", "that is enough"}:
                self.interrupt()
                self.pending_turns.clear()
                self.agent.park_current()
                print("[response parked]", flush=True)
                return
            # Do not cancel a valid question because another transcript arrives
            # while the model is still answering. Wake-word barge-in cancels it
            # earlier, at acoustic detection, and lands here with no live task.
            self.pending_turns.append(text)
            print("[turn queued until current answer finishes]", flush=True)
            return
        if self.tts_active and not wake_triggered:
            self.pending_turns.append(text)
            print("[turn queued until speech finishes]", flush=True)
            return
        self.pending_user_text = text
        self.pending_user_at = time.monotonic()
        self.agent_task = asyncio.create_task(self._answer(text))

    async def run(self) -> None:
        self.speech_task = asyncio.create_task(self.speech_worker())
        self.playback_task = asyncio.create_task(self.playback_worker())
        self.scheduler_task = asyncio.create_task(self.scheduler_worker())
        if self.stt_provider == "moonshine":
            self.recognizer.start()
        onboarding = self.agent.startup_prompt() if self.manager.mode != 'dnd' else None
        if onboarding:
            self.active = True
            print("[profile setup; listening after prompt]", flush=True)
            self.queue_speech(onboarding)
        else:
            print(f"[wake-word mode: say '{self.wake_phrase}']", flush=True)
        retry_delay = 1
        try:
            while True:
                if self.aec_enabled:
                    microphone = EchoCancelledMicrophone(
                        self.input_device, self.output_device, self.aec_delay_ms,
                    )
                else:
                    microphone = Microphone(self.input_device, self.capture_rate)
                frames = microphone.frames()
                try:
                    while True:
                        frame = await asyncio.wait_for(frames.__anext__(), timeout=10)
                        retry_delay = 1
                        if self.stt_needs_recovery:
                            await self.recover_recognizer()
                        now = time.monotonic()
                        if self.active and now - self.last_activity > self.idle_seconds:
                            self.active = False
                            print("[idle timeout; wake-word mode]", flush=True)
                        speaking = self.tts_active or self.speaker.playing
                        if speaking:
                            self.echo_guard_until = now + self.echo_guard_seconds
                        wake_detected = self.wake.accept(frame)
                        self.wake_preroll.append(frame.copy())
                        agent_busy = self.agent_task is not None and not self.agent_task.done()
                        if wake_detected and (
                                not self.active or speaking or agent_busy or self.manager.mode == 'dnd'):
                            if speaking:
                                self.interrupt()
                                print("[wake barge-in]", flush=True)
                            elif agent_busy:
                                self.interrupt()
                                print("[wake barge-in; cancelling model turn]", flush=True)
                            self.active = True
                            self.pending_wake_utterance = True
                            self.last_activity = now
                            self.wake_guard_until = now + 0.25 if self.stt_provider == "moonshine" else 0.0
                            if self.stt_provider == "whisper":
                                self.recognizer.reset()
                                self.guard_frames.clear()
                                if not speaking:
                                    for prior in self.wake_preroll:
                                        self.recognizer.accept(prior)
                            if speaking:
                                # Capture the command immediately after wake barge-in.
                                self.barge_in_capture = True
                                self.echo_guard_until = now
                            print("[wake detected; listening]", flush=True)
                            if self.manager.mode == 'dnd':
                                print(self.manager.set_mode('normal'), flush=True)
                                catchup = self.manager.catch_up()
                                if catchup != "There are no held reminders.":
                                    self.queue_speech(catchup)
                        muted = (speaking or now < self.echo_guard_until) and not self.barge_in_capture
                        listening = self.active or (self.wake_stt_fallback and self.stt_provider == "moonshine")
                        if self.stt_provider == "whisper":
                            if speaking or not listening:
                                self.recognizer.reset()
                                self.guard_frames.clear()
                            elif muted:
                                self.guard_frames.append(frame.copy())
                            elif not wake_detected:
                                buffered = list(self.guard_frames)
                                self.guard_frames.clear()
                                for captured in (*buffered, frame):
                                    started, completed = self.recognizer.accept(captured)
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
                                    self.moonshine_speaking = True
                                    self.on_speech_start()
                                elif kind == "partial":
                                    print(f"[STT partial: {value}]", flush=True)
                                elif kind == "final":
                                    self.on_transcript(value)
                                elif kind == "error":
                                    self.moonshine_speaking = False
                                    print(f"[STT error: {value}]", flush=True)
                except (TimeoutError, OSError) as exc:
                    print(f"[microphone unavailable: {exc}; retry in {retry_delay}s]", flush=True)
                    await asyncio.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 30)
                except Exception as exc:
                    print(f"[audio loop error: {exc}; recovering in {retry_delay}s]", flush=True)
                    try:
                        self.wake = WakeDetector(*self.wake_args)
                        self.stt_needs_recovery = True
                    except Exception as model_exc:
                        print(f"[wake model recovery failed: {model_exc}]", flush=True)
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
            if self.scheduler_task:
                self.scheduler_task.cancel()
            for task in self.stt_tasks:
                task.cancel()
            await asyncio.gather(
                *(task for task in (self.agent_task, self.speech_task,
                                    self.playback_task, self.scheduler_task,
                                    self.pending_turn_worker, *self.stt_tasks) if task),
                return_exceptions=True,
            )
            if self.stt_provider == "moonshine":
                self.recognizer.close()
            self.speaker.close()
            self.organizer.close()
            self.profile.close()
            self.memory.close()
