"""Microphone capture and low-memory Moonshine speech adapters."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pyaudio
import webrtcvad
from faster_whisper import WhisperModel
from moonshine_voice import ModelArch, TextToSpeech, Transcriber, TranscriptEventListener
from openwakeword.model import Model as OpenWakeWordModel

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512


class Microphone:
    def __init__(self, device: int | None = None, capture_rate: int = SAMPLE_RATE) -> None:
        if capture_rate not in (SAMPLE_RATE, 48_000):
            raise ValueError("Microphone capture_rate must be 16000 or 48000 Hz")
        self.device = device
        self.capture_rate = capture_rate
        self.audio = pyaudio.PyAudio()
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)
        self.stream = None
        self._history = np.zeros(32, dtype=np.float32)
        taps = np.sinc((np.arange(33) - 16) / 3) * np.hamming(33)
        self._resample_filter = (taps / taps.sum()).astype(np.float32)

    async def frames(self) -> AsyncIterator[np.ndarray]:
        loop = asyncio.get_running_loop()

        def callback(data: bytes, frame_count: int, time_info: dict, status: int):
            def enqueue() -> None:
                if self.queue.full():
                    self.queue.get_nowait()
                self.queue.put_nowait(data)
            loop.call_soon_threadsafe(enqueue)
            return (None, pyaudio.paContinue)

        try:
            self.stream = self.audio.open(
                format=pyaudio.paInt16, channels=1, rate=self.capture_rate, input=True,
                input_device_index=self.device,
                frames_per_buffer=FRAME_SAMPLES * self.capture_rate // SAMPLE_RATE,
                stream_callback=callback,
            )
            while True:
                data = await self.queue.get()
                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                if self.capture_rate == 48_000:
                    extended = np.concatenate((self._history, samples))
                    filtered = np.convolve(extended, self._resample_filter, mode="valid")
                    self._history = extended[-32:]
                    samples = filtered[::3]
                yield samples
        finally:
            if self.stream is not None:
                self.stream.stop_stream()
                self.stream.close()
            self.audio.terminate()


class _SilentOutputKeepAlive:
    """Keep WASAPI loopback callbacks flowing while the output is otherwise idle."""

    def __init__(self, device: int | None) -> None:
        import pyaudiowpatch as pyaudio_wasapi

        self.pyaudio = pyaudio_wasapi
        self.audio = pyaudio_wasapi.PyAudio()
        if device is None:
            info = dict(self.audio.get_default_output_device_info())
            self.device = int(info["index"])
        else:
            info = dict(self.audio.get_device_info_by_index(device))
            self.device = device
        self.channels = max(1, min(2, int(info.get("maxOutputChannels") or 1)))
        self.rate = int(info.get("defaultSampleRate") or 48_000)
        self.stream = None

    def start(self) -> None:
        def callback(_input, frame_count: int, _time_info, _status):
            silence = bytes(frame_count * self.channels * 2)
            return silence, self.pyaudio.paContinue

        try:
            self.stream = self.audio.open(
                format=self.pyaudio.paInt16,
                channels=self.channels,
                rate=self.rate,
                output=True,
                output_device_index=self.device,
                frames_per_buffer=max(1, self.rate // 10),
                stream_callback=callback,
            )
        except Exception:
            self.audio.terminate()
            raise

    def close(self) -> None:
        try:
            if self.stream is not None:
                self.stream.stop_stream()
                self.stream.close()
        finally:
            self.audio.terminate()


class EchoCancelledMicrophone:
    """Windows full-duplex capture with WebRTC AEC before wake/STT."""

    def __init__(self, device: int | None = None,
                 reference_device: int | None = None,
                 stream_delay_ms: int = 50) -> None:
        self.device = device
        self.reference_device = reference_device
        self.stream_delay_ms = stream_delay_ms

    async def frames(self) -> AsyncIterator[np.ndarray]:
        # Echoff aligns WASAPI loopback and microphone clocks, then runs WebRTC
        # AEC3. Keep its callback tiny; resampling and agent work stay here.
        from echoff import AecCapture, AecConfig

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=100)

        def enqueue(samples: np.ndarray) -> None:
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(samples)

        def on_frame(frame) -> None:
            samples = np.asarray(frame.microphone_clean, dtype=np.float32)
            try:
                loop.call_soon_threadsafe(enqueue, samples)
            except RuntimeError:
                # Event loop has already shut down during application exit.
                pass

        capture = AecCapture(
            AecConfig(stream_delay_ms=self.stream_delay_ms),
            on_frame=on_frame,
            reference_device=(None if self.reference_device is None
                              else str(self.reference_device)),
            microphone_device=(None if self.device is None else str(self.device)),
        )
        history = np.zeros(32, dtype=np.float32)
        taps = np.sinc((np.arange(33) - 16) / 3) * np.hamming(33)
        resample_filter = (taps / taps.sum()).astype(np.float32)
        keepalive = None
        try:
            keepalive = _SilentOutputKeepAlive(self.reference_device)
            # WASAPI loopback can stop invoking callbacks when there is no
            # rendered audio. A silent shared-mode stream keeps a real clocked
            # reference alive so AEC can continue pairing mic frames at idle.
            await asyncio.to_thread(keepalive.start)
            await asyncio.to_thread(capture.start)
            print("[AEC: WebRTC AEC3 capture active]", flush=True)
            while True:
                samples = await queue.get()
                extended = np.concatenate((history, samples))
                filtered = np.convolve(extended, resample_filter, mode="valid")
                history = extended[-32:]
                yield filtered[::3]
                capture.raise_if_failed()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print(f"[AEC capture unavailable: {exc}; falling back to raw microphone]",
                  flush=True)
            async for frame in Microphone(self.device, 48_000).frames():
                yield frame
        finally:
            try:
                await asyncio.to_thread(capture.stop)
            finally:
                if keepalive is not None:
                    await asyncio.to_thread(keepalive.close)


class WakeDetector:
    """Dedicated acoustic Hey Jarvis detector, independent of STT spelling."""

    def __init__(self, model_dir: str | Path, threshold: float = 0.45) -> None:
        model_dir = Path(model_dir)
        files = [
            model_dir / "hey_jarvis_v0.1.onnx",
            model_dir / "melspectrogram.onnx",
            model_dir / "embedding_model.onnx",
        ]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing wake models: " + ", ".join(missing))
        self.model = OpenWakeWordModel(
            wakeword_models=[str(files[0])], inference_framework="onnx",
            melspec_model_path=str(files[1]), embedding_model_path=str(files[2]),
        )
        self.threshold = threshold
        self.buffer = np.empty(0, dtype=np.int16)
        self.last_trigger = 0.0

    def accept(self, frame: np.ndarray) -> bool:
        pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16)
        self.buffer = np.concatenate((self.buffer, pcm))
        triggered = False
        while len(self.buffer) >= 1280:
            chunk, self.buffer = self.buffer[:1280], self.buffer[1280:]
            scores = self.model.predict(chunk)
            score = max(scores.values(), default=0.0)
            now = time.monotonic()
            if score >= self.threshold and now - self.last_trigger > 2.0:
                self.last_trigger = now
                self.model.reset()
                triggered = True
        return triggered


class WhisperRecognizer:
    """Segment live speech with WebRTC VAD, then decode each utterance on CPU."""

    def __init__(self, model_name: str = "small.en", model_root: str | Path = "models/whisper",
                 silence_seconds: float = 0.7, beam_size: int = 2) -> None:
        self.beam_size = beam_size
        self.model = WhisperModel(
            model_name, device="cpu", compute_type="int8", cpu_threads=4,
            download_root=str(model_root), local_files_only=True,
        )
        self.vad = webrtcvad.Vad(2)
        self.silence_frames = max(1, round(silence_seconds / 0.03))
        self.pcm_buffer = np.empty(0, dtype=np.int16)
        self.preroll: list[np.ndarray] = []
        self.active = False
        self.voiced_run = 0
        self.quiet_run = 0
        self.voiced_frames = 0
        self.utterance: list[np.ndarray] = []

    def reset(self) -> None:
        self.pcm_buffer = np.empty(0, dtype=np.int16)
        self.preroll.clear()
        self.active = False
        self.voiced_run = 0
        self.quiet_run = 0
        self.voiced_frames = 0
        self.utterance.clear()

    def accept(self, frame: np.ndarray) -> tuple[bool, list[np.ndarray]]:
        """Return speech-start flag and any completed utterances."""
        pcm = (np.clip(frame, -1, 1) * 32767).astype(np.int16)
        self.pcm_buffer = np.concatenate((self.pcm_buffer, pcm))
        started = False
        completed: list[np.ndarray] = []
        while len(self.pcm_buffer) >= 480:
            chunk, self.pcm_buffer = self.pcm_buffer[:480], self.pcm_buffer[480:]
            rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) / 32768
            voiced = rms > 0.003 and self.vad.is_speech(chunk.tobytes(), SAMPLE_RATE)
            if not self.active:
                self.preroll.append(chunk)
                if len(self.preroll) > 12:
                    self.preroll.pop(0)
                self.voiced_run = self.voiced_run + 1 if voiced else 0
                if self.voiced_run >= 2:
                    self.active = True
                    started = True
                    self.utterance = list(self.preroll)
                    self.voiced_frames = self.voiced_run
                    self.quiet_run = 0
                    self.preroll.clear()
                continue
            self.utterance.append(chunk)
            if voiced:
                self.voiced_frames += 1
                self.quiet_run = 0
            else:
                self.quiet_run += 1
            if self.quiet_run >= self.silence_frames or len(self.utterance) >= 500:
                if self.voiced_frames >= 8:
                    completed.append(np.concatenate(self.utterance).astype(np.float32) / 32768)
                self.active = False
                self.utterance = []
                self.voiced_run = 0
                self.quiet_run = 0
                self.voiced_frames = 0
                self.preroll.clear()
        return started, completed

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=self.beam_size, condition_on_previous_text=False,
            vad_filter=False, temperature=0.0,
        )
        return " ".join(segment.text.strip() for segment in segments).strip()


class _TranscriptListener(TranscriptEventListener):
    def __init__(self, events: queue.Queue[tuple[str, str]]) -> None:
        self.events = events

    def on_line_started(self, event) -> None:
        self.events.put(("start", event.line.text))

    def on_line_text_changed(self, event) -> None:
        self.events.put(("partial", event.line.text))

    def on_line_completed(self, event) -> None:
        self.events.put(("final", event.line.text))

    def on_error(self, event) -> None:
        self.events.put(("error", str(event)))


class MoonshineRecognizer:
    """Run Moonshine's streaming recognizer off the asyncio microphone loop."""

    def __init__(self, model_dir: Path, update_interval: float = 0.2) -> None:
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Moonshine STT model missing: {model_dir}")
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()
        self.audio: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=200)
        self.transcriber = Transcriber(
            model_dir, ModelArch.TINY_STREAMING, update_interval=update_interval,
        )
        self.transcriber.add_listener(_TranscriptListener(self.events))
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            self.transcriber.start()
            while True:
                frame = self.audio.get()
                if frame is None:
                    break
                # Batch queued 32 ms frames to reduce Python/native crossings.
                frames = [frame]
                for _ in range(9):
                    try:
                        frame = self.audio.get_nowait()
                    except queue.Empty:
                        break
                    if frame is None:
                        self.transcriber.add_audio(
                            np.concatenate(frames).tolist(), SAMPLE_RATE,
                        )
                        self.transcriber.stop()
                        return
                    frames.append(frame)
                self.transcriber.add_audio(np.concatenate(frames).tolist(), SAMPLE_RATE)
            self.transcriber.stop()
        except Exception as exc:
            self.events.put(("error", str(exc)))

    def submit(self, frame: np.ndarray) -> None:
        try:
            self.audio.put_nowait(frame)
        except queue.Full:
            self.events.put(("error", "STT audio queue overrun"))
            self.audio.get_nowait()
            self.audio.put_nowait(frame)

    def poll(self) -> list[tuple[str, str]]:
        events = []
        while True:
            try:
                events.append(self.events.get_nowait())
            except queue.Empty:
                return events

    def close(self) -> None:
        if self.thread is not None:
            self.audio.put(None)
            self.thread.join(timeout=10)
        self.transcriber.close()


class MoonshineSpeaker:
    def __init__(self, asset_root: Path, voice: str,
                 device: int | None = None, speed: float = 0.85) -> None:
        if not asset_root.is_dir():
            raise FileNotFoundError(f"Moonshine TTS assets missing: {asset_root}")
        self.tts = (
            TextToSpeech().language("en-us").voice(voice)
            .models_from(asset_root, download=False)
        )
        self.tts.load()
        self.device = device
        if not 0.5 <= speed <= 1.5:
            raise ValueError("TTS speed must be between 0.5 and 1.5")
        self.speed = speed
        self.audio = pyaudio.PyAudio()
        self._lock = threading.Lock()
        self._generation = 0
        self._speak_lock = threading.Lock()
        self._play_lock = threading.Lock()
        self.playing = False

    def stop(self) -> None:
        with self._lock:
            self._generation += 1

    def _current(self, generation: int) -> bool:
        with self._lock:
            return generation == self._generation

    def synthesize_blocking(self, text: str, generation: int) -> tuple[int, np.ndarray, int] | None:
        with self._speak_lock:
            if not self._current(generation):
                return None
            samples, rate = self.tts.synthesize(text, speed=self.speed)
            if not self._current(generation):
                return None
            pcm = (np.clip(np.asarray(samples), -1, 1) * 32767).astype(np.int16)
            return generation, pcm, rate

    def play_blocking(self, audio: tuple[int, np.ndarray, int] | None) -> None:
        if audio is None:
            return
        generation, pcm, rate = audio
        with self._play_lock:
            if not self._current(generation):
                return
            self.playing = True
            output = None
            try:
                output = self.audio.open(
                    format=pyaudio.paInt16, channels=1, rate=rate, output=True,
                    output_device_index=self.device,
                )
                for offset in range(0, len(pcm), 1024):
                    if not self._current(generation):
                        break
                    output.write(pcm[offset:offset + 1024].tobytes())
            finally:
                if output is not None:
                    output.stop_stream()
                    output.close()
                self.playing = False

    async def synthesize(self, text: str) -> tuple[int, np.ndarray, int] | None:
        with self._lock:
            generation = self._generation
        for attempt in range(2):
            try:
                return await asyncio.to_thread(self.synthesize_blocking, text, generation)
            except Exception:
                if attempt:
                    raise
        return None

    async def play(self, audio: tuple[int, np.ndarray, int] | None) -> None:
        await asyncio.to_thread(self.play_blocking, audio)

    def speak_blocking(self, text: str, generation: int | None = None) -> None:
        if generation is None:
            with self._lock:
                generation = self._generation
        self.play_blocking(self.synthesize_blocking(text, generation))

    async def speak(self, text: str) -> None:
        await self.play(await self.synthesize(text))

    def close(self) -> None:
        self.stop()
        with self._speak_lock:
            with self._play_lock:
                self.audio.terminate()
                self.tts.close()
