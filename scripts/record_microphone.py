"""Record the configured microphone path to a short local WAV for diagnosis."""

from __future__ import annotations

import argparse
import asyncio
import wave
from pathlib import Path

import numpy as np
import yaml

from moonshine_voice import ModelArch, Transcriber
from faster_whisper import WhisperModel

from jitai_voice.speech import FRAME_SAMPLES, Microphone, SAMPLE_RATE, WakeDetector
from jitai_voice.voice import device_index


async def record(config_path: Path, seconds: float, output: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    audio = config["audio"]
    microphone = Microphone(
        device_index(audio.get("input_device")),
        int(audio.get("sample_rate", SAMPLE_RATE)),
    )
    frames = microphone.frames()
    samples: list[np.ndarray] = []
    print(f"Recording {seconds:g} seconds from input device {audio.get('input_device')}...")
    try:
        while sum(len(part) for part in samples) < seconds * SAMPLE_RATE:
            samples.append(await frames.__anext__())
    finally:
        await frames.aclose()
    signal = np.concatenate(samples)[:round(seconds * SAMPLE_RATE)]
    pcm = (np.clip(signal, -1, 1) * 32767).astype(np.int16)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(SAMPLE_RATE)
        destination.writeframes(pcm.tobytes())
    rms = float(np.sqrt(np.mean(signal * signal)))
    peak = float(np.max(np.abs(signal)))
    print(f"Saved {output}; RMS={rms:.4f}, peak={peak:.4f}")
    if config["speech"].get("stt_provider") == "whisper":
        recognizer = WhisperModel(
            config["speech"].get("whisper_model", "small.en"), device="cpu",
            compute_type="int8", cpu_threads=4,
            download_root=config["speech"].get("whisper_model_root", "models/whisper"),
            local_files_only=True,
        )
        segments, _ = recognizer.transcribe(signal, language="en", beam_size=2)
        transcript = [segment.text.strip() for segment in segments]
    else:
        recognizer = Transcriber(
            Path(config["speech"]["stt_model"]), ModelArch.TINY_STREAMING,
        )
        try:
            result = recognizer.transcribe_without_streaming(signal.tolist(), SAMPLE_RATE)
            transcript = [line.text for line in result.lines]
        finally:
            recognizer.close()
    wake = WakeDetector(
        Path(config["speech"].get("wake_model", "models/wake")),
        float(config["conversation"].get("wake_threshold", 0.45)),
    )
    wake_detected = False
    for offset in range(0, len(signal), FRAME_SAMPLES):
        frame = signal[offset:offset + FRAME_SAMPLES]
        if len(frame) < FRAME_SAMPLES:
            frame = np.pad(frame, (0, FRAME_SAMPLES - len(frame)))
        wake_detected = wake.accept(frame) or wake_detected
    print(f"Wake detected: {wake_detected}; transcript: {transcript}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--output", type=Path, default=Path("data/mic-check.wav"))
    args = parser.parse_args()
    asyncio.run(record(args.config, args.seconds, args.output))
