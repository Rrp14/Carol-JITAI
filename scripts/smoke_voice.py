"""Offline TTS to acoustic wake detector to selected STT smoke check."""

from collections import deque
from pathlib import Path

import numpy as np
import yaml
from moonshine_voice import TextToSpeech

from jitai_voice.speech import FRAME_SAMPLES, WakeDetector, WhisperRecognizer


config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
speech = config["speech"]
tts = (
    TextToSpeech().language("en-us").voice(speech["tts_voice"])
    .models_from(speech["tts_model"], download=False)
)
tts.load()
audio, rate = tts.synthesize("Hey Jarvis, what time is it?", speed=speech["tts_speed"])
tts.close()

source = np.asarray(audio, dtype=np.float32)
positions = np.arange(round(len(source) * 16000 / rate)) * rate / 16000
resampled = np.interp(positions, np.arange(len(source)), source).astype(np.float32)
resampled = np.concatenate((np.zeros(8000, np.float32), resampled,
                            np.zeros(16000, np.float32)))
wake = WakeDetector(speech["wake_model"], config["conversation"]["wake_threshold"])
recognizer = WhisperRecognizer(
    speech.get("whisper_model", "small.en"),
    speech.get("whisper_model_root", "models/whisper"),
    speech.get("end_silence_seconds", 0.7),
)
history = deque(maxlen=48)
detected = False
transcripts = []
for offset in range(0, len(resampled), FRAME_SAMPLES):
    frame = resampled[offset:offset + FRAME_SAMPLES]
    if len(frame) < FRAME_SAMPLES:
        frame = np.pad(frame, (0, FRAME_SAMPLES - len(frame)))
    wake_now = wake.accept(frame)
    history.append(frame.copy())
    if wake_now and not detected:
        detected = True
        for prior in history:
            recognizer.accept(prior)
    if detected and not wake_now:
        _, completed = recognizer.accept(frame)
        transcripts.extend(recognizer.transcribe(utterance) for utterance in completed)

print(f"WAKE_DETECTED: {detected}")
print(f"FINAL: {transcripts}")
if not detected or not any("time" in text.casefold() for text in transcripts):
    raise SystemExit("Wake or command transcription failed")
