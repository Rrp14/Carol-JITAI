"""Download the speech assets used by the Phase 1 configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

from faster_whisper import WhisperModel
from moonshine_voice import ModelArch, TextToSpeech, get_model_for_language
from openwakeword.utils import download_models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-moonshine-stt", action="store_true",
        help="also download the optional Moonshine Tiny streaming recognizer",
    )
    args = parser.parse_args()

    models_root = Path(__file__).resolve().parents[1] / "models"
    whisper_root = models_root / "whisper"
    moonshine_root = models_root / "moonshine"
    wake_root = models_root / "wake"
    for directory in (whisper_root, moonshine_root, wake_root):
        directory.mkdir(parents=True, exist_ok=True)

    WhisperModel(
        "small.en", device="cpu", compute_type="int8",
        download_root=str(whisper_root),
    )
    print(f"Whisper Small English STT ready: {whisper_root}")

    speaker = (
        TextToSpeech().language("en-us").voice("kokoro_af_heart")
        .models_from(moonshine_root, download=True)
    )
    try:
        speaker.load()
    finally:
        speaker.close()
    print(f"Kokoro Heart TTS ready: {moonshine_root}")

    download_models(model_names=["hey_jarvis"], target_directory=str(wake_root))
    print(f"Hey Jarvis acoustic wake models ready: {wake_root}")

    if args.include_moonshine_stt:
        model_path, arch = get_model_for_language(
            "en", ModelArch.TINY_STREAMING, cache_root=moonshine_root,
        )
        print(f"Optional Moonshine STT ready: {model_path} ({arch.name})")

    print("WebRTC VAD is installed by uv; it does not use a separate model file.")


if __name__ == "__main__":
    main()
