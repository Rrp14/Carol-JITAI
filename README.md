# JITAI Voice

Phase 1 of a local voice agent. Microphone capture, speech recognition, wake phrase detection, speech synthesis, conversation memory, and tools run on this device. Only conversation requests go to an OpenAI-compatible LLM endpoint such as Ollama.

## Install on Windows PowerShell

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [Ollama for Windows](https://ollama.com/download/windows). With WinGet, uv can be installed using `winget install --id astral-sh.uv -e`. Open Ollama once, then open a new PowerShell window so both `uv` and `ollama` are on `PATH`. uv can obtain a compatible Python automatically.
2. Open PowerShell in the cloned project folder and run:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_phase1.ps1
   ```

   The script creates `config.yaml` if needed, installs the locked Python dependencies, downloads speech assets into `models/`, and runs `ollama pull qwen2.5:1.5b`. It can be rerun after an interrupted download. It does not overwrite an existing `config.yaml`.
3. Run `uv run python scripts/check_audio_devices.py`, then edit `audio.input_device`, `audio.output_device`, and `audio.sample_rate` in `config.yaml` for your microphone and speaker. Use the microphone's supported 16 kHz or 48 kHz rate. The supplied config uses device defaults; device index 9 in this developer's private config is specific to one laptop.
4. Run `ollama list` and `uv run python scripts/check_llm.py` to check the configured model and local LLM endpoint. Start Ollama if the endpoint at `http://localhost:11434/v1` is unavailable.

The default setup installs these Phase 1 assets:

| Component | Installed by | Location |
| --- | --- | --- |
| Faster-Whisper Small English STT | Model downloader | `models/whisper/` |
| Kokoro Heart TTS through Moonshine Voice | Model downloader | `models/moonshine/` |
| Hey Jarvis acoustic wake detector and preprocessing | Model downloader | `models/wake/` |
| WebRTC voice activity detection | `uv sync` Python package | `.venv/`; no separate model file |
| Qwen 2.5 1.5B LLM | `ollama pull` | Ollama's own model store |

Moonshine Tiny streaming STT is optional. To download it too, run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_phase1.ps1 -IncludeMoonshineStt`. For a remote OpenAI-compatible LLM, pass `-SkipOllama` and set `llm.base_url`, `llm.model`, and any required `llm.api_key_env` in `config.yaml`. To pull a different Ollama model, pass `-OllamaModel 'model:tag'` and set the same value in `config.yaml`. Ollama manages its own model store; its files are not copied into this project's `models/` folder.

If speech is garbled, run `uv run python scripts/record_microphone.py`, say "Hey Jarvis, what time is it?" during the five-second capture, and listen to `data/mic-check.wav`. The script prints audio levels, wake detection, and the transcript. The app exposes JSON tool schemas to the configured LLM endpoint.

## Run

- `uv run jitai-voice --voice` starts the always-listening voice loop. Say **"Hey Jarvis"**, then your question. A brief pause after the wake phrase gives the recognizer time to clear the wake utterance. To interrupt Jitai while it is speaking, say **"Hey Jarvis"** again, then say a new question or **"stop"**. The stop command needs the wake phrase during playback because STT is muted against echo.
- `uv run jitai-voice` starts a text bridge using the same LLM, tools, and SQLite memory. Type `exit` to quit.
- `uv run python scripts/smoke_voice.py` runs a synthetic TTS to wake detector to Whisper STT check without a microphone.
- `uv run python scripts/check_llm.py` checks LLM reachability and a native `get_local_time` tool call.

The voice commands `stop`, `continue`/`resume`/`go on`, and `repeat` are handled locally. `stop` parks the current response. `continue` replays it within the next two unrelated turns; after a third, it is discarded. `repeat` replays the last completed answer without a new LLM call. Five recent user/assistant turns are stored in `data/jitai.sqlite3` and loaded on restart.

## Phase 1 implementation

The realtime loop uses `asyncio`, openWakeWord's acoustic `hey_jarvis` detector, WebRTC VAD for utterance boundaries, Faster-Whisper Small English for final transcription, and Moonshine TTS with `kokoro_af_heart` at 0.95 speaking speed. While idle, only the acoustic wake detector processes microphone audio. After wake detection, Whisper transcribes each completed utterance. It runs with CPU int8 inference, leaving GPU memory for Ollama. `speech.whisper_model: base.en` uses less RAM and decodes faster at some accuracy cost. Moonshine Tiny remains an optional `stt_provider: moonshine`; its partial transcripts are display-only. Set `conversation.wake_stt_fallback: true` only with Moonshine to also detect the wake phrase in final transcripts. Ordinary answers send sentences or longer natural phrases to TTS as the LLM streams them. The next chunk is synthesized while the current chunk plays. Requests for a specific number of poem lines check that count and send the full poem as one TTS passage, avoiding a new synthesis delay after every line. Microphone capture stays on while Jitai speaks so the wake model can interrupt playback. STT is muted during playback and for `speech.echo_guard_seconds` afterward; empty Whisper results are ignored, and recent spoken text is checked against new transcripts to suppress acoustic echo. Console logs show wake status, final transcripts, interruptions, and offline state. A richer dashboard is future work.

The Kokoro voice sample is `data/voice-sample.wav`; voice quality still needs listening tests. Change `speech.tts_speed` within 0.5 to 1.5 to tune pacing. Local clock answers use words such as “one twenty in the morning” so TTS does not have to interpret `1:20 AM`. The acoustic wake model recognizes **Hey Jarvis**; changing `conversation.wake_word` alone does not change the acoustic model. During Jitai's speech, a new question requires the wake phrase. Natural speech-only barge-in needs acoustic echo cancellation and remains future work. The selected `qwen2.5:1.5b` model is a smaller speed experiment and receives short plain-speech instructions with a 160-token response cap. Switch back to `qwen3-safe:latest` in `config.yaml` if answer quality drops too far.

Phase 2 task, timer, alarm, and web tools are outside Phase 1. The Phase 1 registry exposes `get_local_time` to confirm tool calling. Direct current date and time questions use this local tool even when Ollama is unavailable.

## Manual Phase 1 check

Poem requests without a line count default to four lines.

1. Say "Hey Jarvis, what time is it?" Confirm wake detection, final transcript, spoken answer, then a second question without saying the wake phrase again.
2. Leave it idle for 15 minutes. Confirm it returns to wake-word mode and ignores a question until "Hey Jarvis" is said again.
3. During a long spoken answer, say "Hey Jarvis, stop". Confirm playback stops, the response is parked, and no transcript of Jitai's own answer appears. Then try "continue".
4. During a response, say "Hey Jarvis", then `stop`; say `continue` after the response stops. After three unrelated turns, confirm the parked response no longer resumes.
5. Pause after an answer in a quiet room. Confirm no empty transcript triggers a repeat prompt.
6. Stop Ollama and ask a non-clock question. Confirm a spoken local offline message and `[LLM offline]` in the console. Restart Ollama and ask again after the backoff interval.
7. Say `repeat`; confirm the previous completed answer is replayed without a new LLM request.
8. Have five short turns, restart the app, then ask about an earlier turn. Confirm the answer uses stored context.
9. Ask for a five-line poem. Confirm five printed lines and one continuous spoken passage without a long pause after each line.

The model downloader uses the [Moonshine Voice Python package](https://moonshine-voice.readthedocs.io/en/latest/using/downloading-models/) and its model catalog.
