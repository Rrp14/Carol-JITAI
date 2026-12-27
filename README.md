# JITAI Voice

Phase 2 of a local voice agent. Microphone capture, speech recognition, wake phrase detection, speech synthesis, conversation memory, tasks, timers, alarms, and tool execution run on this device. Conversation requests go to an OpenAI-compatible LLM endpoint such as Ollama; web searches contact public search services when requested.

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
| WebRTC voice activity detection and acoustic echo cancellation | `uv sync` Python packages (`webrtcvad-wheels`, `echoff`) | `.venv/`; no separate model file |
| Qwen 2.5 1.5B LLM | `ollama pull` | Ollama's own model store |

Moonshine Tiny streaming STT is optional. To download it too, run `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_phase1.ps1 -IncludeMoonshineStt`. For a remote OpenAI-compatible LLM, pass `-SkipOllama` and set `llm.base_url`, `llm.model`, and any required `llm.api_key_env` in `config.yaml`. To pull a different Ollama model, pass `-OllamaModel 'model:tag'` and set the same value in `config.yaml`. Ollama manages its own model store; its files are not copied into this project's `models/` folder.

The example config also enables an optional Groq fallback. The app tries the configured local LLM first and uses Groq when the local request cannot connect, times out, or returns a temporary server/resource error. It does not fail over on invalid requests, missing models, or authentication/configuration errors. After a local failure, it uses Groq for 60 seconds before probing the local endpoint again. Failover only happens before streamed content or tool-call data has begun, so partial output from two providers is never combined. Both providers receive the same conversation messages and JSON tool schemas. Groq requests omit Ollama's `think` option.

Create a Groq API key in the Groq console and set it in the environment before starting the app. On Windows PowerShell, use `$env:GROQ_API_KEY = 'your-key'`; on Raspberry Pi OS/Linux, use `export GROQ_API_KEY='your-key'`. The key is read at app startup and is not stored in `config.yaml`. The model ID in `config.yaml` must be available to your Groq account. If the key is unset, local Ollama still works, and the terminal logs that the fallback key is missing if local inference fails. Groq sends request text and conversation context to its hosted API.

If speech is garbled, run `uv run python scripts/record_microphone.py`, say "Hey Jarvis, what time is it?" during the five-second capture, and listen to `data/mic-check.wav`. The script prints audio levels, wake detection, and the transcript. The app exposes JSON tool schemas to the configured LLM endpoint.

## Run

- `uv run jitai-voice --voice` starts the always-listening voice loop. Say **"Hey Jarvis"**, then your question. A brief pause after the wake phrase gives the recognizer time to clear the wake utterance. To interrupt Jitai while it is speaking, say **"Hey Jarvis"** again, then say a new question or **"stop"**. The stop command needs the wake phrase during playback because STT is muted against echo.
- `uv run jitai-voice` starts a text bridge using the same LLM, tools, and SQLite memory. Type `exit` to quit.
- `uv run python scripts/smoke_voice.py` runs a synthetic TTS to wake detector to Whisper STT check without a microphone.
- `uv run python scripts/check_llm.py` checks LLM reachability and a native `get_local_time` tool call.

On the first start with an empty profile, Jitai asks what to call you, then asks for an optional age. You can say `skip` to either question. The answers are saved separately from conversation history in `data/jitai.sqlite3`; onboarding does not repeat after it is completed. Say "Call me Rahul", "I'm 25 years old", or "What do you know about me?" to update or check these details later. Say "Forget my name", "Forget my age", or "Forget my profile" to remove saved fields. With a cloud LLM endpoint, saved details used in the prompt are sent to that endpoint.

The voice commands `stop`, `continue`/`resume`/`go on`, and `repeat` are handled locally. `stop` parks the current response. `continue` replays it within the next two unrelated turns; after a third, it is discarded. `repeat` replays the last completed answer without a new LLM call. Five recent user/assistant turns are stored in `data/jitai.sqlite3` and loaded on restart.

Say "Take my profile details" to restart the interview. You can give several facts together, such as "My name is Rahul, I am 21 years old, and I am a final year engineering student." Explicit corrections update the saved fields and survive restart; volunteered work or study details are optional. Profile writes log `[tool: update_user_profile]`. A startup profile prompt interrupted by an alarm resumes after dismissal.

## Phase 1 implementation

The realtime loop uses `asyncio`, openWakeWord's acoustic `hey_jarvis` detector, WebRTC VAD for utterance boundaries, Faster-Whisper Small English for final transcription, and Moonshine TTS with `kokoro_af_heart` at 0.95 speaking speed. While idle, only the acoustic wake detector processes microphone audio. After wake detection, Whisper transcribes each completed utterance. It runs with CPU int8 inference, leaving GPU memory for Ollama. `speech.whisper_model: base.en` uses less RAM and decodes faster at some accuracy cost. Moonshine Tiny remains an optional `stt_provider: moonshine`; its partial transcripts are display-only. Set `conversation.wake_stt_fallback: true` only with Moonshine to also detect the wake phrase in final transcripts. Ordinary answers send sentences or longer natural phrases to TTS as the LLM streams them. The next chunk is synthesized while the current chunk plays. Requests for a specific number of poem lines check that count and send the full poem as one TTS passage, avoiding a new synthesis delay after every line. On Windows, `audio.aec_enabled: true` uses Echoff to align WASAPI system-output loopback with the microphone and WebRTC AEC3 to reduce speaker echo before wake detection and STT. It keeps capture running during playback so wake-word barge-in remains available. AEC does not identify which nearby person is speaking; the wake phrase is still the room-attention gate. If the AEC device path is unavailable, the app logs the reason and falls back to raw microphone capture. Set `audio.aec_enabled: false` to return to the original path. `audio.aec_delay_ms` is the WebRTC render-to-capture delay hint (default 50 ms); only tune it after comparing raw and cleaned microphone audio. No microphone or loopback recordings are saved by the agent. Console logs show wake status, final transcripts, interruptions, and offline state. A richer dashboard is future work.

The Kokoro voice sample is `data/voice-sample.wav`; voice quality still needs listening tests. Change `speech.tts_speed` within 0.5 to 1.5 to tune pacing. TTS receives spoken versions of clock times such as `12:30 AM`, and spells selected abbreviations such as `BSE` and `NSE`; printed text and saved data remain unchanged. The acoustic wake model recognizes **Hey Jarvis**; changing `conversation.wake_word` alone does not change the acoustic model. During Jitai's speech, a new question requires the wake phrase. Natural speech-only barge-in needs acoustic echo cancellation and remains future work. The selected `qwen2.5:1.5b` model is a smaller speed experiment and receives short plain-speech instructions with a 160-token response cap. Switch back to `qwen3-safe:latest` in `config.yaml` if answer quality drops too far.

## Phase 2 organizer and search

The LLM can call `create_task`, `list_task`, `update_task`, `delete_task`, `set_timer`, `get_all_timers`, `delete_timer`, `set_alarm`, `get_all_alarms`, `update_alarm`, `delete_alarm`, `get_time`, `get_date_day_month`, and `search_web`. The earlier `get_local_time` tool remains available. Arguments are validated against the exposed schemas before execution, and tool calls are serialized. A repeated task description returns the existing ID. Fuzzy task changes ask for the numeric ID before changing or deleting anything.

Tasks, timers, and alarms are stored in `data/jitai.sqlite3`. Clear spoken create/list/cancel requests run directly through local tools, so their confirmations reflect what was actually saved. A newly created task with an explicit time gets a one-time reminder; tasks without a due time are listed as "no reminder scheduled." Existing tasks created before this change keep their descriptions but have no alert attached. Timers survive restart and announce once when due, including ones missed while the app was closed. Alarms use local 24-hour time internally, accept spoken AM/PM, ask before scheduling a time that has passed today, and repeat every 30 seconds after firing until dismissed. A due alarm takes priority over an ongoing answer and is rearmed after restart. When it rings, say "stop" or "dismiss"; "Hey Jarvis, stop" also works. `delete_timer` cancels the newest active timer. Search uses the [`ddgs` metasearch package](https://github.com/deedy5/ddgs), needs an internet connection, and runs off the microphone event loop. Explicit web search requests call the search tool before the LLM summarizes the results.

Recurring timetables and daily check-ins are designed in [architecture.md](architecture.md) for Phases 3 and 4. They are not active yet; task reminders and alarms are one-time alerts.

Try these spoken requests: "Add a task to buy milk", "What are my tasks?", "I finished buying milk", "Set a timer for two minutes called tea", "How much time is left?", "Set an alarm for seven thirty tomorrow morning", and "Search the web for today's space news". For exact task updates or deletions, say the task ID shown by `list_task` if the name is ambiguous.

## Manual Phase 2 check

Phase 2 implementation is ready for user acceptance. The small Ollama model remains configured; model quality and microphone timing still need the live checks below. Windows microphone capture now includes an optional full-duplex WebRTC AEC path with raw-microphone fallback. Recurring workflows and the JITAI policy remain Phase 3/4 work.

1. Add the same task twice, list tasks, then complete it. Confirm one task ID and no duplicate.
2. Create two timers and cancel one. Confirm the newest active timer is removed and the other announces once when due.
3. Set an alarm for a near future time, restart the app, and confirm it rings with a sound and spoken label. Say "Hey Jarvis, stop" and confirm it does not ring again.
4. Ask for an alarm time that already passed today. Confirm it asks about tomorrow and creates nothing until clarified.
5. Ask a question needing current web information. Confirm a search tool log appears and the answer names a source.
6. Give an ambiguous task description or invalid ID. Confirm Jitai asks for a numeric ID rather than changing the wrong task.
7. Immediately after Jitai finishes speaking, start a new sentence. Confirm its first words appear in the `You:` transcript. Also check that Jitai's previous answer is not transcribed as a new request.
8. On first launch with no saved profile, answer the name question, say `skip` for age, restart, and confirm onboarding does not repeat. Ask "What do you know about me?" and correct the name with "Call me ...".
9. Ask Jitai to read a sentence containing `BSE`, `NSE`, and `12:30 AM`. Confirm the letters and time are spoken clearly and that a decimal number stays in one spoken phrase.
10. Ask about today's Indian stock market and a current share price. Confirm `[tool: search_web]` appears for both; the price answer must not invent a live quote from search snippets.
11. While an alarm rings, say "Jarvis stop" or "stop the alarm" after its spoken alert. Confirm the alarm is dismissed and does not repeat. The alert itself should no longer trigger `[wake barge-in]`.
12. Create a task for a few minutes ahead, list it, and confirm a reminder time is shown. Restart before it is due and confirm the task reminder plays once. List the older "read book at 2 p.m." task and confirm it says "no reminder scheduled."
13. Say "Set a reminder for task 1 at 3 PM today" using a future time. Confirm `[tool: set_task_reminder]` appears and listing tasks shows the new reminder. Try a past time and confirm nothing is scheduled.
14. Replay a compound profile answer and a correction, restart, then ask "What do you know about me?" Confirm the corrected name, age, and studies persist.
15. Try "Please delete task 1", "Delete task1 read book", and "Remove this task from my task list". Each successful change must log `[tool: delete_task]` and disappear from the next list. With multiple tasks, a pronoun must ask for an ID; answer "number two" to select it. "Don't delete task 1" must preserve it.
16. Try "Set a task for sleeping at [future time] tomorrow" and "I told you to create a new task for sleeping at [same time] tomorrow". Confirm one saved task with a reminder. "Are you done?" must report the stored result.
17. Say "Create a task for 2-5 PM tomorrow to sleep". It must ask for an exact time and create nothing. Repeat the complete request with "two oh five PM tomorrow" and confirm 02:05 PM in the list. Invalid "2:75 PM" must also create nothing. A bare time correction asks for the ID and full time; use "Set a reminder for task [ID] at 2:05 PM tomorrow".
18. After a task result say "Nice", then ask an unrelated question. It must not announce a new saved task. Check the list to verify no extra record.
19. Ask a general question and add a short fragment before Jitai starts speaking. When generation is still running, the fragment should join the unfinished question. A new command such as "set a timer" must replace it instead. During playback, use "Hey Jarvis" to interrupt.
20. Replay the calorie conversation, including "half a kg" and "search web about this and find out". It must not use percentages of body weight as daily calorie intake. The search should target the NIDDK Body Weight Planner and print source links. This is a resource referral, not a personalized diet calculator. See [NIDDK's planner](https://www.niddk.nih.gov/health-information/weight-management/body-weight-planner).

Automated transcript regression checks use a separate temporary SQLite file and no microphone or LLM service: `uv run python -m unittest discover -s tests -v`.

## Phase 3 progress: persistent modes and backlog

Latency update: the default Ollama `localhost:11434` endpoint is normalized to `127.0.0.1:11434` in the client to avoid a measured Windows IPv6 fallback delay. On this machine the native HTTP comparison was 2.31 seconds through localhost versus 0.39 seconds through IPv4; after the fix, two conversation-client runs produced first output in 0.33 and 0.14 seconds. These are warm model measurements, not full microphone-to-speaker latency. Other hosts, ports, and explicit IPv6 addresses are preserved. Whisper keeps `small.en` and beam width 2, but uses temperature 0 only to avoid repeated temperature-fallback decodes. Optional `speech.whisper_beam_size: 1` can trade recognition accuracy for speed; it is not enabled by default. The first spoken clause can queue before a long sentence finishes. Confirm STT accuracy and natural speech timing with your microphone after restart.

Conversation flow fixes (2026-10-22): "cancel all my tasks" deletes the saved tasks directly; "delete task 1 and task 2" handles both IDs in one transaction. If any requested ID is missing, neither is deleted. Explicit negation preserves tasks. Short acknowledgements run locally, and unrelated conversation no longer inherits organizer schemas from the preceding task command. The shorter conversation prompt reduces input work for the small model. Console latency lines separate STT decode, LLM first delta, and TTS synthesis; these do not include microphone endpointing or speaker playback time. Confirm the live changes with the two delete variants, "thank you", and an unrelated question immediately after a task command.

The first Phase 3 milestone adds `set_mode`, `get_mode`, and `get_backlog`. Say "do not disturb" or "go to sleep" to hold task and timer announcements. Alarms still ring. Say "Hey Jarvis" to return to normal mode and hear held events, or use "wake up" in the text shell. "Current mode" reads the mode; "check backlog" reads up to five held events. More events remain available for the next batch. DND survives restart and suppresses the startup profile prompt. Catch-up is marked delivered when queued for speech; a crash or interruption before playback completes can still lose that spoken batch.

Manual checks for this milestone:

1. Set a 15-second timer, say "do not disturb", and wait. Confirm no timer speech. Say "Hey Jarvis" and confirm one catch-up, then "check backlog" should report none.
2. Repeat but restart while DND is on. Confirm it stays quiet until wake and still reports the held timer.
3. Schedule an alarm a minute ahead, then enable DND. Confirm the alarm rings and can be dismissed.
4. Hold a due task in DND, delete or reschedule it in the text shell, then request catch-up. Confirm the old event is omitted.
5. Ask an ordinary question without waking while DND is on. Confirm no model response; wake it and repeat.

Phase 3 now includes recurring plans, guided setup, occurrence history, and bounded task follow-ups. See the acceptance checklist below. Phase 4 learning is not enabled.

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


## Phase 3 routine and supervisor acceptance

Routines use Asia/Kolkata time and daily, weekdays, or weekends. Nothing is inferred from your age or profile. Say `set up my routine` for optional wake, brushing, meals, work/study, and bedtime questions. Every item accepts `skip`; each proposed item requires `confirm routine` before saving. Defaults are silent except a confirmed wake routine, which enables its alarm. Say `cancel routine setup` to stop the interview; already confirmed items remain.

Explicit examples:

- `Add routine lunch at one PM daily remind me`, then `confirm routine`.
- `Add routine study at nine AM to five PM weekdays`, then `confirm routine` (silent block).
- `List my routine`, `change routine 1 to two PM`, `confirm routine`, `remove routine 1`.
- `Routine history`, `occurrence 1 done at seven fifteen AM`, `occurrence 1 skipped`.
- `Snooze occurrence 1 for 10 minutes` for a wake alert; `snooze task 1` defaults to thirty minutes.

Regular check-ins obey DND, 22:00?06:00 quiet hours, a two-minute shared prompt gap, and conversation availability. Wake alerts use the existing alarm channel and override DND. Routine events older than thirty minutes become unknown instead of generating stale prompts. Silence and alarm dismissal never mean confirmed completion. Bare `yes` or `done` answers a single recent routine check-in; use the occurrence ID when several were announced. Wake check-ins wait fifteen minutes. Due-soon task notices run once in the fifteen-minute window; overdue follow-ups run at most twice after the initial reminder, two minutes apart, then stop. Snoozing explicitly schedules a new reminder. No adaptive JITAI learning runs yet.

Checks:

1. Skip every guided item; confirm no routines were created. Restart halfway through another setup and continue.
2. Propose lunch without confirming; list and confirm it is absent. Confirm, restart, and verify it persists.
3. Schedule a reminder a few minutes ahead with `remind me`. Wait outside conversation; confirm one announcement. Reply using the occurrence ID, then check history.
4. Ignore a check-in for thirty minutes; history should become unknown. Report a completion without a time; the exact time must stay unknown.
5. Add a weekday waking routine shortly ahead. Restart, enter DND, confirm the alarm rings. Dismiss it; history must not say confirmed. Test occurrence snooze and an explicit completion report separately.
6. Try an overnight block, a weekend plan, an overlapping block, and an ambiguous time. Ambiguous times and overlaps must not save silently.
7. Change a routine time, decline/cancel the proposal, and verify the old time remains. Confirm a later edit; verify old occurrence history remains. Remove the routine and confirm its wake alert is cancelled.
8. Leave two due tasks unanswered. Confirm batched follow-ups stop after two and respect DND. `Finished task 1` completes it; `snooze task 2` schedules a new reminder.
9. Repeat normal voice conversation and timer tests to check latency. The supervisor uses local rules and does not invoke an LLM on its ten-second tick.

Current limits: individual guided items are confirmed separately; only the three day groups above and time-only routine edits are supported in speech. Historical labels reflect the current routine label. Delivery is recorded when queued for speech, so interruption or a crash can lose that spoken announcement. Live audio, long-running restart behavior, and routine timing still need user acceptance testing.

Conversation interruption update (2026-11-14): a transcript arriving while an LLM answer or its TTS is still running is held for the next turn instead of cancelling the answer. `Hey Jarvis` remains the barge-in trigger during playback; an explicit stop parks the current answer and drops queued follow-ups. Ordinary questions containing the phrase "what to do" no longer load task tools. To verify, ask for advice, say "thank you" before it finishes, and confirm the answer completes before the thanks response. While it speaks, say `Hey Jarvis, what time is it?` and confirm that deliberate barge-in still works. Task follow-up: `Cancel the task; I have finished it` should target the sole task, or ask which ID when several remain.
