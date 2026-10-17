# Voice Agent — Architecture (v4)

> Phase 1 implementation update (2026-10-17): live speech now uses Faster-Whisper
> Small English STT with WebRTC VAD utterance boundaries, openWakeWord's acoustic
> `hey_jarvis` detector, and Moonshine TTS with `kokoro_af_heart`.
> STT is muted during playback to prevent acoustic self-interruption; wake-word
> detection remains active for barge-in. Clock answers are spoken as words.
> Poem requests are checked for line count and played as one TTS passage.
> Ordinary responses stream in phrase chunks with synthesis overlapped with playback.
> The current speed trial uses `qwen2.5:1.5b`; stop during playback uses wake then STT.
> Moonshine Tiny streaming STT remains an
> optional fallback; its partial transcripts are display-only.
> This replaces the Sherpa-ONNX/Silero/Piper runtime choices shown in the
> original design below. The later phase specifications remain a design plan.

**Project:** 24/7 realtime voice agent with proactive behavior engine
**Constraint:** LLM is a *remote* entity (cloud API or Ollama running on user's laptop/phone). Everything else — wake word, VAD, STT, TTS, agent_manager, jitai-engine, SQLite — runs on-device.

---

## 1. System Overview

### 1.1 Topology

```
┌─────────────────────────────────────────────────────────────┐
│  DEVICE (Raspberry Pi / phone / always-on box)               │
│                                                              │
│  ┌──────────────┐   ┌───────────────────────────────────┐   │
│  │ Audio Layer  │   │  Core Agent (Python, asyncio)     │   │
│  │ mic / speaker│──▶│                                   │   │
│  └──────────────┘   │  wakeword ─▶ vad ─▶ stt ─┐        │   │
│                     │  (sherpa)     (silero) (zipformer)│   │
│                     │                          │        │   │
│                     │  tts ◀── sentence chunk ◀┴─ llm   │   │
│                     │  (piper)   dispatcher    client   │   │
│                     │                          │        │   │
│                     │  ┌─────────────────────────────┐ │   │
│                     │  │ agent_manager (Phase 3)     │ │   │
│                     │  │ jitai_engine   (Phase 4)    │ │   │
│                     │  └──────────────┬──────────────┘ │   │
│                     │                 ▼                │   │
│                     │  SQLite (tasks/timers/alarms/    │   │
│                     │  memory/interventions/habits)    │   │
│                     └──────────────┬───────────────────┘   │
│                                    │                        │
│                     ┌──────────────▼───────────┐            │
│                     │ TUI (rich/textual) logger│            │
│                     └──────────────────────────┘            │
└────────────────────────────────────┬────────────────────────┘
                                     │ HTTPS / LAN (OpenAI-compatible API, streaming)
                              ┌──────▼───────┐
                              │  REMOTE LLM  │
                              │ qwen-3b      │
                              │ (cloud or    │
                              │  ollama on   │
                              │  laptop)     │
                              └──────────────┘
```

### 1.2 Stack

| Component | Model / Tool | Location |
|---|---|---|
| Wake word | sherpa-onnx keyword spotter ("hey jarvis") | device |
| VAD | Silero VAD | device |
| STT | sherpa-onnx streaming zipformer-en-20M (int8) | device |
| LLM | qwen-3b | **remote** (cloud or ollama) |
| TTS | Piper `en_US-lessac-low` | device |
| Storage | SQLite | device |
| LLM transport | OpenAI-compatible streaming API (HTTPS or LAN) | — |

### 1.3 Why LLM-remote changes the design

1. **Latency budget:** STT final → HTTP/stream open → first token. Target < 1.5 s on LAN, < 3 s cloud. Mitigations: keep-alive connection, HTTP/2, streaming tokens, TTS starts on first complete sentence.
2. **Tool calling over the wire:** tools are defined in the system prompt as JSON schemas (or native function-calling if the remote endpoint supports it — Ollama does for qwen models). The device executes tools; results are sent back as a `role=tool` message in the same conversation request.
3. **Network partition resilience (critical for a 24/7 agent):**
   - Device-side features (wake word, VAD, timers, alarms, agent_manager bookkeeping, jitai-engine logging) **must survive total LLM outage**. Time-based events keep firing; only conversational replies degrade.
   - On LLM failure: agent speaks a *local, pre-recorded* fallback line (no LLM needed to say "I'm offline right now"). Fall back to Piper synthesis of fixed strings — no LLM required.
   - Retry with exponential backoff; TUI shows `LLM: offline (retry in Ns)`.
4. **Memory context shipping:** episodic memory (last 5 turns) + system prompt + tool schemas are assembled **on-device** and sent with every request. The remote LLM is stateless — the device owns all state.
5. **Security:** API key stored in local config/env, never in logs; LAN mode uses mTLS or at minimum token header; all transcripts stay on device unless cloud mode is chosen.

---

## 2. Phase 1 — Core Voice Loop

### 2.1 Pipeline states

```
WAKEWORD_LISTEN ──(detect "hey jarvis")──▶ ACTIVE_VAD
ACTIVE_VAD ──(VAD speech start)──▶ STREAMING_STT
ACTIVE_VAD ──(15 min no activity)──▶ WAKEWORD_LISTEN
STREAMING_STT ──(VAD end + final transcript)──▶ LLM_TURN
LLM_TURN ──(streamed sentences)──▶ TTS_PLAYBACK
TTS_PLAYBACK ──(barge-in / stop word / end)──▶ ACTIVE_VAD
```

### 2.2 Components

**Wake word gate:** runs on a small always-on audio tap. On detection → switches full audio path to VAD/STT, optionally plays a short confirmation chime. 15-minute inactivity timer resets on any user speech, tool event, or timer/alarm.

**VAD (Silero):** detects speech start/end, drives STT start/stop, powers barge-in (speech during TTS playback → pause playback, route to new utterance).

**STT (streaming zipformer int8):** partial results shown in TUI; final transcript sent to LLM. Empty/gibberish/low-confidence → retry ask ("Could you repeat that?", max 2 retries).

**LLM client:**
- Builds request: system prompt (persona + tool schemas + rules) + episodic memory (5 turns) + current user text.
- Streams tokens; sentence-splitter emits complete sentences to TTS immediately (latency hiding).
- Parses tool-call JSON blocks mid-stream; on tool call: pause token stream, execute tool on-device, append result, resume.
- Timeouts: connect 5 s, first-token 8 s, inter-token 10 s.

**TTS (Piper):** synthesizes per-sentence chunks, streams to speaker. Buffer keeps last utterance for "repeat" requests (no LLM round-trip). Playback abort on barge-in/stop.

**TUI logger:** panels for wake-word state, VAD level, STT partial/final, LLM latency/tool decisions, TTS state, memory view, parked response.

### 2.3 Memory & stop semantics (episodic)

- Rolling buffer: last **5 turns** (user+agent), stored in SQLite `episodic_memory`, reloaded at boot.
- **Stop word:** "stop" → halt TTS, **park** current response. Parked response survives **2–3 turns**. User returns to topic → resume. User diverges for ≥3 turns → discard. Counter in `memory_state` table.

### 2.4 Error recovery (both sides can ask to repeat)

| Failure | Behavior |
|---|---|
| STT empty/gibberish | "Sorry, I didn't catch that — repeat?" (max 2) |
| STT mid-stream failure | drop partial, keep session, ask again |
| LLM timeout/offline | local pre-recorded fallback line; retry backoff; TUI flag |
| LLM tool-call malformed JSON | one repair attempt (re-ask), else verbal fallback |
| TTS empty/garbled audio | re-synthesize once; else "couldn't play it, want it as text?" |
| User says "repeat" | replay buffered last TTS (no LLM call) |

### 2.5 Phase 1 tests

1. Wake word → VAD activation → full turn → back to VAD.
2. 15-min inactivity → wake-word mode; activity resets timer.
3. Barge-in mid-TTS: playback pauses, new utterance wins.
4. Stop word mid-response → parked; resume within 2 turns; discard after 3 divergent turns.
5. STT gibberish → retry loop exactly 2 times then rephrase prompt.
6. LLM offline (kill endpoint) → local fallback spoken, TUI shows offline, agent recovers when endpoint returns.
7. "repeat" replays last TTS with zero LLM calls.
8. Boot with existing episodic memory → prior 5 turns injected in first request.

---

## 3. Phase 2 — Tool Manager + Hardening

### 3.1 Tool registry

Tools are Python functions + JSON schemas. The LLM client injects schemas into the system prompt; tool results return as `role=tool` messages. All calls serialized through one async lock (single-writer SQLite).

### 3.2 Tools

| # | Tool | Scenarios |
|---|---|---|
| 1 | `create_task(description)` | rambling user → LLM extracts concise description → verbal confirm with id |
| 2 | `list_task()` | empty table → agent says "no tasks", never raw empty |
| 3 | `update_task(task_id, new_desc)` | S1 fuzzy match via list → confirm → update; S2 direct id → validate exists; S3 ambiguous → read both, ask; S4 invalid id → clarify |
| 4 | `delete_task(task_id)` | S1 "I finished X" → match → delete; S2 direct; S3 no match → list closest; S4 empty table |
| 5 | `set_timer(duration, label?)` | concurrent timers allowed |
| 6 | `get_all_timers()` | with remaining time |
| 7 | `delete_timer()` | LIFO (stack); empty → "no timers" |
| 8 | `set_alarm(hh:mm, label?)` | past time → "did you mean tomorrow?" |
| 9 | `update_alarm(alarm_id, time?, label?)` | resolve via get_all_alarms when id omitted |
| 10 | `delete_alarm(alarm_id)` | validate + confirm |
| 11 | `get_all_alarms()` | — |
| 12 | `get_time()` | format per preference |
| 13 | `get_date_day_month()` | — |
| 14 | `search_web(query)` | results → LLM summary spoken; runs async, doesn't block VAD |

### 3.3 Completion behavior

- Timer expiry: sound + TTS label; queued if mid-turn.
- Alarm: sound + TTS, repeats every 30 s until "stop"/"dismiss" → `delete_alarm`.

### 3.4 Hardening (merged into Phase 2)

1. **Persistence:** SQLite; on boot re-arm timers/alarms (recalc remaining or fire missed).
2. **Config:** `config.yaml` — model paths, device, sample rates, memory size, timeouts, retry counts.
3. **Concurrency:** blocking tools (search_web) in executor; TUI "working…" state.
4. **24/7:** no shutdown command. Per-stage crash → catch, log, reinit model, verbal recovery. Watchdog restarts hung audio streams.
5. **Idempotency:** duplicate create in one session → LLM asks instead of duplicating.
6. **Tool call via LLM:** strict JSON schema validation on-device before execution.

### 3.5 Phase 2 tests

- Each tool S1–S4 path (scripted audio + direct unit tests on registry).
- Timer expiry mid-conversation → queued announcement.
- Alarm rings → "stop" → deleted; rings again at +30 s if not stopped.
- Reboot with active timer/alarm → re-armed or fired.
- Malformed tool JSON from LLM → repair once → fallback.
- search_web latency doesn't freeze VAD.
- Duplicate task creation caught.

---

## 4. Phase 3 — Agent Manager + Modes

### 4.1 Supervisor

Background loop (tick 10 s) watching all tables:

```
event detectors (due_soon | past_due | timer_expired | alarm_fired | missed_while_idle)
  → priority queue (alarm > timer > past_due > due_soon)
  → mode gate (Normal vs DND)
  → action router (speak-now | queue-for-end-of-turn | hold-for-backlog)
  → LLM prompt composer → phrase → TTS → tool resolution
```

**Full tool access:** supervisor uses the same registry as user-initiated turns (origin tag `[user]`/`[supervisor]` in logs). Prompts serialized via single lock.

### 4.2 Modes

| Mode | Behavior |
|---|---|
| **Normal** | fully proactive: past-due prompts, reminders, timer/alarm announcements fire automatically |
| **DND** | zero proactive LLM speech; events → silent backlog; LLM runs only on wake word; first post-wake turn includes backlog catch-up |

Switching: "do not disturb"/"go to sleep" ⇄ "wake up"/wake word. Tool: `set_mode`. Alarms (important) override DND (`alarms_override_dnd: true`).

### 4.3 Past-due flow

Detector → proactive prompt → "done" → `delete_task` | "move to 8" → `update_task` | "remind me later" → reschedule | no answer ×2 → snooze (default 30 min), then stop.

### 4.4 Anti-nag rules

Max 2 past-due prompts per task without response; `min_prompt_gap` 2 min; one proactive prompt at a time; during user turn → queue.

### 4.5 Phase 3 tests

- DND suppresses past-due prompt (backlog grows, nothing spoken).
- Wake word in DND → backlog catch-up spoken first.
- Important alarm in DND → fires anyway; non-important → backlog.
- Two past-due tasks same minute → single batched prompt.
- Supervisor-initiated `delete_task` resolves end-to-end.
- Restart → `orphan_check` replays missed events.
- Concurrent user turn + timer expiry → queue order respected.

---

## 5. Phase 4 — jitai-engine (JITAI Adaptive Intervention)

> Built **after** the Phase 1–3 demo. Separate algorithm + framework from scratch. Based on JITAI (Nahum-Shani et al., 2018) — 6 components: distal outcome, proximal outcome, decision points, intervention options, tailoring variables, decision rules — and HeartSteps V2 (Liao et al., UbiComp 2020), the production RL system for JITAIs.

### 5.1 Mapping

| JITAI component | Engine instance |
|---|---|
| Distal outcome | long-term routine adherence (brushing, bathing, meals, tasks) |
| Proximal outcome | did user act within 15–30 min of intervention? |
| Decision points | 5-min tick around learned habit windows + agent_manager events |
| Intervention options | 6-level action space (incl. **do nothing**) |
| Tailoring variables | state vector S_t (below) |
| Decision rule | contextual bandit + Thompson sampling + hard rules |

### 5.2 State vector S_t

```python
{
  # time
  hour_sin, hour_cos, day_of_week, is_weekend,
  # habit model (learned)
  mins_since_window_open,      # brushing window e.g. 07:00–07:30
  habit_compliance_7d,         # did it on schedule last 7 days
  habit_variance,              # spread of actual times
  # receptivity / availability
  in_conversation, agent_speaking, mode,
  recent_interventions_1h,     # dosage
  response_to_last_intervention,   # acted | acknowledged | ignored | said_stop
  minutes_since_user_speech,
  # engagement trend
  acceptance_rate_7d, acceptance_rate_30d,
  # schedule pressure
  tasks_due_next_60m,
}
```

**Availability gate:** mid-conversation on unrelated topic, DND (except important alarms) → only `a=0`.

### 5.3 Action space A

| a | Meaning |
|---|---|
| 0 | nothing (first-class default) |
| 1 | soft nudge |
| 2 | firm reminder w/ consequence framing |
| 3 | offer help / reduce friction |
| 4 | ask-first check-in |
| 5 | propose schedule change (asks confirmation) |

LLM **phrases**; engine **decides**. LLM never invents timing/intensity.

### 5.4 Core algorithm — HeartSteps-style bandit

1. **Reward model (Bayesian linear regression):**
   `R_t = g(S_t)ᵀα₀ + π_t·f(S_t)ᵀα₁ + (A_t − π_t)·f(S_t)ᵀβ + ε`
   Action-centering makes β̂ unbiased even if baseline g() is misspecified.
2. **Thompson sampling:** sample β̃ ~ N(μ,Σ); `π_t = clip(σ(f(S_t)ᵀβ̃), π_min, π_max)` — decision probability *and* exploration mechanism.
3. **Dosage control:** exponentially-decayed intervention count in last 3 h scales π down (anti-habituation).
4. **Reward R_t** (measured 15–30 min later): acted +1, acknowledged +0.3, ignored −0.3, "stop"/dismissed −1. `a=0` rewards whether the habit happened anyway → teaches silence when unnecessary.
5. **Nightly update:** closed-form posterior update at 3 AM over the day's (S, A, π, R).
6. **Cold start:** days 1–3 observation only; hand-set population priors; per-user posterior takes over.

### 5.5 Habit learner (the "constantly teaches the agent" loop)

1. Every habit completion → `habit_events(habit_id, ts)`.
2. Window inference: kernel density over last 30 days → window = μ ± 1.5σ.
3. Day-type patterns (weekday/weekend; later k-means day clustering).
4. Compliance tracking: high compliance + low variance → phase out reminders (engine learns silence); low compliance → escalate options over time.
5. Speech-extracted preferences ("always shower after gym", "no lunch reminders Sunday") → `user_preferences`, **veto power** over the bandit.

### 5.6 Bootstrap (schedule creation: brushing, bathing, meals)

1. **Onboarding interview:** engine asks LLM to interview user → seeds `habit_windows`.
2. **Week 1 inference mode:** no nudges; engine observes and corrects priors.
3. **Confirmation loop:** inferred time drifts >30 min → `a=5` proposal: "You've been eating around 9:15 — update schedule?" → yes = table update.

### 5.7 Hard rules (override bandit always)

| Rule | Constraint |
|---|---|
| R1 availability | unrelated conversation → a=0 (except past-due escalation) |
| R2 DND | a=0 for habit nudges; important alarms only |
| R3 burden cap | ≤3 interventions/h, ≤1/habit/window, 20-min cooldown after "stop" |
| R4 user vetoes | permanent suppression of named habit |
| R5 ceiling | habits never exceed a=2 |
| R6 exploration | first 14 days: 20% forced exploration |
| R7 explainability | every intervention logged: S_t, β̃ sample, π_t, action, later reward — TUI "JITAI" panel shows *why* |
| R8 quiet hours | no habit interventions 22:00–06:00 |

### 5.8 Integration

```
agent_manager events ─▶ policy_gate (R1–R8, availability, dosage)
                     ─▶ bandit samples ─▶ if a>0: prompt composer → LLM phrasing → TTS
user response ─▶ reward_tracker (deferred 15–30 min) ─▶ nightly posterior update
```

Phases 1–3 flows unchanged; engine owns proactive timing/intensity. Runs fully on-device (numpy closed-form updates — no remote dependency, survives network partition).

### 5.9 Phase 4 build order + tests

**Build:** W1 event log + state builder + TUI (observe-only) → W2 habit learner + onboarding → W3 bandit in **shadow mode** (logs decisions, acts on nothing) → W4 enable a=1 for one habit → W5 full space + nightly updates → W6 evaluation vs rule-based baseline.

**Tests:**
1. Shadow mode: logged π vs action distribution sane; no speech emitted.
2. Onboarding → seeded windows; week-1 inference corrects drift.
3. Drift >30 min → a=5 proposal; "yes" updates table.
4. High compliance habit → intervention rate trends to ~0 (engine learns silence).
5. "stop" → 20-min cooldown enforced (R3).
6. DND → all habit actions forced 0; quiet hours R8 enforced.
7. Reward pipeline: acted/ignored/stop map to +1/−0.3/−1 and reach nightly update.
8. Posterior converges on synthetic 30-day acceptance data.
9. Cold start: first 3 days zero interventions.
10. Bandit survives LLM outage (falls back to a=0 + local phrasing or silence).

---

## 6. Data Layer (SQLite)

```sql
tasktable(task_id INTEGER PK, description TEXT, due_time TEXT, created_ts TEXT, status TEXT)
timertable(timer_id INTEGER PK, label TEXT, fire_ts TEXT, created_ts TEXT)
alarmtable(alarm_id INTEGER PK, label TEXT, time_hhmm TEXT, important INTEGER, created_ts TEXT)
episodic_memory(turn_id INTEGER PK, role TEXT, content TEXT, ts TEXT)          -- rolling 5
memory_state(key TEXT PK, value TEXT)                                          -- parked response + expiry counter
mode_state(mode TEXT, updated_ts TEXT)
habit_windows(habit_id INTEGER PK, name TEXT, window_start TEXT, window_end TEXT, compliance_7d REAL, variance REAL)
habit_events(id INTEGER PK, habit_id INTEGER, ts TEXT)
user_preferences(id INTEGER PK, rule TEXT, source TEXT, ts TEXT)
interventions(id INTEGER PK, s_t TEXT, action INTEGER, pi REAL, reward REAL, ts TEXT)  -- Phase 4
posterior_state(id INTEGER PK, mu TEXT, sigma TEXT, updated_ts TEXT)                     -- Phase 4
event_backlog(id INTEGER PK, event_type TEXT, payload TEXT, ts TEXT, delivered INTEGER)
```

## 7. LLM Transport Contract

- **Endpoint config:** `llm: { provider: openai|ollama, base_url, api_key_env, model: qwen-3b, timeout: {...} }`
- **Request:** system prompt (persona, tool schemas, rules R1–R8 summary, mode) + episodic memory + tool results; `stream: true`.
- **Tool calling:** native function-calling if supported, else JSON-in-prompt with on-device schema validation and one repair retry.
- **No state on remote:** every request carries full context; device owns memory.

## 8. Config (`config.yaml`)

```yaml
audio: { sample_rate: 16000, device: "default" }
wake_word: { model_path: ..., keyword: "hey jarvis", timeout_minutes: 15 }
stt: { model_path: ... }   # zipformer-en-20M int8
tts: { model_path: ..., speaker: "en_US-lessac-low" }
llm: { provider: ollama, base_url: "http://192.168.1.5:11434/v1", model: "qwen3:3b", connect_timeout_s: 5, first_token_timeout_s: 8 }
memory: { turns: 5, parked_turn_limit: 3 }
agent_manager: { tick_seconds: 10, due_soon_window_min: 15, past_due_prompt_limit: 2, snooze_interval_min: 30, min_prompt_gap_sec: 120, alarms_override_dnd: true }
jitai: { tick_seconds: 300, quiet_hours: [22, 6], dosage_decay_h: 3, exploration_days: 14, shadow_mode: true }
```

## 9. Failure & Recovery Matrix (24/7)

| Failure | Detection | Recovery |
|---|---|---|
| LLM unreachable | connect/first-token timeout | local pre-recorded fallback; exponential backoff; device features unaffected |
| STT model crash | process exception | reinit model, log, continue |
| Audio stream hang | watchdog (no frames N s) | restart audio capture |
| Tool call malformed | schema validation fail | one repair prompt, else verbal fallback |
| SQLite locked | timeout on write | retry queue, serialize via lock |
| Power loss | — | SQLite WAL; tables re-armed on boot; `orphan_check` replays missed events |
