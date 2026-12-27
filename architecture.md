# Voice Agent — Architecture (v4)

> Phase 2 implementation update (2026-10-17): SQLite-backed tasks, timers,
> alarms, and an optional user profile are connected to voice and text agents.
> Common organizer requests confirm the stored result. Alarms take priority
> over an ongoing answer, including after restart. Spoken text expands clock
> times and selected abbreviations before synthesis. The lower sections retain
> the original plan; Sections 3.6, 4.6, and 5.10 define the current profile
> and routine design for later phases.
>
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
| --- | --- | --- |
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
| --- | --- |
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
| --- | --- | --- |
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
- Timed task reminder: sound + TTS once; persists until the scheduler can announce it. An older task with only a time in its description has no scheduled reminder until `set_task_reminder` is called.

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

### 3.6 User profile and first-run conversation (implemented)

- `user_profile` is a single local SQLite record with optional `name` and `age`, an onboarding step, and update time. It is separate from rolling conversation memory, so the details survive pruning and restart.
- If onboarding is unfinished, the agent asks for a preferred name at startup, then an optional age. Each question accepts `skip`. An unrelated question is handled normally; the interview can resume on a later start. No field is inferred from an unrelated transcript.
- Explicit later changes such as "Call me Rahul" or "I'm 25 years old" replace the saved value. `get_user_profile` and `update_user_profile` expose the data to the LLM with schema validation. The prompt includes only fields the user supplied.
- Age is optional context. It never implies a routine, health need, or permission. If a cloud LLM endpoint is configured, profile fields included in requests go to that endpoint; storage stays on-device.
- The interview stays short. Daily schedules belong to a separate opt-in Phase 3 conversation.

### 3.7 Spoken text and tool truth (implemented)

- Keep the display transcript unchanged. Before TTS, render `12:30 AM` as natural words and spell selected initialisms such as `BSE` and `NSE`. This presentation transform does not change stored task or alarm text.
- Hold a partial LLM stream ending in a decimal point until the next token, so a price such as `2,585.54` is not split into two spoken sentences.
- Confirm an organizer action from the returned local tool result. An LLM statement alone is not evidence that an alarm, timer, or task exists.
- A newly created task with an explicit time stores a one-time `due_at` reminder. Legacy task descriptions with a time remain checklist text until the user supplies a new reminder time; task listing states this explicitly. This is distinct from recurring Phase 3 schedule items.

---

## 4. Phase 3 — Agent Manager + Modes

Implementation update (2026-10-23): `routines.py` now stores confirmed schedule items, guided setup drafts, and routine occurrences. Voice/text supervisors tick every ten seconds using deterministic rules, with DND/quiet-hours/availability gates, batched due-soon and bounded overdue task prompts. Wake occurrences create one alarm transactionally and support snoozing. Completion is user-reported; silence becomes unknown. Edits require confirmation and preserve past occurrences; removal disables future generation and cancels related alarms. Windows timezone data is a declared dependency. See the README for the exact supported speech grammar, acceptance checks, and limits. Older planned specifications below remain targets where they exceed that implementation.


Implementation status (2026-10-22): first milestone implemented in `manager.py`: persistent Normal/DND state, durable task/timer backlog, bounded catch-up batches, stale-task reconciliation, voice wake recovery, and local mode tools. Existing alarms override DND. Backlog delivery is acknowledged at speech queue time, not after completed playback. Recurring schedules, guided setup, occurrence logs, overdue follow-up caps, and configurable alarm importance remain planned; Phase 3 is not yet complete.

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
| --- | --- |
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

### 4.6 Timetable and essential routine creation (planned)

Two entry paths share one data model:

1. **Explicit plan:** user says "I work from 9 to 5 on weekdays" or edits a time directly. The assistant parses it into a proposed schedule item, reads back the time, days, timezone, and reminder behavior, then saves only after confirmation. Ambiguous AM/PM, overlapping work blocks, and unsupported dates require clarification.
2. **Guided setup:** with the user's agreement, ask one question at a time for usual wake time and days, then optional brushing, breakfast, lunch, dinner, work/study blocks, and bedtime. Offer "skip" for every item and a final spoken summary before enabling reminders. A default time can be suggested but is never silently saved.

Store explicit plans as `schedule_items` with local start/end times, day-of-week set, IANA timezone, effective dates, optional grace period, reminder policy, and source=`user`. Store each day's realization in `routine_occurrences` with a unique `(schedule_item_id, local_date)` key and status `planned | reminded | confirmed | skipped | unknown`. Timezone and daylight-saving changes are resolved when generating an occurrence; a work or sleep block may cross midnight. A one-off task remains a task; a repeating routine remains a schedule item. Do not create many one-shot alarms for a recurring plan.

**Wake-up example:** after the user confirms a 7:00 AM wake routine and enables sound, Phase 3 schedules a daily wake alert through the alarm channel. After the user-defined grace period, it may ask "Are you up? What time did you wake up?" at most once if the user is available. A stated time is stored as the reported wake time; a bare "yes" confirms waking but leaves the exact time unknown. "Not yet" offers a snooze; silence leaves status `unknown`. Ringing an alarm is never proof that the user woke up. Brushing and meal check-ins follow the same event model, but are silent by default until individually enabled.

The supervisor generates each occurrence once and uses the event priority queue. User-enabled wake alarms override DND; ordinary routine nudges obey DND, quiet hours, and a per-item cooldown. On restart, it reconciles missed occurrences without blasting stale prompts. User edits affect future occurrences; historical events stay intact for learning. Phase 3 provides deterministic reminder rules before any adaptive policy is enabled.

### 4.7 Phase 3 acceptance checks for routines (planned)

- Guided setup can skip every item, correct a mistaken time, and review the plan before saving.
- A weekday wake alert fires once on schedule after restart; weekend rules and cross-midnight blocks remain correct.
- A wake check-in records `confirmed` only after the user's answer. No answer remains `unknown`.
- DND and quiet hours suppress ordinary meal/brushing prompts; enabled wake alarms follow their override setting.
- Editing a recurring item does not duplicate today's occurrence or erase previous history.

---

## 5. Phase 4 — jitai-engine (JITAI Adaptive Intervention)

> Built **after** the Phase 1–3 demo. Separate algorithm + framework from scratch. Based on JITAI (Nahum-Shani et al., 2018) — 6 components: distal outcome, proximal outcome, decision points, intervention options, tailoring variables, decision rules — and HeartSteps V2 (Liao et al., UbiComp 2020), the production RL system for JITAIs.

### 5.1 Mapping

| JITAI component | Engine instance |
| --- | --- |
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
| --- | --- |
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

### 5.6 Bootstrap (learning from the approved timetable)

1. **Phase 3 setup:** the user confirms optional routine times and reminder behavior; the manager creates `schedule_items`. Phase 4 does not create a schedule from inferred habits.
2. **Observation period:** the engine reads `routine_occurrences` and confirmed responses under Phase 3's deterministic rules. Missing replies stay `unknown`.
3. **Confirmation loop:** if reported times repeatedly drift from a planned time, the engine may propose a change within burden limits. It updates the schedule only after the user confirms.

### 5.7 Hard rules (override bandit always)

| Rule | Constraint |
| --- | --- |
| R1 availability | unrelated conversation → a=0 (except past-due escalation) |
| R2 DND | a=0 for habit nudges; important alarms only |
| R3 burden cap | ≤3 interventions/h, ≤1/habit/window, 20-min cooldown after "stop" |
| R4 user vetoes | permanent suppression of named habit |
| R5 ceiling | automatic habit nudges never exceed a=2; check-ins and schedule changes need the user's enabled policy or confirmation |
| R6 exploration | no exploration during observation-only days; later sample only user-enabled actions within burden limits |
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

### 5.10 Timetable as JITAI input, not an automatic command (planned)

Phase 4 reads the user-approved schedule and Phase 3 occurrence log. Its state adds time until the next planned window, recent reported completions, uncertainty when no answer was given, the user's reminder preference, and current availability. It chooses whether to make an optional check-in inside an allowed window; it cannot move a work block, create a daily alarm, or intensify a reminder without the user's approval. The LLM may phrase a chosen check-in but cannot choose timing or assert that an activity happened.

Use the first days to collect baseline observations under Phase 3's fixed rules. Do not run forced exploration while the engine is observation-only. Later exploration applies only among actions the user enabled and within burden limits. Treat `unknown` separately from `skipped` and `confirmed`; otherwise sparse voice replies would teach the policy the wrong lesson. Evaluate against the deterministic Phase 3 baseline using confirmed outcomes, prompt burden, dismissals, and user edits, not only acceptance rate. A user preference or quiet-hours rule always overrides the learned policy.

---

## 6. Data Layer (SQLite)

```sql
tasktable(task_id INTEGER PK, description TEXT, due_time TEXT, created_ts TEXT, status TEXT)
timertable(timer_id INTEGER PK, label TEXT, fire_ts TEXT, created_ts TEXT)
alarmtable(alarm_id INTEGER PK, label TEXT, time_hhmm TEXT, important INTEGER, created_ts TEXT)
episodic_memory(turn_id INTEGER PK, role TEXT, content TEXT, ts TEXT)          -- rolling 5
memory_state(key TEXT PK, value TEXT)                                          -- parked response + expiry counter
user_profile(id INTEGER PK CHECK(id=1), name TEXT, age INTEGER, occupation TEXT,
             onboarding_step TEXT, updated_at TEXT)                           -- Phase 2, implemented
mode_state(mode TEXT, updated_ts TEXT)
schedule_items(id INTEGER PK, label TEXT, category TEXT, weekdays TEXT,
               local_start TEXT, local_end TEXT, timezone TEXT,
               effective_from TEXT, effective_until TEXT, grace_minutes INTEGER,
               reminder_policy TEXT, source TEXT, enabled INTEGER)            -- Phase 3, planned
routine_occurrences(id INTEGER PK, schedule_item_id INTEGER, local_date TEXT,
                    planned_at TEXT, prompted_at TEXT, reported_at TEXT,
                    status TEXT, UNIQUE(schedule_item_id, local_date))        -- Phase 3, planned
habit_windows(habit_id INTEGER PK, name TEXT, window_start TEXT, window_end TEXT, compliance_7d REAL, variance REAL)
habit_events(id INTEGER PK, habit_id INTEGER, ts TEXT)
user_preferences(id INTEGER PK, rule TEXT, source TEXT, ts TEXT)
interventions(id INTEGER PK, s_t TEXT, action INTEGER, pi REAL, reward REAL, ts TEXT)  -- Phase 4
posterior_state(id INTEGER PK, mu TEXT, sigma TEXT, updated_ts TEXT)                     -- Phase 4
event_backlog(id INTEGER PK, event_type TEXT, payload TEXT, ts TEXT, delivered INTEGER)
```

## 7. LLM Transport Contract

Phase 2 implementation note (2026-10-21): clear organizer requests use deterministic local tools; ambiguous hyphenated times require clarification before writing. Only offered tools may execute model calls, and mutation confirmations come from tool results. Ordinary conversation streams at sentence/phrase boundaries; tool-bearing turns buffer model planning text. Token delivery uses an asyncio queue fed by the network reader. Short final transcript additions before speech begins can extend an unfinished question; explicit new commands replace it. The microphone remains gated during playback with wake-word interruption, so this is not full duplex AEC. Personalized calorie targets are not implemented; calorie questions use a conservative clarification/resource path to avoid unreliable arithmetic from the small model. Phase 2 is ready for manual acceptance, with the README checklist as the acceptance gate before Phase 3.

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
| --- | --- | --- |
| LLM unreachable | connect/first-token timeout | local pre-recorded fallback; exponential backoff; device features unaffected |
| STT model crash | process exception | reinit model, log, continue |
| Audio stream hang | watchdog (no frames N s) | restart audio capture |
| Tool call malformed | schema validation fail | one repair prompt, else verbal fallback |
| SQLite locked | timeout on write | retry queue, serialize via lock |
| Power loss | — | SQLite WAL; tables re-armed on boot; `orphan_check` replays missed events |
