# Contact-Center Voice AI Agent (OpenAI Realtime API, Python)

A local, runnable prototype of a contact-center voice agent. It handles one workflow end to end: **look up a customer booking, reschedule it, and hand the call to a human with full context when needed.**

The focus is the engineering around the model, not the prompt: an explicit call state machine, barge-in with correct truncation, a telephony audio adapter (8 kHz PCM / G.711 mu-law to 24 kHz PCM16), validated and idempotent tool execution, per-turn latency telemetry, fault injection, and an automated eval suite that runs without an API key.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 1. Run the eval suite (no API key, no network)
python -m pytest -q

# 2. Run the live demo
cp .env.example .env          # then set OPENAI_API_KEY
python -m uvicorn src.server:app --port 8000
# open http://127.0.0.1:8000 in Chrome or Edge, use headphones, click "Start call"
```

Demo script for the browser: say "BK-1001", then the phone number ending "123 4567", then ask to move to "the 15th of December at 10". Watch `/api/bookings` change. Then try the fault toggles (tool timeout, 503 count, drop model socket) and ask for "a human".

CLI harness (acts as a phone line, streams a WAV or silence at real-time pace):

```bash
python -m src.harness --seconds 25                       # silence: check-in, then clean hangup
python -m src.harness --wav caller.wav --codec ulaw --out agent.wav
python -m src.harness --wav caller.wav --fault-tool-timeout
```

## Architecture

```mermaid
flowchart LR
    subgraph Caller side
        B[Browser page or CLI harness<br/>8 kHz PCM16 / mu-law]
    end
    subgraph Server [FastAPI process]
        WS[server.py<br/>WebSocket bridge]
        CC[realtime/client.py<br/>CallController]
        SM[state/session.py<br/>state machine + ledger]
        AU[audio/codec.py<br/>resample, frame, playback buffer]
        TE[tools/executor.py<br/>validate, timeout, retry, idempotency]
        TM[telemetry/metrics.py<br/>JSON logs, turn latency]
    end
    BK[(booking_service.py<br/>mock CRM)]
    HO[(mock CCaaS<br/>handoff sink)]
    OA[OpenAI Realtime API<br/>24 kHz PCM16]

    B <-->|binary audio + JSON events| WS
    WS <--> CC
    CC <-->|WebSocket events| OA
    CC --- SM
    CC --- AU
    CC --- TM
    CC --> TE
    TE --> BK
    TE --> HO
```

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Typed settings: model, timeouts, buffer bounds, fault-injection flags. Loaded from env or `.env`. |
| `src/state/session.py` | `CallState` enum, the table of valid transitions, turn history, verification status, tool audit trail, and the idempotency ledger. |
| `src/audio/codec.py` | G.711 mu-law tables, streaming 8 kHz to 24 kHz FIR resamplers, 20 ms framer, and the bounded, paced `PlaybackBuffer`. |
| `src/realtime/client.py` | `CallController`: Realtime event loop, turn-taking, barge-in, silence handling, tool round trips, handoff, disconnect fallback. Also the real WebSocket transport. |
| `src/tools/executor.py` | Pydantic argument models, state guards, timeout and retry wrapper, idempotency enforcement, handoff payload builder. |
| `src/tools/booking_service.py` | Deterministic in-memory booking backend and CCaaS handoff sink, with fault injection. |
| `src/telemetry/metrics.py` | One JSON object per log line, plus per-turn latency records. |
| `src/server.py`, `static/index.html` | FastAPI WebSocket bridge and a minimal browser client (mic, speaker, fault toggles, live event log). |
| `src/harness.py` | CLI telephony client for scripted audio runs. |
| `tests/` | 38 tests: codec DSP, state machine, tools, and full call evaluations against a scripted Realtime transport. |

## Call state machine

```mermaid
stateDiagram-v2
    [*] --> INITIALIZING
    INITIALIZING --> LISTENING: session.updated
    LISTENING --> THINKING: speech_stopped / agent starts a turn
    THINKING --> SPEAKING: first audio delta
    THINKING --> TOOL_RUNNING: function call
    THINKING --> LISTENING: response ended with no audio / caller resumed
    SPEAKING --> LISTENING: playback complete / barge-in
    SPEAKING --> TOOL_RUNNING: function call after spoken preamble
    TOOL_RUNNING --> THINKING: tool output sent
    TOOL_RUNNING --> HANDOFF: handoff_to_human
    LISTENING --> HANDOFF: model connection lost
    HANDOFF --> ENDED: closing message played
    LISTENING --> ENDED: hangup / silence timeout
    ENDED --> [*]
```

Every live state can also go to `ENDED` (hangup, disconnect). Anything not in the table raises `InvalidTransition`, which is logged and never silently accepted.

## How the control and audio flow works

**Normal turn**

1. The browser sends 20 ms frames of 8 kHz audio. `InboundPipeline` decodes mu-law if needed, upsamples to 24 kHz, and the frames go through a bounded queue to `input_audio_buffer.append`.
2. Server VAD emits `speech_stopped`. The controller stamps `speech_end`, moves `LISTENING -> THINKING`.
3. The first `response.output_audio.delta` stamps `first_audio` and moves `THINKING -> SPEAKING`. Audio is downsampled to 8 kHz, cut into 20 ms frames and queued in the `PlaybackBuffer`.
4. The playback loop releases frames at real-time pace plus a 100 ms lead.
5. After `response.done` and once the last frame has played out, `SPEAKING -> LISTENING`, the turn record is emitted and the silence timer starts.

**Barge-in**

1. `input_audio_buffer.speech_started` arrives while audio is playing.
2. The controller reads how many milliseconds of the current item the caller heard, then flushes the playback buffer. Nothing more leaves the server.
3. It sends `clear` to the client (drops the client's small lead), `response.cancel` to stop generation, and `conversation.item.truncate` with `audio_end_ms` so the model's memory matches what was audible.
4. The interruption is written to the turn record (`played_ms`, `dropped_ms`), the state returns to `LISTENING`, and late deltas from the cancelled response are ignored.

**Tool call with retry and idempotency**

1. `response.function_call_arguments.done` moves the call to `TOOL_RUNNING`. The tool runs in its own task so the event loop keeps handling barge-in and disconnects.
2. The executor validates arguments with Pydantic. Invalid input is returned to the model as `validation_error` and never reaches a backend.
3. `reschedule_booking` is refused with `not_verified` unless `lookup_booking` succeeded for the same reference in this call.
4. The backend call runs under `asyncio.wait_for` with bounded retries and exponential backoff. Only timeouts and 503s are retried, business errors are not.
5. Mutations go through the ledger keyed by `(session_id, idempotency_key)`. A repeated or concurrent duplicate gets the first result back with `cached: true`. Transient failures are not cached, so a later retry with the same key really retries.
6. The result is sent as `function_call_output`, followed by `response.create`. If every attempt failed, that `response.create` forces a fixed spoken fallback, so the caller always hears a predictable sentence.

**Warm handoff**: the executor builds the payload (`session_id`, `verification_status`, `attempted_tool_calls`, `issue_summary`, `recent_turns`, `collected_fields`), emits it to the mock CCaaS sink, the agent speaks a short closing message, and the call goes `HANDOFF -> ENDED` once that message has played.

## Latency and reliability design decisions

| Decision | Why it exists | Tradeoff |
| --- | --- | --- |
| Server-paced `PlaybackBuffer` with 100 ms lead | The model generates audio faster than real time. Pacing on the server means one flush stops playback and the server knows what the caller heard, which truncation needs. | Up to 100 ms of already-sent audio can still play after a barge-in. A smaller lead risks underruns on a jittery link. |
| Playback bound (30 s, drop oldest) | Caps memory if a response is very long or the client stalls. | Dropped audio is lost. The drop count is logged at session end. |
| Inbound queue bound (50 frames, drop oldest) | If the upstream socket is slower than real time, stale caller audio is worth less than fresh audio, and the caller side must never block. | Under sustained stall some speech is lost. |
| 63-tap FIR resamplers with history | A low-pass below 4 kHz prevents aliasing (down) and imaging (up). History across chunks avoids clicks at frame edges. Tests check chunked output equals one-shot output. | About 1.3 ms of delay per direction. |
| 20 ms frames | The standard telephony packet time (RTP ptime). Small enough for fast barge-in, large enough to keep overhead low. | None worth noting. |
| Tool timeout 3 s, 2 retries, backoff 0.2 s doubling | A caller will not wait silently for long. Worst case is bounded at about 9.6 s before the spoken fallback. | A slow but healthy backend can be cut off. In production, add a filler phrase ("one moment") past about 1.5 s. |
| Idempotency at two layers | The session ledger stops duplicate calls from the model. The backend also honours the key, which covers "the write succeeded but the response timed out". | The key is supplied by the model per the tool spec. A stricter design derives it on the server from the arguments. |
| Verification guard in code | The model cannot change a booking before a successful lookup, whatever the prompt or the caller says. | None. |
| Transitions as a table | Illegal moves fail loudly and are logged, instead of leaving the call in an undefined mix of states. | A little more ceremony per handler. |
| Silence: one check-in, then hang up | Avoids holding a line open on a dead call, without being abrupt. | A caller who is thinking for a long time gets one prompt. |
| Model socket loss: client-side notice plus handoff payload | Without the model there is no synthesized voice, so the client speaks a canned notice and the context still reaches a human queue. | Production would use a pre-recorded prompt and attempt one reconnect first. |

### Speech-to-speech (Realtime) versus a modular STT -> LLM -> TTS pipeline

| | OpenAI Realtime (speech to speech) | Modular STT -> LLM -> TTS |
| --- | --- | --- |
| Latency | One hop. Lowest time to first audio. | Three hops. Each adds latency, streaming and endpointing need tuning per stage. |
| Naturalness | Hears tone and hesitation, produces prosody directly, native interruption support. | Text bottleneck loses paralinguistics. |
| Control and audit | Harder: the transcript is a side channel and can lag or differ from the audio. | Text at every stage: easy to log, redact, filter and replay. |
| Vendor flexibility | One vendor for the whole loop. | Swap any stage: domain-tuned STT, cheaper LLM, branded TTS voice. |
| Cost | Audio tokens are priced higher than text. | Usually cheaper per minute at scale. |
| Determinism | Fixed phrases are requested, not guaranteed word for word. | TTS reads exactly the text you give it. |
| Telephony fit | Accepts G.711 directly, so a production bridge can skip resampling. | Each stage needs its own format handling. |

This prototype uses Realtime for the conversational loop and keeps everything that needs to be exact (verification, mutations, retries, handoff, fallbacks) in ordinary code outside the model.

Note on the resampler: the Realtime API also accepts `audio/pcmu` (G.711 mu-law) natively. The explicit 8 kHz to 24 kHz adapter is here because the brief asks for it and because it is what you need for any codec or carrier format the API does not speak.

## Telemetry

Every event is one JSON line (`session_start`, `state`, `tool_call`, `tool_attempt_failed`, `barge_in`, `silence_check_in`, `turn`, `session_end`). A `turn` record looks like this:

```json
{"event": "turn", "session_id": "9f2c41d07a3b", "turn_id": 3, "trigger": "caller",
 "outcome": "completed", "speech_end_to_first_audio_ms": 612.4, "tool_execution_ms": 143.0,
 "tool_calls": 1, "total_turn_ms": 4310.8, "interrupted": false,
 "played_ms_at_interrupt": null, "dropped_ms_at_interrupt": null}
```

`speech_end_to_first_audio_ms` is measured from the server VAD `speech_stopped` event to the first audio delta, so it includes the VAD's own `silence_duration_ms` only as far as the server reports it. The most recent call's events are at `/api/telemetry`.

## Fault injection

| Flag | Env var | Per call (browser or query string) | Expected behaviour |
| --- | --- | --- | --- |
| Tool timeout | `FAULT_TOOL_TIMEOUT=1` | `fault_tool_timeout=1` | 3 attempts, then the fixed "taking too long" sentence. Nothing is changed. |
| Transient 503 | `FAULT_TOOL_503_COUNT=2` | `fault_503_count=2` | Retried with backoff, succeeds on the third attempt, caller notices nothing. |
| Model socket drop | `FAULT_WS_DISCONNECT_AFTER_S=10` | `fault_ws_disconnect_after_s=10` | Playback cleared, canned notice, handoff payload emitted, call ends. |

## Tests

```bash
python -m pytest -q                         # all 38
python -m pytest tests/test_call_flow.py -v # scripted end-to-end call evaluations
```

Covered: happy-path lookup and reschedule, barge-in truncation mid-playback, idempotent retry deduplication (sequential and concurrent), 503 recovery, tool timeout fallback, validation and verification guards, warm handoff payload, silence check-in and hangup, model disconnect fallback, inbound queue bounds, mu-law and resampler correctness, and the FastAPI WebSocket bridge.

## Known limits

The full list of design choices and accepted shortcuts is in [DECISIONS.md](DECISIONS.md).

- The eval suite uses a scripted transport. The live path needs your own `OPENAI_API_KEY`.
- `audio_end_ms` on truncation is the server's playout estimate. It can be off by up to the client lead (100 ms).
- If the caller speaks while a tool is running, server VAD may start its own response before the tool output is added. The controller tolerates this but does not suppress it.
- State is in memory and single process. A real deployment needs a shared session store, authentication on the WebSocket, and PII redaction in logs.
