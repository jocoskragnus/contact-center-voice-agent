# Architectural decisions

A plain record of the choices made while building this prototype, including the ones that are shortcuts. The README covers the headline design (state machine, playback pacing, tool layer). This file covers everything else, so nothing in the code is a surprise.

Each entry says what was decided, why, and what I would do differently for production.

## 1. Deliberate deviations from the brief

| Decision | Why | For production |
| --- | --- | --- |
| The `openai` package is listed in `requirements.txt` but not imported. The Realtime connection uses raw `websockets`. | Full control over the event loop, the send path and disconnect handling, and a transport small enough to fake in tests. | Either drop the dependency or use the SDK's Realtime client behind the same `RealtimeTransport` protocol. |
| Voice activity detection is server-side only (`server_vad`). There is no local VAD. | One source of truth for turn boundaries, and no second detector to keep in agreement with the first. | Add a cheap local VAD only to stop playback a few tens of milliseconds sooner, while still letting the server decide turns. |
| Repeated silence ends the call. It does not escalate to a human. | A silent line is most often an abandoned call. Sending those to a queue wastes agent time. | Make it policy driven: escalate if the caller is verified and mid-task, hang up otherwise. |
| Default model is `gpt-realtime`. | It was the generally available name when written. | Pin an explicit version. Current docs use `gpt-realtime-2.1` in examples. It is one setting (`REALTIME_MODEL`). |
| An explicit 8 kHz to 24 kHz resampling adapter is used even though the API accepts G.711 (`audio/pcmu`) natively. | The brief asks for explicit, testable codec handling. | With a mu-law carrier, pass G.711 straight through and delete the resampling hop. |

## 2. Known risks accepted in the prototype

| Risk | Detail | Fix |
| --- | --- | --- |
| A call can stay in `THINKING`. | On `speech_stopped` the controller assumes the server will create a response. If it never does, nothing recovers the call. | A watchdog: if no `response.created` arrives within about 2 s, send `response.create` or return to `LISTENING`. |
| Personal data in logs. | Tool arguments are logged as received, so `caller_phone` appears in the JSON log and in `/api/telemetry`. | Redact or hash sensitive fields in the logger, keyed by a per-tool allow list. |
| Fault flags are not isolated between simultaneous calls. | Booking data is shared across calls on purpose (so changes stay visible in the demo), and the fault injector is attached to that shared service. Two calls at once overwrite each other's faults. | Pass the injector per request instead of storing it on the service. |
| The WebSocket has no authentication, and fault flags and codec come from the query string. | Convenient for a local demo. | Signed, short-lived call tokens. Fault injection only in non-production builds. |
| Unbounded per-call lists. | Telemetry events and the set of cancelled response IDs grow for the life of a call. | Ring buffer for events, and drop a response ID once its `response.done` arrives. |
| Speech during a tool call. | Server VAD may start its own response before the tool output is added. The controller tolerates it but does not prevent it. | Turn off `create_response` while a tool is running, then restore it. |
| Truncation offset is an estimate. | It is the server's playout clock, so it can be off by up to the client lead (100 ms). | Client playback acknowledgements (carriers call them marks). |
| No reconnect. | A dropped model socket goes straight to a handoff. | One fast reconnect with conversation replay, then handoff. |

## 3. Call control behaviour

- **`transition()` is synchronous and takes no lock.** Everything runs on one event loop and the method never awaits, so a check-then-set on the state is already atomic. The idempotency ledger does span awaits, so it tracks in-flight work with futures.
- **`SPEAKING` ends on playout, not on `response.done`.** The model finishes generating long before the caller finishes hearing.
- **Caller audio is dropped during `INITIALIZING` and `HANDOFF`.** Before the session is configured there is nowhere to send it. During handoff the call is already leaving.
- **Barge-in is disabled in `HANDOFF`.** The closing message must not be interruptible, or a caller could talk the call back into a state it has left.
- **Barge-in cancels twice on purpose.** The server is allowed to interrupt its own response (`interrupt_response: true`) and the controller also sends `response.cancel`. The harmless "nothing to cancel" error is ignored. Truncation is always sent by the controller, because only it knows what was played.
- **Late audio is dropped by response ID.** Deltas already in flight when a response is cancelled would otherwise restart playback.
- **Tools run in their own task, and their output waits for `response.done`.** The read loop stays free for barge-in and disconnects, and the API rejects a new response while the requesting one is still open.
- **The agent speaks first.** The greeting is an agent-initiated turn, so the caller never meets silence.
- **Silence counter resets when the caller speaks.** "Repeated silence" means a check-in followed by another full silent window.
- **A caller who speaks cancels a pending silence hangup.**
- **A safety timer ends the call if a closing message never arrives** (`closing_message_max_s`, 15 s), so a handoff cannot hang forever.
- **Unexpected input is logged, not fatal.** An illegal transition or an unknown event type is recorded and the call continues.

## 4. Speech and prompts

- **Fixed phrases are spoken by the model.** Fallbacks, the check-in, and the closing message are sent as a `response.create` with a "say exactly this" instruction. This is highly reliable but not word-for-word guaranteed. Legally sensitive wording should use recorded or synthesized prompts.
- **The disconnect notice is spoken by the client.** With the model socket gone there is no voice, so the browser's speech synthesis reads a canned sentence.
- **Caller transcripts use a second model** (`gpt-4o-mini-transcribe`). They cost extra and arrive slightly after the audio, so they feed the handoff context and the UI, never control flow.
- **The workflow is in the prompt, the rules are in code.** The prompt describes the steps. Verification, validation and idempotency are enforced by the executor regardless of what the model does.

## 5. Tools and data

- **Verification matches on the last 7 digits of the phone number**, so country and trunk prefixes do not matter. It is a demo-grade check, not real authentication.
- **Verification unlocks one booking only**: the reference that was looked up. After two failures the tool output tells the model to offer a human.
- **Validation is strict.** References must match `BK-1234`, slots are normalized to the minute, unknown argument fields are rejected. Errors go back to the model in readable form so it can re-ask the caller.
- **Only timeouts and 503s are retried.** Business outcomes such as "slot unavailable" return immediately.
- **Transient failures are not stored in the ledger**, so the same idempotency key can succeed later. Definitive outcomes are replayed.
- **Handoff happens at most once per call**, however many times the model asks.
- **The backend also de-duplicates by key.** This covers the case where a write succeeded but its response timed out.
- **The idempotency key comes from the model**, as the tool signature in the brief requires. The stricter design derives it on the server from the normalized arguments.
- **Every attempt is recorded**, including validation failures, so the handoff payload reflects what really happened.

## 6. Audio

- **Resampling is zero-stuffing plus a 63-tap Hamming-windowed sinc filter, cutoff 3.3 kHz.** Simple and provably correct for an exact factor of 3. A polyphase implementation would do the same work with a third of the multiplications.
- **Resamplers keep filter history between chunks**, and tests assert that chunked output equals one-shot output.
- **Mu-law uses lookup tables** built once at import.
- **Outbound audio is framed as PCM first, then encoded**, so mu-law frames stay sample aligned. A stray byte from a delta that splits a 16-bit sample is carried to the next chunk.
- **On underrun the playout clock is re-anchored**, so pacing does not try to "catch up" by bursting audio.
- **The browser opens its audio context at 8 kHz** and lets the browser resample the microphone. That keeps the page small, and is why Chrome or Edge is recommended.

## 7. Telemetry

- **A turn starts when the caller stops speaking** (or when the agent starts on its own) and ends when playback finishes, is interrupted, or the call ends.
- **Tool round trips stay inside the same turn**, so `tool_execution_ms` is attributed to the turn that caused it.
- **Agent-initiated turns have no turn-taking latency.** `speech_end_to_first_audio_ms` is null for the greeting and check-ins.
- **Timings use `time.perf_counter()`**, which is monotonic. Wall-clock time is logged separately for correlation.

## 8. Project and testing

- **Two small protocols (`RealtimeTransport`, `ClientChannel`) isolate the controller from the network.** That is what lets the suite run whole calls with no API key.
- **Controller tests use real, very short timers** (tens of milliseconds) instead of a fake clock. Only the playback buffer takes time as a parameter and is fully deterministic. Timing assertions use windows wide enough for coarse OS timers.
- **`.env` is read by a small hand-written parser** to avoid another dependency.
- **`numpy` was added** beyond the brief's dependency list, for the filters and lookup tables.
- **`src` is the package name**, so everything runs as `python -m src...` from the project root.
- **State is in memory and single process.** A real deployment needs a shared session store and database-level idempotency.
