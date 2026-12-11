"""OpenAI Realtime session manager: event loop, turn-taking, barge-in, tools.

`CallController` owns one phone call. It sits between two channels:

  caller  <->  ClientChannel       (8 kHz telephony audio + small JSON events)
  model   <->  RealtimeTransport   (OpenAI Realtime WebSocket, 24 kHz PCM16)

Both are small protocols, so the eval suite drives the controller with a fake
transport and the same code runs unchanged against the real API.
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Protocol

from src.audio.codec import InboundPipeline, OutboundPipeline, PlaybackBuffer
from src.config import Settings
from src.state.session import CallSession, CallState, InvalidTransition
from src.telemetry.metrics import Telemetry, TurnTracker
from src.tools.booking_service import BookingService, HandoffSink
from src.tools.executor import TOOL_SCHEMAS, ToolExecutor

S = CallState

AGENT_INSTRUCTIONS = """\
You are the phone assistant for Northwind Clinic's booking line. You help callers \
look up and reschedule an existing appointment. Speak English, in one or two short \
sentences per turn, as on a phone call.

Workflow:
1. Ask for the booking reference (format BK-1234) and the phone number on the booking.
2. Call lookup_booking. Never state or guess booking details before it succeeds.
3. Tell the caller the current time and the available slots from the tool output. \
When they choose one, repeat it back and wait for a yes.
4. Call reschedule_booking with idempotency_key "<reference_id>:<new_slot>". If you \
retry the same change, reuse the same key.
5. Confirm the change using only the tool output. Never say a change was made unless \
the tool returned ok true.

Call handoff_to_human when the caller asks for a person, when verification fails \
twice, when a tool keeps failing, or when the request is outside rescheduling. \
Include a short summary and the fields collected so far.
If a tool returns an error, explain it plainly and offer the next step. Do not invent \
slots, references or confirmations."""

GREETING = (
    "Thanks for calling Northwind Clinic. I can help you reschedule an appointment. "
    "What is your booking reference?"
)
SAY_CHECK_IN = "Are you still there?"
SAY_SILENCE_GOODBYE = (
    "I haven't heard anything, so I'll end the call now. Please call back any time. Goodbye."
)
NOTICE_UPSTREAM_LOST = (
    "I'm sorry, we hit a technical problem. I'm passing your details to a team member "
    "who will follow up. Goodbye."
)


class TransportClosed(Exception):
    """The Realtime connection is gone."""


class RealtimeTransport(Protocol):
    async def send(self, event: dict[str, Any]) -> None: ...
    async def recv(self) -> dict[str, Any]: ...
    async def close(self) -> None: ...


class ClientChannel(Protocol):
    async def send_audio(self, frame: bytes) -> None: ...
    async def send_event(self, event: dict[str, Any]) -> None: ...


class OpenAIRealtimeTransport:
    """Thin JSON-over-WebSocket wrapper around the OpenAI Realtime endpoint."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._ws: Any = None

    async def connect(self) -> "OpenAIRealtimeTransport":
        from websockets.asyncio.client import connect

        if not self._settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        url = f"{self._settings.realtime_url}?model={self._settings.realtime_model}"
        self._ws = await connect(
            url,
            additional_headers={"Authorization": f"Bearer {self._settings.openai_api_key}"},
            max_size=None,
            open_timeout=10,
        )
        return self

    async def send(self, event: dict[str, Any]) -> None:
        from websockets.exceptions import ConnectionClosed

        try:
            await self._ws.send(json.dumps(event))
        except ConnectionClosed as exc:
            raise TransportClosed(str(exc)) from exc

    async def recv(self) -> dict[str, Any]:
        from websockets.exceptions import ConnectionClosed

        try:
            return json.loads(await self._ws.recv())
        except ConnectionClosed as exc:
            raise TransportClosed(str(exc)) from exc

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()


def build_session_update(settings: Settings) -> dict[str, Any]:
    """The one `session.update` that configures audio formats, VAD and tools."""
    return {
        "type": "session.update",
        "session": {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": AGENT_INSTRUCTIONS,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "transcription": {"model": settings.transcription_model},
                    "turn_detection": {
                        "type": "server_vad",
                        "threshold": settings.vad_threshold,
                        "prefix_padding_ms": settings.vad_prefix_padding_ms,
                        "silence_duration_ms": settings.vad_silence_duration_ms,
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": settings.voice,
                },
            },
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
        },
    }


def _say(text: str) -> dict[str, Any]:
    return {"instructions": f'Say exactly this to the caller and nothing else: "{text}"'}


class CallController:
    def __init__(
        self,
        *,
        settings: Settings,
        transport: RealtimeTransport,
        client: ClientChannel,
        booking: BookingService,
        handoff_sink: HandoffSink,
        session: CallSession | None = None,
        telemetry: Telemetry | None = None,
    ) -> None:
        self.settings = settings
        self.transport = transport
        self.client = client
        self.session = session or CallSession()
        self.telemetry = telemetry or Telemetry(self.session.session_id)
        self.tracker = TurnTracker(self.telemetry)
        self.executor = ToolExecutor(
            settings=settings, session=self.session, booking=booking,
            handoff_sink=handoff_sink, telemetry=self.telemetry,
        )
        self.inbound = InboundPipeline(settings.client_codec, settings.frame_ms)
        self.outbound = OutboundPipeline(settings.client_codec, settings.frame_ms)
        self.playback = PlaybackBuffer(
            settings.frame_ms, settings.playback_buffer_max_ms, settings.playback_lead_ms
        )
        self.inbound_dropped_frames = 0

        self._uplink: asyncio.Queue[bytes] = asyncio.Queue(settings.inbound_queue_max_frames)
        # Set while no model response is in flight. Cleared when we send
        # response.create or the server announces one, set again on response.done.
        self._idle = asyncio.Event()
        self._idle.set()
        self._response_id: str | None = None
        self._cancelled_responses: set[str] = set()
        self._pending_tools = 0
        self._caller_speaking = False
        self._silence_deadline: float | None = None
        self._silence_prompts = 0
        self._end_after_playback: str | None = None
        self._end_deadline: float | None = None
        self._closing = False
        self._ended = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self._tool_tasks: set[asyncio.Task[None]] = set()

        self._handlers = {
            "session.updated": self._on_session_updated,
            "input_audio_buffer.speech_started": self._on_speech_started,
            "input_audio_buffer.speech_stopped": self._on_speech_stopped,
            "response.created": self._on_response_created,
            "response.output_audio.delta": self._on_audio_delta,
            "response.audio.delta": self._on_audio_delta,  # pre-GA name
            "response.output_audio_transcript.done": self._on_agent_transcript,
            "response.audio_transcript.done": self._on_agent_transcript,  # pre-GA name
            "conversation.item.input_audio_transcription.completed": self._on_caller_transcript,
            "response.function_call_arguments.done": self._on_function_call,
            "response.done": self._on_response_done,
            "error": self._on_error,
        }

    # ------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self.telemetry.log(
            "session_start", codec=self.settings.client_codec, model=self.settings.realtime_model,
            faults=self.settings.faults.model_dump(),
        )
        await self._notify({"type": "state", "state": self.session.state.value, "reason": "start"})
        await self._send(build_session_update(self.settings))
        self._tasks = [
            asyncio.create_task(self._upstream_loop(), name="upstream"),
            asyncio.create_task(self._uplink_loop(), name="uplink"),
            asyncio.create_task(self._playback_loop(), name="playback"),
            asyncio.create_task(self._silence_loop(), name="silence"),
        ]
        if self.settings.faults.ws_disconnect_after_s is not None:
            self._tasks.append(asyncio.create_task(self._fault_disconnect(), name="fault"))

    async def wait_ended(self) -> None:
        await self._ended.wait()

    async def shutdown(self, reason: str) -> None:
        """Idempotent teardown: final state, summary log, tasks, sockets."""
        if self._closing:
            return
        self._closing = True
        self.playback.flush()
        if self.session.state is not S.ENDED:
            await self._to(S.ENDED, reason)
        self.tracker.end("call_ended")
        self.telemetry.log(
            "session_end", reason=reason,
            verification_status=self.session.verification_status,
            tool_calls=len(self.session.attempted_tool_calls),
            handed_off=self.session.handoff_payload is not None,
            inbound_dropped_frames=self.inbound_dropped_frames,
            playback_overflow_dropped_frames=self.playback.overflow_dropped_frames,
            **self.tracker.summary(),
        )
        await self._notify({"type": "call_ended", "reason": reason})
        current = asyncio.current_task()
        for task in [*self._tasks, *self._tool_tasks]:
            if task is not current:
                task.cancel()
        try:
            await self.transport.close()
        except Exception:  # noqa: BLE001 - closing a dead socket must not fail teardown
            pass
        self._ended.set()

    # ------------------------------------------------------- caller -> model

    def handle_client_audio(self, data: bytes) -> None:
        """Accept caller audio in the telephony codec. Never blocks the caller side."""
        if self._closing or self.session.state in (S.INITIALIZING, S.HANDOFF, S.ENDED):
            return
        for frame in self.inbound.process(data):
            if self._uplink.full():
                # Upstream is slower than real time: keep the freshest audio.
                self._uplink.get_nowait()
                self.inbound_dropped_frames += 1
            self._uplink.put_nowait(frame)

    async def _uplink_loop(self) -> None:
        while True:
            frame = await self._uplink.get()
            try:
                await self.transport.send({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(frame).decode("ascii"),
                })
            except TransportClosed:
                return  # the upstream loop owns disconnect handling

    # ------------------------------------------------------- model -> caller

    async def _upstream_loop(self) -> None:
        while True:
            try:
                event = await self.transport.recv()
            except TransportClosed:
                if not self._closing:
                    await self._on_upstream_lost()
                return
            handler = self._handlers.get(event.get("type", ""))
            if handler is None:
                continue
            try:
                await handler(event)
            except InvalidTransition as exc:
                self.telemetry.log("invalid_transition", detail=str(exc), on=event.get("type"))
            except TransportClosed:
                continue  # the next recv() reports it and triggers the fallback

    async def _playback_loop(self) -> None:
        tick = self.settings.frame_ms / 2000
        while True:
            now = time.perf_counter()
            for frame in self.playback.pop_due(now):
                await self.client.send_audio(frame)
            finished = self._idle.is_set() and not self.playback.is_playing(now)
            if self._end_after_playback is not None:
                timed_out = self._end_deadline is not None and now >= self._end_deadline
                if finished or timed_out:
                    await self.shutdown(self._end_after_playback)
                    return
            elif finished and self.session.state is S.SPEAKING and self._pending_tools == 0:
                await self._to(S.LISTENING, "playback_complete")
                self.tracker.end("completed")
            await asyncio.sleep(tick)

    async def _silence_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.silence_poll_s)
            deadline = self._silence_deadline
            if (
                deadline is None
                or self.session.state is not S.LISTENING
                or self._caller_speaking
                or not self._idle.is_set()
                or time.perf_counter() < deadline
            ):
                continue
            self._silence_deadline = None
            if self._silence_prompts < self.settings.max_silence_prompts:
                self._silence_prompts += 1
                self.telemetry.log("silence_check_in", prompt=self._silence_prompts)
                await self._create_response(SAY_CHECK_IN, "silence_check_in")
            else:
                self.telemetry.log("silence_hangup")
                self._arm_end("silence_timeout")
                await self._create_response(SAY_SILENCE_GOODBYE, "silence_goodbye")

    async def _fault_disconnect(self) -> None:
        await asyncio.sleep(self.settings.faults.ws_disconnect_after_s or 0)
        self.telemetry.log("fault_injected", fault="ws_disconnect")
        await self.transport.close()

    # --------------------------------------------------------- event handlers

    async def _on_session_updated(self, _event: dict[str, Any]) -> None:
        if self.session.state is S.INITIALIZING:
            await self._to(S.LISTENING, "session_ready")
            await self._create_response(GREETING, "greeting")

    async def _on_speech_started(self, _event: dict[str, Any]) -> None:
        self._caller_speaking = True
        self._silence_prompts = 0
        self._silence_deadline = None
        state = self.session.state
        if state in (S.INITIALIZING, S.HANDOFF, S.ENDED):
            return
        if state is S.SPEAKING or self.playback.is_playing(time.perf_counter()):
            await self._barge_in()
        elif state is S.THINKING:
            # The caller carried on before any audio came back: drop that response.
            self._end_after_playback = None
            await self._cancel_response()
            await self._to(S.LISTENING, "caller_resumed")
            self.tracker.end("abandoned")

    async def _barge_in(self) -> None:
        """Caller spoke over the agent: stop audio now, then tell the model what was heard."""
        now = time.perf_counter()
        item_id, played_ms = self.playback.position(now)
        dropped_ms = self.playback.flush()  # 1. nothing more leaves the server
        self.outbound.reset()
        await self._notify({"type": "clear"})  # 2. client drops its small lead
        await self._cancel_response()  # 3. stop generation
        if item_id is not None:  # 4. align model memory with what was audible
            await self._send({
                "type": "conversation.item.truncate",
                "item_id": item_id,
                "content_index": 0,
                "audio_end_ms": played_ms,
            })
        self._end_after_playback = None  # a caller who speaks cancels a silence hangup
        self.tracker.mark_interrupted(played_ms, dropped_ms)
        self.telemetry.log(
            "barge_in", item_id=item_id, played_ms=played_ms, dropped_ms=dropped_ms,
            state=self.session.state.value,
        )
        if self.session.state is S.SPEAKING:
            await self._to(S.LISTENING, "barge_in")
            self.tracker.end("interrupted")

    async def _on_speech_stopped(self, _event: dict[str, Any]) -> None:
        self._caller_speaking = False
        if self.session.state is S.LISTENING:
            self.tracker.mark_speech_end()
            # Server VAD creates the response itself (create_response: true).
            self._idle.clear()
            await self._to(S.THINKING, "speech_stopped")

    async def _on_response_created(self, event: dict[str, Any]) -> None:
        self._response_id = event.get("response", {}).get("id")
        self._idle.clear()
        if self.session.state is S.LISTENING:
            self.tracker.begin("agent")
            await self._to(S.THINKING, "response_created")

    async def _on_audio_delta(self, event: dict[str, Any]) -> None:
        if event.get("response_id") in self._cancelled_responses:
            return  # late audio from a response the caller already interrupted
        state = self.session.state
        if state in (S.INITIALIZING, S.ENDED):
            return
        self.tracker.mark_first_audio()
        if state is S.LISTENING:
            await self._to(S.THINKING, "audio_without_turn")
        if self.session.state is S.THINKING:
            await self._to(S.SPEAKING, "first_audio")
        item_id = event.get("item_id", "")
        for frame in self.outbound.process(base64.b64decode(event.get("delta", ""))):
            self.playback.push(item_id, frame)

    async def _on_agent_transcript(self, event: dict[str, Any]) -> None:
        text = event.get("transcript", "")
        self.session.add_turn("agent", text)
        await self._notify({"type": "transcript", "role": "agent", "text": text})

    async def _on_caller_transcript(self, event: dict[str, Any]) -> None:
        text = event.get("transcript", "")
        self.session.add_turn("caller", text)
        await self._notify({"type": "transcript", "role": "caller", "text": text})

    async def _on_function_call(self, event: dict[str, Any]) -> None:
        if self.session.state in (S.INITIALIZING, S.HANDOFF, S.ENDED):
            return
        if self.session.state is S.LISTENING:
            await self._to(S.THINKING, "function_call_without_turn")
        await self._to(S.TOOL_RUNNING, f"tool:{event.get('name')}")
        self._pending_tools += 1
        # Run off the event loop's read path so barge-in and disconnects stay responsive.
        task = asyncio.create_task(
            self._run_tool(event.get("call_id", ""), event.get("name", ""), event.get("arguments", ""))
        )
        self._tool_tasks.add(task)
        task.add_done_callback(self._tool_tasks.discard)

    async def _run_tool(self, call_id: str, name: str, arguments: str) -> None:
        result = await self.executor.execute(name, arguments)
        self.tracker.add_tool(result.duration_ms)
        await self._notify({
            "type": "tool", "name": name, "ok": result.ok, "error": result.error,
            "attempts": result.attempts, "cached": result.cached,
            "duration_ms": result.duration_ms,
        })
        # The response that issued the call must finish before we add to the conversation.
        await self._idle.wait()
        self._pending_tools -= 1
        if self._closing or self.session.state is not S.TOOL_RUNNING:
            return
        await self._send({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": call_id, "output": result.for_model()},
        })
        if self._pending_tools:
            return  # another call from the same response is still running
        if name == "handoff_to_human":
            # Closing message, then HANDOFF -> ENDED once it has played.
            await self._to(S.HANDOFF, "handoff_requested" if result.ok else "handoff_degraded")
            self._arm_end("handoff" if result.ok else "handoff_degraded")
            await self._create_response(result.say, "handoff_closing")
            return
        await self._to(S.THINKING, "tool_done")
        await self._create_response(result.say, "tool_followup")

    async def _on_response_done(self, event: dict[str, Any]) -> None:
        response = event.get("response", {})
        self._response_id = None
        self._idle.set()
        if (
            self.session.state is S.THINKING
            and self._pending_tools == 0
            and not self.playback.is_playing(time.perf_counter())
        ):
            # Nothing audible came out (cancelled, failed, or text only).
            await self._to(S.LISTENING, f"response_{response.get('status', 'done')}")
            self.tracker.end("no_audio")

    async def _on_error(self, event: dict[str, Any]) -> None:
        error = event.get("error", {})
        code = error.get("code")
        self.telemetry.log("realtime_error", code=code, message=error.get("message"))
        if code == "response_cancel_not_active":
            return  # benign race: the response ended as we cancelled it
        if self._response_id is None and not self._idle.is_set():
            # A response.create of ours was rejected. Do not wait for it forever.
            self._idle.set()
            if self.session.state is S.THINKING:
                await self._to(S.LISTENING, "response_rejected")
                self.tracker.end("error")

    async def _on_upstream_lost(self) -> None:
        """The model connection dropped mid-call. Fail predictably and keep the context."""
        self.telemetry.log("upstream_disconnected", state=self.session.state.value)
        self.playback.flush()
        await self._notify({"type": "clear"})
        # No model means no synthesized speech: the client speaks a canned notice.
        await self._notify({"type": "notice", "say": NOTICE_UPSTREAM_LOST})
        for task in list(self._tool_tasks):
            task.cancel()
        await self.executor.handoff(
            reason="upstream_disconnect",
            summary="The voice model connection dropped mid-call. The caller needs a follow-up.",
        )
        if self.session.can_transition(S.HANDOFF):
            await self._to(S.HANDOFF, "upstream_disconnect")
        await self.shutdown("upstream_disconnect")

    # ---------------------------------------------------------------- helpers

    async def _to(self, target: CallState, reason: str) -> None:
        previous = self.session.state
        if not self.session.transition(target, reason):
            return
        # Silence is only measured while we are waiting on the caller.
        self._silence_deadline = (
            time.perf_counter() + self.settings.silence_timeout_s
            if target is S.LISTENING else None
        )
        self.telemetry.log("state", source=previous.value, target=target.value, reason=reason)
        await self._notify({"type": "state", "state": target.value, "reason": reason})

    async def _create_response(self, say: str | None, reason: str) -> None:
        event: dict[str, Any] = {"type": "response.create"}
        if say:
            event["response"] = _say(say)
        self._idle.clear()
        if self.session.state is S.LISTENING:
            self.tracker.begin("agent")
            await self._to(S.THINKING, reason)
        await self._send(event)

    async def _cancel_response(self) -> None:
        if self._response_id is None:
            return
        self._cancelled_responses.add(self._response_id)
        await self._send({"type": "response.cancel", "response_id": self._response_id})

    def _arm_end(self, reason: str) -> None:
        self._end_after_playback = reason
        self._end_deadline = time.perf_counter() + self.settings.closing_message_max_s

    async def _send(self, event: dict[str, Any]) -> None:
        if not self._closing:
            await self.transport.send(event)

    async def _notify(self, event: dict[str, Any]) -> None:
        try:
            await self.client.send_event(event)
        except Exception:  # noqa: BLE001 - a gone client must not break call teardown
            pass
