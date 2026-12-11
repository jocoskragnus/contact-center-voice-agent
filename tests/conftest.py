"""Fakes and a scripted-call driver shared by the eval suite.

`FakeRealtime` stands in for the OpenAI Realtime socket: tests push server
events in and inspect the client events the controller sent out.
"""
from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Callable

import pytest

from src.config import FaultInjection, Settings
from src.realtime.client import CallController, TransportClosed
from src.state.session import CallSession, CallState
from src.telemetry.metrics import Telemetry
from src.tools.booking_service import BookingService, FaultInjector, HandoffSink
from src.tools.executor import ToolExecutor


def fast_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = dict(
        openai_api_key="test",
        tool_timeout_s=0.05,
        tool_max_retries=2,
        tool_backoff_base_s=0.005,
        silence_timeout_s=0.25,
        silence_poll_s=0.02,
        playback_lead_ms=40,
        closing_message_max_s=2.0,
    )
    values.update(overrides)
    return Settings(**values)


async def until(predicate: Callable[[], Any], timeout: float = 3.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.005)


class FakeRealtime:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.closed = False
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def send(self, event: dict[str, Any]) -> None:
        if self.closed:
            raise TransportClosed("closed")
        self.sent.append(event)

    async def recv(self) -> dict[str, Any]:
        event = await self._events.get()
        if event is None:
            raise TransportClosed("closed")
        return event

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.put_nowait(None)

    def emit(self, event: dict[str, Any]) -> None:
        self._events.put_nowait(event)

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [event for event in self.sent if event["type"] == event_type]


class FakeClient:
    def __init__(self) -> None:
        self.audio: list[bytes] = []
        self.events: list[dict[str, Any]] = []

    async def send_audio(self, frame: bytes) -> None:
        self.audio.append(frame)

    async def send_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def of_type(self, event_type: str) -> list[dict[str, Any]]:
        return [event for event in self.events if event["type"] == event_type]


def pcm24k(ms: int) -> str:
    """Base64 PCM16 at 24 kHz, as carried by response.output_audio.delta."""
    return base64.b64encode(b"\x10\x00" * (24 * ms)).decode("ascii")


class ScriptedCall:
    """Drives a CallController the way the Realtime API would."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.transport = FakeRealtime()
        self.client = FakeClient()
        self.faults = FaultInjector(settings.faults)
        self.booking = BookingService(self.faults, latency_s=0.02)
        self.sink = HandoffSink(self.faults)
        self.controller = CallController(
            settings=settings, transport=self.transport, client=self.client,
            booking=self.booking, handoff_sink=self.sink,
        )
        self._n = 0

    @property
    def session(self) -> CallSession:
        return self.controller.session

    @property
    def state(self) -> CallState:
        return self.session.state

    def _id(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}_{self._n}"

    async def start(self) -> None:
        """Connect, configure, and let the greeting play out."""
        await self.controller.start()
        self.transport.emit({"type": "session.updated", "session": {}})
        await self.responses(1)
        await self.agent_says("Thanks for calling.")
        await self.in_state(CallState.LISTENING)

    async def responses(self, count: int) -> dict[str, Any]:
        """Wait until the controller has sent `count` response.create events."""
        await until(lambda: len(self.transport.of_type("response.create")) >= count)
        return self.transport.of_type("response.create")[count - 1]

    async def in_state(self, state: CallState) -> None:
        await until(lambda: self.state is state)

    def begin_response(self) -> tuple[str, str]:
        response_id, item_id = self._id("resp"), self._id("item")
        self.transport.emit({"type": "response.created", "response": {"id": response_id}})
        return response_id, item_id

    def audio(self, response_id: str, item_id: str, ms: int) -> None:
        self.transport.emit({
            "type": "response.output_audio.delta", "response_id": response_id,
            "item_id": item_id, "content_index": 0, "delta": pcm24k(ms),
        })

    def finish_response(self, response_id: str, status: str = "completed") -> None:
        self.transport.emit({"type": "response.done", "response": {"id": response_id, "status": status}})

    async def agent_says(self, text: str, ms: int = 60) -> None:
        response_id, item_id = self.begin_response()
        self.audio(response_id, item_id, ms)
        self.transport.emit({"type": "response.output_audio_transcript.done", "transcript": text})
        self.finish_response(response_id)

    async def caller_says(self, text: str) -> None:
        self.transport.emit({"type": "input_audio_buffer.speech_started"})
        self.transport.emit({"type": "input_audio_buffer.speech_stopped"})
        self.transport.emit({
            "type": "conversation.item.input_audio_transcription.completed", "transcript": text,
        })
        await self.in_state(CallState.THINKING)

    async def model_calls(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """The model issues a function call. Returns the output sent back to it."""
        before = len(self.transport.of_type("conversation.item.create"))
        response_id, _ = self.begin_response()
        call_id = self._id("call")
        self.transport.emit({
            "type": "response.function_call_arguments.done", "response_id": response_id,
            "call_id": call_id, "name": name, "arguments": json.dumps(arguments),
        })
        self.finish_response(response_id)
        await until(lambda: len(self.transport.of_type("conversation.item.create")) > before)
        item = self.transport.of_type("conversation.item.create")[-1]["item"]
        assert item["type"] == "function_call_output" and item["call_id"] == call_id
        return json.loads(item["output"])


@pytest.fixture
async def make_call():
    calls: list[ScriptedCall] = []

    def factory(**overrides: Any) -> ScriptedCall:
        faults = overrides.pop("faults", None)
        settings = fast_settings(**overrides)
        if faults:
            settings = settings.model_copy(update={"faults": FaultInjection(**faults)})
        call = ScriptedCall(settings)
        calls.append(call)
        return call

    yield factory
    for call in calls:
        await call.controller.shutdown("test_teardown")


@pytest.fixture
async def call(make_call):
    return make_call()


@pytest.fixture
def executor_env():
    """A ToolExecutor wired to fresh mock backends, without any audio or transport."""
    def factory(**fault_flags: Any):
        settings = fast_settings(faults=FaultInjection(**fault_flags))
        faults = FaultInjector(settings.faults)
        booking = BookingService(faults)
        sink = HandoffSink(faults)
        session = CallSession("sess-test")
        telemetry = Telemetry(session.session_id)
        executor = ToolExecutor(
            settings=settings, session=session, booking=booking,
            handoff_sink=sink, telemetry=telemetry,
        )
        return executor, session, booking, sink, faults

    return factory
