"""End-to-end call evaluations against a scripted Realtime transport.

Each test plays the role of the OpenAI Realtime API (server events in) and
asserts on what the controller did: client events sent upstream, audio and
events sent to the caller, state transitions, telemetry and backend effects.
"""
import asyncio
import base64
import json

from fastapi.testclient import TestClient

from src.realtime.client import GREETING, SAY_CHECK_IN, SAY_SILENCE_GOODBYE, build_session_update
from src.server import create_app
from src.state.session import CallState
from src.tools.executor import SAY_HANDOFF, SAY_TIMEOUT
from tests.conftest import FakeRealtime, fast_settings, pcm24k, until

S = CallState
LOOKUP = {"reference_id": "BK-1001", "caller_phone": "+381 64 123 4567"}
RESCHEDULE = {
    "reference_id": "BK-1001",
    "new_slot": "2026-12-15T10:00",
    "idempotency_key": "BK-1001:2026-12-15T10:00",
}


def path(call) -> list[str]:
    return [t.target.value for t in call.session.transitions]


async def test_session_is_configured_before_the_greeting(call):
    await call.start()
    update = call.transport.sent[0]
    assert update == build_session_update(call.settings)
    audio = update["session"]["audio"]
    assert audio["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert audio["input"]["turn_detection"]["type"] == "server_vad"
    assert [tool["name"] for tool in update["session"]["tools"]] == [
        "lookup_booking", "reschedule_booking", "handoff_to_human",
    ]
    greeting = await call.responses(1)
    assert GREETING in greeting["response"]["instructions"]
    assert path(call) == ["LISTENING", "THINKING", "SPEAKING", "LISTENING"]
    assert call.client.audio and all(len(frame) == 320 for frame in call.client.audio)


async def test_happy_path_lookup_and_reschedule(call):
    await call.start()

    await call.caller_says("It's BK-1001, phone 064 123 4567")
    output = await call.model_calls("lookup_booking", LOOKUP)
    assert output["ok"] and output["data"]["customer_name"] == "Ana Petrovic"
    await call.responses(2)
    await call.in_state(S.THINKING)
    await call.agent_says("You're booked for the 14th at 9. I have the 15th at 10. Shall I move it?")
    await call.in_state(S.LISTENING)

    await call.caller_says("Yes please")
    output = await call.model_calls("reschedule_booking", RESCHEDULE)
    assert output["ok"] and output["data"]["new_slot"] == "2026-12-15T10:00"
    await call.responses(3)
    await call.agent_says("Done, you're now booked for the 15th at 10.")
    await call.in_state(S.LISTENING)

    assert call.booking.bookings["BK-1001"].slot == "2026-12-15T10:00"
    assert call.booking.mutation_count == 1
    assert call.session.verification_status == "verified"
    assert path(call)[4:] == [
        "THINKING", "TOOL_RUNNING", "THINKING", "SPEAKING", "LISTENING",
        "THINKING", "TOOL_RUNNING", "THINKING", "SPEAKING", "LISTENING",
    ]
    assert [t.role for t in call.session.turns] == ["agent", "caller", "agent", "caller", "agent"]

    # Latency telemetry: one record per turn, tool time attributed to the right turns.
    turns = call.controller.telemetry.of_type("turn")
    assert [t["trigger"] for t in turns] == ["agent", "caller", "caller"]
    for turn in turns[1:]:
        assert turn["outcome"] == "completed" and turn["tool_calls"] == 1
        assert turn["tool_execution_ms"] > 0
        assert 0 < turn["speech_end_to_first_audio_ms"] <= turn["total_turn_ms"]
    assert turns[0]["speech_end_to_first_audio_ms"] is None  # the greeting had no caller speech


async def test_barge_in_truncates_playback_mid_response(call):
    await call.start()
    await call.caller_says("What times do you have?")

    response_id, item_id = call.begin_response()
    call.audio(response_id, item_id, 2000)  # two seconds arrive at once, faster than real time
    await call.in_state(S.SPEAKING)
    frames_before_speech = len(call.client.audio)
    await asyncio.sleep(0.2)

    call.transport.emit({"type": "input_audio_buffer.speech_started"})
    await until(lambda: call.transport.of_type("conversation.item.truncate"))

    # 1. Outbound audio stopped: queue flushed, client told to clear, nothing more is sent.
    await call.in_state(S.LISTENING)
    assert call.controller.playback.queued_ms == 0
    assert call.client.of_type("clear")
    sent = len(call.client.audio)
    heard_ms = (sent - frames_before_speech) * 20
    assert heard_ms < 600  # about 200 ms elapsed + 40 ms lead, far from the 2000 ms generated
    call.audio(response_id, item_id, 500)  # late delta from the cancelled response
    await asyncio.sleep(0.1)
    assert len(call.client.audio) == sent

    # 2. The model was told to stop and how much the caller actually heard.
    (truncate,) = call.transport.of_type("conversation.item.truncate")
    assert truncate["item_id"] == item_id and truncate["content_index"] == 0
    assert 100 <= truncate["audio_end_ms"] <= 500
    assert call.transport.of_type("response.cancel") == [
        {"type": "response.cancel", "response_id": response_id}
    ]

    # 3. The interruption is in the turn telemetry.
    (barge,) = call.controller.telemetry.of_type("barge_in")
    assert barge["played_ms"] == truncate["audio_end_ms"] and barge["dropped_ms"] >= 1400
    turn = call.controller.telemetry.of_type("turn")[-1]
    assert turn["interrupted"] and turn["outcome"] == "interrupted"
    assert turn["played_ms_at_interrupt"] == truncate["audio_end_ms"]
    assert path(call)[-3:] == ["THINKING", "SPEAKING", "LISTENING"]

    # 4. The call carries on normally afterwards.
    call.finish_response(response_id, "cancelled")
    await call.caller_says("Actually, the 17th")
    await call.agent_says("The 17th at 9 is free.")
    await call.in_state(S.LISTENING)


async def test_tool_timeout_produces_spoken_fallback(make_call):
    call = make_call(faults={"tool_timeout": True})
    await call.start()
    await call.caller_says("BK-1001, 064 123 4567")

    output = await call.model_calls("lookup_booking", LOOKUP)
    assert output == {
        "ok": False, "error": "timeout",
        "message": "The booking system timed out. Nothing was changed.",
    }
    followup = await call.responses(2)
    assert SAY_TIMEOUT in followup["response"]["instructions"]
    await call.in_state(S.THINKING)

    # Conversation state matches the real outcome: not verified, nothing changed.
    assert call.session.verification_status == "unverified"
    assert call.session.attempted_tool_calls[-1]["attempts"] == 3
    assert call.booking.mutation_count == 0
    (tool_event,) = call.client.of_type("tool")
    assert tool_event["error"] == "timeout" and tool_event["attempts"] == 3

    await call.agent_says(SAY_TIMEOUT)
    await call.in_state(S.LISTENING)
    turn = call.controller.telemetry.of_type("turn")[-1]
    assert turn["tool_execution_ms"] >= 100  # three attempts at the 50 ms timeout (coarse timers)


async def test_transient_503_recovers_within_the_same_turn(make_call):
    call = make_call(faults={"tool_transient_503_count": 2})
    await call.start()
    await call.caller_says("BK-1001, 064 123 4567")
    output = await call.model_calls("lookup_booking", LOOKUP)
    assert output["ok"]
    followup = await call.responses(2)
    assert "response" not in followup  # no forced fallback: the model answers normally
    assert call.session.attempted_tool_calls[-1]["attempts"] == 3


async def test_warm_handoff_emits_payload_then_ends_the_call(call):
    await call.start()
    await call.caller_says("I want to speak to a person about my bill")
    output = await call.model_calls("handoff_to_human", {
        "reason": "caller_requested_agent",
        "summary": "Caller has a billing question, outside rescheduling.",
        "collected_fields": {"topic": "billing"},
    })
    assert output["ok"] and output["data"]["queue"] == "bookings-tier1"

    (payload,) = call.sink.received
    assert payload["session_id"] == call.session.session_id
    assert payload["issue_summary"].startswith("Caller has a billing question")
    assert payload["verification_status"] == "unverified"
    assert payload["attempted_tool_calls"] == []  # nothing ran before the handoff itself
    assert payload["recent_turns"][-1]["text"] == "I want to speak to a person about my bill"

    closing = await call.responses(2)
    assert SAY_HANDOFF in closing["response"]["instructions"]
    await call.in_state(S.HANDOFF)

    # A caller talking over the closing message cannot pull the call back.
    call.transport.emit({"type": "input_audio_buffer.speech_started"})
    await call.agent_says(SAY_HANDOFF)
    await asyncio.wait_for(call.controller.wait_ended(), 3)

    assert path(call)[-3:] == ["TOOL_RUNNING", "HANDOFF", "ENDED"]
    assert call.session.end_reason == "handoff"
    assert call.client.of_type("call_ended") == [{"type": "call_ended", "reason": "handoff"}]
    assert call.transport.closed
    assert not call.transport.of_type("conversation.item.truncate")


async def test_silence_gets_one_check_in_then_a_clean_hangup(call):
    await call.start()

    check_in = await call.responses(2)  # nobody spoke for silence_timeout_s
    assert SAY_CHECK_IN in check_in["response"]["instructions"]
    await call.agent_says(SAY_CHECK_IN)

    goodbye = await call.responses(3)
    assert SAY_SILENCE_GOODBYE in goodbye["response"]["instructions"]
    await call.agent_says(SAY_SILENCE_GOODBYE)
    await asyncio.wait_for(call.controller.wait_ended(), 3)

    assert call.session.end_reason == "silence_timeout"
    assert len(call.controller.telemetry.of_type("silence_check_in")) == 1
    assert len(call.transport.of_type("response.create")) == 3
    assert not call.sink.received


async def test_caller_speech_resets_the_silence_counter(call):
    await call.start()
    await call.responses(2)
    await call.agent_says(SAY_CHECK_IN)
    await call.in_state(S.LISTENING)
    await call.caller_says("Yes, sorry, I'm here")
    await call.agent_says("No problem. What is your booking reference?")
    await call.in_state(S.LISTENING)
    # The next silence earns a fresh check-in, not a hangup.
    again = await call.responses(3)  # greeting, first check-in, and now this one
    assert SAY_CHECK_IN in again["response"]["instructions"]


async def test_abrupt_model_disconnect_falls_back_and_keeps_context(make_call):
    call = make_call(faults={"ws_disconnect_after_s": 0.15})
    await call.start()
    await call.caller_says("BK-1001, 064 123 4567")
    await asyncio.wait_for(call.controller.wait_ended(), 3)

    assert call.controller.telemetry.of_type("fault_injected")
    (notice,) = call.client.of_type("notice")
    assert "technical problem" in notice["say"]
    (payload,) = call.sink.received
    assert payload["reason"] == "upstream_disconnect"
    assert payload["recent_turns"][-1]["role"] == "caller"
    assert path(call)[-2:] == ["HANDOFF", "ENDED"]
    assert call.session.end_reason == "upstream_disconnect"
    end = call.controller.telemetry.of_type("session_end")[0]
    assert end["handed_off"] is True


async def test_inbound_audio_is_resampled_and_bounded(call):
    await call.start()
    call.controller.handle_client_audio(b"\x01\x00" * 160)  # one 20 ms frame at 8 kHz
    await until(lambda: call.transport.of_type("input_audio_buffer.append"))
    appended = base64.b64decode(call.transport.of_type("input_audio_buffer.append")[0]["audio"])
    assert len(appended) == 960  # 20 ms at 24 kHz PCM16

    # With upstream stalled, the queue keeps only the newest second of audio.
    for task in call.controller._tasks:
        if task.get_name() == "uplink":
            task.cancel()
    await asyncio.sleep(0)
    call.controller.handle_client_audio(b"\x01\x00" * 160 * 80)
    assert call.controller._uplink.qsize() == call.settings.inbound_queue_max_frames
    assert call.controller.inbound_dropped_frames == 30


# ----------------------------------------------------------- WebSocket bridge


class AutoRealtime(FakeRealtime):
    """Answers like the API would, so the FastAPI bridge can be tested end to end."""

    async def send(self, event):
        await super().send(event)
        if event["type"] == "session.update":
            self.emit({"type": "session.updated", "session": {}})
        elif event["type"] == "response.create":
            self.emit({"type": "response.created", "response": {"id": "resp_1"}})
            self.emit({"type": "response.output_audio.delta", "response_id": "resp_1",
                       "item_id": "item_1", "content_index": 0, "delta": pcm24k(200)})
            self.emit({"type": "response.done", "response": {"id": "resp_1", "status": "completed"}})


def test_websocket_bridge_streams_mulaw_frames_and_tears_down():
    transport = AutoRealtime()

    async def factory(_settings):
        return transport

    app = create_app(fast_settings(silence_timeout_s=30), transport_factory=factory)
    with TestClient(app) as client, client.websocket_connect("/ws/call?codec=ulaw") as ws:
        states, frames = [], []
        while states.count("LISTENING") < 2:  # until the greeting has played out
            message = ws.receive()
            if message.get("bytes") is not None:
                frames.append(message["bytes"])
            else:
                event = json.loads(message["text"])
                if event["type"] == "state":
                    states.append(event["state"])
        assert states == ["INITIALIZING", "LISTENING", "THINKING", "SPEAKING", "LISTENING"]
        assert len(frames) == 10 and all(len(frame) == 160 for frame in frames)  # 200 ms of mu-law

        ws.send_bytes(b"\xff" * 160)
        ws.send_text('{"type": "hangup"}')
        while True:
            message = ws.receive()
            if message.get("text") and '"call_ended"' in message["text"]:
                break
    assert transport.closed
    assert transport.of_type("input_audio_buffer.append")
