"""FastAPI bridge: browser or harness (telephony audio over WS) <-> CallController.

Wire protocol on /ws/call:
  client -> server  binary: 8 kHz audio in the negotiated codec (pcm16 or ulaw)
                    text:   {"type": "hangup"}
  server -> client  binary: 20 ms frames of 8 kHz audio in the same codec
                    text:   state / transcript / tool / clear / notice / call_ended events
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from src.config import FaultInjection, Settings
from src.realtime.client import CallController, OpenAIRealtimeTransport, RealtimeTransport
from src.tools.booking_service import BookingService, FaultInjector, HandoffSink

logging.basicConfig(level=logging.INFO, format="%(message)s")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
TransportFactory = Callable[[Settings], Awaitable[RealtimeTransport]]


async def _openai_transport(settings: Settings) -> RealtimeTransport:
    return await OpenAIRealtimeTransport(settings).connect()


class WebSocketClientChannel:
    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws
        self._open = True

    async def send_audio(self, frame: bytes) -> None:
        if self._open:
            try:
                await self._ws.send_bytes(frame)
            except Exception:  # noqa: BLE001 - client went away mid-send
                self._open = False

    async def send_event(self, event: dict[str, Any]) -> None:
        if self._open:
            try:
                await self._ws.send_text(json.dumps(event))
            except Exception:  # noqa: BLE001
                self._open = False


def _settings_for_call(base: Settings, query: dict[str, str]) -> Settings:
    """Per-call overrides from the query string, so the demo can flip faults live."""
    faults = FaultInjection(
        tool_timeout=query.get("fault_tool_timeout", "") in {"1", "true"} or base.faults.tool_timeout,
        tool_transient_503_count=int(
            query.get("fault_503_count") or base.faults.tool_transient_503_count
        ),
        ws_disconnect_after_s=(
            float(query["fault_ws_disconnect_after_s"])
            if query.get("fault_ws_disconnect_after_s")
            else base.faults.ws_disconnect_after_s
        ),
    )
    codec = query.get("codec") or base.client_codec
    return base.model_copy(update={"faults": faults, "client_codec": codec})


def create_app(
    settings: Settings | None = None, transport_factory: TransportFactory | None = None
) -> FastAPI:
    app = FastAPI(title="Contact-center voice agent")
    app.state.settings = settings or Settings.from_env()
    app.state.transport_factory = transport_factory or _openai_transport
    app.state.booking = BookingService()
    app.state.handoffs = HandoffSink()
    app.state.last_events = []

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/bookings")
    async def bookings() -> dict[str, Any]:
        return app.state.booking.snapshot()

    @app.get("/api/handoffs")
    async def handoffs() -> list[dict[str, Any]]:
        return app.state.handoffs.received

    @app.get("/api/telemetry")
    async def telemetry() -> list[dict[str, Any]]:
        """JSON events of the most recent call."""
        return app.state.last_events

    @app.post("/api/reset")
    async def reset() -> dict[str, str]:
        app.state.booking.reset()
        app.state.handoffs.received.clear()
        return {"status": "reset"}

    @app.websocket("/ws/call")
    async def call(ws: WebSocket) -> None:
        await ws.accept()
        channel = WebSocketClientChannel(ws)
        try:
            call_settings = _settings_for_call(app.state.settings, dict(ws.query_params))
            transport = await app.state.transport_factory(call_settings)
        except Exception as exc:  # noqa: BLE001 - report setup failures to the page
            await channel.send_event({"type": "error", "message": str(exc)})
            await ws.close()
            return

        # Faults are per call, the booking data is shared so changes stay visible.
        injector = FaultInjector(call_settings.faults)
        booking: BookingService = app.state.booking
        sink: HandoffSink = app.state.handoffs
        booking.faults = injector
        sink.faults = injector

        controller = CallController(
            settings=call_settings, transport=transport, client=channel,
            booking=booking, handoff_sink=sink,
        )
        app.state.last_events = controller.telemetry.events
        await controller.start()
        reader = asyncio.create_task(_read_client(ws, controller))
        try:
            await controller.wait_ended()
        finally:
            reader.cancel()
            try:
                await ws.close()
            except Exception:  # noqa: BLE001 - already closed by the client
                pass

    return app


async def _read_client(ws: WebSocket, controller: CallController) -> None:
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if (data := message.get("bytes")) is not None:
                controller.handle_client_audio(data)
            elif (text := message.get("text")) is not None:
                try:
                    payload = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if payload.get("type") == "hangup":
                    await controller.shutdown("client_hangup")
                    return
    except WebSocketDisconnect:
        pass
    await controller.shutdown("client_disconnect")


app = create_app()
