"""Structured JSON event log and per-turn latency tracking.

One JSON object per line, so the output can be shipped as is to any log
pipeline. Timings use `time.perf_counter()` (monotonic, sub-millisecond).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger("voice_agent")


class Telemetry:
    """Session-scoped JSON logger. Keeps events in memory for tests and debug endpoints."""

    def __init__(
        self,
        session_id: str,
        sink: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.events: list[dict[str, Any]] = []
        self._sink = sink
        self._t0 = time.perf_counter()

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {
            "ts": round(time.time(), 3),
            "t_ms": round((time.perf_counter() - self._t0) * 1000, 1),
            "session_id": self.session_id,
            "event": event,
            **fields,
        }
        self.events.append(record)
        logger.info(json.dumps(record, default=str))
        if self._sink is not None:
            self._sink(record)
        return record

    def of_type(self, event: str) -> list[dict[str, Any]]:
        return [record for record in self.events if record["event"] == event]


@dataclass
class TurnMetrics:
    turn_id: int
    trigger: str  # "caller" (speech ended) or "agent" (greeting, check-in, closing)
    started_at: float
    speech_end_at: float | None = None
    first_audio_at: float | None = None
    ended_at: float | None = None
    tool_execution_ms: float = 0.0
    tool_calls: int = 0
    interrupted: bool = False
    played_ms_at_interrupt: int | None = None
    dropped_ms_at_interrupt: int | None = None
    outcome: str = "open"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def speech_end_to_first_audio_ms(self) -> float | None:
        if self.speech_end_at is None or self.first_audio_at is None:
            return None
        return round((self.first_audio_at - self.speech_end_at) * 1000, 1)

    @property
    def total_turn_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        start = self.speech_end_at if self.speech_end_at is not None else self.started_at
        return round((self.ended_at - start) * 1000, 1)

    def as_record(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "trigger": self.trigger,
            "outcome": self.outcome,
            "speech_end_to_first_audio_ms": self.speech_end_to_first_audio_ms,
            "tool_execution_ms": round(self.tool_execution_ms, 1),
            "tool_calls": self.tool_calls,
            "total_turn_ms": self.total_turn_ms,
            "interrupted": self.interrupted,
            "played_ms_at_interrupt": self.played_ms_at_interrupt,
            "dropped_ms_at_interrupt": self.dropped_ms_at_interrupt,
        }


class TurnTracker:
    """Tracks one open turn at a time and emits a `turn` event when it closes.

    A turn starts when the caller stops speaking (or the agent starts talking
    on its own) and ends when the agent's audio has finished playing, was
    interrupted, or the call ended. Tool round trips stay inside the same turn.
    """

    def __init__(self, telemetry: Telemetry) -> None:
        self._telemetry = telemetry
        self._next_id = 1
        self.current: TurnMetrics | None = None
        self.completed: list[TurnMetrics] = []

    def begin(self, trigger: str) -> TurnMetrics:
        if self.current is not None:
            return self.current
        self.current = TurnMetrics(self._next_id, trigger, time.perf_counter())
        self._next_id += 1
        return self.current

    def mark_speech_end(self) -> None:
        turn = self.begin("caller")
        turn.speech_end_at = time.perf_counter()

    def mark_first_audio(self) -> None:
        turn = self.begin("agent")
        if turn.first_audio_at is None:
            turn.first_audio_at = time.perf_counter()

    def add_tool(self, duration_ms: float) -> None:
        turn = self.begin("agent")
        turn.tool_execution_ms += duration_ms
        turn.tool_calls += 1

    def mark_interrupted(self, played_ms: int, dropped_ms: int) -> None:
        turn = self.begin("agent")
        turn.interrupted = True
        turn.played_ms_at_interrupt = played_ms
        turn.dropped_ms_at_interrupt = dropped_ms

    def end(self, outcome: str) -> TurnMetrics | None:
        turn = self.current
        if turn is None:
            return None
        turn.ended_at = time.perf_counter()
        turn.outcome = outcome
        self.current = None
        self.completed.append(turn)
        self._telemetry.log("turn", **turn.as_record())
        return turn

    def summary(self) -> dict[str, Any]:
        latencies = [
            t.speech_end_to_first_audio_ms
            for t in self.completed
            if t.speech_end_to_first_audio_ms is not None
        ]
        return {
            "turns": len(self.completed),
            "interruptions": sum(1 for t in self.completed if t.interrupted),
            "avg_speech_end_to_first_audio_ms": (
                round(sum(latencies) / len(latencies), 1) if latencies else None
            ),
            "max_speech_end_to_first_audio_ms": max(latencies) if latencies else None,
            "tool_execution_ms": round(sum(t.tool_execution_ms for t in self.completed), 1),
        }
