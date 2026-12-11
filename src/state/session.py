"""Call state machine, turn history and the idempotency ledger.

Concurrency model: everything runs on one asyncio event loop. `transition()`
never awaits, so a check-then-set on the state is atomic with respect to every
other coroutine. The idempotency ledger does span awaits (a tool call is in
flight while a duplicate arrives), so it tracks in-flight work with futures.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Awaitable, Callable, Hashable, TypeVar

T = TypeVar("T")


class CallState(str, Enum):
    INITIALIZING = "INITIALIZING"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    TOOL_RUNNING = "TOOL_RUNNING"
    HANDOFF = "HANDOFF"
    ENDED = "ENDED"


S = CallState

VALID_TRANSITIONS: dict[CallState, frozenset[CallState]] = {
    # Session configured upstream -> ready for the caller.
    S.INITIALIZING: frozenset({S.LISTENING, S.ENDED}),
    # Caller finished speaking, or the agent starts a turn itself (greeting, check-in).
    S.LISTENING: frozenset({S.THINKING, S.HANDOFF, S.ENDED}),
    # First audio -> SPEAKING, function call -> TOOL_RUNNING, nothing to say -> LISTENING.
    S.THINKING: frozenset({S.SPEAKING, S.TOOL_RUNNING, S.LISTENING, S.HANDOFF, S.ENDED}),
    # Playback finished or barge-in -> LISTENING. A call after a spoken preamble -> TOOL_RUNNING.
    S.SPEAKING: frozenset({S.LISTENING, S.TOOL_RUNNING, S.HANDOFF, S.ENDED}),
    # Tool output handed back to the model -> THINKING. handoff_to_human -> HANDOFF.
    S.TOOL_RUNNING: frozenset({S.THINKING, S.HANDOFF, S.ENDED}),
    # Terminal path: the closing message plays, then the call ends.
    S.HANDOFF: frozenset({S.ENDED}),
    S.ENDED: frozenset(),
}


class InvalidTransition(RuntimeError):
    def __init__(self, current: CallState, target: CallState, reason: str) -> None:
        super().__init__(f"invalid transition {current.value} -> {target.value} ({reason})")
        self.current = current
        self.target = target


@dataclass(frozen=True)
class Turn:
    role: str  # "caller" | "agent"
    text: str
    at_ms: float


@dataclass(frozen=True)
class Transition:
    source: CallState
    target: CallState
    reason: str
    at_ms: float


class IdempotencyLedger:
    """Runs an operation at most once per key and replays its result afterwards.

    A duplicate that arrives while the first call is still running waits for
    that call instead of starting a second one. Results the caller marks as
    non-cacheable (transient failures) are forgotten so a later retry can
    genuinely try again.
    """

    def __init__(self) -> None:
        self._done: dict[Hashable, Any] = {}
        self._in_flight: dict[Hashable, asyncio.Future[Any]] = {}

    def __contains__(self, key: Hashable) -> bool:
        return key in self._done

    def __len__(self) -> int:
        return len(self._done)

    async def run_once(
        self,
        key: Hashable,
        operation: Callable[[], Awaitable[T]],
        cache_if: Callable[[T], bool] = lambda _result: True,
    ) -> tuple[T, bool]:
        """Returns (result, replayed). `operation` must not raise."""
        if key in self._done:
            return self._done[key], True
        if (pending := self._in_flight.get(key)) is not None:
            return await asyncio.shield(pending), True

        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._in_flight[key] = future
        try:
            result = await operation()
        except BaseException as exc:
            # Includes cancellation. Wake any waiter, then forget the attempt.
            if not future.done():
                future.set_exception(exc)
                future.exception()  # mark retrieved, waiters still receive it
            raise
        else:
            if cache_if(result):
                self._done[key] = result
            future.set_result(result)
            return result, False
        finally:
            self._in_flight.pop(key, None)


class CallSession:
    """All per-call state. One instance per phone call."""

    def __init__(self, session_id: str | None = None) -> None:
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.state = CallState.INITIALIZING
        self._t0 = time.perf_counter()
        self.transitions: list[Transition] = []
        self.turns: list[Turn] = []
        # Verification is set only by a successful lookup_booking, never by the model.
        self.verification_status = "unverified"  # unverified | verified | failed
        self.verified_reference: str | None = None
        self.failed_verifications = 0
        self.attempted_tool_calls: list[dict[str, Any]] = []
        self.ledger = IdempotencyLedger()
        self.handoff_payload: dict[str, Any] | None = None
        self.end_reason: str | None = None

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._t0) * 1000, 1)

    # --- state machine ---
    def can_transition(self, target: CallState) -> bool:
        return target in VALID_TRANSITIONS[self.state]

    def transition(self, target: CallState, reason: str) -> bool:
        """Move to `target`. Returns False for a no-op, raises if not allowed."""
        if target is self.state:
            return False
        if not self.can_transition(target):
            raise InvalidTransition(self.state, target, reason)
        self.transitions.append(Transition(self.state, target, reason, self.elapsed_ms()))
        self.state = target
        if target is CallState.ENDED:
            self.end_reason = reason
        return True

    @property
    def is_active(self) -> bool:
        return self.state not in (CallState.HANDOFF, CallState.ENDED)

    # --- conversation record ---
    def add_turn(self, role: str, text: str) -> None:
        text = text.strip()
        if text:
            self.turns.append(Turn(role, text, self.elapsed_ms()))

    def recent_turns(self, count: int) -> list[dict[str, Any]]:
        return [asdict(turn) for turn in self.turns[-count:]]

    def record_tool_call(self, record: dict[str, Any]) -> None:
        self.attempted_tool_calls.append(record)

    # --- verification ---
    def mark_verified(self, reference_id: str) -> None:
        self.verification_status = "verified"
        self.verified_reference = reference_id

    def mark_verification_failed(self) -> None:
        self.failed_verifications += 1
        if self.verification_status != "verified":
            self.verification_status = "failed"
