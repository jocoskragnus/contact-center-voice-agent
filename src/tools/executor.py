"""Tool execution: validation, timeout, bounded retry, idempotency, audit trail.

The model only proposes a tool call. This module decides what actually runs:

1. arguments are validated with Pydantic (bad input never reaches a backend),
2. state guards are enforced in code (no reschedule without a verified lookup),
3. every backend call has a timeout and bounded retries with backoff,
4. mutations go through the session's idempotency ledger,
5. every attempt is recorded on the session, success or not, so the handoff
   payload and the conversation reflect what really happened.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.config import Settings
from src.state.session import CallSession
from src.telemetry.metrics import Telemetry
from src.tools.booking_service import (
    BookingError,
    BookingService,
    HandoffSink,
    PhoneMismatch,
    TransientServiceError,
    phone_digits,
)

# Predictable spoken fallbacks. The controller makes the model say these verbatim.
SAY_TIMEOUT = (
    "I'm sorry, our booking system is taking too long to respond. "
    "I can try again, or connect you with a team member."
)
SAY_UNAVAILABLE = (
    "I'm sorry, I can't reach our booking system right now. "
    "I can try again, or connect you with a team member."
)
SAY_HANDOFF = (
    "I'm connecting you with a team member now. "
    "They will have the details of our conversation. Please hold."
)
SAY_HANDOFF_DEGRADED = (
    "I'm sorry, I could not reach our team just now. "
    "Someone will call you back on this number shortly. Goodbye."
)

TRANSIENT_ERRORS = frozenset({"timeout", "unavailable"})

# ------------------------------------------------------------------ arguments


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _normalise_reference(value: Any) -> Any:
    return value.strip().upper().replace(" ", "") if isinstance(value, str) else value


class LookupArgs(_Args):
    reference_id: str = Field(pattern=r"^BK-\d{4}$")
    caller_phone: str

    _ref = field_validator("reference_id", mode="before")(_normalise_reference)

    @field_validator("caller_phone")
    @classmethod
    def _phone(cls, value: str) -> str:
        if len(phone_digits(value)) < 7:
            raise ValueError("phone number needs at least 7 digits")
        return value


class RescheduleArgs(_Args):
    reference_id: str = Field(pattern=r"^BK-\d{4}$")
    new_slot: str
    idempotency_key: str = Field(min_length=1, max_length=128)

    _ref = field_validator("reference_id", mode="before")(_normalise_reference)

    @field_validator("new_slot")
    @classmethod
    def _slot(cls, value: str) -> str:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("new_slot must be ISO 8601, for example 2026-12-15T10:00") from exc
        return parsed.strftime("%Y-%m-%dT%H:%M")


class HandoffArgs(_Args):
    reason: str = Field(min_length=1, max_length=200)
    summary: str = Field(min_length=1, max_length=1000)
    collected_fields: dict[str, Any] = Field(default_factory=dict)


class HandoffPayload(BaseModel):
    session_id: str
    reason: str
    issue_summary: str
    verification_status: str
    verified_reference: str | None
    collected_fields: dict[str, Any]
    attempted_tool_calls: list[dict[str, Any]]
    recent_turns: list[dict[str, Any]]


class ToolResult(BaseModel):
    tool: str
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    message: str | None = None
    say: str | None = None  # spoken fallback the controller should force
    attempts: int = 0
    duration_ms: float = 0.0
    cached: bool = False

    def for_model(self) -> str:
        """The function_call_output the model sees. Kept small and unambiguous."""
        body: dict[str, Any] = {"ok": self.ok}
        if self.ok:
            body["data"] = self.data
        else:
            body["error"] = self.error
            body["message"] = self.message
            if self.data:
                body["data"] = self.data
        return json.dumps(body)


# --------------------------------------------------------- Realtime tool specs

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "lookup_booking",
        "description": (
            "Look up a booking and verify the caller. Must succeed before any "
            "booking detail is shared or changed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reference_id": {
                    "type": "string",
                    "description": "Booking reference in the form BK-1234.",
                },
                "caller_phone": {
                    "type": "string",
                    "description": "Phone number the caller says is on the booking.",
                },
            },
            "required": ["reference_id", "caller_phone"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "reschedule_booking",
        "description": (
            "Move a verified booking to a new slot. Only call after the caller "
            "confirmed the new time. Reuse the same idempotency_key when "
            "retrying the same change."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reference_id": {"type": "string"},
                "new_slot": {
                    "type": "string",
                    "description": "ISO 8601 local time, for example 2026-12-15T10:00.",
                },
                "idempotency_key": {
                    "type": "string",
                    "description": "Use '<reference_id>:<new_slot>'.",
                },
            },
            "required": ["reference_id", "new_slot", "idempotency_key"],
            "additionalProperties": False,
        },
    },
    {
        "type": "function",
        "name": "handoff_to_human",
        "description": (
            "Transfer the caller to a human agent with context. Use when the "
            "caller asks for a person, verification fails twice, a tool keeps "
            "failing, or the request is out of scope."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
                "summary": {
                    "type": "string",
                    "description": "One or two sentences on what the caller needs.",
                },
                "collected_fields": {
                    "type": "object",
                    "description": "Facts gathered so far, such as reference_id or desired_slot.",
                },
            },
            "required": ["reason", "summary", "collected_fields"],
        },
    },
]


class _BackendFailure(Exception):
    def __init__(self, code: str, attempts: int) -> None:
        super().__init__(code)
        self.code = code
        self.attempts = attempts


class ToolExecutor:
    def __init__(
        self,
        *,
        settings: Settings,
        session: CallSession,
        booking: BookingService,
        handoff_sink: HandoffSink,
        telemetry: Telemetry,
    ) -> None:
        self.settings = settings
        self.session = session
        self.booking = booking
        self.handoff_sink = handoff_sink
        self.telemetry = telemetry

    # ------------------------------------------------------------ public API

    async def execute(self, name: str, raw_arguments: str | dict[str, Any]) -> ToolResult:
        """Run one model-proposed tool call. Never raises (except cancellation)."""
        started = time.perf_counter()
        arguments: Any = raw_arguments
        try:
            if isinstance(raw_arguments, str):
                arguments = json.loads(raw_arguments or "{}")
            result = await self._dispatch(name, arguments)
        except json.JSONDecodeError as exc:
            result = ToolResult(
                tool=name, ok=False, error="validation_error",
                message=f"Arguments were not valid JSON: {exc.msg}",
            )
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            result = ToolResult(tool=name, ok=False, error="validation_error", message=problems)
        result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        self._record(name, arguments, result)
        return result

    async def handoff(
        self, reason: str, summary: str, collected_fields: dict[str, Any] | None = None
    ) -> ToolResult:
        """Server-initiated handoff (for example after losing the model connection)."""
        return await self.execute(
            "handoff_to_human",
            {"reason": reason, "summary": summary, "collected_fields": collected_fields or {}},
        )

    def build_handoff_payload(self, args: HandoffArgs) -> HandoffPayload:
        session = self.session
        return HandoffPayload(
            session_id=session.session_id,
            reason=args.reason,
            issue_summary=args.summary,
            verification_status=session.verification_status,
            verified_reference=session.verified_reference,
            collected_fields=args.collected_fields,
            attempted_tool_calls=list(session.attempted_tool_calls),
            recent_turns=session.recent_turns(self.settings.recent_turns_in_handoff),
        )

    # -------------------------------------------------------------- dispatch

    async def _dispatch(self, name: str, arguments: Any) -> ToolResult:
        if not isinstance(arguments, dict):
            return ToolResult(
                tool=name, ok=False, error="validation_error",
                message="Arguments must be a JSON object.",
            )
        if name == "lookup_booking":
            return await self._lookup(LookupArgs.model_validate(arguments))
        if name == "reschedule_booking":
            return await self._reschedule(RescheduleArgs.model_validate(arguments))
        if name == "handoff_to_human":
            return await self._handoff(HandoffArgs.model_validate(arguments))
        return ToolResult(
            tool=name, ok=False, error="unknown_tool", message=f"No tool named {name}."
        )

    async def _lookup(self, args: LookupArgs) -> ToolResult:
        name = "lookup_booking"
        try:
            data, attempts = await self._call_backend(
                lambda: self.booking.lookup(args.reference_id, args.caller_phone)
            )
        except PhoneMismatch as exc:
            self.session.mark_verification_failed()
            hint = (
                " Verification has failed twice, offer a handoff to a team member."
                if self.session.failed_verifications >= 2 else ""
            )
            return ToolResult(
                tool=name, ok=False, error=exc.code, message=str(exc) + hint, attempts=1
            )
        except BookingError as exc:
            return ToolResult(tool=name, ok=False, error=exc.code, message=str(exc), attempts=1)
        except _BackendFailure as exc:
            return self._transient(name, exc)
        self.session.mark_verified(args.reference_id)
        return ToolResult(tool=name, ok=True, data=data, attempts=attempts)

    async def _reschedule(self, args: RescheduleArgs) -> ToolResult:
        name = "reschedule_booking"
        # State guard enforced in code, not in the prompt.
        if (
            self.session.verification_status != "verified"
            or self.session.verified_reference != args.reference_id
        ):
            return ToolResult(
                tool=name, ok=False, error="not_verified",
                message="Run lookup_booking successfully for this reference first.",
            )

        async def run() -> ToolResult:
            try:
                data, attempts = await self._call_backend(
                    lambda: self.booking.reschedule(
                        args.reference_id, args.new_slot, args.idempotency_key
                    )
                )
            except BookingError as exc:
                return ToolResult(
                    tool=name, ok=False, error=exc.code, message=str(exc),
                    data=exc.details or None, attempts=1,
                )
            except _BackendFailure as exc:
                return self._transient(name, exc)
            return ToolResult(tool=name, ok=True, data=data, attempts=attempts)

        result, replayed = await self.session.ledger.run_once(
            (self.session.session_id, args.idempotency_key),
            run,
            # Definitive outcomes are replayed. Transient failures are not stored,
            # so a later retry with the same key really retries.
            cache_if=lambda r: r.error not in TRANSIENT_ERRORS,
        )
        if replayed:
            result = result.model_copy(update={"cached": True, "attempts": 0})
        return result

    async def _handoff(self, args: HandoffArgs) -> ToolResult:
        name = "handoff_to_human"

        async def run() -> ToolResult:
            payload = self.build_handoff_payload(args).model_dump()
            try:
                receipt, attempts = await self._call_backend(
                    lambda: self.handoff_sink.emit(payload)
                )
            except _BackendFailure as exc:
                # Keep the payload so it can still be delivered out of band.
                self.session.handoff_payload = payload
                return ToolResult(
                    tool=name, ok=False, error=exc.code, attempts=exc.attempts,
                    message="The handoff system did not respond.", say=SAY_HANDOFF_DEGRADED,
                )
            self.session.handoff_payload = payload
            return ToolResult(tool=name, ok=True, data=receipt, attempts=attempts, say=SAY_HANDOFF)

        # One handoff per call, however many times the model asks.
        result, replayed = await self.session.ledger.run_once(
            (self.session.session_id, "__handoff__"),
            run,
            cache_if=lambda r: r.ok,
        )
        if replayed:
            result = result.model_copy(update={"cached": True, "attempts": 0})
        return result

    # ------------------------------------------------------ timeout and retry

    async def _call_backend(
        self, operation: Callable[[], Awaitable[dict[str, Any]]]
    ) -> tuple[dict[str, Any], int]:
        """Timeout per attempt, bounded retries with exponential backoff.

        Only transient failures are retried. Business errors propagate at once.
        """
        settings = self.settings
        max_attempts = settings.tool_max_retries + 1
        last_error = "unavailable"
        for attempt in range(1, max_attempts + 1):
            try:
                value = await asyncio.wait_for(operation(), timeout=settings.tool_timeout_s)
                return value, attempt
            except asyncio.TimeoutError:
                last_error = "timeout"
            except TransientServiceError:
                last_error = "unavailable"
            self.telemetry.log(
                "tool_attempt_failed", attempt=attempt, max_attempts=max_attempts, error=last_error
            )
            if attempt < max_attempts:
                delay = min(
                    settings.tool_backoff_base_s * 2 ** (attempt - 1), settings.tool_backoff_max_s
                )
                await asyncio.sleep(delay)
        raise _BackendFailure(last_error, max_attempts)

    @staticmethod
    def _transient(name: str, failure: _BackendFailure) -> ToolResult:
        timed_out = failure.code == "timeout"
        return ToolResult(
            tool=name, ok=False, error=failure.code, attempts=failure.attempts,
            message=(
                "The booking system timed out. Nothing was changed."
                if timed_out else "The booking system is unavailable. Nothing was changed."
            ),
            say=SAY_TIMEOUT if timed_out else SAY_UNAVAILABLE,
        )

    def _record(self, name: str, arguments: Any, result: ToolResult) -> None:
        record = {
            "tool": name,
            "arguments": arguments if isinstance(arguments, dict) else {"raw": str(arguments)},
            "ok": result.ok,
            "error": result.error,
            "attempts": result.attempts,
            "cached": result.cached,
            "duration_ms": result.duration_ms,
        }
        self.session.record_tool_call(record)
        self.telemetry.log("tool_call", **record)
