"""Deterministic in-memory stand-ins for the CRM/booking API and the CCaaS handoff API.

They behave like real remote services where it matters for the agent:
calls are async, can fail transiently, can hang, and the mutation endpoint
honours an idempotency key.
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import asdict, dataclass
from typing import Any

from src.config import FaultInjection


class TransientServiceError(Exception):
    """A retryable failure, the mock's version of HTTP 503."""

    status_code = 503


class BookingError(Exception):
    """A definitive business outcome. Retrying will not change it."""

    code = "booking_error"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.details = details


class BookingNotFound(BookingError):
    code = "not_found"


class PhoneMismatch(BookingError):
    code = "verification_failed"


class SlotUnavailable(BookingError):
    code = "slot_unavailable"


class FaultInjector:
    """Runtime-mutable copy of the fault flags, consulted before every backend call."""

    def __init__(self, faults: FaultInjection | None = None) -> None:
        faults = faults or FaultInjection()
        self.tool_timeout = faults.tool_timeout
        self.transient_503_remaining = faults.tool_transient_503_count
        self.calls_seen = 0

    async def before_call(self) -> None:
        self.calls_seen += 1
        if self.tool_timeout:
            await asyncio.sleep(3600)  # cancelled by the executor's timeout
        if self.transient_503_remaining > 0:
            self.transient_503_remaining -= 1
            raise TransientServiceError("503 Service Unavailable (injected)")


@dataclass
class Booking:
    reference_id: str
    customer_name: str
    phone: str
    service: str
    slot: str  # ISO local time, minute precision


def _seed_bookings() -> dict[str, Booking]:
    rows = [
        Booking("BK-1001", "Ana Petrovic", "+381641234567", "Dental check-up", "2026-12-14T09:00"),
        Booking("BK-1002", "Marko Jovanovic", "+381601112223", "Physiotherapy", "2026-12-14T11:30"),
        Booking("BK-1003", "Sara Nikolic", "+381655550199", "Eye exam", "2026-12-16T15:00"),
    ]
    return {row.reference_id: row for row in rows}


_SEED_SLOTS = ("2026-12-15T10:00", "2026-12-15T14:30", "2026-12-17T09:00", "2026-12-18T16:00")


def phone_digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def phones_match(stored: str, given: str) -> bool:
    """Compare on the last 7 digits so country and trunk prefixes do not matter."""
    a, b = phone_digits(stored), phone_digits(given)
    return len(b) >= 7 and a[-7:] == b[-7:]


class BookingService:
    def __init__(self, faults: FaultInjector | None = None, latency_s: float = 0.0) -> None:
        self.faults = faults or FaultInjector()
        self.latency_s = latency_s
        self.bookings: dict[str, Booking] = {}
        self.available_slots: list[str] = []
        self.mutation_count = 0
        self._applied: dict[str, dict[str, Any]] = {}
        self.reset()

    def reset(self) -> None:
        self.bookings = _seed_bookings()
        self.available_slots = list(_SEED_SLOTS)
        self.mutation_count = 0
        self._applied = {}

    async def _enter(self) -> None:
        await self.faults.before_call()
        if self.latency_s:
            await asyncio.sleep(self.latency_s)

    async def lookup(self, reference_id: str, caller_phone: str) -> dict[str, Any]:
        await self._enter()
        booking = self.bookings.get(reference_id)
        if booking is None:
            raise BookingNotFound(f"No booking with reference {reference_id}.")
        if not phones_match(booking.phone, caller_phone):
            raise PhoneMismatch("The phone number does not match the booking.")
        return {
            "reference_id": booking.reference_id,
            "customer_name": booking.customer_name,
            "service": booking.service,
            "current_slot": booking.slot,
            "available_slots": sorted(self.available_slots),
        }

    async def reschedule(
        self, reference_id: str, new_slot: str, idempotency_key: str
    ) -> dict[str, Any]:
        await self._enter()
        # Same contract as an Idempotency-Key header: a repeated key replays the
        # original outcome even if the first response never reached the caller.
        if idempotency_key in self._applied:
            return self._applied[idempotency_key]
        booking = self.bookings.get(reference_id)
        if booking is None:
            raise BookingNotFound(f"No booking with reference {reference_id}.")
        if new_slot == booking.slot:
            raise SlotUnavailable(
                "The booking is already at that time.",
                available_slots=sorted(self.available_slots),
            )
        if new_slot not in self.available_slots:
            raise SlotUnavailable(
                f"{new_slot} is not available.",
                available_slots=sorted(self.available_slots),
            )
        previous = booking.slot
        self.available_slots.remove(new_slot)
        self.available_slots.append(previous)
        booking.slot = new_slot
        self.mutation_count += 1
        result = {
            "reference_id": reference_id,
            "previous_slot": previous,
            "new_slot": new_slot,
            "confirmation": f"CONF-{reference_id[-4:]}-{self.mutation_count:03d}",
        }
        self._applied[idempotency_key] = result
        return result

    def snapshot(self) -> dict[str, Any]:
        return {
            "bookings": [asdict(b) for b in self.bookings.values()],
            "available_slots": sorted(self.available_slots),
            "mutation_count": self.mutation_count,
        }


class HandoffSink:
    """Mock CCaaS endpoint that receives warm-transfer context for a human agent."""

    def __init__(self, faults: FaultInjector | None = None) -> None:
        self.faults = faults or FaultInjector()
        self.received: list[dict[str, Any]] = []

    async def emit(self, payload: dict[str, Any]) -> dict[str, Any]:
        await self.faults.before_call()
        self.received.append(payload)
        return {"ticket_id": f"HO-{len(self.received):04d}", "queue": "bookings-tier1"}
