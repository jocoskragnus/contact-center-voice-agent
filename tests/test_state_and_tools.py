import asyncio

import pytest

from src.state.session import (
    VALID_TRANSITIONS,
    CallSession,
    CallState,
    IdempotencyLedger,
    InvalidTransition,
)
from src.tools.executor import SAY_HANDOFF, SAY_TIMEOUT

S = CallState
LOOKUP = {"reference_id": "BK-1001", "caller_phone": "064 123 4567"}
RESCHEDULE = {
    "reference_id": "BK-1001",
    "new_slot": "2026-12-15T10:00",
    "idempotency_key": "BK-1001:2026-12-15T10:00",
}

# ------------------------------------------------------------- state machine


def test_state_machine_walks_a_full_call():
    session = CallSession()
    path = [S.LISTENING, S.THINKING, S.TOOL_RUNNING, S.THINKING, S.SPEAKING, S.LISTENING,
            S.THINKING, S.TOOL_RUNNING, S.HANDOFF, S.ENDED]
    for state in path:
        assert session.transition(state, "test")
    assert [t.target for t in session.transitions] == path
    assert session.end_reason == "test"


@pytest.mark.parametrize("source,target", [
    (S.INITIALIZING, S.SPEAKING),
    (S.LISTENING, S.SPEAKING),
    (S.LISTENING, S.TOOL_RUNNING),
    (S.TOOL_RUNNING, S.SPEAKING),
    (S.HANDOFF, S.LISTENING),
    (S.ENDED, S.LISTENING),
])
def test_state_machine_rejects_invalid_transitions(source, target):
    session = CallSession()
    session.state = source
    with pytest.raises(InvalidTransition):
        session.transition(target, "test")
    assert session.state is source


def test_every_live_state_can_end_and_ended_is_terminal():
    assert all(S.ENDED in targets for state, targets in VALID_TRANSITIONS.items() if state is not S.ENDED)
    assert VALID_TRANSITIONS[S.ENDED] == frozenset()
    assert CallSession().transition(S.INITIALIZING, "noop") is False


async def test_ledger_runs_concurrent_duplicates_once():
    ledger, runs = IdempotencyLedger(), 0

    async def operation() -> str:
        nonlocal runs
        runs += 1
        await asyncio.sleep(0.02)
        return "done"

    results = await asyncio.gather(*(ledger.run_once("k", operation) for _ in range(5)))
    assert runs == 1
    assert [value for value, _ in results] == ["done"] * 5
    assert [replayed for _, replayed in results].count(False) == 1


# --------------------------------------------------------------------- tools


async def test_happy_path_lookup_then_reschedule(executor_env):
    executor, session, booking, _, _ = executor_env()

    lookup = await executor.execute("lookup_booking", LOOKUP)
    assert lookup.ok and lookup.data["current_slot"] == "2026-12-14T09:00"
    assert session.verification_status == "verified"

    result = await executor.execute("reschedule_booking", RESCHEDULE)
    assert result.ok and result.attempts == 1 and not result.cached
    assert result.data["previous_slot"] == "2026-12-14T09:00"
    assert booking.bookings["BK-1001"].slot == "2026-12-15T10:00"
    assert "2026-12-14T09:00" in booking.available_slots  # old slot is released
    assert [c["tool"] for c in session.attempted_tool_calls] == ["lookup_booking", "reschedule_booking"]


async def test_idempotent_retry_does_not_duplicate_the_mutation(executor_env):
    executor, session, booking, _, _ = executor_env()
    await executor.execute("lookup_booking", LOOKUP)

    first = await executor.execute("reschedule_booking", RESCHEDULE)
    retry = await executor.execute("reschedule_booking", RESCHEDULE)
    assert first.ok and retry.ok
    assert retry.cached and not first.cached
    assert retry.data == first.data  # same confirmation number
    assert booking.mutation_count == 1
    assert len(session.ledger) == 1

    # Duplicates racing each other are also collapsed into one backend call.
    other = {**RESCHEDULE, "new_slot": "2026-12-17T09:00", "idempotency_key": "BK-1001:second"}
    burst = await asyncio.gather(*(executor.execute("reschedule_booking", other) for _ in range(4)))
    assert all(r.ok for r in burst) and booking.mutation_count == 2
    assert sum(1 for r in burst if not r.cached) == 1


async def test_transient_503_is_retried_with_backoff_then_succeeds(executor_env):
    executor, _, booking, _, faults = executor_env(tool_transient_503_count=2)
    result = await executor.execute("lookup_booking", LOOKUP)
    assert result.ok and result.attempts == 3
    assert faults.calls_seen == 3
    failed = executor.telemetry.of_type("tool_attempt_failed")
    assert [e["error"] for e in failed] == ["unavailable", "unavailable"]
    assert booking.mutation_count == 0


async def test_tool_timeout_returns_spoken_fallback_and_changes_nothing(executor_env):
    executor, session, booking, _, faults = executor_env()
    await executor.execute("lookup_booking", LOOKUP)
    faults.tool_timeout = True

    result = await executor.execute("reschedule_booking", RESCHEDULE)
    assert not result.ok and result.error == "timeout"
    assert result.attempts == 3  # 1 try + 2 bounded retries
    assert result.say == SAY_TIMEOUT
    assert booking.mutation_count == 0
    assert booking.bookings["BK-1001"].slot == "2026-12-14T09:00"

    # A transient failure is not cached: once the backend recovers, the same key works.
    faults.tool_timeout = False
    recovered = await executor.execute("reschedule_booking", RESCHEDULE)
    assert recovered.ok and not recovered.cached and booking.mutation_count == 1


async def test_validation_errors_never_reach_the_backend(executor_env):
    executor, session, _, _, faults = executor_env()
    bad_ref = await executor.execute("lookup_booking", {"reference_id": "1001", "caller_phone": "0641234567"})
    bad_json = await executor.execute("lookup_booking", '{"reference_id": ')
    extra = await executor.execute("lookup_booking", {**LOOKUP, "admin": True})
    bad_slot = await executor.execute("reschedule_booking", {**RESCHEDULE, "new_slot": "next tuesday"})
    unknown = await executor.execute("delete_booking", {})
    assert [r.error for r in (bad_ref, bad_json, extra, bad_slot)] == ["validation_error"] * 4
    assert unknown.error == "unknown_tool"
    assert faults.calls_seen == 0
    assert len(session.attempted_tool_calls) == 5  # failures are still on the audit trail


async def test_reschedule_is_blocked_until_the_caller_is_verified(executor_env):
    executor, session, booking, _, faults = executor_env()
    blocked = await executor.execute("reschedule_booking", RESCHEDULE)
    assert blocked.error == "not_verified" and faults.calls_seen == 0

    wrong_phone = await executor.execute("lookup_booking", {**LOOKUP, "caller_phone": "0600000000"})
    assert wrong_phone.error == "verification_failed"
    assert session.verification_status == "failed"
    assert (await executor.execute("reschedule_booking", RESCHEDULE)).error == "not_verified"

    # Verified for BK-1001 does not unlock a different booking.
    await executor.execute("lookup_booking", LOOKUP)
    other = await executor.execute("reschedule_booking", {**RESCHEDULE, "reference_id": "BK-1002"})
    assert other.error == "not_verified" and booking.mutation_count == 0


async def test_business_errors_are_not_retried(executor_env):
    executor, _, booking, _, faults = executor_env()
    await executor.execute("lookup_booking", LOOKUP)
    taken = await executor.execute("reschedule_booking", {**RESCHEDULE, "new_slot": "2026-12-25T10:00"})
    assert taken.error == "slot_unavailable" and taken.attempts == 1
    assert "2026-12-15T10:00" in taken.data["available_slots"]
    assert faults.calls_seen == 2  # one lookup, one reschedule


async def test_handoff_payload_carries_full_context(executor_env):
    executor, session, _, sink, _ = executor_env()
    session.add_turn("caller", "I need to move my appointment")
    session.add_turn("agent", "Sure, what is your booking reference?")
    await executor.execute("lookup_booking", {**LOOKUP, "caller_phone": "0600000000"})

    result = await executor.execute("handoff_to_human", {
        "reason": "verification_failed",
        "summary": "Caller could not be verified for BK-1001 and wants to reschedule.",
        "collected_fields": {"reference_id": "BK-1001", "desired_slot": "2026-12-15T10:00"},
    })
    assert result.ok and result.say == SAY_HANDOFF and result.data["ticket_id"] == "HO-0001"

    (payload,) = sink.received
    assert set(payload) >= {
        "session_id", "verification_status", "attempted_tool_calls", "issue_summary", "recent_turns",
    }
    assert payload["session_id"] == "sess-test"
    assert payload["verification_status"] == "failed"
    assert payload["attempted_tool_calls"][0]["tool"] == "lookup_booking"
    assert payload["attempted_tool_calls"][0]["error"] == "verification_failed"
    assert [t["role"] for t in payload["recent_turns"]] == ["caller", "agent"]
    assert payload["collected_fields"]["desired_slot"] == "2026-12-15T10:00"

    # Asking twice still produces exactly one transfer.
    again = await executor.execute("handoff_to_human", {"reason": "x", "summary": "y", "collected_fields": {}})
    assert again.cached and len(sink.received) == 1
