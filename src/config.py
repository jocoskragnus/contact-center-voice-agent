"""Typed settings for the voice agent.

Everything tunable lives here so that tests can build a `Settings` with tiny
timeouts and the demo can flip fault-injection flags per call.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

ClientCodec = Literal["pcm16", "ulaw"]


class FaultInjection(BaseModel):
    """Deterministic failure switches used by the demo and the eval suite."""

    # Every backend (CRM / CCaaS) call hangs until the per-call timeout fires.
    tool_timeout: bool = False
    # The next N backend calls raise a transient 503 before succeeding.
    tool_transient_503_count: int = Field(default=0, ge=0)
    # Abruptly drop the OpenAI Realtime socket this many seconds into the call.
    ws_disconnect_after_s: float | None = Field(default=None, gt=0)


class Settings(BaseModel):
    # --- OpenAI Realtime ---
    openai_api_key: str = ""
    realtime_model: str = "gpt-realtime"
    realtime_url: str = "wss://api.openai.com/v1/realtime"
    voice: str = "marin"
    transcription_model: str = "gpt-4o-mini-transcribe"
    vad_threshold: float = 0.5
    vad_prefix_padding_ms: int = 300
    vad_silence_duration_ms: int = 500

    # --- Telephony side audio ---
    client_codec: ClientCodec = "pcm16"
    frame_ms: int = 20
    # Upper bound on audio queued for the caller. Oldest audio is dropped beyond it.
    playback_buffer_max_ms: int = 30_000
    # How far ahead of real time we let the client buffer (its jitter cushion).
    playback_lead_ms: int = 100
    # Upper bound on caller audio waiting to be sent upstream (frames of frame_ms).
    inbound_queue_max_frames: int = 50

    # --- Tool execution ---
    tool_timeout_s: float = 3.0
    tool_max_retries: int = 2
    tool_backoff_base_s: float = 0.2
    tool_backoff_max_s: float = 2.0

    # --- Turn-taking ---
    silence_timeout_s: float = 8.0
    silence_poll_s: float = 0.1
    max_silence_prompts: int = 1
    # Safety net: never wait longer than this for a closing message to play.
    closing_message_max_s: float = 15.0

    # --- Handoff ---
    recent_turns_in_handoff: int = 6

    faults: FaultInjection = Field(default_factory=FaultInjection)

    @classmethod
    def from_env(cls, env_file: str | Path | None = ".env") -> "Settings":
        """Build settings from process env, optionally seeded from a .env file."""
        env = dict(_read_env_file(env_file)) if env_file else {}
        env.update(os.environ)

        def get(name: str, default: str | None = None) -> str | None:
            value = env.get(name)
            return value if value not in (None, "") else default

        faults = FaultInjection(
            tool_timeout=_as_bool(get("FAULT_TOOL_TIMEOUT", "0")),
            tool_transient_503_count=int(get("FAULT_TOOL_503_COUNT", "0") or 0),
            ws_disconnect_after_s=(
                float(v) if (v := get("FAULT_WS_DISCONNECT_AFTER_S")) else None
            ),
        )
        fields: dict[str, object] = {"faults": faults}
        mapping = {
            "OPENAI_API_KEY": "openai_api_key",
            "REALTIME_MODEL": "realtime_model",
            "REALTIME_URL": "realtime_url",
            "REALTIME_VOICE": "voice",
            "CLIENT_CODEC": "client_codec",
            "TOOL_TIMEOUT_S": "tool_timeout_s",
            "TOOL_MAX_RETRIES": "tool_max_retries",
            "SILENCE_TIMEOUT_S": "silence_timeout_s",
        }
        for env_name, field in mapping.items():
            if (value := get(env_name)) is not None:
                fields[field] = value
        return cls.model_validate(fields)


def _as_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _read_env_file(path: str | Path) -> list[tuple[str, str]]:
    file = Path(path)
    if not file.is_file():
        return []
    pairs: list[tuple[str, str]] = []
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        pairs.append((key.strip(), value.strip().strip('"').strip("'")))
    return pairs
