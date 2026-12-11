"""Telephony <-> OpenAI Realtime audio adapter.

Telephony side: 8 kHz mono, either PCM16 little-endian or G.711 mu-law.
Realtime side:  24 kHz mono PCM16 little-endian.

The ratio is exactly 3, so resampling is a polyphase-style FIR:
  up:   insert two zeros after every sample, then low-pass (gain 3)
  down: low-pass, then keep every third sample
Both resamplers are streaming: they keep filter history between chunks so
frame boundaries do not click, and chunked output equals one-shot output.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

TELEPHONY_RATE = 8_000
REALTIME_RATE = 24_000
RATIO = REALTIME_RATE // TELEPHONY_RATE  # 3
PCM16_DTYPE = np.dtype("<i2")

# ---------------------------------------------------------------- G.711 mu-law

_ULAW_BIAS = 0x84
_ULAW_CLIP = 32635


def _build_ulaw_decode_table() -> np.ndarray:
    u = (~np.arange(256, dtype=np.uint8)).astype(np.int32) & 0xFF
    exponent = (u >> 4) & 0x07
    mantissa = u & 0x0F
    magnitude = (((mantissa << 3) + _ULAW_BIAS) << exponent) - _ULAW_BIAS
    return np.where(u & 0x80, -magnitude, magnitude).astype(np.int16)


def _build_ulaw_encode_table() -> np.ndarray:
    # Indexed by the int16 sample reinterpreted as uint16.
    samples = np.arange(65536, dtype=np.uint16).view(np.int16).astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(samples), _ULAW_CLIP) + _ULAW_BIAS
    exponent = np.zeros_like(magnitude)
    for threshold in (0x100, 0x200, 0x400, 0x800, 0x1000, 0x2000, 0x4000):
        exponent += magnitude >= threshold
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8)


_ULAW_DECODE = _build_ulaw_decode_table()
_ULAW_ENCODE = _build_ulaw_encode_table()


def ulaw_to_pcm16(data: bytes) -> bytes:
    """G.711 mu-law bytes -> PCM16 LE bytes (1 byte in, 2 bytes out)."""
    return _ULAW_DECODE[np.frombuffer(data, dtype=np.uint8)].astype(PCM16_DTYPE).tobytes()


def pcm16_to_ulaw(data: bytes) -> bytes:
    """PCM16 LE bytes -> G.711 mu-law bytes (2 bytes in, 1 byte out)."""
    samples = np.frombuffer(data, dtype=PCM16_DTYPE)
    return _ULAW_ENCODE[samples.view(np.uint16)].tobytes()


# ------------------------------------------------------------------ resampling


def design_lowpass(num_taps: int = 63, cutoff_hz: float = 3300.0) -> np.ndarray:
    """Hamming-windowed sinc low-pass at the 24 kHz rate, unity DC gain.

    Cutoff sits below the 4 kHz telephony Nyquist so that images (when going
    up) and aliases (when going down) land in the stop band. 63 taps cost
    31 samples of delay at 24 kHz, about 1.3 ms per direction.
    """
    n = np.arange(num_taps) - (num_taps - 1) / 2
    fc = cutoff_hz / REALTIME_RATE
    taps = 2 * fc * np.sinc(2 * fc * n) * np.hamming(num_taps)
    return taps / taps.sum()


def _to_pcm16_bytes(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype(PCM16_DTYPE).tobytes()


class Upsampler:
    """Streaming 8 kHz -> 24 kHz PCM16 resampler."""

    def __init__(self, taps: np.ndarray | None = None) -> None:
        base = design_lowpass() if taps is None else taps
        self._taps = base * RATIO  # make up for the energy lost to zero stuffing
        self._history = np.zeros(len(self._taps) - 1)

    def reset(self) -> None:
        self._history[:] = 0.0

    def process(self, pcm8k: bytes) -> bytes:
        samples = np.frombuffer(pcm8k, dtype=PCM16_DTYPE)
        if samples.size == 0:
            return b""
        stuffed = np.zeros(samples.size * RATIO)
        stuffed[::RATIO] = samples
        buffer = np.concatenate([self._history, stuffed])
        self._history = buffer[-(len(self._taps) - 1):]
        return _to_pcm16_bytes(np.convolve(buffer, self._taps, mode="valid"))


class Downsampler:
    """Streaming 24 kHz -> 8 kHz PCM16 resampler."""

    def __init__(self, taps: np.ndarray | None = None) -> None:
        self._taps = design_lowpass() if taps is None else taps
        self._history = np.zeros(len(self._taps) - 1)
        self._phase = 0  # index in the next chunk of the next sample to keep

    def reset(self) -> None:
        self._history[:] = 0.0
        self._phase = 0

    def process(self, pcm24k: bytes) -> bytes:
        samples = np.frombuffer(pcm24k, dtype=PCM16_DTYPE)
        if samples.size == 0:
            return b""
        buffer = np.concatenate([self._history, samples.astype(np.float64)])
        self._history = buffer[-(len(self._taps) - 1):]
        filtered = np.convolve(buffer, self._taps, mode="valid")
        kept = filtered[self._phase::RATIO]
        self._phase = (self._phase - samples.size) % RATIO
        return _to_pcm16_bytes(kept)


# --------------------------------------------------------------------- framing


class Framer:
    """Re-chunks an arbitrary byte stream into fixed-size frames."""

    def __init__(self, frame_bytes: int) -> None:
        if frame_bytes <= 0:
            raise ValueError("frame_bytes must be positive")
        self.frame_bytes = frame_bytes
        self._pending = bytearray()

    def reset(self) -> None:
        self._pending.clear()

    def push(self, data: bytes) -> list[bytes]:
        self._pending.extend(data)
        frames: list[bytes] = []
        while len(self._pending) >= self.frame_bytes:
            frames.append(bytes(self._pending[: self.frame_bytes]))
            del self._pending[: self.frame_bytes]
        return frames


def telephony_frame_bytes(codec: str, frame_ms: int) -> int:
    samples = TELEPHONY_RATE * frame_ms // 1000
    return samples if codec == "ulaw" else samples * 2


class InboundPipeline:
    """Caller audio (8 kHz PCM16 or mu-law, any chunking) -> 24 kHz PCM16 frames."""

    def __init__(self, codec: str, frame_ms: int = 20) -> None:
        self.codec = codec
        self._framer = Framer(telephony_frame_bytes(codec, frame_ms))
        self._upsampler = Upsampler()

    def process(self, data: bytes) -> list[bytes]:
        out: list[bytes] = []
        for frame in self._framer.push(data):
            pcm8k = ulaw_to_pcm16(frame) if self.codec == "ulaw" else frame
            out.append(self._upsampler.process(pcm8k))
        return out


class OutboundPipeline:
    """Model audio (24 kHz PCM16, any chunking) -> fixed telephony frames."""

    def __init__(self, codec: str, frame_ms: int = 20) -> None:
        self.codec = codec
        self._downsampler = Downsampler()
        # Frame on the PCM16 side, then encode, so mu-law frames stay sample aligned.
        self._framer = Framer(telephony_frame_bytes("pcm16", frame_ms))
        self._odd = b""  # a dangling byte when a delta splits a 16-bit sample

    def reset(self) -> None:
        self._downsampler.reset()
        self._framer.reset()
        self._odd = b""

    def process(self, pcm24k: bytes) -> list[bytes]:
        data = self._odd + pcm24k
        if len(data) % 2:
            data, self._odd = data[:-1], data[-1:]
        else:
            self._odd = b""
        frames = self._framer.push(self._downsampler.process(data))
        if self.codec == "ulaw":
            return [pcm16_to_ulaw(frame) for frame in frames]
        return frames


# ------------------------------------------------------------ playback buffer


@dataclass
class _Segment:
    item_id: str
    start_ms: float  # position on the playout timeline where this item began
    sent_ms: float = 0.0


class PlaybackBuffer:
    """Bounded, paced queue of outbound frames. The server is the playback authority.

    The model produces audio much faster than real time. Instead of dumping it
    on the client, frames are released at real-time pace plus a small lead
    (`lead_ms`, the client's jitter cushion). That gives two properties:

    * a barge-in can drop everything not yet released with one `flush()`,
      leaving at most `lead_ms` of audio in the client, and
    * the server knows how much of each item the caller actually heard, which
      is what `conversation.item.truncate` needs.

    `max_ms` bounds memory: beyond it the oldest queued audio is dropped.
    Time is passed in explicitly so pacing is deterministic under test.
    """

    def __init__(self, frame_ms: int = 20, max_ms: int = 30_000, lead_ms: int = 100) -> None:
        self.frame_ms = frame_ms
        self.max_frames = max(1, max_ms // frame_ms)
        self.lead_ms = lead_ms
        self._queue: deque[tuple[str, bytes]] = deque()
        self._origin: float | None = None  # wall time of timeline position 0
        self._sent_ms = 0.0
        self._segments: list[_Segment] = []
        self.overflow_dropped_frames = 0

    # --- producer side ---
    def push(self, item_id: str, frame: bytes) -> None:
        if len(self._queue) >= self.max_frames:
            self._queue.popleft()
            self.overflow_dropped_frames += 1
        self._queue.append((item_id, frame))

    # --- consumer side ---
    def _elapsed_ms(self, now: float) -> float:
        return 0.0 if self._origin is None else (now - self._origin) * 1000

    def pop_due(self, now: float) -> list[bytes]:
        """Frames that should go to the client now to keep it `lead_ms` ahead."""
        if not self._queue:
            return []
        if self._origin is None or self._elapsed_ms(now) >= self._sent_ms:
            # Nothing is audible any more (first audio, or an underrun): re-anchor.
            self._origin = now
            self._sent_ms = 0.0
            self._segments.clear()
        due: list[bytes] = []
        while self._queue and self._sent_ms - self._elapsed_ms(now) < self.lead_ms:
            item_id, frame = self._queue.popleft()
            if not self._segments or self._segments[-1].item_id != item_id:
                self._segments.append(_Segment(item_id, self._sent_ms))
            self._segments[-1].sent_ms += self.frame_ms
            self._sent_ms += self.frame_ms
            due.append(frame)
        return due

    def position(self, now: float) -> tuple[str | None, int]:
        """(item_id, played_ms) for the item the caller is hearing right now."""
        if not self._segments:
            if self._queue:  # queued but nothing released yet
                return self._queue[0][0], 0
            return None, 0
        elapsed = self._elapsed_ms(now)
        current = self._segments[0]
        for segment in self._segments:
            if segment.start_ms <= elapsed:
                current = segment
        played = min(max(elapsed - current.start_ms, 0.0), current.sent_ms)
        return current.item_id, int(played)

    def flush(self) -> int:
        """Drop everything not yet released. Returns the milliseconds dropped."""
        dropped = len(self._queue) * self.frame_ms
        self._queue.clear()
        self._origin = None
        self._sent_ms = 0.0
        self._segments.clear()
        return dropped

    @property
    def queued_ms(self) -> int:
        return len(self._queue) * self.frame_ms

    def is_playing(self, now: float) -> bool:
        """True while audio is queued here or still playing out of the client's lead."""
        if self._queue:
            return True
        return self._origin is not None and self._elapsed_ms(now) < self._sent_ms
