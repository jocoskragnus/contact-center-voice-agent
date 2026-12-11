import numpy as np

from src.audio.codec import (
    Downsampler,
    Framer,
    InboundPipeline,
    OutboundPipeline,
    PlaybackBuffer,
    Upsampler,
    pcm16_to_ulaw,
    ulaw_to_pcm16,
)


def tone(freq_hz: float, rate: int, seconds: float = 0.5, amplitude: float = 8000.0) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    return (amplitude * np.sin(2 * np.pi * freq_hz * t)).astype("<i2").tobytes()


def rms(pcm: bytes, skip: int = 200) -> float:
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)[skip:]
    return float(np.sqrt(np.mean(samples**2)))


def test_ulaw_is_stable_for_every_code_word():
    codes = bytes(range(256))
    # 0x7F is "negative zero": it decodes to 0, which canonically encodes as 0xFF.
    expected = codes.replace(b"\x7f", b"\xff")
    assert pcm16_to_ulaw(ulaw_to_pcm16(codes)) == expected


def test_ulaw_round_trip_stays_within_companding_error():
    pcm = tone(440, 8000)
    decoded = np.frombuffer(ulaw_to_pcm16(pcm16_to_ulaw(pcm)), dtype="<i2").astype(np.int32)
    original = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    assert len(pcm16_to_ulaw(pcm)) == len(pcm) // 2
    assert np.max(np.abs(decoded - original)) <= 8000 * 0.07  # largest step near this level


def test_upsample_triples_length_and_keeps_tone():
    pcm8 = tone(1000, 8000)
    pcm24 = Upsampler().process(pcm8)
    assert len(pcm24) == 3 * len(pcm8)
    assert abs(rms(pcm24) - rms(pcm8)) / rms(pcm8) < 0.03
    spectrum = np.abs(np.fft.rfft(np.frombuffer(pcm24, dtype="<i2")[600:]))
    peak_hz = np.argmax(spectrum) * 24000 / (2 * (len(spectrum) - 1))
    assert abs(peak_hz - 1000) < 10


def test_downsample_rejects_content_above_telephony_band():
    in_band = Downsampler().process(tone(1000, 24000))
    aliasing = Downsampler().process(tone(6000, 24000))  # would fold to 2 kHz unfiltered
    assert len(in_band) == len(tone(1000, 24000)) // 3
    assert abs(rms(in_band) - rms(tone(1000, 24000))) / rms(in_band) < 0.03
    assert rms(aliasing) < rms(in_band) / 100  # more than 40 dB down


def test_streaming_resamplers_match_one_shot_output():
    pcm8, pcm24 = tone(700, 8000), tone(700, 24000)
    up, down = Upsampler(), Downsampler()
    # Uneven chunk sizes, including ones that are not a multiple of 3 samples.
    chunked_up = b"".join(up.process(pcm8[i:i + 74]) for i in range(0, len(pcm8), 74))
    chunked_down = b"".join(down.process(pcm24[i:i + 250]) for i in range(0, len(pcm24), 250))
    assert chunked_up == Upsampler().process(pcm8)
    assert chunked_down == Downsampler().process(pcm24)


def test_framer_rechunks_without_losing_bytes():
    framer = Framer(320)
    frames = framer.push(b"a" * 500) + framer.push(b"b" * 500)
    assert [len(frame) for frame in frames] == [320, 320, 320]
    assert b"".join(frames) == (b"a" * 500 + b"b" * 500)[:960]


def test_pipelines_produce_fixed_frames_for_both_codecs():
    inbound = InboundPipeline("ulaw")
    frames24 = inbound.process(b"\xff" * 400)  # 2.5 mu-law frames
    assert [len(frame) for frame in frames24] == [960, 960]  # 20 ms at 24 kHz PCM16

    assert all(len(f) == 160 for f in OutboundPipeline("ulaw").process(tone(500, 24000, 0.1)))
    pcm_out = OutboundPipeline("pcm16")
    odd_split = tone(500, 24000, 0.1)
    frames = pcm_out.process(odd_split[:1001]) + pcm_out.process(odd_split[1001:])
    assert all(len(f) == 320 for f in frames) and len(frames) == 5


def test_playback_buffer_paces_at_real_time_plus_lead():
    buffer = PlaybackBuffer(frame_ms=20, max_ms=10_000, lead_ms=100)
    for _ in range(50):  # one second of audio arrives at once
        buffer.push("item_a", b"x")
    assert len(buffer.pop_due(now=0.0)) == 5  # only the 100 ms lead is released
    assert len(buffer.pop_due(now=0.0)) == 0
    released = sum(len(buffer.pop_due(now=tick / 100)) for tick in range(1, 21))  # pump every 10 ms
    assert released == 10  # 200 ms later, exactly 200 ms more
    assert buffer.position(now=0.2) == ("item_a", 200)
    assert buffer.queued_ms == 700


def test_playback_buffer_flush_drops_unreleased_audio():
    buffer = PlaybackBuffer(frame_ms=20, max_ms=10_000, lead_ms=100)
    for _ in range(50):
        buffer.push("item_a", b"x")
    buffer.pop_due(now=0.0)
    assert buffer.position(now=0.06) == ("item_a", 60)
    assert buffer.flush() == 900
    assert buffer.queued_ms == 0 and not buffer.is_playing(now=0.06)
    assert buffer.pop_due(now=1.0) == []


def test_playback_buffer_is_bounded_and_tracks_items():
    buffer = PlaybackBuffer(frame_ms=20, max_ms=200, lead_ms=40)
    for index in range(15):
        buffer.push("old" if index < 5 else "new", bytes([index]))
    assert buffer.queued_ms == 200 and buffer.overflow_dropped_frames == 5
    assert buffer.pop_due(now=0.0) == [bytes([5]), bytes([6])]  # oldest audio was dropped
    assert buffer.position(now=0.01)[0] == "new"
    # After playout completes the buffer reports idle.
    for tick in range(1, 40):
        buffer.pop_due(now=tick / 100)
    assert buffer.queued_ms == 0 and not buffer.is_playing(now=20.0)
