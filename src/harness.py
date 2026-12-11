"""CLI audio harness: acts as a telephony client against the local server.

Streams an 8 kHz mono 16-bit WAV (or silence) at real-time pace in the chosen
codec, records what the agent says, and prints every server event.

  python -m src.harness --wav caller.wav --codec ulaw --out agent.wav
  python -m src.harness --seconds 25            # pure silence: exercises check-in + hangup
"""
from __future__ import annotations

import argparse
import asyncio
import json
import wave

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from src.audio.codec import TELEPHONY_RATE, pcm16_to_ulaw, ulaw_to_pcm16

FRAME_SAMPLES = TELEPHONY_RATE // 50  # 20 ms


def _load_wav(path: str) -> bytes:
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (TELEPHONY_RATE, 1, 2):
            raise SystemExit("input WAV must be 8 kHz, mono, 16-bit PCM")
        return wav.readframes(wav.getnframes())


async def run(args: argparse.Namespace) -> None:
    pcm = _load_wav(args.wav) if args.wav else b""
    total_frames = int(args.seconds * 50)
    silence = b"\x00\x00" * FRAME_SAMPLES
    received = bytearray()
    query = f"codec={args.codec}"
    if args.fault_tool_timeout:
        query += "&fault_tool_timeout=1"
    if args.fault_503_count:
        query += f"&fault_503_count={args.fault_503_count}"
    if args.fault_ws_disconnect_after_s:
        query += f"&fault_ws_disconnect_after_s={args.fault_ws_disconnect_after_s}"

    async with connect(f"{args.url}?{query}", max_size=None) as ws:

        async def send() -> None:
            loop = asyncio.get_running_loop()
            start = loop.time()
            for index in range(total_frames):
                chunk = pcm[index * FRAME_SAMPLES * 2:(index + 1) * FRAME_SAMPLES * 2]
                frame = chunk.ljust(FRAME_SAMPLES * 2, b"\x00") if chunk else silence
                await ws.send(pcm16_to_ulaw(frame) if args.codec == "ulaw" else frame)
                await asyncio.sleep(max(0.0, start + (index + 1) * 0.02 - loop.time()))
            await ws.send(json.dumps({"type": "hangup"}))

        sender = asyncio.create_task(send())
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    received.extend(ulaw_to_pcm16(message) if args.codec == "ulaw" else message)
                else:
                    print(message)
                    if json.loads(message).get("type") in {"call_ended", "error"}:
                        break
        except ConnectionClosed:
            pass
        finally:
            sender.cancel()

    if args.out:
        with wave.open(args.out, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(TELEPHONY_RATE)
            wav.writeframes(bytes(received))
        print(f"wrote {len(received) / 2 / TELEPHONY_RATE:.1f}s of agent audio to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/call")
    parser.add_argument("--wav", help="caller audio: 8 kHz mono 16-bit WAV (default: silence)")
    parser.add_argument("--out", help="write the agent's audio to this WAV")
    parser.add_argument("--codec", choices=["pcm16", "ulaw"], default="ulaw")
    parser.add_argument("--seconds", type=float, default=30.0, help="call length before hangup")
    parser.add_argument("--fault-tool-timeout", action="store_true")
    parser.add_argument("--fault-503-count", type=int, default=0)
    parser.add_argument("--fault-ws-disconnect-after-s", type=float, default=0.0)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
