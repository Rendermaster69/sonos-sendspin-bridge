"""End to end: a real Sendspin server streams to a zone; a fake Sonos reads the WAV stream.

Checks that the audio arrives bit-exact and that each output sample carries
the content the server scheduled for the moment the (modelled) Sonos plays it.
"""

from __future__ import annotations

import asyncio
import contextlib
import socket
from pathlib import Path

import numpy as np
import pytest
from aiohttp import ClientSession, web

pytest.importorskip("sendspin")

from aiosendspin.noise import Identity  # noqa: E402
from aiosendspin.server import AudioFormat, ClientAddedEvent  # noqa: E402
from sendspin.serve.server import SendspinPlayerServer  # noqa: E402

from sonos_sendspin_bridge.audio import bench_onsets_s, calibration_track, chirp_a  # noqa: E402
from sonos_sendspin_bridge.calibration import detect_chirps, match_track, matched_envelope  # noqa: E402
from sonos_sendspin_bridge.config import ZoneConfig  # noqa: E402
from sonos_sendspin_bridge.sonos import SonosDirectory  # noqa: E402
from sonos_sendspin_bridge.zone import Zone  # noqa: E402

RATE = 48000
MOD = 32000


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def source_chunk(start: int, n: int) -> bytes:
    v = ((np.arange(start, start + n) % MOD) + 1).astype("<i2")
    return np.stack([v, v], axis=1).tobytes()


async def test_stream_is_bit_exact_and_on_time(tmp_path: Path) -> None:
    loop = asyncio.get_running_loop()
    server = SendspinPlayerServer(loop=loop, identity=Identity.generate(), server_name="test", allow_unencrypted=True)
    server_port = free_port()
    pushed = asyncio.Event()

    async def push(group) -> None:
        stream = group.start_stream()
        fmt = AudioFormat(sample_rate=RATE, bit_depth=16, channels=2)
        i = 0
        while True:
            stream.prepare_audio(source_chunk(i, 960), fmt)
            await stream.commit_audio()
            i += 960
            pushed.set()
            await stream.sleep_to_limit_buffer(max_buffer_us=3_000_000)

    tasks: list[asyncio.Task] = []

    def on_event(srv, event) -> None:
        if isinstance(event, ClientAddedEvent):
            client = srv.get_client(event.client_id)
            tasks.append(asyncio.create_task(push(client.group)))

    server.add_event_listener(on_event)
    await server.start_server(port=server_port, host="127.0.0.1", discover_clients=False)

    http_port = free_port()
    cfg = ZoneConfig(speaker="127.0.0.1", name="E2E", takeover=False, auto_measure=False,
                     volume_mode="fixed", sample_rate=RATE, prefill_ms=800, startup_latency_ms=300)
    zone = Zone(
        cfg,
        data_dir=tmp_path / "zone",
        directory=SonosDirectory(),
        stream_base_url=lambda: f"http://127.0.0.1:{http_port}",
        connection_mode="connect",
        server_url=f"ws://127.0.0.1:{server_port}/sendspin",
        listen_port=0,
        unpaired_access=True,
    )
    received: list[tuple[int, int]] = []  # (buffer index of first sample, its source value)
    original_add = zone.buffer.add

    def spy_add(ts: int, frames: np.ndarray) -> None:
        if len(received) < 50:
            received.append((round(zone.buffer.ts_to_index(ts)), int(frames[0, 0])))
        original_add(ts, frames)

    zone.buffer.add = spy_add  # type: ignore[method-assign]

    app = web.Application()
    app.router.add_get("/stream/{zone}.wav", zone.serve)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", http_port).start()
    try:
        await zone.start()
        await asyncio.wait_for(pushed.wait(), 15)
        for _ in range(100):
            if zone.link.client and zone.link.client.is_time_synchronized():
                break
            await asyncio.sleep(0.1)
        assert zone.stream_active, "stream/start never arrived"

        data = bytearray()
        async with ClientSession() as session, session.get(f"http://127.0.0.1:{http_port}{zone.stream_path}") as resp:
            assert resp.status == 200
            deadline = loop.time() + 6.0
            async for chunk in resp.content.iter_chunked(8192):
                data.extend(chunk)
                if loop.time() > deadline:
                    break
            model, client = zone.model, zone.link.client
            assert model is not None and client is not None

        assert data[:4] == b"RIFF"
        pcm = np.frombuffer(bytes(data[44 : 44 + (len(data) - 44) // 4 * 4]), dtype="<i2").reshape(-1, 2)
        left = pcm[:, 0].astype(np.int64)
        nz = np.flatnonzero(left)
        assert len(nz) > RATE * 2, "less than 2 s of audio arrived"

        # 1. Bit exact: consecutive samples step by exactly one (mod MOD).
        seg = left[nz[0] :]
        steps = np.diff(seg) % MOD
        assert (steps == 1).mean() > 0.999, (seg[:12].tolist(), zone.cursor.jumps, zone.cursor.slips, zone.stats)
        assert np.array_equal(pcm[nz[0] :, 0], pcm[nz[0] :, 1])

        # 2. On time: content index of the last output sample == model prediction.
        n = len(left) - 1
        ref_index, ref_value = received[-1]
        value = int(left[n])
        # Source value v sits at buffer index ref_index + (v - ref_value) (mod MOD);
        # MOD samples is 0.67 s, far more than any timing error, so take the nearest wrap.
        ideal = zone.buffer.ts_to_index(client.compute_server_time(int(model.audible_time_us(n))))
        actual = ref_index + ((value - ref_value) % MOD)
        actual += round((ideal - actual) / MOD) * MOD
        assert abs(actual - ideal) <= 3, f"off by {actual - ideal:.1f} samples"
        assert zone.cursor.jumps <= 1
    finally:
        await zone.stop()
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            await server.close()
        await runner.cleanup()


TRACK = calibration_track(RATE, seconds=30)[:, 0]


def track_chunk(start: int, n: int) -> bytes:
    v = np.take(TRACK, np.arange(start, start + n), mode="wrap").astype("<i2")
    return np.stack([v, v], axis=1).tobytes()


@pytest.mark.parametrize("bench", [False, True])
async def test_calibration_track_plays_and_mute_silences(tmp_path: Path, bench: bool) -> None:
    """The calibration chirps reach the Sonos stream; muting for calibration silences it
    while the timing keeps running."""
    loop = asyncio.get_running_loop()
    server = SendspinPlayerServer(loop=loop, identity=Identity.generate(), server_name="test", allow_unencrypted=True)
    server_port = free_port()
    pushed = asyncio.Event()

    async def push(group) -> None:
        stream = group.start_stream()
        fmt = AudioFormat(sample_rate=RATE, bit_depth=16, channels=2)
        i = 0
        while True:
            stream.prepare_audio(track_chunk(i, 960), fmt)
            await stream.commit_audio()
            i += 960
            pushed.set()
            await stream.sleep_to_limit_buffer(max_buffer_us=3_000_000)

    tasks: list[asyncio.Task] = []
    server.add_event_listener(
        lambda srv, ev: isinstance(ev, ClientAddedEvent)
        and tasks.append(asyncio.create_task(push(srv.get_client(ev.client_id).group)))
    )
    await server.start_server(port=server_port, host="127.0.0.1", discover_clients=False)

    http_port = free_port()
    cfg = ZoneConfig(speaker="127.0.0.1", name="Cal", takeover=False, auto_measure=False,
                     volume_mode="fixed", sample_rate=RATE, prefill_ms=800, startup_latency_ms=300)
    zone = Zone(
        cfg,
        data_dir=tmp_path / "zone",
        directory=SonosDirectory(),
        stream_base_url=lambda: f"http://127.0.0.1:{http_port}",
        connection_mode="connect",
        server_url=f"ws://127.0.0.1:{server_port}/sendspin",
        listen_port=0,
        unpaired_access=True,
        sonos_offset_ms=lambda: 12.5,
    )
    content: dict[int, np.ndarray] = {}
    original_add = zone.buffer.add
    zone.set_pattern(bench)
    listen_s = 15.0 if bench else 4.0

    def spy_add(ts: int, frames: np.ndarray) -> None:
        content[round(zone.buffer.ts_to_index(ts))] = frames[:, 0].copy()
        original_add(ts, frames)

    zone.buffer.add = spy_add  # type: ignore[method-assign]
    app = web.Application()
    app.router.add_get("/stream/{zone}.wav", zone.serve)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", http_port).start()
    try:
        await zone.start()
        await asyncio.wait_for(pushed.wait(), 15)
        for _ in range(100):
            if zone.link.client and zone.link.client.is_time_synchronized():
                break
            await asyncio.sleep(0.1)
        assert zone.total_delay_ms == 12.5
        data = bytearray()
        muted_at = None
        async with ClientSession() as http, http.get(f"http://127.0.0.1:{http_port}{zone.stream_path}") as resp:
            start = loop.time()
            async for chunk in resp.content.iter_chunked(8192):
                data.extend(chunk)
                if muted_at is None and loop.time() > start + listen_s:
                    zone.set_calibration_mute(True)
                    muted_at = len(data)
                if loop.time() > start + listen_s + 4.0:
                    break
        assert zone.model is not None
        pcm = np.frombuffer(bytes(data[44 : 44 + (len(data) - 44) // 4 * 4]), dtype="<i2").reshape(-1, 2)[:, 0]
        before = pcm[: (muted_at - 44) // 4].astype(np.float64)
        if bench:  # its own beeps, on its own schedule
            times, _, _ = detect_chirps(before, RATE, down=True)
            _, hit, _, _ = match_track(times, bench_onsets_s(), tol=0.001)
            assert len(hit) >= 4 and len(hit) == len(times)
        else:
            env = matched_envelope(before, chirp_a(RATE).astype(np.float64))
            assert env.max() > 1000, "no chirps in the stream before muting"
        tail = pcm[-RATE:]
        assert not tail.any(), "zone still audible after calibration mute"
        assert zone.status()["calibration_muted"] is True
    finally:
        await zone.stop()
        for t in tasks:
            t.cancel()
        with contextlib.suppress(Exception):
            await server.close()
        await runner.cleanup()
