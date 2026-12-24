"""The Sonos side of streaming: several requests at once, stuck ones, and getting back up quickly."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from aiohttp import ClientSession, web
from test_native import house, play, settle  # noqa: F401 - fixture
from test_recovery import PlayingSpeaker, make_zone

from sonos_sendspin_bridge import zone as zone_mod
from sonos_sendspin_bridge.zone import Zone

RATE = 44100


def content(index: np.ndarray) -> np.ndarray:
    """Every content sample tells where it is (repeats after 0.68 s)."""
    return (index % 30000 + 1).astype(np.int16)


@pytest.fixture
async def rig(tmp_path: Path) -> AsyncIterator[Any]:
    zone: Zone = make_zone(tmp_path, volume_mode="fixed", prefill_ms=600, startup_latency_ms=200, auto_measure=False)
    now = time.monotonic_ns() // 1000
    client = SimpleNamespace(is_time_synchronized=lambda: True, compute_server_time=lambda t: t,
                             now_us=lambda: time.monotonic_ns() // 1000, output_delay_ms=0.0)
    zone.link.client = client  # type: ignore[assignment]
    first = round(zone.buffer.ts_to_index(now - 1_000_000))
    idx = np.arange(first, first + 30 * RATE)
    for k in range(0, len(idx), 4410):
        zone.buffer.add(round(zone.buffer.index_to_ts(idx[k])), np.repeat(content(idx[k : k + 4410])[:, None], 2, 1))
    zone.session_token = "t1"
    app = web.Application()
    app.router.add_get("/stream/{zone}.wav", zone.serve)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with ClientSession() as http:
        yield SimpleNamespace(zone=zone, http=http, url=f"http://127.0.0.1:{port}{zone.stream_path}?s=")
    zone.stream_active = False
    zone._close_connections()
    await runner.cleanup()


async def read(resp: Any, seconds: float) -> np.ndarray:
    data = bytearray()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with contextlib.suppress(TimeoutError):
            chunk = await asyncio.wait_for(resp.content.readany(), max(0.01, end - time.monotonic()))
            if not chunk:
                break
            data += chunk
    return np.frombuffer(bytes(data[: len(data) // 4 * 4]), dtype="<i2").reshape(-1, 2)[:, 0].astype(int)


def unbroken(pcm: np.ndarray) -> bool:
    step = np.diff(pcm)
    return bool(len(pcm) > RATE // 2 and np.all((step == 1) | (step == -29999)))


async def test_a_second_request_does_not_cut_off_the_first(rig: Any) -> None:
    """24 December: two requests 3 ms apart; the Sonos dropped the second and wanted to play the first."""
    main = await rig.http.get(rig.url + "t1")
    probe = await rig.http.get(rig.url + "t1")
    head = await read(main, 0.3)
    probe.close()
    pcm = np.concatenate([head, await read(main, 1.5)])
    assert unbroken(pcm[22:]), "the stream that plays was interrupted"
    assert len(rig.zone.connections) == 1 and rig.zone.session_writer_running
    assert rig.zone._last_closed is None and rig.zone.stats["recoveries"] == 0
    main.close()


async def test_the_later_request_can_be_the_real_one(rig: Any) -> None:
    probe = await rig.http.get(rig.url + "t1")
    await asyncio.sleep(0.4)
    main = await rig.http.get(rig.url + "t1")
    probe.close()
    assert unbroken((await read(main, 1.5))[22:])
    assert rig.zone.model is rig.zone.connections[0].model
    main.close()


async def test_a_stuck_request_does_not_hold_up_the_music(rig: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(zone_mod, "WRITE_STUCK_S", 0.3)
    stuck = await rig.http.get(rig.url + "t1")
    conn = rig.zone.connections[0]
    main = await rig.http.get(rig.url + "t1")
    conn.writing_since = time.monotonic() - 1  # the Sonos takes nothing from this one
    assert conn.stuck
    rig.zone._choose_primary()
    assert rig.zone._primary is rig.zone.connections[1]
    assert unbroken((await read(main, 1.0))[22:])
    stuck.close()
    main.close()


async def test_a_new_play_command_replaces_the_old_stream(rig: Any) -> None:
    old = await rig.http.get(rig.url + "t1")
    rig.zone.session_token = "t2"
    new = await rig.http.get(rig.url + "t2")
    assert [c.token for c in rig.zone.connections] == ["t2"]
    async with rig.http.get(rig.url + "t1") as late:
        assert late.status == 410
    assert unbroken((await read(new, 1.0))[22:])
    old.close()
    new.close()


async def test_a_lost_stream_is_back_within_two_seconds(rig: Any) -> None:
    zone = rig.zone
    speaker = PlayingSpeaker(zone)
    speaker.uri, speaker.state = "http://x" + zone.stream_path, "STOPPED"
    zone.speaker = speaker
    del zone.ensure_sonos_playing  # the real one
    zone._last_start = time.monotonic()  # it had only just started
    main = await rig.http.get(rig.url + "t1")
    await read(main, 0.2)
    main.close()
    for _ in range(40):
        await asyncio.sleep(0.05)
        if speaker.plays:
            break
    assert speaker.plays == 1 and zone.recent_losses == 1
    assert zone.session_token != "t1"


async def test_two_restarts_at_once_are_one(tmp_path: Path) -> None:
    zone = make_zone(tmp_path, volume_mode="fixed")
    del zone.ensure_sonos_playing
    speaker = zone.speaker = PlayingSpeaker(zone)  # type: ignore[assignment]
    quick = speaker.play_stream

    async def slow(*args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.05)
        await quick(*args, **kwargs)

    speaker.play_stream = slow  # type: ignore[method-assign]
    await asyncio.gather(*(zone.ensure_sonos_playing(force=True) for _ in range(3)))
    assert zone.speaker.plays == 1


async def test_a_start_that_failed_does_not_block_the_next_song(tmp_path: Path) -> None:
    zone = make_zone(tmp_path, volume_mode="fixed")
    del zone.ensure_sonos_playing
    zone.speaker = PlayingSpeaker(zone)  # type: ignore[assignment]
    await zone.ensure_sonos_playing()
    zone._last_closed = time.monotonic() - 2  # the Sonos fetched the stream and dropped it
    assert not zone.connecting
    await zone.ensure_sonos_playing()
    assert zone.speaker.plays == 2


async def test_no_reconnect_without_music(rig: Any) -> None:
    speaker = PlayingSpeaker(rig.zone)
    speaker.uri = "http://x" + rig.zone.stream_path
    rig.zone.speaker = speaker
    main = await rig.http.get(rig.url + "t1")
    rig.zone.stream_active = False
    main.close()
    await asyncio.sleep(1.4)
    assert speaker.plays == 0 and rig.zone.starts == 0


async def test_a_group_that_keeps_failing_plays_apart(house: Any) -> None:  # noqa: F811
    for z in (house.a, house.b, house.c):
        play(z, "g")
    await settle(house)
    assert house.home.leader_of == {"b": "a", "c": "a"}
    for _ in range(3):
        house.a._losses.append(time.monotonic())
        house.native.trouble(house.a)
    await settle(house)
    assert house.home.leader_of == {} and house.native.status()["apart"]
    assert all(z.speaker.plays == 1 for z in (house.a, house.b, house.c))
    house.native.apart["g"] = time.monotonic() - 1  # time is up, but not in the middle of the music
    await settle(house)
    assert house.home.leader_of == {}
    for z in (house.a, house.b, house.c):
        z._on_stream_end(None)
    await settle(house)
    for z in (house.a, house.b, house.c):
        play(z, "g")
    await settle(house)
    assert house.home.leader_of == {"b": "a", "c": "a"}
