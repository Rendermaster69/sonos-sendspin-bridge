"""A Sonos that hangs or loses the stream is restarted; the calibration's shared Sonos offset."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sonos_sendspin_bridge.calibration import SegmentResult
from sonos_sendspin_bridge.calibrator import Calibrator
from sonos_sendspin_bridge.config import BridgeConfig, ZoneConfig
from sonos_sendspin_bridge.native import NativeGroups
from sonos_sendspin_bridge.session import CalibrationRun, PlayerInfo
from sonos_sendspin_bridge.sonos import SonosDirectory
from sonos_sendspin_bridge.timing import PlaybackModel
from sonos_sendspin_bridge.zone import STALL_S, Zone


class FakeSpeaker:
    name, ip = "Fake", "127.0.0.1"

    def __init__(self, zone: Zone) -> None:
        self.uri, self.state = "http://x" + zone.stream_path, "TRANSITIONING"

    async def current_uri(self) -> str:
        return self.uri

    async def transport_state(self) -> str:
        return self.state


def make_zone(tmp_path: Path, name: str = "A", offset=lambda: 0.0, **kw) -> Zone:
    zone = Zone(ZoneConfig(speaker="127.0.0.1", name=name, **kw), data_dir=tmp_path / name,
                directory=SonosDirectory(), stream_base_url=lambda: "http://x", connection_mode="connect",
                server_url="ws://127.0.0.1:9/sendspin", listen_port=0, unpaired_access=True, sonos_offset_ms=offset)
    zone.starts = 0  # type: ignore[attr-defined]

    async def restart(force: bool = False) -> bool:
        zone.starts += 1  # type: ignore[attr-defined]
        return True

    zone.ensure_sonos_playing = restart  # type: ignore[method-assign]
    zone.speaker = FakeSpeaker(zone)  # type: ignore[assignment]
    zone.stream_active = True
    zone._last_restart = time.monotonic() - 100
    return zone


async def test_stuck_position_restarts_once(tmp_path: Path) -> None:
    zone = make_zone(tmp_path)
    assert not await zone._check_stall(50)
    assert not await zone._check_stall(51)
    assert not await zone._check_stall(51)  # not stuck long enough yet
    zone._progress = (time.monotonic() - STALL_S - 1, 51)
    assert await zone._check_stall(51)
    assert zone.starts == 1 and zone.stats["recoveries"] == 1
    zone._progress = (time.monotonic() - STALL_S - 1, 51)
    assert not await zone._check_stall(51)  # backoff


async def test_paused_or_idle_is_left_alone(tmp_path: Path) -> None:
    zone = make_zone(tmp_path)
    zone.speaker.state = "PAUSED_PLAYBACK"
    zone._progress = (time.monotonic() - 60, 51)
    assert not await zone._check_stall(51)
    zone.speaker.state, zone.stream_active = "STOPPED", False
    assert not await zone._check_stall(51)
    assert zone.starts == 0


async def test_lost_stream_reconnects_unless_other_source(tmp_path: Path) -> None:
    zone = make_zone(tmp_path)
    zone.last_activity = time.monotonic() - 60  # the stream has been going for a while
    zone.speaker.uri = "x-rincon-stream:other"
    await zone._check_lost_stream()
    assert zone.starts == 0
    zone.speaker.uri = "http://x" + zone.stream_path
    zone.model = PlaybackModel(44100, 0.0)
    await zone._check_lost_stream()
    assert zone.starts == 0  # still connected
    zone.model = None
    await zone._check_lost_stream()
    await zone._check_lost_stream()
    assert zone.starts == 1


async def test_negative_delay_asks_for_more_lead(tmp_path: Path) -> None:
    assert make_zone(tmp_path, extra_delay_ms=30).lead_time_ms == 1900
    assert make_zone(tmp_path, extra_delay_ms=-499.4).lead_time_ms == 2400


async def test_timing_ready_waits_for_the_measurement(tmp_path: Path) -> None:
    zone = make_zone(tmp_path)
    zone._timing_changed = time.monotonic() - 60
    assert not zone.timing_ready
    zone.model = PlaybackModel(44100, 0.0)
    assert not zone.timing_ready  # no position measurement yet
    for k in range(1, 15):
        zone.lock.add_poll(k * 1e6 - 10_000, k * 1e6 - 5_000, k - 1)
        zone.lock.add_poll(k * 1e6 - 1_000, k * 1e6 + 4_000, k)
    assert zone.timing_ready
    zone._timing_changed = time.monotonic()
    assert not zone.timing_ready  # it just jumped


def result(offset_s: float) -> SegmentResult:
    onsets = np.array([10.0, 11.1, 12.0, 13.2, 14.0])
    return SegmentResult(True, "", onsets + 3.0 + offset_s, onsets, 5, 5)


@pytest.mark.parametrize("old", [0.0, -519.5])
async def test_apply_shares_the_sonos_offset(tmp_path: Path, old: float) -> None:
    cfg = BridgeConfig()
    zones = {n: make_zone(tmp_path, n, lambda: cfg.sonos_offset_ms) for n in ("a", "b", "c")}
    zones["b"].cfg.extra_delay_ms = old
    bridge = SimpleNamespace(cfg=cfg, zones=zones, save=lambda: None, ip="x")
    bridge.native = NativeGroups(bridge)  # type: ignore[arg-type]
    cal = Calibrator(bridge)  # type: ignore[arg-type]
    cal.run = CalibrationRun({"ref": PlayerInfo("ref", "Ref"), "a": PlayerInfo("a", "A", "a", 0.0)}, "ref")
    cal.run.add("ref", "r", 0.0, result(0.0))
    cal.run.add("a", "r", 0.0, result(0.5))
    cal.apply()
    assert zones["a"].total_delay_ms == pytest.approx(-500, abs=0.1)
    if old:  # tuned before: untouched. Never tuned (c): follows the others.
        assert zones["b"].total_delay_ms == pytest.approx(old, abs=0.1)
        assert zones["c"].total_delay_ms == pytest.approx(-509.75, abs=0.1)
    else:
        assert zones["b"].total_delay_ms == zones["c"].total_delay_ms == pytest.approx(-500, abs=0.1)


class PlayingSpeaker(FakeSpeaker):
    """Accepts play commands; the Sonos itself fetches the stream a bit later."""

    def __init__(self, zone: Zone) -> None:
        super().__init__(zone)
        self.uri, self.plays, self.stops = "", 0, 0

    async def play_stream(self, url: str, title: str, mime: str) -> None:
        self.uri, self.plays = url, self.plays + 1

    async def stop(self) -> None:
        self.stops += 1


def real_zone(tmp_path: Path) -> Zone:
    zone = make_zone(tmp_path, volume_mode="fixed")
    del zone.ensure_sonos_playing  # the real one
    zone.speaker = PlayingSpeaker(zone)  # type: ignore[assignment]
    return zone


async def test_a_start_is_not_cut_off_by_a_second_one(tmp_path: Path) -> None:
    zone = real_zone(tmp_path)
    zone.last_activity = time.monotonic() - 100
    assert await zone.ensure_sonos_playing()
    assert await zone.ensure_sonos_playing()  # still connecting
    await zone._check_lost_stream()
    assert zone.speaker.plays == 1 and zone.stats["recoveries"] == 0
    zone._last_start = time.monotonic() - 60  # never connected: now it is really lost
    await zone._check_lost_stream()
    assert zone.speaker.plays == 2 and zone.stats["recoveries"] == 1


async def test_idle_release_and_start_again(tmp_path: Path) -> None:
    zone = real_zone(tmp_path)
    await zone.ensure_sonos_playing()
    zone.model = PlaybackModel(44100, 0.0)
    assert not await zone.stop_sonos(only_idle=True)  # music is playing
    zone.stream_active = False
    assert await zone.stop_sonos(only_idle=True)
    assert zone.speaker.stops == 1 and not zone.session_writer_running
    zone.stream_active = True
    assert await zone.ensure_sonos_playing()  # the Sonos still shows our address, but must play again
    assert zone.speaker.plays == 2
