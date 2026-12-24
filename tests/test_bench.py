"""Measuring from the couch: two players at once, on a phone that loses pieces of the recording."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_groups import FakeHA, ha  # noqa: F401 - fixture
from test_measure_calibration import RATE, record
from test_recovery import make_zone

from sonos_sendspin_bridge.audio import (
    bench_onsets_s,
    calibration_onsets_s,
    calibration_pcm,
    chirp_a,
    chirp_b,
)
from sonos_sendspin_bridge.bench import PatternSource
from sonos_sendspin_bridge.calibration import PairResult, analyze_recording, compare_players, detect_chirps
from sonos_sendspin_bridge.calibrator import Calibrator
from sonos_sendspin_bridge.config import BridgeConfig
from sonos_sendspin_bridge.native import NativeGroups
from sonos_sendspin_bridge.session import CalibrationRun, PlayerInfo


def drop(samples: np.ndarray, *at_s: float, ms: float = 40.0) -> np.ndarray:
    for t in sorted(at_s, reverse=True):
        i = round(t * RATE)
        samples = np.delete(samples, np.s_[i : i + round(ms / 1000 * RATE)])
    return samples


def couch(offset_ms: float, *, at: float = 60.0, seconds: float = 20.0, ref: float = 0.2, sonos: float = 0.2,
          seed: int = 0) -> np.ndarray:
    """The reference and the Sonos in one recording, with echoes and noise."""
    n = round(seconds * RATE)
    out = np.random.default_rng(seed).normal(0, 0.01, n)
    for onsets, tpl, gain, off in ((calibration_onsets_s(), chirp_a(RATE), ref, 0.0),
                                   (bench_onsets_s(), chirp_b(RATE), sonos, offset_ms / 1000)):
        for o in onsets[(onsets > at - 1) & (onsets < at + seconds + 1)]:
            for delay, g in ((0.0, 1.0), (0.006, 0.6), (0.017, 0.35)):
                i = round((o + off - at + delay) * RATE)
                if 0 <= i < n - len(tpl):
                    out[i : i + len(tpl)] += gain * g * tpl
    return out


@pytest.mark.parametrize("offset", [-480.3, 0.0, 12.5, 530.0])
def test_offset_survives_lost_audio(offset: float) -> None:
    res = compare_players(drop(couch(offset), 3.1, 7.7, 12.4, 16.0), RATE)
    assert res.ok and res.offset_ms == pytest.approx(offset, abs=0.3), res


def living_room(offset_ms: float, rt60: float, direct_db: float, seed: int) -> np.ndarray:
    """Both players in a room with real reverberation: hundreds of echoes, each player its own."""
    rng = np.random.default_rng(seed)
    n, at = 20 * RATE, 70.0
    out = rng.normal(0, 0.002, n)
    for onsets, tpl, off in ((calibration_onsets_s(), chirp_a(RATE), 0.0),
                             (bench_onsets_s(), chirp_b(RATE), offset_ms / 1000)):
        dry = np.zeros(n)
        for o in onsets[(onsets > at - 1) & (onsets < at + 21)]:
            i = round((o + off - at) * RATE)
            if 0 <= i < n - len(tpl):
                dry[i : i + len(tpl)] += 0.2 * tpl
        t = np.arange(round(0.9 * RATE)) / RATE
        room = rng.normal(0, 1, len(t)) * 10 ** (-3 * t / rt60) * (rng.random(len(t)) < 0.05)
        room[: round(0.003 * RATE)] = 0
        room /= np.sqrt((room**2).sum())
        room[0] = 10 ** (direct_db / 20)
        size = 1 << 20
        out += np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(room, size), size)[:n]
    return out


@pytest.mark.parametrize(("rt60", "direct_db"), [(0.3, 3), (0.5, -3), (0.8, -9)])
def test_a_living_room_with_reverb(rt60: float, direct_db: float) -> None:
    """22 December: every beep was counted twice and four good measurements were refused."""
    for seed, offset in ((0, -31.7), (1, 412.0)):
        res = compare_players(drop(living_room(offset, rt60, direct_db, seed), 3.3, 8.1, 13.9), RATE)
        assert res.ok and res.offset_ms == pytest.approx(offset, abs=0.5), res


def test_one_player_much_softer() -> None:
    """The loud one's beeps leak into where we look for the soft one."""
    for kw in ({"sonos": 0.03}, {"ref": 0.03}):
        res = compare_players(couch(100.0, **kw), RATE)
        assert res.ok and res.offset_ms == pytest.approx(100.0, abs=0.3), res


def test_says_which_player_is_missing() -> None:
    assert "de Sonos te zacht" in compare_players(couch(0, sonos=0.0), RATE).message
    assert "de referentie te zacht" in compare_players(couch(0, ref=0.0), RATE).message
    quiet = np.random.default_rng(1).normal(0, 0.05, 10 * RATE)
    assert not compare_players(quiet, RATE).ok
    assert not compare_players(np.zeros(0), RATE).ok


async def test_sonos_beeps_come_at_the_right_place_in_the_track() -> None:
    src = PatternSource(RATE)
    first = 1_000_000  # content index of track second 100
    for k in range(400):
        src.feed(first + k * 960, np.repeat(calibration_pcm(RATE, 100 * RATE + k * 960, 960).reshape(960, -1)[:, :1], 2, 1))
        await asyncio.sleep(0)
    for _ in range(200):
        if src.track_start is not None:
            break
        await asyncio.sleep(0.02)
    assert src.track_start == pytest.approx(first - 100 * RATE, abs=2)
    heard, _, _ = detect_chirps(src.render(first, 10 * RATE)[:, 0].astype(float), RATE, down=True)
    want = bench_onsets_s()
    want = want[(want > 100.05) & (want < 109.9)] - 100
    assert len(heard) == len(want) and np.abs(heard - want).max() < 0.001
    src.reset()
    assert not src.render(first, 100).any()


def test_walk_repairs_lost_pieces() -> None:
    res = analyze_recording(drop(record(3.71, 0.0, 50.0), 2.4, 4.6), RATE, 50.0)
    assert res.ok and res.lost_ms == pytest.approx(80, abs=0.5)
    assert np.median(res.arrivals - res.onsets) == pytest.approx(3.71, abs=0.0005)
    res.apply_noticed_losses("2.4:40,4.6:40", 50.0)
    assert res.unnoticed_ms == 0
    res.apply_noticed_losses("", 50.0)
    assert res.unnoticed_ms == pytest.approx(80, abs=0.5)
    # Lost before the first beep: only the page can know.
    early = analyze_recording(drop(record(3.71, 0.0, 50.0), 0.02), RATE, 50.0)
    early.apply_noticed_losses("0.02:40,bad", 50.0)
    assert np.median(early.arrivals - early.onsets) == pytest.approx(3.71, abs=0.0005)


def test_a_player_that_corrects_itself_is_not_lost_audio() -> None:
    for step in (0.0234, 0.06):  # by any amount, or later: not a phone dropping buffers
        both = np.concatenate([record(3.71, 0.0, 50.0, 4.0), record(3.71 - step, 0.0, 54.0, 4.0)])
        later = np.concatenate([record(3.71, 0.0, 50.0, 4.0), record(3.71 + step, 0.0, 54.0, 4.0)])
        assert analyze_recording(later, RATE, 50.0).lost_ms == 0
        if step == 0.0234:
            assert analyze_recording(both, RATE, 50.0).lost_ms == 0


def test_a_room_far_off_from_the_others_is_refused() -> None:
    names = ("a", "b", "c")
    run = CalibrationRun({"ref": PlayerInfo("ref", "Ref"), **{n: PlayerInfo(n, n, n, 0.0) for n in names}}, "ref")
    run.add("ref", "r", 5.0, analyze_recording(record(3.7, 0.0, 5.0), RATE, 5.0))
    for i, (n, off) in enumerate(zip(names, (500.0, 505.0, 620.0), strict=True)):
        start = 20.0 + 15 * i
        run.add(n, "r", start, analyze_recording(record(3.7, off, start, seed=i), RATE, start))
    plan = run.plan()
    assert "new_total_ms" in plan.players["a"] and "new_total_ms" in plan.players["b"]
    assert "new_total_ms" not in plan.players["c"] and "wijkt" in plan.players["c"]["status"]


def bench_calibrator(tmp_path: Path) -> tuple[Calibrator, SimpleNamespace]:
    cfg = BridgeConfig(sonos_offset_ms=-500.0)
    bridge = SimpleNamespace(cfg=cfg, zones={}, save=lambda: None, ip="x")
    bridge.native = NativeGroups(bridge)  # type: ignore[arg-type]
    for n in ("a", "b"):
        zone = make_zone(tmp_path, n, lambda: cfg.sonos_offset_ms)
        zone.native = bridge.native
        zone.mutes = []  # type: ignore[attr-defined]

        async def set_mute(muted: bool, zone=zone) -> None:  # noqa: ANN001
            zone.mutes.append(muted)

        zone.speaker.set_mute = set_mute  # type: ignore[union-attr]
        bridge.zones[n] = zone
    cal = Calibrator(bridge)  # type: ignore[arg-type]
    cal.mode = "bench"
    cal.run = CalibrationRun({"ref": PlayerInfo("ref", "Ref"), "a": PlayerInfo("a", "A", "a", 0.0)}, "ref")
    return cal, bridge


async def test_apply_moves_all_sonos_once(tmp_path: Path) -> None:
    cal, bridge = bench_calibrator(tmp_path)
    cal.bench_measured(PairResult(True, "", offset_ms=20.0), -500.0)
    assert cal.apply_bench() == {"old_ms": -500.0, "new_ms": -520.0}
    assert {z.total_delay_ms for z in bridge.zones.values()} == {-520.0}
    with pytest.raises(ValueError):
        cal.apply_bench()  # the same measurement never counts twice
    bridge.cfg.native_groups = False
    cal.bench_measured(PairResult(True, "", offset_ms=20.0), -500.0)
    cal.apply_bench()
    assert [z.total_delay_ms for z in bridge.zones.values()] == [-520.0, -500.0]  # only the measured one


async def test_other_rooms_are_silent_during_the_bench(tmp_path: Path) -> None:
    cal, bridge = bench_calibrator(tmp_path)
    await cal._mute_other_rooms("a")
    await cal._mute_other_rooms("a")
    assert bridge.zones["a"].mutes == [] and bridge.zones["b"].mutes == [True]
    await cal._mute_other_rooms(None)
    assert bridge.zones["b"].mutes == [True, False]


async def test_bench_needs_one_sonos_and_one_other_player(tmp_path: Path, ha: FakeHA) -> None:  # noqa: F811
    cal, bridge = bench_calibrator(tmp_path)
    cal.run = None
    with pytest.raises(ValueError, match="één Sonos"):
        await cal.start(["media_player.shield"], "media_player.shield", mode="bench")
    with pytest.raises(ValueError, match="één Sonos"):
        await cal.start(["media_player.a", "media_player.b"], "media_player.a", mode="bench")
