"""Measurement against a simulated Sonos, and the acoustic calibration analysis."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from sonos_sendspin_bridge.audio import (
    calibration_onsets_s,
    calibration_track,
    chirp_a,
    chirp_b,
    jittered_intervals,
)
from sonos_sendspin_bridge.calibration import ChirpTracker, Schedule, analyze_measurement
from sonos_sendspin_bridge.measure import PositionLock


def simulate(lock: PositionLock, p0: float, period: float, seconds: float, seed: int = 1, jitter_ms: float = 12.0):
    rng = random.Random(seed)
    now = p0 - 300_000.0  # we start polling just before playback starts
    end = p0 + seconds * 1e6
    while now < end:
        at = max(now, lock.next_poll_at(now))
        up = rng.uniform(1_500, jitter_ms * 1000)
        down = rng.uniform(1_500, jitter_ms * 1000)
        arrive = at + up
        rel = math.floor((arrive - p0) / period) if arrive >= p0 else 0
        lock.add_poll(at, arrive + down, rel)
        now = arrive + down + 1_000


def test_lock_finds_latency_quickly() -> None:
    lock = PositionLock()
    p0 = 5_000_000.0
    simulate(lock, p0, 1e6, seconds=20)
    est = lock.estimate()
    assert est is not None
    assert abs(est.p0_us - p0) < 15_000
    assert est.uncertainty_ms < 20


def test_lock_converges_and_measures_drift() -> None:
    lock = PositionLock()
    p0 = 5_000_000.0
    period = 1e6 * (1 + 80e-6)  # Sonos clock 80 ppm slow
    simulate(lock, p0, period, seconds=400, seed=7)
    est = lock.estimate()
    assert est is not None and est.drift_fitted
    assert abs(est.p0_us - p0) < 4_000
    assert est.drift_ppm == pytest.approx(-80, abs=15)
    # Polling slows down once locked: far fewer polls than 10 per second.
    assert lock.polls < 400 * 4


def test_lock_resets_on_restart() -> None:
    lock = PositionLock()
    simulate(lock, 5_000_000.0, 1e6, seconds=30)
    resets = lock.resets
    lock.add_poll(40_000_000, 40_010_000, 0)  # position went back: stream restarted
    assert lock.resets == resets + 1 and lock.estimate() is None


RATE = 48000
T0 = 50e6


def schedule(seed: int, start_us: float = T0 - 2e6, end_us: float = T0 + 9e6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    times = [start_us + rng.uniform(0, 1e6)]
    while times[-1] < end_us:
        times.append(times[-1] + float(jittered_intervals(rng, 1)[0]) * 1e6)
    return np.array(times)


def recording(
    sources: list[tuple[str, np.ndarray, float, float]],
    *,
    seconds: float = 7.0,
    latency_ms: float = 120.0,
    upf: float = 1e6 / RATE * (1 + 25e-6),
    noise: float = 0.01,
    echoes: tuple[tuple[float, float], ...] = ((0.0, 1.0), (6.5, 0.6), (17.0, 0.35)),
    seed: int = 0,
) -> np.ndarray:
    """A phone recording: each source = (kind, predicted times, true error ms, amplitude)."""
    rng = np.random.default_rng(seed)
    sig = rng.normal(0, noise, int(seconds * RATE))
    for kind, times, err_ms, amp in sources:
        tpl = chirp_a(RATE) if kind == "A" else chirp_b(RATE)
        for t in times:
            i = round((t + (err_ms + latency_ms) * 1000 - T0) / upf)
            for d_ms, gain in echoes:
                j = i + round(d_ms * RATE / 1000)
                lo, hi = max(0, j), min(len(sig), j + len(tpl))
                if hi > lo:
                    sig[lo:hi] += tpl[lo - j : hi - j] * amp * gain
    return sig.astype(np.float32)


def sched(kind: str, times: np.ndarray) -> Schedule:
    return Schedule.of(kind, [(float(t), True) for t in times])


@pytest.mark.parametrize("latency", [-40.0, 0.0, 120.0, 650.0])
def test_offset_found_with_reflections_and_unknown_latency(latency: float) -> None:
    times = schedule(1)
    sig = recording([("B", times, 23.0, 0.3)], latency_ms=latency)
    upf = 1e6 / RATE * (1 + 25e-6)
    res = analyze_measurement(sig, RATE, T0, upf, {"woon": sched("B", times)})["woon"]
    assert res.ok, res
    assert res.offset_ms == pytest.approx(23.0 + latency, abs=0.2)
    assert res.matched >= 5 and res.locked


def test_reference_and_sonos_in_one_recording() -> None:
    ref, woon = schedule(2), schedule(3)
    sig = recording([("A", ref, 61.0, 0.3), ("B", woon, 18.5, 0.25)])
    upf = 1e6 / RATE * (1 + 25e-6)
    out = analyze_measurement(sig, RATE, T0, upf, {"reference": sched("A", ref), "woon": sched("B", woon)})
    assert out["reference"].ok and out["woon"].ok
    assert out["reference"].offset_ms - out["woon"].offset_ms == pytest.approx(61.0 - 18.5, abs=0.2)


def test_zones_told_apart_by_schedule() -> None:
    near, far, silent = schedule(4), schedule(5), schedule(6)
    sig = recording([("B", near, 12.0, 0.4), ("B", far, -30.0, 0.08)])
    upf = 1e6 / RATE * (1 + 25e-6)
    out = analyze_measurement(
        sig, RATE, T0, upf, {"near": sched("B", near), "far": sched("B", far), "silent": sched("B", silent)}
    )
    assert out["near"].ok and out["near"].offset_ms == pytest.approx(132.0, abs=0.2)
    assert out["far"].ok and out["far"].offset_ms == pytest.approx(90.0, abs=0.3)
    assert out["near"].level_db > out["far"].level_db + 8
    assert not out["silent"].ok


def test_direct_sound_wins_over_a_louder_reflection() -> None:
    times = schedule(7)
    sig = recording([("B", times, 5.0, 0.3)], echoes=((0.0, 0.6), (3.0, 1.0)))
    upf = 1e6 / RATE * (1 + 25e-6)
    res = analyze_measurement(sig, RATE, T0, upf, {"z": sched("B", times)})["z"]
    assert res.ok and res.offset_ms == pytest.approx(125.0, abs=0.2)


def test_unlocked_sonos_is_flagged() -> None:
    times = schedule(8)
    sig = recording([("B", times, 0.0, 0.3)])
    upf = 1e6 / RATE * (1 + 25e-6)
    entries = [(float(t), i % 2 == 0) for i, t in enumerate(times)]
    res = analyze_measurement(sig, RATE, T0, upf, {"z": Schedule.of("B", entries)})["z"]
    assert res.ok and not res.locked


def test_chirp_tracker_finds_onsets_across_chunks() -> None:
    rate = 44100
    track = calibration_track(rate, seconds=12)
    tracker = ChirpTracker(rate)
    base = 1_000_000
    found: list[int] = []
    for i in range(0, len(track), 882):  # 20 ms chunks
        found += tracker.feed(base + i, track[i : i + 882])
    expected = [base + round(t * rate) for t in calibration_onsets_s(12)]
    assert len(found) == len(expected) >= 8
    for f, e in zip(found, expected, strict=True):
        assert abs(f - e) <= 2


def test_calibration_track_is_not_periodic() -> None:
    gaps = np.diff(calibration_onsets_s())
    assert gaps.min() >= 0.7 and gaps.max() <= 1.3 and gaps.std() > 0.1
