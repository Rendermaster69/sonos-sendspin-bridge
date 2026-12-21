"""Measurement against a simulated Sonos, and the acoustic calibration analysis."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from sonos_sendspin_bridge.audio import calibration_onsets_s, calibration_pcm, chirp_a
from sonos_sendspin_bridge.calibration import analyze_segment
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


RATE = 48000


def record(track_start: float, offset_ms: float, start_s: float, seconds: float = 7.0, *, drift: float = 0.0,
           seed: int = 1, gain: float = 0.2, echo: float = 0.6, echo_ms: float = 6.0, noise: float = 0.01,
           echo_first: bool = False) -> np.ndarray:
    """Phone recording of one player alone: chirp at track second o is heard at
    recording second track_start + offset + o * (1 + drift)."""
    rng = np.random.default_rng(seed)
    n = round(seconds * RATE)
    out = rng.normal(0, noise, n)
    tpl = chirp_a(RATE)
    for o in calibration_onsets_s():
        t = track_start + offset_ms / 1000 + o * (1 + drift) - start_s
        if not -0.1 < t < seconds:
            continue
        for delay, g in ((0.0, gain), (echo_ms / 1000, gain * echo)):
            pos = (t + delay) * RATE
            i = math.floor(pos)
            frac = pos - i
            # Fractional delay by linear interpolation of the template.
            shifted = np.interp(np.arange(len(tpl)) - frac, np.arange(len(tpl)), tpl, left=0, right=0) * g
            lo, hi = max(0, i), min(n, i + len(tpl))
            if hi > lo:
                out[lo:hi] += shifted[lo - i : hi - i]
    return out


@pytest.mark.parametrize("start_s", [3.0, 95.5, 640.25])
def test_segment_finds_its_place_in_the_track(start_s: float) -> None:
    rec = record(track_start=1.234, offset_ms=0.0, start_s=start_s)
    res = analyze_segment(rec, RATE, start_s)
    assert res.ok, res.message
    assert len(res.arrivals) >= 0.9 * res.expected
    err = (res.arrivals - res.onsets) - 1.234
    assert np.abs(err).max() < 0.05e-3, err


def test_direct_sound_wins_over_a_louder_reflection() -> None:
    rec = record(2.0, 0.0, 30.0, echo=1.4, echo_ms=4.0)
    res = analyze_segment(rec, RATE, 30.0)
    assert res.ok, res.message
    assert np.abs((res.arrivals - res.onsets) - 2.0).max() < 0.1e-3


def test_silence_and_noise_are_rejected() -> None:
    rng = np.random.default_rng(3)
    res = analyze_segment(rng.normal(0, 0.05, RATE * 7), RATE, 10.0)
    assert not res.ok


def test_track_chunks_match_the_whole_track() -> None:
    whole = calibration_pcm(RATE, 0, RATE * 20)
    part = calibration_pcm(RATE, 123_457, 50_000)
    assert np.array_equal(part, whole[123_457 : 173_457])
    gaps = np.diff(calibration_onsets_s())
    assert len(calibration_onsets_s()) > 1000 and gaps.min() >= 0.7 and gaps.max() <= 1.3
    # Any 4 consecutive gaps identify their place: no other window comes within 8 ms.
    win = np.lib.stride_tricks.sliding_window_view(gaps, 4)
    dist = np.abs(win[:, None, :] - win[None, :, :]).max(axis=2)
    np.fill_diagonal(dist, 1.0)
    assert dist.min() > 0.008
