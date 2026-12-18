"""Measurement against a simulated Sonos, and the acoustic calibration analysis."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

from sonos_sendspin_bridge.audio import CALIBRATION_PERIOD_S, calibration_track, chirp_a, chirp_b
from sonos_sendspin_bridge.calibration import ChirpTracker, analyze_recording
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


def _recording(rate: int, offset_ms: float, seconds: float = 8.0, noise: float = 0.02, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig = rng.normal(0, noise, int(rate * seconds))
    a, b = chirp_a(rate) * 0.4, chirp_b(rate) * 0.3
    t = 0.3
    while t + 0.2 < seconds:
        ia = int(t * rate)
        ib = int((t + offset_ms / 1000) * rate)
        sig[ia : ia + len(a)] += a
        if 0 <= ib and ib + len(b) < len(sig):
            sig[ib : ib + len(b)] += b
        t += CALIBRATION_PERIOD_S
    return sig.astype(np.float32)


@pytest.mark.parametrize("offset", [-120.0, -7.0, 0.0, 35.0, 250.0])
def test_calibration_offset(offset: float) -> None:
    result = analyze_recording(_recording(48000, offset), 48000)
    assert result.ok, result.message
    assert result.offset_ms == pytest.approx(offset, abs=1.0)


def test_calibration_reports_missing_sonos() -> None:
    sig = _recording(48000, 0.0)
    sig_only_a = sig.copy()
    rng = np.random.default_rng(1)
    sig_only_a = rng.normal(0, 0.02, len(sig)).astype(np.float32)
    a = chirp_a(48000) * 0.4
    for k in range(7):
        i = int((0.3 + k) * 48000)
        sig_only_a[i : i + len(a)] += a
    result = analyze_recording(sig_only_a, 48000)
    assert not result.ok and result.sonos_chirps == 0


def test_chirp_tracker_finds_onsets_across_chunks() -> None:
    rate = 44100
    track = calibration_track(rate, seconds=6)
    tracker = ChirpTracker(rate)
    base = 1_000_000
    for i in range(0, len(track), 882):  # 20 ms chunks
        tracker.feed(base + i, track[i : i + 882])
    expected = [base + int((2 + k) * rate) for k in range(4)]
    found = tracker.onsets_in(base, base + len(track))
    assert len(found) == len(expected)
    for f, e in zip(found, expected, strict=True):
        assert abs(f - e) <= 2
