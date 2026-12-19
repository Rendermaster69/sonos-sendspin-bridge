"""Acoustic calibration with a phone: finding the chirps in a recording.

How the pieces fit (``session.py`` does the bookkeeping):

* The reference player (e.g. the Shield) plays chirp A: it is in the
  calibration track that Music Assistant streams. The bridge receives the same
  stream, so for every chirp A it knows when, on its own clock, a perfectly
  compensated Sendspin player would play it.
* Every Sonos zone plays chirp B on its own random schedule, and the bridge
  logs when it predicts each one to be heard.
* The phone records and tells us which bridge time its first sample was
  recorded at (clock sync over a WebSocket). Here we find the chirps and, per
  source, the offset between heard and predicted time. That offset includes
  the phone's own latency, which is unknown but the same for every source and
  every measurement of one session, so it cancels in all comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .audio import chirp_a, chirp_b

MAX_OFFSET_US = 1_500_000.0
"""Largest phone latency + Sonos error we expect (the search window)."""


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def matched_envelope(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Envelope of the cross-correlation of ``signal`` with ``template``.

    Index i corresponds to the template starting at signal[i]. Scaled so that a
    copy of the template with amplitude g gives a peak of g * |template|.
    """
    n = len(signal) + len(template)
    size = _next_pow2(n)
    spec = np.fft.rfft(signal, size) * np.conj(np.fft.rfft(template, size))
    full = np.fft.fft(np.fft.irfft(spec, size))
    # Analytic signal (Hilbert) for a smooth envelope.
    h = np.zeros(size)
    h[0] = 1
    h[1 : size // 2] = 2
    if size % 2 == 0:
        h[size // 2] = 1
    env = np.abs(np.fft.ifft(full * h))[: len(signal)]
    norm = float(np.linalg.norm(template)) or 1.0
    return env / norm


def find_peaks(env: np.ndarray, sample_rate: int, *, min_distance_s: float, threshold: float) -> list[int]:
    """Greedy peak picking: strongest first, keep peaks at least ``min_distance_s`` apart."""
    if len(env) == 0:
        return []
    min_dist = max(1, int(min_distance_s * sample_rate))
    candidates = np.flatnonzero(env >= threshold)
    if len(candidates) == 0:
        return []
    order = candidates[np.argsort(env[candidates])[::-1]]
    taken: list[int] = []
    blocked = np.zeros(len(env), dtype=bool)
    for idx in order:
        if blocked[idx]:
            continue
        taken.append(int(idx))
        blocked[max(0, idx - min_dist) : idx + min_dist] = True
    return sorted(taken)


def first_arrival(env: np.ndarray, peak: int, sample_rate: int, lookback_s: float = 0.008, ratio: float = 0.5) -> int:
    """The direct sound: the earliest strong local maximum shortly before ``peak``.

    In a room the strongest arrival can be a reflection; the direct path comes
    first and is usually at least half as strong.
    """
    lo = max(0, peak - int(lookback_s * sample_rate))
    level = ratio * env[peak]
    above = np.flatnonzero(env[lo : peak + 1] >= level)
    if len(above) == 0:
        return peak
    i = lo + int(above[0])
    while i < peak and env[i + 1] >= env[i]:
        i += 1
    return i


@lru_cache(maxsize=8)
def _templates(sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    return chirp_a(sample_rate).astype(np.float64), chirp_b(sample_rate).astype(np.float64)


@lru_cache(maxsize=8)
def crosstalk(sample_rate: int) -> float:
    """How strongly one chirp shows up in the other chirp's matched filter (relative)."""
    a, b = _templates(sample_rate)
    padded = np.concatenate([np.zeros(len(b)), a, np.zeros(len(b))])
    return float(matched_envelope(padded, b).max() / np.linalg.norm(a))


@dataclass
class Detections:
    """Chirp onsets found in a recording (sample indices) with their strength."""

    index: np.ndarray
    height: np.ndarray
    noise: float


def detect(
    env: np.ndarray, other: np.ndarray | None, sample_rate: int, *, xtalk: float, min_distance_s: float = 0.05
) -> Detections:
    noise = float(np.median(env)) + 1e-12
    top = float(np.percentile(env, 99.9)) if len(env) else 0.0
    threshold = max(noise * 7.0, 0.06 * top)
    if other is not None and len(other):
        # A loud chirp of the other kind leaks into this filter at ~xtalk of its strength.
        threshold = max(threshold, 1.5 * xtalk * float(np.percentile(other, 99.9)))
    peaks = find_peaks(env, sample_rate, min_distance_s=min_distance_s, threshold=threshold)
    onsets = np.array([first_arrival(env, p, sample_rate) for p in peaks], dtype=np.int64)
    heights = np.array([env[p] for p in peaks], dtype=np.float64)
    return Detections(onsets, heights, noise)


@dataclass
class SourceResult:
    """How one source (the reference, or one Sonos zone) was heard in a recording."""

    source: str
    ok: bool
    offset_ms: float | None
    """Heard minus predicted time, including the phone's own latency."""
    spread_ms: float | None
    matched: int
    expected: int
    level_db: float | None
    locked: bool
    """All matched chirps came from a Sonos whose playback position was measured."""
    message: str = ""

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "ok": self.ok,
            "offset_ms": None if self.offset_ms is None else round(self.offset_ms, 2),
            "spread_ms": None if self.spread_ms is None else round(self.spread_ms, 2),
            "matched": self.matched,
            "expected": self.expected,
            "level_db": None if self.level_db is None else round(self.level_db, 1),
            "locked": self.locked,
            "message": self.message,
        }


@dataclass
class Schedule:
    """When a source was predicted to sound (bridge clock, µs)."""

    kind: str  # "A" (reference) or "B" (Sonos)
    times_us: np.ndarray
    locked: np.ndarray  # bool per emission

    @classmethod
    def of(cls, kind: str, entries: list[tuple[float, bool]]) -> Schedule:
        times = np.array([t for t, _ in entries], dtype=np.float64)
        locked = np.array([m for _, m in entries], dtype=bool)
        order = np.argsort(times)
        return cls(kind, times[order], locked[order])


def match_schedule(
    times_us: np.ndarray, heights: np.ndarray, schedule_us: np.ndarray, *, tol_us: float = 6_000.0
) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Find the offset that lines detections up with a schedule.

    Every (detection, emission) pair within ``MAX_OFFSET_US`` votes for its time
    difference; detections of this source agree on one value, anything else
    scatters. Returns (offset, residuals, matched emission indices).
    """
    if len(times_us) == 0 or len(schedule_us) == 0:
        return None
    diffs: list[float] = []
    weights: list[float] = []
    for t, h in zip(times_us, heights, strict=True):
        lo = np.searchsorted(schedule_us, t - MAX_OFFSET_US)
        hi = np.searchsorted(schedule_us, t + MAX_OFFSET_US)
        for e in schedule_us[lo:hi]:
            diffs.append(t - e)
            weights.append(1.0 + 0.001 * h)  # count first, strength breaks ties
    if not diffs:
        return None
    bin_us = 2_000.0
    nbins = int(2 * MAX_OFFSET_US / bin_us) + 1
    idx = ((np.array(diffs) + MAX_OFFSET_US) / bin_us).astype(int).clip(0, nbins - 1)
    hist = np.bincount(idx, weights=np.array(weights), minlength=nbins)
    votes = np.convolve(hist, np.ones(3), mode="same")
    offset = (int(np.argmax(votes)) + 0.5) * bin_us - MAX_OFFSET_US

    best: dict[int, tuple[float, float]] = {}
    for tol in (tol_us, tol_us / 2):
        best = {}  # emission index -> (residual, height)
        for t, h in zip(times_us, heights, strict=True):
            j = int(np.searchsorted(schedule_us, t - offset))
            for k in (j - 1, j):
                if 0 <= k < len(schedule_us):
                    r = t - schedule_us[k] - offset
                    if abs(r) < tol and (k not in best or h > best[k][1]):
                        best[k] = (r, h)
        if len(best) < 3:
            return None
        offset += float(np.median([r for r, _ in best.values()]))
    matched = np.array(sorted(best), dtype=np.int64)
    raw = np.array([best[k][0] for k in sorted(best)])
    return offset, raw - float(np.median(raw)), matched


def analyze_measurement(
    samples: np.ndarray,
    sample_rate: int,
    t0_us: float,
    us_per_frame: float,
    schedules: dict[str, Schedule],
) -> dict[str, SourceResult]:
    """Per source: how much later than predicted it was heard (phone latency included)."""
    sig = np.asarray(samples, dtype=np.float64)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    sig = sig - (sig.mean() if len(sig) else 0.0)
    results: dict[str, SourceResult] = {}
    if len(sig) < sample_rate * 2:
        for name in schedules:
            results[name] = SourceResult(name, False, None, None, 0, 0, None, False, "Opname te kort.")
        return results

    tpl_a, tpl_b = _templates(sample_rate)
    env = {"A": matched_envelope(sig, tpl_a), "B": matched_envelope(sig, tpl_b)}
    xt = crosstalk(sample_rate)
    det = {
        "A": detect(env["A"], env["B"], sample_rate, xtalk=xt),
        "B": detect(env["B"], env["A"], sample_rate, xtalk=xt),
    }
    span_end_us = t0_us + len(sig) * us_per_frame
    chirp_us = {"A": len(tpl_a) * us_per_frame, "B": len(tpl_b) * us_per_frame}

    for name, sched in schedules.items():
        d = det[sched.kind]
        times = t0_us + d.index.astype(np.float64) * us_per_frame
        found = match_schedule(times, d.height, sched.times_us)
        if found is None:
            results[name] = SourceResult(name, False, None, None, 0, 0, None, False, "Niet gehoord.")
            continue
        offset, residuals, matched = found
        # Emissions that should have been completely inside the recording.
        heard_at = sched.times_us + offset
        expected = int(np.sum((heard_at >= t0_us) & (heard_at + chirp_us[sched.kind] <= span_end_us)))
        spread = 1.4826 * float(np.median(np.abs(residuals)))
        # Strength of the matched chirps, relative to the noise floor.
        heard = sched.times_us[matched] + offset
        heights = [h for t, h in zip(times, d.height, strict=True) if np.min(np.abs(heard - t)) < 6_000]
        level_db = 20 * float(np.log10(float(np.median(heights)) / d.noise)) if heights else None
        locked = bool(np.all(sched.locked[matched]))
        enough = len(matched) >= 3 and len(matched) >= 0.6 * max(expected, 1)
        ok = enough and spread < 4_000
        message = "" if ok else ("Te weinig tikken gehoord." if not enough else "Metingen lopen te ver uiteen.")
        results[name] = SourceResult(
            name, ok, offset / 1000.0, spread / 1000.0, len(matched), expected, level_db, locked, message
        )
    return results


class ChirpTracker:
    """Finds chirp A in the incoming (digital) Sendspin audio, by content index."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.template = chirp_a(sample_rate).astype(np.float64)
        self._norm = float(np.linalg.norm(self.template))
        self._tail = np.zeros(0, dtype=np.float64)
        self._tail_start = 0
        self.onsets: list[int] = []

    def reset(self) -> None:
        self._tail = np.zeros(0, dtype=np.float64)
        self.onsets.clear()

    def feed(self, start_index: int, frames: np.ndarray) -> list[int]:
        """Add received audio; returns chirp onsets (content indices) found for the first time."""
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
        if len(self._tail) and self._tail_start + len(self._tail) == start_index:
            sig = np.concatenate([self._tail, mono])
            sig_start = self._tail_start
        else:
            sig = mono
            sig_start = start_index
        new: list[int] = []
        if len(sig) >= len(self.template):
            env = matched_envelope(sig, self.template)
            # Only trust positions where the whole template fits.
            valid = env[: len(sig) - len(self.template) + 1]
            threshold = max(0.03 * self._norm, 8.0 * float(np.median(valid)))
            for p in find_peaks(valid, self.sample_rate, min_distance_s=0.5, threshold=threshold):
                onset = sig_start + p
                if not self.onsets or onset - self.onsets[-1] > self.sample_rate // 2:
                    self.onsets.append(onset)
                    new.append(onset)
        keep = len(self.template) * 2
        self._tail = sig[-keep:]
        self._tail_start = sig_start + len(sig) - len(self._tail)
        del self.onsets[:-200]
        return new
