"""Acoustic calibration with a phone: finding the chirps in a recording.

Every player in the calibration group plays the same calibration track in sync
(Music Assistant keeps them on one timeline). The chirps in that track come at
jittered, never-repeating moments, so a few seconds of chirps tell exactly
which part of the track was heard.

The phone records one continuous recording while you walk around. While one
player is measured, the bridge silences all the others. For each piece we find
the chirps and match them to the track: "track second x was heard at recording
second y". All pieces share the phone's sample clock, so comparing players
needs no clock sync: a player that is 20 ms late is heard 20 ms later relative
to the track than the reference. The phone's own latency is the same for every
piece and cancels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .audio import calibration_onsets_s, chirp_a

MATCH_TOLERANCE_S = 0.004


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


def first_arrival(env: np.ndarray, peak: int, sample_rate: int, lookback_s: float = 0.008, ratio: float = 0.5) -> float:
    """The direct sound: the earliest strong local maximum shortly before ``peak``
    (sub-sample, by a parabola through the maximum).

    In a room the strongest arrival can be a reflection; the direct path comes
    first and is usually at least half as strong.
    """
    lo = max(0, peak - int(lookback_s * sample_rate))
    level = ratio * env[peak]
    above = np.flatnonzero(env[lo : peak + 1] >= level)
    i = peak if len(above) == 0 else lo + int(above[0])
    while i < peak and env[i + 1] >= env[i]:
        i += 1
    if 0 < i < len(env) - 1:
        a, b, c = env[i - 1], env[i], env[i + 1]
        den = a - 2 * b + c
        if den < 0:
            return i + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return float(i)


@lru_cache(maxsize=8)
def _template(sample_rate: int) -> np.ndarray:
    return chirp_a(sample_rate).astype(np.float64)


def detect_chirps(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Chirp onsets (seconds from the first sample), their heights and the noise level."""
    env = matched_envelope(np.asarray(samples, dtype=np.float64), _template(sample_rate))
    if len(env) == 0:
        return np.zeros(0), np.zeros(0), 1e-12
    noise = float(np.median(env)) + 1e-12
    top = float(np.percentile(env, 99.9))
    threshold = max(noise * 8.0, 0.12 * top)
    peaks = find_peaks(env, sample_rate, min_distance_s=0.35, threshold=threshold)
    onsets = np.array([first_arrival(env, p, sample_rate) for p in peaks], dtype=np.float64) / sample_rate
    heights = np.array([env[p] for p in peaks], dtype=np.float64)
    return onsets, heights, noise


@dataclass
class SegmentResult:
    """What one measurement heard: chirps matched to their place in the track."""

    ok: bool
    message: str
    arrivals: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Recording time (s) of each matched chirp."""
    onsets: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Track time (s) of the same chirps."""
    found: int = 0
    expected: int = 0
    level_db: float = 0.0
    spread_ms: float | None = None
    misfit_ms: list[float] = field(default_factory=list)
    """Every detection's distance to the nearest chirp of the track, for the log."""

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "message": self.message,
            "matched": int(len(self.arrivals)),
            "found": self.found,
            "expected": self.expected,
            "level_db": round(self.level_db, 1),
            "spread_ms": None if self.spread_ms is None else round(self.spread_ms, 2),
            "track_s": None if not len(self.onsets) else round(float(self.onsets[0]), 1),
        }


def match_track(times: np.ndarray, onsets: np.ndarray, tol: float = MATCH_TOLERANCE_S) -> tuple[float, np.ndarray, np.ndarray, int]:
    """Find the shift c with times ≈ c + onset for as many detections as possible.

    Returns (c, index of the matched detections, their onsets, runner-up count).
    """
    if len(times) < 2 or len(onsets) == 0:
        return 0.0, np.zeros(0, dtype=int), np.zeros(0), 0
    seeds = times[: min(len(times), 10)]
    cands = (seeds[:, None] - onsets[None, :]).ravel()
    best_c, best_n, scores = 0.0, -1, np.zeros(len(cands), dtype=int)
    for k, t in enumerate(times):
        shifted = t - cands
        j = np.clip(np.searchsorted(onsets, shifted), 1, len(onsets) - 1)
        near = np.minimum(np.abs(shifted - onsets[j - 1]), np.abs(shifted - onsets[j]))
        scores += near < tol
    best = int(np.argmax(scores))
    best_c, best_n = float(cands[best]), int(scores[best])
    far = np.abs(cands - best_c) > 0.05
    runner = int(scores[far].max()) if far.any() else 0
    shifted = times - best_c
    j = np.clip(np.searchsorted(onsets, shifted), 1, len(onsets) - 1)
    pick = np.where(np.abs(shifted - onsets[j - 1]) < np.abs(shifted - onsets[j]), j - 1, j)
    hit = np.flatnonzero(np.abs(shifted - onsets[pick]) < tol)
    if len(hit):
        best_c = float(np.median(times[hit] - onsets[pick[hit]]))
    return best_c, hit, onsets[pick[hit]], runner


def analyze_segment(samples: np.ndarray, sample_rate: int, start_s: float,
                    onsets: np.ndarray | None = None) -> SegmentResult:
    """Find the calibration chirps in one piece of the recording.

    ``start_s`` is the recording time of the first sample; returned arrivals are
    on that same timeline.
    """
    if onsets is None:
        onsets = calibration_onsets_s()
    duration = len(samples) / sample_rate
    times, heights, noise = detect_chirps(samples, sample_rate)
    if len(times) < 3:
        return SegmentResult(False, "Geen piepjes gehoord. Speelt de kalibratie, en staat deze speler hard genoeg?",
                             found=len(times))
    c, hit, matched_onsets, runner = match_track(times, onsets)
    inside = onsets[(onsets + c > 0.02) & (onsets + c < duration - 0.06)]
    expected = len(inside)
    level = float(20 * np.log10(np.median(heights[hit]) / noise)) if len(hit) else 0.0
    res = SegmentResult(False, "", start_s + times[hit], matched_onsets, len(times), expected, level)
    if len(onsets):
        j = np.abs((times - c)[:, None] - onsets[None, :]).argmin(axis=1)
        res.misfit_ms = [round(float(v) * 1000, 1) for v in times - c - onsets[j]]
    if len(hit) >= 2:
        resid = (times[hit] - matched_onsets) - c
        res.spread_ms = float(np.std(resid) * 1000)
    if len(hit) < 4 or len(hit) < 0.6 * expected:
        res.message = (f"Te weinig piepjes herkend ({len(hit)} van {expected}). Zet het volume hoger, "
                       "ga dichter bij de speaker staan of maak het stiller in de kamer.")
    elif runner >= 0.7 * len(hit):
        res.message = "De piepjes waren niet eenduidig; meet nog een keer."
    elif res.spread_ms is not None and res.spread_ms > 3.0:
        res.message = f"De tijden sprongen te veel ({res.spread_ms:.1f} ms); veel galm of een tweede speaker aan?"
    else:
        res.ok = True
        res.message = f"{len(hit)} piepjes herkend, {level:.0f} dB boven de ruis."
    return res


def analyze_recording(samples: np.ndarray, sample_rate: int, start_s: float,
                      onsets: np.ndarray | None = None, window_s: float = 7.0) -> SegmentResult:
    """Like :func:`analyze_segment`, but a longer recording may contain a bad part.

    When the whole does not fit (a slammed door, a player that corrected itself halfway),
    the best stretch of ``window_s`` seconds counts, the latest one if several are equal.
    """
    whole = analyze_segment(samples, sample_rate, start_s, onsets)
    size = round(window_s * sample_rate)
    if whole.ok or len(samples) < size + sample_rate:
        return whole
    best = whole
    for lo in range(0, len(samples) - size + 1, sample_rate):
        res = analyze_segment(samples[lo : lo + size], sample_rate, start_s + lo / sample_rate, onsets)
        if res.ok and (not best.ok or len(res.arrivals) >= len(best.arrivals)):
            best = res
    return best
