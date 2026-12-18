"""Acoustic fine-tuning with a phone microphone.

How it works:

1. Music Assistant plays the calibration track (chirp A once per second) on a
   group with the Sonos bridge and a reference player (e.g. the Shield).
2. While a calibration is armed, the bridge swaps every chirp A in its Sonos
   output for chirp B, at exactly the same timeline position.
3. A phone that hears both records a few seconds. Matched filters find the
   A chirps (reference) and B chirps (Sonos); the median distance between them
   is how far the Sonos is off. The phone's own latency cancels out.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .audio import CALIBRATION_PERIOD_S, chirp_a, chirp_b


def _next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def matched_envelope(signal: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Envelope of the normalized cross-correlation of ``signal`` with ``template``.

    Index i corresponds to the template starting at signal[i].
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


@dataclass
class CalibrationResult:
    ok: bool
    offset_ms: float | None
    spread_ms: float | None
    pairs: int
    reference_chirps: int
    sonos_chirps: int
    message: str

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "offset_ms": None if self.offset_ms is None else round(self.offset_ms, 1),
            "spread_ms": None if self.spread_ms is None else round(self.spread_ms, 1),
            "pairs": self.pairs,
            "reference_chirps": self.reference_chirps,
            "sonos_chirps": self.sonos_chirps,
            "message": self.message,
        }


def analyze_recording(samples: np.ndarray, sample_rate: int) -> CalibrationResult:
    """Find how much later (ms, positive) the Sonos (chirp B) sounds than the reference (A)."""
    sig = np.asarray(samples, dtype=np.float64)
    if sig.ndim > 1:
        sig = sig.mean(axis=1)
    sig = sig - sig.mean()
    if len(sig) < sample_rate * 2:
        return CalibrationResult(False, None, None, 0, 0, 0, "Opname te kort (minimaal 2 seconden).")

    env_a = matched_envelope(sig, chirp_a(sample_rate).astype(np.float64))
    env_b = matched_envelope(sig, chirp_b(sample_rate).astype(np.float64))
    crosstalk = _crosstalk(sample_rate)
    peaks_a = _pick(env_a, env_b, sample_rate, crosstalk)
    peaks_b = _pick(env_b, env_a, sample_rate, crosstalk)

    half_period = CALIBRATION_PERIOD_S * sample_rate / 2
    offsets = []
    for b in peaks_b:
        if not peaks_a:
            break
        nearest = min(peaks_a, key=lambda a: abs(a - b))
        if abs(nearest - b) < half_period * 0.95:
            offsets.append((b - nearest) * 1000.0 / sample_rate)

    if not peaks_a:
        return CalibrationResult(False, None, None, 0, 0, len(peaks_b),
                                 "Geen referentie-tikken gehoord. Speelt de kalibratietrack op de andere speler?")
    if not peaks_b:
        return CalibrationResult(False, None, None, 0, len(peaks_a), 0,
                                 "Geen Sonos-tikken gehoord. Staat de kalibratie aan en speelt de Sonos mee?")
    if len(offsets) < 3:
        return CalibrationResult(False, None, None, len(offsets), len(peaks_a), len(peaks_b),
                                 "Te weinig tik-paren gevonden; neem langer op of zet het volume hoger.")
    arr = np.array(offsets)
    median = float(np.median(arr))
    spread = float(np.median(np.abs(arr - median)))
    ok = spread < 15.0
    msg = (
        f"Sonos klinkt {abs(median):.0f} ms {'later' if median > 0 else 'eerder'} dan de referentie."
        if ok
        else "Metingen lopen ver uiteen; probeer dichter bij beide speakers en in een stillere ruimte."
    )
    return CalibrationResult(ok, median, spread, len(offsets), len(peaks_a), len(peaks_b), msg)


@lru_cache(maxsize=4)
def _crosstalk(sample_rate: int) -> float:
    """How strongly one chirp shows up in the other chirp's matched filter (relative)."""
    a = chirp_a(sample_rate).astype(np.float64)
    b = chirp_b(sample_rate).astype(np.float64)
    return float(matched_envelope(np.concatenate([np.zeros(len(a)), a, np.zeros(len(a))]), b).max() / np.linalg.norm(a))


def _pick(env: np.ndarray, other: np.ndarray, sample_rate: int, crosstalk: float) -> list[int]:
    noise = float(np.median(env)) + 1e-12
    # A loud chirp of the other kind leaks into this filter at about ``crosstalk``
    # of its strength; demand clearly more than that, and clearly above noise.
    leak = 2.5 * crosstalk * float(np.percentile(other, 99.95))
    threshold = max(noise * 8.0, leak, 0.25 * float(np.percentile(env, 99.95)))
    return find_peaks(env, sample_rate, min_distance_s=CALIBRATION_PERIOD_S * 0.6, threshold=threshold)


class ChirpTracker:
    """Finds chirp A in the incoming (digital) Sendspin audio, by content index.

    Used while a calibration is armed: the stream writer replaces each found
    chirp A with chirp B at the same index.
    """

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self.template = chirp_a(sample_rate).astype(np.float64)
        self._tail = np.zeros(0, dtype=np.float64)
        self._tail_start = 0
        self.onsets: list[int] = []

    def reset(self) -> None:
        self._tail = np.zeros(0, dtype=np.float64)
        self.onsets.clear()

    def feed(self, start_index: int, frames: np.ndarray) -> None:
        mono = frames.astype(np.float64).mean(axis=1) / 32768.0
        if len(self._tail) and self._tail_start + len(self._tail) == start_index:
            sig = np.concatenate([self._tail, mono])
            sig_start = self._tail_start
        else:
            sig = mono
            sig_start = start_index
        keep = len(self.template) * 2
        if len(sig) >= len(self.template):
            env = matched_envelope(sig, self.template)
            # Only trust positions where the whole template fits.
            valid = env[: len(sig) - len(self.template) + 1]
            threshold = 0.35 * float(np.linalg.norm(self.template)) * 0.5
            for p in find_peaks(valid, self.sample_rate, min_distance_s=0.5, threshold=threshold):
                onset = sig_start + p
                if not self.onsets or onset - self.onsets[-1] > self.sample_rate // 2:
                    self.onsets.append(onset)
        self._tail = sig[-keep:]
        self._tail_start = sig_start + len(sig) - len(self._tail)
        del self.onsets[:-200]

    def onsets_in(self, start: int, end: int) -> list[int]:
        margin = len(self.template)
        return [o for o in self.onsets if start - margin < o < end]
