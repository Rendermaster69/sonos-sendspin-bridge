"""The Sonos side of a bench measurement: its own beeps, at a known place in the track.

Music Assistant plays the calibration track on every player. For a phone to tell the
Sonos from the reference, the Sonos has to sound different. The zone receives the
track's audio, so it can find out exactly where in the track each sample is, and play
other beeps at that same place.
"""

from __future__ import annotations

import asyncio
import logging

import numpy as np

from .audio import calibration_onsets_s, pattern_pcm

logger = logging.getLogger(__name__)

LISTEN_S = 7.0


class PatternSource:
    def __init__(self, sample_rate: int) -> None:
        self.rate = sample_rate
        self.track_start: float | None = None
        """Content sample index of track second 0; None until found."""
        self._parts: list[np.ndarray] = []
        self._first = 0
        self._next = 0
        self._busy = False

    def reset(self) -> None:
        """The stream started over: the track may be somewhere else now."""
        self.track_start = None
        self._parts = []

    def feed(self, index: int, frames: np.ndarray) -> None:
        if self.track_start is not None or self._busy:
            return
        if self._parts and index != self._next:
            self._parts = []
        if not self._parts:
            self._first = index
        self._parts.append(frames[:, 0].copy())
        self._next = index + len(frames)
        if self._next - self._first >= LISTEN_S * self.rate:
            self._busy = True
            asyncio.get_running_loop().create_task(self._locate(self._first, self._parts))
            self._parts = []

    async def _locate(self, first: int, parts: list[np.ndarray]) -> None:
        try:
            seconds = await asyncio.to_thread(locate_track, np.concatenate(parts), self.rate)
            if seconds is not None:
                self.track_start = first + seconds * self.rate
                logger.info("Calibration track found, playing the Sonos beeps")
        finally:
            self._busy = False

    def render(self, start: int, count: int) -> np.ndarray:
        if self.track_start is None:
            return np.zeros((count, 2), dtype=np.int16)
        mono = pattern_pcm(self.rate, (start - self.track_start) / self.rate, count)
        return np.repeat(mono[:, None], 2, axis=1)


def locate_track(samples: np.ndarray, rate: int) -> float | None:
    """At which second of ``samples`` the calibration track started (usually negative)."""
    from .calibration import detect_chirps, match_track

    if not samples.any():
        return None
    times, _, _ = detect_chirps(samples.astype(np.float64), rate)
    c, hit, _, runner = match_track(times, calibration_onsets_s(), tol=0.0005)
    return c if len(hit) >= 4 and runner < len(hit) else None
