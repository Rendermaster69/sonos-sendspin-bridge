"""Timestamped audio buffer, addressed in absolute server sample indices.

Sendspin delivers chunks stamped with the server time (µs) at which their first
sample must be heard. We convert that time to an absolute sample index on the
server timeline (``ts_us * rate / 1e6``), which lets the stream writer read any
sample range by index, with silence where nothing was received.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class _Chunk:
    start: int
    frames: np.ndarray  # int16, (n, channels)

    @property
    def end(self) -> int:
        return self.start + len(self.frames)


class ContentBuffer:
    """Holds the most recent ``max_seconds`` of received audio."""

    def __init__(self, sample_rate: int, channels: int = 2, max_seconds: float = 45.0) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._max_frames = int(max_seconds * sample_rate)
        self._chunks: list[_Chunk] = []
        self._starts: list[int] = []

    def ts_to_index(self, ts_us: float) -> float:
        return ts_us * self.sample_rate / 1_000_000.0

    def index_to_ts(self, index: float) -> float:
        return index * 1_000_000.0 / self.sample_rate

    def clear(self) -> None:
        self._chunks.clear()
        self._starts.clear()

    @property
    def empty(self) -> bool:
        return not self._chunks

    @property
    def end_index(self) -> int | None:
        """Index just past the newest received sample."""
        return self._chunks[-1].end if self._chunks else None

    @property
    def start_index(self) -> int | None:
        return self._chunks[0].start if self._chunks else None

    def add(self, server_ts_us: int, frames: np.ndarray) -> None:
        """Insert a chunk; overlapping older data is overwritten by the new chunk."""
        if len(frames) == 0:
            return
        start = round(self.ts_to_index(server_ts_us))
        chunk = _Chunk(start, frames)
        if not self._chunks or start >= self._chunks[-1].end:
            self._chunks.append(chunk)
            self._starts.append(start)
        else:
            # Out of order or overlapping (rare): trim overlaps, then insert sorted.
            self._remove_range(start, chunk.end)
            pos = bisect.bisect_left(self._starts, start)
            self._chunks.insert(pos, chunk)
            self._starts.insert(pos, start)
        self._prune()

    def _remove_range(self, start: int, end: int) -> None:
        kept: list[_Chunk] = []
        for c in self._chunks:
            if c.end <= start or c.start >= end:
                kept.append(c)
                continue
            if c.start < start:
                kept.append(_Chunk(c.start, c.frames[: start - c.start]))
            if c.end > end:
                kept.append(_Chunk(end, c.frames[end - c.start :]))
        kept.sort(key=lambda c: c.start)
        self._chunks = kept
        self._starts = [c.start for c in kept]

    def _prune(self) -> None:
        newest = self._chunks[-1].end
        limit = newest - self._max_frames
        drop = 0
        while drop < len(self._chunks) - 1 and self._chunks[drop].end < limit:
            drop += 1
        if drop:
            del self._chunks[:drop]
            del self._starts[:drop]

    def discard_before(self, index: int) -> None:
        """Forget audio that has already been written out."""
        drop = 0
        while drop < len(self._chunks) and self._chunks[drop].end <= index:
            drop += 1
        if drop:
            del self._chunks[:drop]
            del self._starts[:drop]

    def read(self, start: int, count: int) -> tuple[np.ndarray, int]:
        """Return ``count`` frames starting at ``start`` plus how many were real audio."""
        out = np.zeros((count, self.channels), dtype=np.int16)
        if not self._chunks or count <= 0:
            return out, 0
        end = start + count
        covered = 0
        pos = max(0, bisect.bisect_right(self._starts, start) - 1)
        for c in self._chunks[pos:]:
            if c.start >= end:
                break
            if c.end <= start:
                continue
            a = max(start, c.start)
            b = min(end, c.end)
            out[a - start : b - start] = c.frames[a - c.start : b - c.start]
            covered += b - a
        return out, covered
