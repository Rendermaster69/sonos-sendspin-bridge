"""Automatic latency and drift measurement from the Sonos playback position.

A Sonos reports its playback position (``RelTime``) only in whole seconds.
The moment that counter ticks from ``k-1`` to ``k`` is when output sample
``k * rate`` of our stream is played. Polling in short bursts around each
predicted tick squeezes every tick into a window about two round trips wide.
Many windows together pin down:

* ``p0``: when sample 0 of our stream became audible (the Sonos latency), and
* ``period``: how many of our microseconds one Sonos-second lasts (clock drift).

No microphone needed. What remains is any constant offset between the
position counter and the actual sound; trim that acoustically
(``calibration.py``) or by ear with the extra delay setting.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

_US = 1_000_000.0


@dataclass(slots=True)
class EdgeWindow:
    second: int
    lo_us: float
    hi_us: float

    @property
    def width_us(self) -> float:
        return self.hi_us - self.lo_us

    @property
    def mid_us(self) -> float:
        return (self.lo_us + self.hi_us) / 2.0


@dataclass(slots=True)
class LockEstimate:
    p0_us: float
    period_us: float
    uncertainty_ms: float
    edges: int
    drift_fitted: bool

    @property
    def drift_ppm(self) -> float:
        # period > 1 s means the Sonos plays slower than our clock.
        return (_US / self.period_us - 1.0) * 1e6


class PositionLock:
    """Collects position polls and turns them into a p0/period estimate."""

    def __init__(
        self,
        *,
        min_edges: int = 6,
        max_edges: int = 400,
        drift_min_span_s: float = 90.0,
        max_drift_ppm: float = 500.0,
        steady_interval_s: int = 5,
        burst_gap_us: float = 25_000.0,
        search_gap_us: float = 60_000.0,
    ) -> None:
        self.min_edges = min_edges
        self.drift_min_span_s = drift_min_span_s
        self.max_drift_ppm = max_drift_ppm
        self.steady_interval_s = steady_interval_s
        self.burst_gap_us = burst_gap_us
        self.search_gap_us = search_gap_us
        self.edges: deque[EdgeWindow] = deque(maxlen=max_edges)
        self.rtt_us = 30_000.0
        self.polls = 0
        self.unavailable = False
        self.resets = 0
        self._last: tuple[float, int] | None = None  # (send time, rel seconds)
        self._first_poll_us: float | None = None
        self._moved = False
        self._outliers = 0
        self._estimate: LockEstimate | None = None
        self._kept_period: float | None = None
        self._target: int | None = None

    # -- input ---------------------------------------------------------------

    def reset(self, *, keep_period: bool = False) -> None:
        est = self._estimate
        period = est.period_us if (keep_period and est is not None and est.drift_fitted) else None
        self.edges.clear()
        self._last = None
        self._outliers = 0
        self._estimate = None
        self._kept_period = period
        self._target = None
        self.resets += 1

    def add_poll(self, t_before_us: float, t_after_us: float, rel_seconds: int | None) -> bool:
        """Feed one position poll. Returns True when it produced a new edge window."""
        self.polls += 1
        rtt = max(0.0, t_after_us - t_before_us)
        self.rtt_us = 0.85 * self.rtt_us + 0.15 * rtt
        if self._first_poll_us is None:
            self._first_poll_us = t_before_us
        if rel_seconds is None:
            self._check_unavailable(t_after_us)
            return False
        last = self._last
        # The Sonos read its position somewhere between our send and receive
        # time, so a tick lies after the previous send and before this receive.
        self._last = (t_before_us, rel_seconds)
        if last is None:
            return False
        last_before, last_rel = last
        if rel_seconds < last_rel:
            # The stream restarted underneath us.
            self.reset()
            self._last = (t_before_us, rel_seconds)
            return False
        if rel_seconds == last_rel:
            self._check_unavailable(t_after_us)
            return False
        self._moved = True
        self.unavailable = False
        window = EdgeWindow(rel_seconds, last_before, t_after_us)
        if window.width_us > 0.9 * _US:
            return False  # too coarse to add information
        if not self._consistent(window):
            self._outliers += 1
            if self._outliers >= 3:
                # The Sonos re-buffered or skipped: start a fresh lock.
                self.reset(keep_period=True)
                self.edges.append(window)
            return True
        self._outliers = 0
        self.edges.append(window)
        self._estimate = None
        return True

    def _check_unavailable(self, now_us: float) -> None:
        if not self._moved and self._first_poll_us is not None and now_us - self._first_poll_us > 12 * _US:
            self.unavailable = True

    def _consistent(self, w: EdgeWindow) -> bool:
        est = self.estimate()
        if est is None:
            return True
        predicted = est.p0_us + w.second * est.period_us
        slack = 60_000.0 + 3 * est.uncertainty_ms * 1000
        return w.lo_us - slack <= predicted <= w.hi_us + slack

    # -- estimation ----------------------------------------------------------

    def estimate(self) -> LockEstimate | None:
        if self._estimate is not None:
            return self._estimate
        if len(self.edges) < self.min_edges:
            return None
        edges = list(self.edges)
        k = np.array([e.second for e in edges], dtype=np.float64)
        lo = np.array([e.lo_us for e in edges], dtype=np.float64)
        hi = np.array([e.hi_us for e in edges], dtype=np.float64)
        nominal = self._kept_period or _US
        fitted = False
        if k.max() - k.min() >= self.drift_min_span_s:
            center, span = nominal, self.max_drift_ppm
            for points in (201, 81, 81):
                periods = center * (1.0 + np.linspace(-span, span, points) * 1e-6)
                period, p0, half, p_lo, p_hi = self._solve(k, lo, hi, periods)
                center = period
                span = max(span / 20.0, 0.2)
            fitted = (p_hi - p_lo) / _US * 1e6 < 40.0
        if not fitted:
            # Too short to see drift: use the nominal period and recent edges only,
            # so an unknown drift cannot bend the estimate.
            recent = k >= k.max() - 30
            period, p0, half, _, _ = self._solve(k[recent], lo[recent], hi[recent], np.array([nominal]))
        self._estimate = LockEstimate(p0, period, half / 1000.0, len(edges), fitted)
        return self._estimate

    @staticmethod
    def _solve(k: np.ndarray, lo: np.ndarray, hi: np.ndarray, periods: np.ndarray):
        """For each candidate period: the p0 region inside the most edge windows.

        Returns (period, p0, half width of the p0 region, lowest and highest
        period reaching the best coverage). Taking the middle of the feasible
        range in both directions keeps the estimate unbiased.
        """
        n = len(k)
        rows = np.arange(len(periods))
        opens = lo[None, :] - k[None, :] * periods[:, None]
        closes = hi[None, :] - k[None, :] * periods[:, None]
        pos = np.concatenate([opens, closes], axis=1)
        delta = np.concatenate([np.ones((len(periods), n)), -np.ones((len(periods), n))], axis=1)
        # Openings sort before closings at the same position.
        order = np.argsort(pos + (delta < 0) * 1e-3, axis=1, kind="stable")
        pos_sorted = np.take_along_axis(pos, order, axis=1)
        depth = np.cumsum(np.take_along_axis(delta, order, axis=1), axis=1)
        idx = depth.argmax(axis=1)
        coverage = depth[rows, idx]
        region_lo = pos_sorted[rows, idx]
        region_hi = pos_sorted[rows, np.minimum(idx + 1, 2 * n - 1)]
        winners = np.flatnonzero(coverage == coverage.max())
        pick = winners[len(winners) // 2]
        return (
            float(periods[pick]),
            float((region_lo[pick] + region_hi[pick]) / 2.0),
            float(max(0.0, region_hi[pick] - region_lo[pick]) / 2.0),
            float(periods[winners.min()]),
            float(periods[winners.max()]),
        )

    def _prediction(self) -> tuple[float, float, float] | None:
        """(p0, period, uncertainty) from the lock, or a rough one from the edges so far."""
        est = self.estimate()
        if est is not None:
            return est.p0_us, est.period_us, est.uncertainty_ms * 1000.0
        if not self.edges:
            return None
        best = min(list(self.edges)[-4:], key=lambda e: e.width_us)
        return best.mid_us - best.second * _US, _US, best.width_us / 2.0

    # -- polling schedule ----------------------------------------------------

    @property
    def locked(self) -> bool:
        est = self.estimate()
        return est is not None and est.uncertainty_ms < 8.0 and est.edges >= 20

    def margin_us(self, seconds_ahead: float = 1.0) -> float:
        pred = self._prediction()
        if pred is None:
            return 0.0
        est = self.estimate()
        drift_allowance = 0.0 if (est and est.drift_fitted) else 300e-6 * seconds_ahead * _US
        return min(400_000.0, 2.0 * pred[2] + drift_allowance + 8_000.0 + self.rtt_us / 2.0)

    def next_poll_at(self, now_us: float) -> float:
        """When to poll next (local µs): dense while searching, bursts around ticks once predicted."""
        pred = self._prediction()
        if pred is None or self._last is None:
            return now_us + self.search_gap_us
        p0, period, _ = pred
        last_rel = self._last[1]
        skip = self.steady_interval_s if self.locked else 1
        if self._target is None or self._target <= last_rel:
            self._target = last_rel + skip
        while True:
            edge = p0 + self._target * period
            margin = self.margin_us(self._target - last_rel)
            start = edge - margin - self.rtt_us / 2.0
            stop = edge + margin
            if now_us <= stop:
                break
            self._target += 1  # missed it (or polling lagged): aim for the next tick
        if now_us < start:
            return start
        return now_us + min(self.burst_gap_us, max(2_000.0, margin / 4.0))

    def status(self) -> dict:
        est = self.estimate()
        return {
            "polls": self.polls,
            "edges": len(self.edges),
            "locked": self.locked,
            "unavailable": self.unavailable,
            "rtt_ms": round(self.rtt_us / 1000.0, 1),
            "uncertainty_ms": None if est is None else round(est.uncertainty_ms, 1),
            "drift_ppm": None if est is None or not est.drift_fitted else round(est.drift_ppm, 1),
            "resets": self.resets,
        }
