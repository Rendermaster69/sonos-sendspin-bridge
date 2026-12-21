"""Timing model of a Sonos stream and the output-sample -> content-sample mapping.

The bridge writes an endless PCM stream to the Sonos. Output sample ``n`` of
that stream becomes audible at local time::

    p(n) = p0 + n * 1e6 / rate

``p0`` (when sample 0 was heard) and ``rate`` (the Sonos sample clock, seen
through our clock) are first guessed, then measured (see ``measure.py``).
To be in sync, output sample ``n`` must carry the content that Sendspin
scheduled for ``p(n)``. ``ContentCursor`` keeps that mapping bit-exact and
corrects drift by slipping single samples instead of resampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PlaybackModel:
    """Where on our clock each output sample of the current Sonos stream is heard."""

    nominal_rate: int
    p0_us: float
    rate: float = 0.0
    measured: bool = False
    """True once p0 comes from a measurement instead of a guess."""
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.rate <= 0:
            self.rate = float(self.nominal_rate)

    def audible_time_us(self, n: float) -> float:
        return self.p0_us + n * 1_000_000.0 / self.rate

    def sample_at(self, t_us: float) -> float:
        return (t_us - self.p0_us) * self.rate / 1_000_000.0

    @property
    def drift_ppm(self) -> float:
        return (self.rate / self.nominal_rate - 1.0) * 1e6

    def update(self, p0_us: float | None = None, rate: float | None = None, note: str = "") -> None:
        if p0_us is not None:
            self.p0_us = p0_us
            self.measured = True
        if rate is not None:
            self.rate = rate
        if note:
            self.history.append(note)
            del self.history[:-20]


class ContentCursor:
    """Maps consecutive output samples to content sample indices.

    Normally the cursor advances exactly one content sample per output sample
    (bit-perfect). When the ideal position drifts away by one sample or more,
    one sample is skipped or repeated. A large error (a seek, a delay change,
    a new measurement) makes the cursor jump.
    """

    def __init__(self, hard_threshold: int, max_slip_per_block: int = 1) -> None:
        self.hard_threshold = hard_threshold
        self.max_slip_per_block = max_slip_per_block
        self.position: int | None = None
        self.error = 0.0
        """Samples between the ideal and the actual position, after the last block."""
        self.jumps = 0
        self.slips = 0

    def reset(self) -> None:
        self.position = None

    def plan(self, ideal: float) -> int:
        """Return the content index for the next block, given the ideal (float) index."""
        if self.position is None:
            self.position = round(ideal)
            self.error = 0.0
            return self.position
        err = ideal - self.position
        if abs(err) > self.hard_threshold:
            self.position = round(ideal)
            self.jumps += 1
        elif abs(err) >= 1.0:
            step = int(min(self.max_slip_per_block, abs(err)))
            self.position += step if err > 0 else -step
            self.slips += step
        self.error = ideal - self.position
        return self.position

    def advance(self, count: int) -> None:
        if self.position is not None:
            self.position += count
