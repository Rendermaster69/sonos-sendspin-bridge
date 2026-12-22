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

from .audio import bench_onsets_s, calibration_onsets_s, chirp_a, chirp_b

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
def _template(sample_rate: int, down: bool = False) -> np.ndarray:
    return (chirp_b if down else chirp_a)(sample_rate).astype(np.float64)


def detect_chirps(samples: np.ndarray, sample_rate: int, *, down: bool = False,
                  min_distance_s: float = 0.35, relative: float = 0.12) -> tuple[np.ndarray, np.ndarray, float]:
    """Chirp onsets (seconds from the first sample), their heights and the noise level."""
    env = matched_envelope(np.asarray(samples, dtype=np.float64), _template(sample_rate, down))
    if len(env) == 0:
        return np.zeros(0), np.zeros(0), 1e-12
    noise = float(np.median(env)) + 1e-12
    top = float(np.percentile(env, 99.9))
    threshold = max(noise * 8.0, relative * top)
    peaks = find_peaks(env, sample_rate, min_distance_s=min_distance_s, threshold=threshold)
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
    lost_ms: float = 0.0
    """How much audio the phone lost during this measurement, seen as jumps in the chirps."""
    unnoticed_ms: float = 0.0
    """The part of that which the page did not notice, so probably more between measurements."""
    times: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Recording time (s) of every detection."""

    def apply_noticed_losses(self, spec: str, start_s: float) -> float:
        """``spec``: the losses the page noticed, as "second:ms,second:ms" counted from the
        start of this measurement. Returns their total (ms)."""
        losses = []
        for part in spec.split(",")[:50]:
            at, _, ms = part.partition(":")
            try:
                losses.append((float(at), float(ms)))
            except ValueError:
                continue
        total = sum(ms for _, ms in losses)
        if len(self.arrivals):
            # Lost before the first chirp: that does not show in the chirps themselves.
            first = float(self.arrivals[0]) - start_s
            self.arrivals = self.arrivals + sum(ms for at, ms in losses if at < first) / 1000
        self.unnoticed_ms = self.lost_ms - total if self.lost_ms - total > 8.0 else 0.0
        return total

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "message": self.message,
            "matched": int(len(self.arrivals)),
            "found": self.found,
            "expected": self.expected,
            "level_db": round(self.level_db, 1),
            "lost_ms": round(self.lost_ms, 1),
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
        res.times = start_s + times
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


LOSS_MIN_S = 0.015  # smaller jumps are echo
LOSS_MAX_S = 0.3
LOSS_UNIT_S = 0.01  # audio is lost in whole buffers; a player that corrects itself moves by any amount
LOSS_UNIT_TOLERANCE_S = 0.0015


def _follow(times: np.ndarray, onsets: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """With track second 0 at about ``c``: (time, onset, time - onset) of the chirps that
    agree with a neighbour, when the only jumps between them are lost audio."""
    j = np.abs((times - c)[:, None] - onsets[None, :]).argmin(axis=1)
    r = times - onsets[j]
    near = np.flatnonzero(np.abs(r - c) < LOSS_MAX_S)
    if len(near) < 2:
        return None
    t, o, r = times[near], onsets[j][near], r[near]
    same = np.abs(np.diff(r)) < MATCH_TOLERANCE_S
    keep = np.r_[False, same] | np.r_[same, False]
    t, o, r = t[keep], o[keep], r[keep]
    jumps = np.diff(r)
    jumps = jumps[np.abs(jumps) >= LOSS_MIN_S]
    whole = np.abs(jumps - np.round(jumps / LOSS_UNIT_S) * LOSS_UNIT_S) < LOSS_UNIT_TOLERANCE_S
    if len(r) < 2 or (jumps > 0).any() or not whole.all() or len(np.unique(o)) != len(o):
        return None
    return t, o, r


def repair_losses(res: SegmentResult, times: np.ndarray, onsets: np.ndarray) -> None:
    """Undo the jumps of a phone that dropped pieces of the recording (often 40 ms each).

    Every chirp after a lost piece arrives that much too early. The jumps show in the
    chirps themselves, so all are moved back to the timeline at the start of the
    measurement.
    """
    if len(times) < 4:
        return
    if res.ok:
        starts = np.array([np.median(res.arrivals - res.onsets)])
    else:
        # Two chirps with nothing lost in between are exactly as far apart as in the track.
        i, j = np.nonzero(np.abs(np.diff(times)[:, None] - np.diff(onsets)[None, :]) < MATCH_TOLERANCE_S)
        starts = times[i] - onsets[j]
    found = [(len(f[0]), float(c), f) for c in starts if (f := _follow(times, onsets, float(c))) is not None]
    if not found:
        return
    count, start, (t, o, r) = max(found, key=lambda x: x[0])
    runner = max((n for n, c, _ in found if abs(c - start) > LOSS_MAX_S), default=0)
    jumps = np.diff(r)
    jumps[np.abs(jumps) < LOSS_MIN_S] = 0.0
    if not jumps.any() or count < max(4, 0.6 * res.expected) or runner >= 0.7 * count:
        return
    shift = np.r_[0.0, np.cumsum(jumps)]
    res.arrivals, res.onsets = t - shift, o
    res.spread_ms = float(np.std(res.arrivals - o) * 1000)
    res.lost_ms = float(-shift[-1] * 1000)
    res.ok = res.spread_ms <= 3.0
    if res.ok:
        res.message = f"{len(o)} piepjes herkend, {res.level_db:.0f} dB boven de ruis."


def analyze_recording(samples: np.ndarray, sample_rate: int, start_s: float,
                      onsets: np.ndarray | None = None, window_s: float = 7.0) -> SegmentResult:
    """Like :func:`analyze_segment`, but a longer recording may contain a bad part.

    When the whole does not fit (a slammed door, a player that corrected itself halfway),
    the best stretch of ``window_s`` seconds counts, the latest one if several are equal.
    """
    whole = analyze_segment(samples, sample_rate, start_s, onsets)
    repair_losses(whole, whole.times, calibration_onsets_s() if onsets is None else onsets)
    size = round(window_s * sample_rate)
    if whole.ok or len(samples) < size + sample_rate:
        return whole
    best = whole
    for lo in range(0, len(samples) - size + 1, sample_rate):
        res = analyze_segment(samples[lo : lo + size], sample_rate, start_s + lo / sample_rate, onsets)
        if res.ok and (not best.ok or len(res.arrivals) >= len(best.arrivals)):
            best = res
    return best


@dataclass
class PairResult:
    """Two players heard at once: how much later the Sonos is than the reference."""

    ok: bool
    message: str
    offset_ms: float | None = None
    heard_ref: int = 0
    heard_sonos: int = 0
    expected: int = 0
    pairs: int = 0
    spread_ms: float | None = None

    def as_dict(self) -> dict:
        return {k: round(v, 2) if isinstance(v, float) else v for k, v in self.__dict__.items()}


def _anchors(times: np.ndarray, onsets: np.ndarray) -> list[float]:
    """Candidates for when track second 0 is heard: where most beeps of a stretch agree."""
    out: list[tuple[int, float]] = []
    end = float(times[-1]) if len(times) else 0.0
    for lo in np.arange(0.0, max(end - 7.0, 0.0) + 0.1, 3.0):
        part = times[(times >= lo) & (times < lo + 8.0)]
        cands = np.sort((part[:, None] - onsets[None, :]).ravel())
        count = np.searchsorted(cands, cands + PAIR_TOLERANCE_S, side="right") - np.arange(len(cands))
        for k in np.argsort(count)[::-1][:12]:
            if count[k] >= 3 and all(abs(cands[k] - c) > 0.2 for _, c in out):
                out.append((int(count[k]), float(cands[k])))
    return [c for _, c in sorted(out, reverse=True)[:16]]


PAIR_WINDOW_S = 1.5
PAIR_TOLERANCE_S = 0.003
MAX_OFFSET_S = 1.5


def compare_players(samples: np.ndarray, sample_rate: int) -> PairResult:
    """Compare the track's beeps (reference) with the Sonos beeps in one recording.

    Only beeps that sound shortly after one another are compared. A phone that loses
    bits of the recording shifts both players alike, so that hardly matters: just the
    few pairs with such a gap in between disagree, and the majority wins.
    """
    ref_onsets, sonos_onsets = calibration_onsets_s(), bench_onsets_s()
    ref, _, _ = detect_chirps(samples, sample_rate, min_distance_s=0.1, relative=0.04)
    son, _, _ = detect_chirps(samples, sample_rate, down=True, min_distance_s=0.1, relative=0.04)
    res = PairResult(False, "", expected=max(0, int(len(samples) / sample_rate) - 1))

    def own_beeps(times: np.ndarray, onsets: np.ndarray, start: float) -> tuple[np.ndarray, np.ndarray]:
        """(time, arrival - onset) of the beeps that agree with their neighbours; the rest
        is echo, noise or the other player."""
        i, j = np.nonzero(np.abs((times - start)[:, None] - onsets[None, :]) < MAX_OFFSET_S)
        t, r = times[i], times[i] - onsets[j]
        near = np.abs(t[:, None] - t[None, :]) < 5.0
        keep = (near & (np.abs(r[:, None] - r[None, :]) < PAIR_TOLERANCE_S)).sum(axis=1) >= 3
        return t[keep], r[keep]

    # Both play the same track at nearly the same moment, so either one can tell where in
    # the track we are. Only the right place gives many pairs that agree.
    best = np.zeros(0)
    others = 0
    alone = (0, 0)
    for start in dict.fromkeys([*_anchors(ref, ref_onsets), *_anchors(son, sonos_onsets)]):
        ref_t, ref_r = own_beeps(ref, ref_onsets, start)
        son_t, son_r = own_beeps(son, sonos_onsets, start)
        heard = len(np.unique(ref_t)), len(np.unique(son_t))
        if sum(heard) > sum(alone):
            alone = heard
        i, j = np.nonzero(np.abs(ref_t[:, None] - son_t[None, :]) < PAIR_WINDOW_S)
        diff = np.sort(son_r[j] - ref_r[i])
        if not len(diff):
            continue
        count = np.searchsorted(diff, diff + PAIR_TOLERANCE_S, side="right") - np.arange(len(diff))
        lo = int(np.argmax(count))
        group = diff[lo : lo + int(count[lo])]
        if len(group) > len(best):
            best = group
            rest = count[np.abs(diff - np.median(group)) > 0.01]
            others = int(rest.max()) if len(rest) else 0
            res.heard_ref, res.heard_sonos = heard
    if len(best) < 5:
        res.heard_ref, res.heard_sonos = alone
    if max(res.heard_ref, res.heard_sonos) < 5:
        res.message = "Geen piepjes herkend. Speelt de kalibratie, en staan beide spelers hard genoeg?"
        return res
    if min(res.heard_ref, res.heard_sonos) < 4 or len(best) < 5:
        who = "de referentie" if res.heard_ref < res.heard_sonos else "de Sonos"
        res.message = f"Ik hoor {who} te zacht. Zet die harder, of de andere zachter."
        return res
    offset = float(np.median(best))
    res.pairs, res.offset_ms = len(best), offset * 1000
    res.spread_ms = float(np.std(best) * 1000)
    if len(best) < 8 or others > 0.6 * len(best):
        res.message = "De meting was niet eenduidig. Blijf stil staan en meet nog een keer."
        return res
    res.ok = True
    late = "later" if offset > 0 else "eerder"
    res.message = f"De Sonos klinkt {abs(offset) * 1000:.1f} ms {late} dan de referentie."
    return res
