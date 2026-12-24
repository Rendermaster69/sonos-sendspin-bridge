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

import itertools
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
    agree: float = 0.0
    """Which part of all comparisons gives this same answer."""
    level_db: float | None = None
    """How much louder the Sonos comes through than the reference."""
    doubt_ms: float = 0.0
    """How far off it may be because an echo is stronger than the direct sound."""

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


PAIR_WINDOW_S = 1.3
PAIR_TOLERANCE_S = 0.003
ROOM_BEFORE_S, ROOM_AFTER_S = 0.35, 0.65  # the stretch around a beep in which its room echo is compared
ROOM_SHIFT_S = 0.30
COARSE = 8  # comparing echoes needs less detail than timing them


@dataclass
class _Heard:
    """All beeps of one player: every one sounds with the same room echo."""

    onsets: np.ndarray
    shifts: np.ndarray
    """Per beep: how much later than the first guess (s). Jumps where the phone lost audio."""
    clear: int
    """Beeps that really look like the others."""
    first: dict[float, float]
    """When the direct sound comes (s), for a strict and a lenient idea of "direct"."""
    level: float
    """How loud the beeps come through, on average."""


def _listen_for(env: np.ndarray, rate: int, onsets: np.ndarray, start: float, tries: int = 3) -> _Heard | None:
    """Lay the beeps of one player on top of each other.

    A single beep in a living room is a cloud of peaks, and which one is the highest
    differs each time. But the cloud itself is the same for every beep, so the clouds
    fit together exactly, and added up the direct sound stands out.
    """
    every = onsets
    fine = rate // COARSE
    env = env[: len(env) // COARSE * COARSE]
    coarse = env.reshape(-1, COARSE).max(axis=1)
    before, after, most = round(ROOM_BEFORE_S * fine), round(ROOM_AFTER_S * fine), round(ROOM_SHIFT_S * fine)
    at = np.round((onsets + start) * fine).astype(int)
    inside = (at >= before) & (at + after < len(coarse))
    onsets, at = onsets[inside], at[inside]
    if len(at) < 5:
        return None
    win = np.stack([coarse[i - before : i + after] for i in at])
    win = win - win.mean(axis=1, keepdims=True)
    win = win / (np.linalg.norm(win, axis=1, keepdims=True) + 1e-12)
    n = _next_pow2(2 * win.shape[1])
    spec = np.fft.rfft(win, n)
    freq = np.arange(spec.shape[1])
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for seed in range(0, len(win), max(1, len(win) // 5)):
        like = spec[seed]
        for _ in range(4):
            corr = np.fft.irfft(spec * np.conj(like), n)
            corr = np.concatenate([corr[:, -most:], corr[:, : most + 1]], axis=1)
            shift = corr.argmax(axis=1) - most
            like = (spec * np.exp(2j * np.pi * freq * shift[:, None] / n)).mean(axis=0)
        fit = corr.max(axis=1) / (np.sqrt((np.fft.irfft(like, n) ** 2).sum()) + 1e-12)
        if best is None or fit.sum() > best[0]:
            best = (float(fit.sum()), shift, fit)
    assert best is not None
    _, shift, fit = best
    # Look further than the window: the two players may be up to half a second apart.
    lead, tail = round((ROOM_BEFORE_S + ROOM_SHIFT_S) * rate), round((ROOM_AFTER_S + ROOM_SHIFT_S) * rate)
    total, used = np.zeros(lead + tail), 0
    for i, k, f in zip(np.round((onsets + start) * rate).astype(int), shift, fit, strict=True):
        lo = i + k * COARSE - lead
        if f >= 0.5 and lo >= 0 and lo + len(total) <= len(env):
            total += env[lo : lo + len(total)]
            used += 1
    if not total.any():
        return None
    peak = int(np.argmax(total))
    off = (peak - lead) / rate
    if abs(off) > 0.05 and tries > 1:
        # Not where we were looking: again, now with the beep itself in the middle.
        again = _listen_for(env, rate, every, start + off, tries - 1)
        if again is not None:
            again.first = {k: v + off for k, v in again.first.items()}
        return again
    first = {ratio: (first_arrival(total, peak, rate, 0.03, ratio) - lead) / rate for ratio in (0.3, 0.6)}
    return _Heard(onsets, shift / fine, int((fit >= 0.5).sum()), first, float(total[peak] / used))


def _without_leak(env: np.ndarray, other: np.ndarray, own: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Take out what the beeps of the other player (``others``) leave in this player's envelope.

    The two chirps are not perfectly distinct: a loud one also shows up, smeared out and
    12 dB softer, where we look for the other. That hides a player that is much softer.
    """
    pad = len(own)
    alone = np.concatenate([np.zeros(pad), others, np.zeros(2 * pad)])
    smear = matched_envelope(alone, own) ** 2
    clean = matched_envelope(alone, others) ** 2
    gain = smear / (clean.sum() + 1e-12)
    n = _next_pow2(len(env) + len(gain))
    leak = np.fft.irfft(np.fft.rfft(other**2, n) * np.fft.rfft(gain, n), n)
    leak = leak[int(np.argmax(clean)) :][: len(env)]
    return np.sqrt(np.maximum(env**2 - 3.0 * leak, 0.0))


def _compare_from(env_ref: np.ndarray, env_son: np.ndarray, rate: int, start: float) -> PairResult:
    ref, son = _listen_for(env_ref, rate, calibration_onsets_s(), start), _listen_for(env_son, rate, bench_onsets_s(), start)
    res = PairResult(False, "", heard_ref=ref.clear if ref else 0, heard_sonos=son.clear if son else 0)
    if ref is None or son is None:
        return res
    res.level_db = float(20 * np.log10((son.level + 1e-12) / (ref.level + 1e-12)))
    i, j = np.nonzero(np.abs(ref.onsets[:, None] - son.onsets[None, :]) < PAIR_WINDOW_S)
    diff = np.sort(son.shifts[j] - ref.shifts[i])
    if not len(diff):
        return res
    count = np.searchsorted(diff, diff + PAIR_TOLERANCE_S, side="right") - np.arange(len(diff))
    lo = int(np.argmax(count))
    group = diff[lo : lo + int(count[lo])]
    middle = float(np.median(group))
    answers = [middle + son.first[a] - ref.first[b] for a in son.first for b in ref.first]
    res.pairs, res.agree = len(group), len(group) / len(diff)
    res.offset_ms = (middle + son.first[0.3] - ref.first[0.3]) * 1000
    res.spread_ms = float(np.std(group) * 1000)
    res.doubt_ms = max(abs(a * 1000 - res.offset_ms) for a in answers)
    return res


def compare_players(samples: np.ndarray, sample_rate: int) -> PairResult:
    """Compare the track's beeps (reference) with the Sonos beeps in one recording.

    Only beeps that sound shortly after one another are compared. A phone that loses
    bits of the recording shifts both players alike, so that hardly matters: just the
    few pairs with such a gap in between disagree, and the majority wins.
    """
    expected = max(0, int(len(samples) / sample_rate) - 1)
    nothing = PairResult(False, "Geen piepjes herkend. Speelt de kalibratie, en staan beide spelers hard genoeg?",
                         expected=expected)
    ref, _, _ = detect_chirps(samples, sample_rate)
    son, _, _ = detect_chirps(samples, sample_rate, down=True)
    if len(ref) + len(son) < 5:
        return nothing
    # Both play the same track at nearly the same moment, so either one can tell where in
    # the track we are. Only the right place makes the beeps agree.
    x = np.asarray(samples, dtype=np.float64)
    up, down = _template(sample_rate), _template(sample_rate, True)
    env_ref, env_son = matched_envelope(x, up), matched_envelope(x, down)
    envs = _without_leak(env_ref, env_son, up, down), _without_leak(env_son, env_ref, down, up)
    starts = [c for pair in itertools.zip_longest(_anchors(ref, calibration_onsets_s())[:4],
                                                  _anchors(son, bench_onsets_s())[:4]) for c in pair if c is not None]
    res = nothing
    for start in starts:
        this = _compare_from(*envs, sample_rate, start)
        if (this.agree, this.heard_ref + this.heard_sonos) > (res.agree, res.heard_ref + res.heard_sonos):
            res = this
        if res.agree > 0.6 and res.pairs >= 8:
            break
    res.expected = expected
    if res is nothing:
        return res
    if res.agree < 0.5 or res.pairs < 8 or res.offset_ms is None:
        # A player that is not there still seems to be: the other one's beeps leak through, softly.
        level = res.level_db if res.level_db is not None else float(res.heard_sonos - res.heard_ref)
        if abs(level) > 9:
            who = "de Sonos" if level < 0 else "de referentie"
            res.message = f"Ik hoor {who} te zacht. Zet die harder, of de andere zachter."
        else:
            res.message = "De meting was niet eenduidig. Blijf stil zitten en meet nog een keer."
        return res
    res.ok = True
    late = "later" if res.offset_ms > 0 else "eerder"
    res.message = f"De Sonos klinkt {abs(res.offset_ms):.1f} ms {late} dan de referentie."
    if res.doubt_ms > 5:
        res.message += (f" Door echo in de kamer kan dat tot {res.doubt_ms:.0f} ms schelen: houd je telefoon vrij, op "
                        "oorhoogte, en meet nog een keer.")
    return res
