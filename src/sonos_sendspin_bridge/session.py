"""Bookkeeping of one calibration walk: which player was heard when, and the plan.

Model for every matched chirp i of measurement (segment) s:

    arrival_i - onset_i = T(timeline) + P(player) + e(s) + drift * onset_i

``onset`` is the chirp's place in the track, ``arrival`` its time in the phone
recording and ``drift`` the small rate difference between the phone's sample clock
and Music Assistant's clock. ``P`` is what we want: how much later than the
reference (P = 0) a player is heard. ``e`` is the millisecond or so by which you
never stand on exactly the same spot twice.

``T`` is when track second 0 would be heard. It stays the same as long as the
recording and the track both run on. After an interruption a new timeline starts
with its own unknown ``T``; any player measured on both sides ties the two
together, so earlier measurements stay valid.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibration import SegmentResult

CHIRP_SIGMA_S = 0.0003  # how precisely one chirp is timed
SPOT_SIGMA_S = 0.002  # measuring a player again: not exactly the same spot (3 ms per metre)
REF_SPOT_SIGMA_S = 0.001  # the reference asks for the same spot explicitly
DRIFT_SIGMA = 100e-6  # sample clocks of phones
TRACK_JUMP_S = 3.0
SIBLING_LIMIT_MS = 60.0  # Sonos rooms differ a few ms, plus how far away you stand


@dataclass
class PlayerInfo:
    id: str
    """Home Assistant entity id, or ``zone:<id>`` for a bridge zone not seen in HA."""
    name: str
    zone_id: str | None = None
    """The bridge zone this player is, if any: those the bridge can correct itself."""
    total_delay_ms: float | None = None

    @property
    def adjustable(self) -> bool:
        return self.zone_id is not None

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "zone_id": self.zone_id, "adjustable": self.adjustable,
                "total_delay_ms": self.total_delay_ms}


@dataclass
class Segment:
    id: int
    player: str
    recording: str
    start_s: float
    result: SegmentResult
    created: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "player": self.player, "recording": self.recording,
                "start_s": round(self.start_s, 2), **self.result.as_dict()}


@dataclass
class Plan:
    ok: bool
    message: str
    players: dict[str, dict[str, Any]] = field(default_factory=dict)
    drift_ppm: float | None = None
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "message": self.message, "players": self.players,
                "drift_ppm": None if self.drift_ppm is None else round(self.drift_ppm, 1),
                "warnings": self.warnings}


class CalibrationRun:
    def __init__(self, players: dict[str, PlayerInfo], reference: str) -> None:
        if reference not in players:
            raise ValueError("reference must be one of the players")
        self.players = players
        self.reference = reference
        self.segments: list[Segment] = []
        self.solo: str | None = None
        self.started = time.time()
        self._ids = itertools.count(1)

    def add(self, player: str, recording: str, start_s: float, result: SegmentResult) -> Segment:
        if player not in self.players:
            raise KeyError(player)
        seg = Segment(next(self._ids), player, recording, start_s, result)
        self.segments.append(seg)
        return seg

    def remove(self, segment_id: int) -> None:
        self.segments = [s for s in self.segments if s.id != segment_id]

    def _timelines(self) -> tuple[dict[int, tuple[str, int]], list[Segment]]:
        """The timeline of every good measurement, plus those measurements.

        A new recording is a new timeline, and so is a track that jumped (started again):
        that moves everything by far more than players ever differ.
        """
        good = [s for s in self.segments if s.result.ok]
        lines: dict[int, tuple[str, int]] = {}
        last: dict[str, tuple[int, float]] = {}
        for s in good:
            c = float(np.median(s.result.arrivals - s.result.onsets))
            n, before = last.get(s.recording, (0, c))
            if abs(c - before) > TRACK_JUMP_S:
                n += 1
            last[s.recording] = (n, c)
            lines[s.id] = (s.recording, n)
        return lines, good

    def _linked(self, lines: dict[int, tuple[str, int]], good: list[Segment]) -> set[tuple[str, int]]:
        """Timelines tied to the reference, directly or through players they share."""
        players = {self.reference}
        linked: set[tuple[str, int]] = set()
        while True:
            more = {lines[s.id] for s in good if s.player in players} - linked
            if not more:
                return linked
            linked |= more
            players |= {s.player for s in good if lines[s.id] in linked}

    def plan(self) -> Plan:
        ref = self.players[self.reference]
        lines, good = self._timelines()
        linked = self._linked(lines, good)
        if not linked:
            return Plan(False, f"Meet eerst de referentie ({ref.name}).")
        segs = [s for s in good if lines[s.id] in linked]
        loose = {s.player for s in good} - {s.player for s in segs}

        t_col = {t: 1 + i for i, t in enumerate(dict.fromkeys(lines[s.id] for s in segs))}
        others = dict.fromkeys(s.player for s in segs if s.player != self.reference)
        p_col = {p: 1 + len(t_col) + i for i, p in enumerate(others)}
        e_col = {s.id: 1 + len(t_col) + len(p_col) + i for i, s in enumerate(segs)}
        n_cols = 1 + len(t_col) + len(p_col) + len(e_col)
        mid = float(np.mean(np.concatenate([s.result.onsets for s in segs])))
        rows, ys, owner = [], [], []
        for s in segs:
            for a, o in zip(s.result.arrivals, s.result.onsets, strict=True):
                x = np.zeros(n_cols)
                x[0] = o - mid
                x[t_col[lines[s.id]]] = 1.0
                if s.player in p_col:
                    x[p_col[s.player]] = 1.0
                x[e_col[s.id]] = 1.0
                rows.append(x)
                ys.append(a - o)
                owner.append(s.id)
        x_mat, y_vec = np.array(rows), np.array(ys)
        # What we know beforehand: clocks are off by a little, and so are listening spots.
        prior = np.zeros((1 + len(segs), n_cols))
        prior[0, 0] = 1 / DRIFT_SIGMA
        for i, s in enumerate(segs, start=1):
            prior[i, e_col[s.id]] = 1 / (REF_SPOT_SIGMA_S if s.player == self.reference else SPOT_SIGMA_S)
        coef, *_ = np.linalg.lstsq(np.vstack([x_mat / CHIRP_SIGMA_S, prior]),
                                   np.concatenate([y_vec / CHIRP_SIGMA_S, np.zeros(len(prior))]), rcond=None)
        drift = float(coef[0])
        spread_onsets = float(np.ptp(x_mat[:, 0]))

        plan = Plan(True, "", drift_ppm=drift * 1e6)
        ref_segs = [s for s in segs if s.player == self.reference]
        span = max(float(np.ptp([s.start_s for s in segs if lines[s.id] == t])) for t in t_col)
        if len(ref_segs) < 2 and span > 45:
            plan.warnings.append(f"Meet tot slot nog een keer {ref.name} op dezelfde plek: dan wordt de "
                                 "klokafwijking van je telefoon exact weggerekend.")
        if loose:
            names = ", ".join(self.players[p].name for p in self.players if p in loose)
            plan.warnings.append(f"Nog niet te vergelijken door een onderbreking: {names}. Meet één speler die voor én "
                                 f"na de onderbreking gemeten is, bijvoorbeeld {ref.name}.")
        if any(s.result.unnoticed_ms for s in segs):
            plan.warnings.append("Je telefoon laat stukjes van de opname vallen zonder dat de pagina het merkt. Kamers "
                                 "kunnen daardoor 40 ms of meer verkeerd uitkomen. Meet liever vanaf de bank.")
        if abs(drift) > 300e-6:
            plan.warnings.append(f"Je telefoon loopt {drift * 1e6:.0f} ppm af: vreemd veel. Begin opnieuw als de "
                                 "uitkomst raar is.")
        if len(ref_segs) >= 2 and len(t_col) == 1 and spread_onsets >= 3.0:
            # The shared reference spot is what pins the drift down. Check it against the
            # drift seen inside each measurement on its own: if you moved, they disagree.
            ids = sorted(e_col)
            x_w = np.zeros((len(owner), 1 + len(ids)))
            x_w[:, 0] = x_mat[:, 0]
            for row, o in enumerate(owner):
                x_w[row, 1 + ids.index(o)] = 1.0
            coef_w, *_ = np.linalg.lstsq(x_w, y_vec, rcond=None)
            dof = max(1, len(y_vec) - x_w.shape[1])
            sigma2 = float(np.sum((y_vec - x_w @ coef_w) ** 2)) / dof
            with np.errstate(all="ignore"):
                se = float(np.sqrt(sigma2 * np.linalg.pinv(x_w.T @ x_w)[0, 0]))
            gap = abs(float(coef_w[0]) - drift)
            if gap > max(4 * se, 5e-6):
                moved_ms = gap * spread_onsets * 1000
                plan.warnings.append(f"De metingen van {ref.name} passen niet bij elkaar (~{moved_ms:.0f} ms). "
                                     "Stond je steeds op dezelfde plek? Afstand telt: 1 m is 3 ms.")

        for pid, info in self.players.items():
            mine = [s for s in segs if s.player == pid]
            entry: dict[str, Any] = {"name": info.name, "adjustable": info.adjustable,
                                     "current_total_ms": info.total_delay_ms, "measured": bool(mine),
                                     "reference": pid == self.reference, "loose": pid in loose}
            spread = float(np.ptp([coef[e_col[s.id]] for s in mine])) * 1000 if len(mine) > 1 else None
            if spread is not None and spread > 10:
                plan.warnings.append(f"De metingen van {info.name} verschillen {spread:.0f} ms van elkaar. Vergeet de "
                                     "verkeerde met × of meet nog eens.")
            if pid == self.reference:
                entry.update(offset_ms=0.0, status="referentie")
            elif mine:
                off = float(coef[p_col[pid]]) * 1000
                entry["offset_ms"] = round(off, 2)
                entry["spread_ms"] = None if spread is None else round(spread, 2)
                if info.adjustable and info.total_delay_ms is not None:
                    entry["new_total_ms"] = round(info.total_delay_ms - off, 2)
                    entry["status"] = "wordt gecorrigeerd"
                else:
                    entry["status"] = "alleen gemeten: stel dit zelf bij in Music Assistant"
            else:
                entry["status"] = "nog niet te vergelijken" if pid in loose else "niet gemeten"
            plan.players[pid] = entry
        # Three or more Sonos rooms: one that is far off from the others was measured wrong.
        totals = {pid: e["new_total_ms"] for pid, e in plan.players.items() if "new_total_ms" in e}
        if len(totals) >= 3:
            middle = float(np.median(list(totals.values())))
            for pid, total in totals.items():
                if abs(total - middle) > SIBLING_LIMIT_MS:
                    entry = plan.players[pid]
                    del entry["new_total_ms"]
                    entry["status"] = f"wijkt {abs(total - middle):.0f} ms af van de andere Sonos: meet opnieuw"
        elif len(totals) == 2 and float(np.ptp(list(totals.values()))) > SIBLING_LIMIT_MS:
            plan.warnings.append(f"De twee Sonos liggen {float(np.ptp(list(totals.values()))):.0f} ms uit elkaar. Dat is "
                                 "onwaarschijnlijk veel: meet ze allebei nog een keer.")
        measured = sum(1 for p in plan.players.values() if p["measured"] and not p["reference"])
        plan.message = (f"{measured} speler(s) vergeleken met {ref.name}." if measured
                        else "Referentie gemeten. Meet nu de andere spelers.")
        return plan

    def as_dict(self) -> dict[str, Any]:
        return {
            "reference": self.reference,
            "solo": self.solo,
            "players": {k: v.as_dict() for k, v in self.players.items()},
            "segments": [s.as_dict() for s in self.segments],
            "plan": self.plan().as_dict(),
        }
