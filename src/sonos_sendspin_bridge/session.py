"""Bookkeeping of one calibration walk: which player was heard when, and the plan.

Model for every matched chirp i of measurement (segment) s:

    arrival_i - onset_i = c_g(s) + drift * onset_i

``onset`` is the chirp's place in the track, ``arrival`` its time in the phone
recording, ``drift`` the small rate difference between the phone's sample clock
and Music Assistant's clock, and ``c_g`` when track second 0 would be heard. All
reference measurements share one ``c`` (you stand on the same spot), which pins
the drift down; every other measurement gets its own ``c``. A player's offset is
``c_player - c_reference``: how much later than the reference it is heard.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibration import SegmentResult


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

    def _usable(self) -> tuple[str | None, list[Segment]]:
        """The latest recording with a good reference measurement, and its good segments."""
        for seg in reversed(self.segments):
            if seg.player == self.reference and seg.result.ok:
                rec = seg.recording
                return rec, [s for s in self.segments if s.recording == rec and s.result.ok]
        return None, []

    def plan(self) -> Plan:
        ref = self.players[self.reference]
        rec, segs = self._usable()
        if rec is None:
            return Plan(False, f"Meet eerst de referentie ({ref.name}).")
        group: dict[int, int] = {}
        for s in segs:
            group[s.id] = 0 if s.player == self.reference else 1 + sum(1 for g in group.values() if g > 0)
        n_groups = 1 + max(group.values())
        mid = float(np.mean(np.concatenate([s.result.onsets for s in segs])))
        xs, ys, owner = [], [], []
        for s in segs:
            for a, o in zip(s.result.arrivals, s.result.onsets, strict=True):
                x = np.zeros(1 + n_groups)
                x[0] = o - mid
                x[1 + group[s.id]] = 1.0
                xs.append(x)
                ys.append(a - o)
                owner.append(s.id)
        x_mat, y_vec = np.array(xs), np.array(ys)
        # Drift is only trustworthy when measurements are far apart in time.
        spread_onsets = float(np.ptp(x_mat[:, 0]))
        coef, *_ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
        if spread_onsets < 3.0:
            coef, *_ = np.linalg.lstsq(x_mat[:, 1:], y_vec, rcond=None)
            coef = np.concatenate([[0.0], coef])
        drift = float(coef[0])
        resid = y_vec - x_mat @ coef
        c = coef[1:]

        plan = Plan(True, "", drift_ppm=drift * 1e6)
        ref_segs = [s for s in segs if s.player == self.reference]
        span = float(np.ptp([s.start_s for s in segs])) if len(segs) > 1 else 0.0
        if len(ref_segs) < 2 and span > 45:
            plan.warnings.append(f"Meet tot slot nog een keer {ref.name} op dezelfde plek: dan wordt de "
                                 "klokafwijking van je telefoon exact weggerekend.")
        if abs(drift) > 300e-6:
            plan.warnings.append(f"Je telefoon loopt {drift * 1e6:.0f} ppm af: vreemd veel. Begin opnieuw als de "
                                 "uitkomst raar is.")
        if len(ref_segs) >= 2 and spread_onsets >= 3.0:
            # The shared reference spot is what pins the drift down. Check it against the
            # drift seen inside each measurement on its own: if you moved, they disagree.
            ids = sorted({o for o in owner})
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
                                     "reference": pid == self.reference}
            if pid == self.reference:
                entry.update(offset_ms=0.0, status="referentie")
            elif mine:
                weights = np.array([len(s.result.arrivals) for s in mine], dtype=float)
                offs = np.array([c[group[s.id]] - c[0] for s in mine]) * 1000
                off = float(np.average(offs, weights=weights))
                entry["offset_ms"] = round(off, 2)
                entry["spread_ms"] = round(float(np.ptp(offs)), 2) if len(offs) > 1 else None
                if info.adjustable and info.total_delay_ms is not None:
                    entry["new_total_ms"] = round(info.total_delay_ms - off, 2)
                    entry["status"] = "wordt gecorrigeerd"
                else:
                    entry["status"] = "alleen gemeten: stel dit zelf bij in Music Assistant"
            else:
                entry["status"] = "niet gemeten"
            plan.players[pid] = entry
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
