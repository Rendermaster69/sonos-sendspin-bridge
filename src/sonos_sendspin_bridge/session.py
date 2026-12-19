"""A walk-around calibration session: chirp logs, measurements and the resulting delays.

The numbers (all ms; "offset" = heard minus predicted, phone latency L included):

* reference measurement, in the room with the reference player (e.g. the
  Shield) and Sonos zone r:  a = offset of chirp A,  s_r = offset of zone r.
  Both come from one recording, so L cancels in ``a - s_r``.
* room measurement in any room with zone z:  s_z.  Comparing it with s_r from
  the same phone session ("epoch") cancels L as well.

A zone plays content heard at ``ideal + total_delay - mma_delay + error``; the
reference player at ``ideal + a - L``. Equal sound means::

    total(r) = mma_delay(r) + a - s_r                       (reference room)
    total(z) = total(r) + mma_delay(z) - mma_delay(r) + s_r - s_z

``total = sonos_offset_ms (all zones) + extra_delay_ms (per zone)``. Applying
moves the shared offset so zone r is right and keeps its own fine-tuning, then
sets the fine-tuning of every other measured zone.
"""

from __future__ import annotations

import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .calibration import Schedule, SourceResult

REFERENCE = "reference"
REF_DEDUPE_US = 3_000.0


@dataclass
class ZoneInfo:
    """What the plan needs to know about a zone right now."""

    zone_id: str
    name: str
    extra_ms: float
    mma_delay_ms: float


@dataclass
class Measurement:
    id: int
    kind: str  # "reference" | "room"
    epoch: str
    created: float
    zone: str | None
    """The Sonos zone in the room where this was recorded."""
    results: dict[str, SourceResult]

    def offset(self, source: str) -> float | None:
        r = self.results.get(source)
        return r.offset_ms if r is not None and r.ok else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "epoch": self.epoch,
            "created": self.created,
            "zone": self.zone,
            "results": {k: v.as_dict() for k, v in self.results.items()},
        }


@dataclass
class Plan:
    ok: bool
    message: str
    reference_zone: str | None = None
    mode: str | None = None  # "player" (reference player heard) or "sonos" (Sonos zones only)
    sonos_offset_ms: float | None = None
    zones: dict[str, dict[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "message": self.message,
            "reference_zone": self.reference_zone,
            "mode": self.mode,
            "sonos_offset_ms": None if self.sonos_offset_ms is None else round(self.sonos_offset_ms, 1),
            "zones": self.zones,
        }


class CalibrationSession:
    def __init__(self, zone_ids: list[str], seconds: float = 1200.0) -> None:
        self.id = secrets.token_hex(3)
        self.zone_ids = list(zone_ids)
        self.started = time.time()
        self.until = time.monotonic() + seconds
        self.emissions: dict[str, deque[tuple[float, bool]]] = {z: deque(maxlen=4000) for z in zone_ids}
        self.references: deque[tuple[float, bool]] = deque(maxlen=4000)
        self.measurements: list[Measurement] = []
        self._next_id = 1

    @property
    def active(self) -> bool:
        return time.monotonic() < self.until

    def extend(self, seconds: float) -> None:
        self.until = max(self.until, time.monotonic() + seconds)

    # -- logs, written by the zones while they play ------------------------------------

    def log_emission(self, zone_id: str, t_us: float, locked: bool) -> None:
        if zone_id in self.emissions:
            self.emissions[zone_id].append((t_us, locked))

    def log_reference(self, t_us: float) -> None:
        """A chirp A from the content stream; several zones report the same one."""
        for t, _ in list(self.references)[-8:]:
            if abs(t - t_us) < REF_DEDUPE_US:
                return
        self.references.append((t_us, True))

    def schedules(self, t_from_us: float, t_to_us: float) -> dict[str, Schedule]:
        def window(entries: deque[tuple[float, bool]]) -> list[tuple[float, bool]]:
            return [(t, m) for t, m in entries if t_from_us <= t <= t_to_us]

        out = {z: Schedule.of("B", window(e)) for z, e in self.emissions.items()}
        out[REFERENCE] = Schedule.of("A", window(self.references))
        return out

    # -- measurements -------------------------------------------------------------------

    def add(self, kind: str, epoch: str, results: dict[str, SourceResult], zone: str | None) -> Measurement:
        if zone is None:
            heard = [r for name, r in results.items() if name != REFERENCE and r.ok and r.level_db is not None]
            if heard:
                zone = max(heard, key=lambda r: r.level_db or 0.0).source
        m = Measurement(self._next_id, kind, epoch, time.time(), zone, results)
        self._next_id += 1
        self.measurements.append(m)
        return m

    def remove(self, measurement_id: int) -> None:
        self.measurements = [m for m in self.measurements if m.id != measurement_id]

    def _reference(self) -> Measurement | None:
        for m in reversed(self.measurements):
            if m.kind == "reference" and m.zone is not None and m.offset(m.zone) is not None:
                return m
        return None

    def anchors(self, zone: str) -> dict[str, list[float]]:
        """Per epoch: every offset measured for ``zone`` in its own room."""
        out: dict[str, list[float]] = {}
        for m in self.measurements:
            if m.zone == zone and (s := m.offset(zone)) is not None:
                out.setdefault(m.epoch, []).append(s)
        return out

    def plan(self, zones: dict[str, ZoneInfo], sonos_offset_ms: float) -> Plan:
        ref = self._reference()
        if ref is None or ref.zone not in zones:
            return Plan(False, "Meet eerst in de referentiekamer.")
        r = ref.zone
        zr = zones[r]
        s_r = ref.offset(r)
        assert s_r is not None
        a = ref.offset(REFERENCE)
        current_r = sonos_offset_ms + zr.extra_ms
        if a is not None:
            mode = "player"
            target_r = zr.mma_delay_ms + a - s_r
        else:
            mode = "sonos"
            target_r = current_r
        new_offset = target_r - zr.extra_ms
        anchors = {e: float(np.mean(v)) for e, v in self.anchors(r).items()}

        plan_zones: dict[str, dict[str, Any]] = {}
        for zid, info in zones.items():
            current = sonos_offset_ms + info.extra_ms
            entry: dict[str, Any] = {
                "name": info.name,
                "current_total_ms": round(current, 1),
                "new_total_ms": None,
                "new_extra_ms": round(info.extra_ms, 1),
                "status": "niet gemeten",
                "locked": None,
            }
            if zid == r:
                entry.update(new_total_ms=round(target_r, 1), status="referentie", locked=ref.results[r].locked)
            else:
                for m in reversed(self.measurements):
                    s_z = m.offset(zid)
                    if m.zone != zid or s_z is None:
                        continue
                    if m.epoch not in anchors:
                        entry["status"] = "referentie-Sonos in deze sessie nog niet gemeten"
                        break
                    target = target_r + info.mma_delay_ms - zr.mma_delay_ms + anchors[m.epoch] - s_z
                    entry.update(
                        new_total_ms=round(target, 1),
                        new_extra_ms=round(target - new_offset, 1),
                        status="gemeten",
                        locked=m.results[zid].locked,
                    )
                    break
                else:
                    # Not measured: keeps its own fine-tuning, moves with the shared offset.
                    entry["new_total_ms"] = round(new_offset + info.extra_ms, 1)
            if entry["new_total_ms"] is not None:
                entry["change_ms"] = round(entry["new_total_ms"] - current, 1)
            plan_zones[zid] = entry

        spread = [max(v) - min(v) for v in self.anchors(r).values() if len(v) > 1]
        message = "Klaar om toe te passen."
        if spread and max(spread) > 4.0:
            message = (f"Let op: de referentie-Sonos verschilde {max(spread):.0f} ms tussen metingen; "
                       "meet nog eens in de referentiekamer.")
        plan = Plan(True, message, r, mode, new_offset, plan_zones)
        return plan

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "active": self.active,
            "seconds_left": max(0, round(self.until - time.monotonic())),
            "zones": self.zone_ids,
            "references_logged": len(self.references),
            "emissions_logged": {z: len(e) for z, e in self.emissions.items()},
            "measurements": [m.as_dict() for m in self.measurements],
        }
