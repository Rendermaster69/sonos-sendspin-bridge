"""The arithmetic of a walk-around calibration: which delays the measurements lead to."""

from __future__ import annotations

import pytest

from sonos_sendspin_bridge.calibration import SourceResult
from sonos_sendspin_bridge.session import REFERENCE, CalibrationSession, ZoneInfo


def res(name: str, offset: float | None, *, level: float = 30.0, locked: bool = True) -> SourceResult:
    ok = offset is not None
    return SourceResult(name, ok, offset, 0.3 if ok else None, 6 if ok else 0, 6, level if ok else None, locked)


def infos(woon_mma: float = 0.0) -> dict[str, ZoneInfo]:
    return {
        "woon": ZoneInfo("woon", "Woonkamer", extra_ms=5.0, mma_delay_ms=woon_mma),
        "zolder": ZoneInfo("zolder", "Zolder", extra_ms=-3.0, mma_delay_ms=0.0),
        "slaap": ZoneInfo("slaap", "Slaapkamer", extra_ms=2.0, mma_delay_ms=0.0),
    }


def walk() -> CalibrationSession:
    s = CalibrationSession(["woon", "zolder", "slaap"])
    # Living room: the Shield (chirp A) and the living-room Sonos, phone latency included.
    s.add("reference", "e1", {REFERENCE: res(REFERENCE, 140.0), "woon": res("woon", 165.0),
                              "zolder": res("zolder", None), "slaap": res("slaap", None)}, None)
    # Attic: the attic Sonos is loud, the living room one faint through the floor.
    s.add("room", "e1", {REFERENCE: res(REFERENCE, None), "woon": res("woon", 166.0, level=9.0),
                         "zolder": res("zolder", 172.0), "slaap": res("slaap", None)}, None)
    return s


def test_rooms_follow_from_the_loudest_zone() -> None:
    s = walk()
    assert [m.zone for m in s.measurements] == ["woon", "zolder"]


def test_plan_matches_the_reference_player() -> None:
    plan = walk().plan(infos(), sonos_offset_ms=10.0)
    assert plan.ok and plan.mode == "player" and plan.reference_zone == "woon"
    # Woonkamer must sound with the Shield: total = 140 - 165 = -25; it keeps its own +5.
    assert plan.sonos_offset_ms == pytest.approx(-30.0)
    z = plan.zones
    assert z["woon"]["new_total_ms"] == pytest.approx(-25.0) and z["woon"]["new_extra_ms"] == pytest.approx(5.0)
    # Zolder: 7 ms later than the Woonkamer Sonos at the same settings -> 7 ms earlier.
    assert z["zolder"]["new_total_ms"] == pytest.approx(-32.0) and z["zolder"]["new_extra_ms"] == pytest.approx(-2.0)
    assert z["zolder"]["change_ms"] == pytest.approx(-32.0 - 7.0)
    # Not measured: keeps its fine-tuning and moves along with the shared offset.
    assert z["slaap"]["status"] == "niet gemeten" and z["slaap"]["new_total_ms"] == pytest.approx(-28.0)


def test_music_assistant_output_delay_is_taken_into_account() -> None:
    plan = walk().plan(infos(woon_mma=20.0), sonos_offset_ms=0.0)
    assert plan.zones["woon"]["new_total_ms"] == pytest.approx(-5.0)
    assert plan.zones["zolder"]["new_total_ms"] == pytest.approx(-32.0)  # physical result unchanged


def test_new_phone_session_needs_its_own_anchor() -> None:
    s = CalibrationSession(["woon", "zolder"])
    s.add("reference", "e1", {REFERENCE: res(REFERENCE, 140.0), "woon": res("woon", 165.0)}, None)
    s.add("room", "e2", {"zolder": res("zolder", 182.0)}, None)  # phone restarted: other latency
    zones = {k: v for k, v in infos().items() if k != "slaap"}
    assert s.plan(zones, 0.0).zones["zolder"]["new_total_ms"] is None
    s.add("room", "e2", {"woon": res("woon", 175.0)}, None)  # back in the living room
    plan = s.plan(zones, 0.0)
    assert plan.zones["zolder"]["new_total_ms"] == pytest.approx(-25.0 + 175.0 - 182.0)


def test_sonos_only_keeps_the_reference_zone() -> None:
    s = CalibrationSession(["woon", "zolder"])
    s.add("reference", "e1", {REFERENCE: res(REFERENCE, None), "woon": res("woon", 165.0)}, None)
    s.add("room", "e1", {"zolder": res("zolder", 172.0)}, None)
    zones = {k: v for k, v in infos().items() if k != "slaap"}
    plan = s.plan(zones, sonos_offset_ms=10.0)
    assert plan.mode == "sonos" and plan.sonos_offset_ms == pytest.approx(10.0)
    assert plan.zones["zolder"]["new_total_ms"] == pytest.approx(15.0 - 7.0)


def test_inconsistent_reference_is_reported() -> None:
    s = walk()
    s.add("room", "e1", {"woon": res("woon", 171.0)}, "woon")
    assert "verschilde" in s.plan(infos(), 0.0).message


def test_no_plan_without_reference() -> None:
    s = CalibrationSession(["woon"])
    s.add("room", "e1", {"woon": res("woon", 100.0)}, None)
    assert not s.plan(infos(), 0.0).ok


def test_reference_chirps_from_several_zones_are_merged() -> None:
    s = CalibrationSession(["a", "b"])
    s.log_reference(1_000_000.0)
    s.log_reference(1_000_400.0)  # same chirp, seen by another zone
    s.log_reference(2_100_000.0)
    assert len(s.references) == 2
    sched = s.schedules(0, 3e6)
    assert len(sched[REFERENCE].times_us) == 2 and sched[REFERENCE].kind == "A"
