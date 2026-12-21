"""A whole calibration walk, simulated: one continuous phone recording, players soloed in turn."""

from __future__ import annotations

import pytest
from test_measure_calibration import RATE, record

from sonos_sendspin_bridge.calibration import analyze_segment
from sonos_sendspin_bridge.session import CalibrationRun, PlayerInfo

TRACK_START = 3.71  # when (recording seconds) track second 0 would be heard, phone latency included
OFFSETS = {"shield": 0.0, "woonkamer": 23.4, "zolder": -11.25, "kantoor": 4.0}


def make_run() -> CalibrationRun:
    players = {
        "shield": PlayerInfo("shield", "Shield"),
        "woonkamer": PlayerInfo("woonkamer", "Woonkamer", "woonkamer", 30.0),
        "zolder": PlayerInfo("zolder", "Zolder", "zolder", 0.0),
        "kantoor": PlayerInfo("kantoor", "Kantoor", "kantoor", -5.0),
    }
    return CalibrationRun(players, "shield")


def measure(run: CalibrationRun, player: str, start_s: float, drift: float, seed: int, rec: str = "r1") -> None:
    samples = record(TRACK_START, OFFSETS[player], start_s, drift=drift, seed=seed)
    res = analyze_segment(samples, RATE, start_s)
    assert res.ok, res.message
    run.add(player, rec, start_s, res)


@pytest.mark.parametrize("drift", [0.0, 40e-6, -85e-6])
def test_walk_recovers_offsets_despite_phone_drift(drift: float) -> None:
    run = make_run()
    walk = [("shield", 5.0), ("woonkamer", 40.0), ("kantoor", 130.0), ("zolder", 210.0), ("shield", 300.0)]
    for i, (player, t) in enumerate(walk):
        measure(run, player, t, drift, seed=i)
    plan = run.plan()
    assert plan.ok and not plan.warnings, plan.warnings
    assert abs(plan.drift_ppm - drift * 1e6) < 3
    for pid, off in OFFSETS.items():
        assert abs(plan.players[pid]["offset_ms"] - off) < 0.2, (pid, plan.players[pid])
    w = plan.players["woonkamer"]
    assert abs(w["new_total_ms"] - (30.0 - 23.4)) < 0.2 and w["status"] == "wordt gecorrigeerd"
    assert "new_total_ms" not in plan.players["shield"]


def test_single_reference_warns_but_still_works_without_drift() -> None:
    run = make_run()
    for i, (player, t) in enumerate([("shield", 5.0), ("woonkamer", 70.0)]):
        measure(run, player, t, 0.0, seed=i)
    plan = run.plan()
    assert plan.ok and any("nog een keer" in w for w in plan.warnings)
    assert abs(plan.players["woonkamer"]["offset_ms"] - 23.4) < 0.3
    assert plan.players["zolder"]["status"] == "niet gemeten"


def test_needs_reference_in_the_same_recording() -> None:
    run = make_run()
    measure(run, "woonkamer", 40.0, 0.0, seed=1)
    assert not run.plan().ok
    measure(run, "shield", 5.0, 0.0, seed=2, rec="other")
    plan = run.plan()
    assert plan.ok and not plan.players["woonkamer"]["measured"]


def test_reference_moved_is_flagged() -> None:
    run = make_run()
    measure(run, "shield", 5.0, 0.0, seed=1)
    samples = record(TRACK_START + 0.004, 0.0, 200.0, seed=2)  # 1.3 m further away
    run.add("shield", "r1", 200.0, analyze_segment(samples, RATE, 200.0))
    assert any("passen niet" in w for w in run.plan().warnings)
