"""A whole calibration walk, simulated: one continuous phone recording, players soloed in turn."""

from __future__ import annotations

import numpy as np
import pytest
from test_measure_calibration import RATE, record

from sonos_sendspin_bridge.calibration import SegmentResult, analyze_recording, analyze_segment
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


def add_exact(run: CalibrationRun, player: str, start_s: float, rec: str, track_start: float, drift: float = 0.0,
              spot_ms: float = 0.0) -> None:
    onsets = start_s - track_start + np.array([0.2, 1.1, 2.3, 3.1, 4.4, 5.2, 6.1])
    arrivals = track_start + (OFFSETS[player] + spot_ms) / 1000 + onsets * (1 + drift)
    run.add(player, rec, start_s, SegmentResult(True, "ok", arrivals, onsets, 7, 7, 50.0))


@pytest.mark.parametrize("link", ["shield", "kantoor"])
def test_measurements_survive_an_interruption(link: str) -> None:
    run = make_run()
    for player, t in [("shield", 5.0), ("woonkamer", 40.0), ("kantoor", 70.0)]:
        add_exact(run, player, t, "r1", 3.7, 30e-6)
    # The recording broke: its timeline moved by an unknown amount.
    add_exact(run, "zolder", 110.0, "r2", -8.4, 30e-6)
    plan = run.plan()
    assert plan.players["zolder"]["loose"] and "new_total_ms" not in plan.players["zolder"]
    assert abs(plan.players["woonkamer"]["offset_ms"] - 23.4) < 1 and any("onderbreking" in w for w in plan.warnings)
    # Any player measured on both sides ties the two together, not only the reference.
    add_exact(run, link, 140.0, "r2", -8.4, 30e-6)
    add_exact(run, "shield", 170.0, "r2", -8.4, 30e-6)
    plan = run.plan()
    assert not any(p["loose"] for p in plan.players.values()) and not plan.warnings, plan.warnings
    for pid, off in OFFSETS.items():
        assert abs(plan.players[pid]["offset_ms"] - off) < 0.5, (pid, plan.players[pid])


def test_track_that_starts_again_is_an_interruption_too() -> None:
    run = make_run()
    add_exact(run, "shield", 5.0, "r1", 3.7)
    add_exact(run, "woonkamer", 40.0, "r1", 3.7)
    add_exact(run, "zolder", 100.0, "r1", 90.0)
    assert run.plan().players["zolder"]["loose"]
    add_exact(run, "woonkamer", 130.0, "r1", 90.0)
    assert abs(run.plan().players["zolder"]["offset_ms"] - OFFSETS["zolder"]) < 0.5


def test_contradicting_measurements_are_flagged() -> None:
    run = make_run()
    add_exact(run, "shield", 5.0, "r1", 3.7)
    add_exact(run, "zolder", 20.0, "r1", 3.7)
    add_exact(run, "zolder", 35.0, "r1", 3.7, spot_ms=40)
    assert any("Zolder verschillen" in w for w in run.plan().warnings)


def test_listening_longer_gets_past_a_jump() -> None:
    rec = np.concatenate([record(TRACK_START, 0.0, 20.0, 4.0, seed=1), record(TRACK_START, 60.0, 24.0, 10.0, seed=2)])
    assert not analyze_segment(rec[: 7 * RATE], RATE, 20.0).ok
    res = analyze_recording(rec, RATE, 20.0)
    assert res.ok and abs(np.median(res.arrivals - res.onsets) - TRACK_START - 0.06) < 0.001
