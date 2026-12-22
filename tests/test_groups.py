"""Groups survive a calibration, incomplete groups are repaired, and nothing gets switched on."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sonos_sendspin_bridge import calibrator as cal_mod
from sonos_sendspin_bridge import groups as groups_mod
from sonos_sendspin_bridge.calibrator import Calibrator
from sonos_sendspin_bridge.config import BridgeConfig, load_config, save_config
from sonos_sendspin_bridge.native import NativeGroups
from sonos_sendspin_bridge.groups import GroupGuard, group_snapshot

SHIELD, A, B, G = (f"media_player.{n}" for n in ("shield", "a", "b", "group"))


class FakeHA:
    """Behaves like Music Assistant: unjoin also leaves a group player, join switches players on."""

    configured = True

    def __init__(self) -> None:
        self.state_of = {SHIELD: "idle", A: "idle", B: "idle", G: "idle"}
        self.members: dict[str, list[str]] = {G: [SHIELD, A, B]}
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.ignore_joins = 0

    async def media_players(self) -> list[dict[str, Any]]:
        return [{"entity_id": e, "name": e.split(".")[1], "state": s, "music_assistant": True,
                 "player_type": "group" if e == G else "player", "volume_level": 0.3, "is_volume_muted": False,
                 "supported_features": 12, "group_members": list(self.members.get(e, []))}
                for e, s in self.state_of.items()]

    async def state(self, entity: str) -> dict[str, Any]:
        return {"state": self.state_of[entity], "attributes": {"group_members": list(self.members.get(entity, []))}}

    async def call(self, _: str, service: str, data: dict[str, Any]) -> None:
        self.calls.append((service, data))
        entity = data["entity_id"]
        if service == "unjoin":
            for m in self.members.values():
                if entity in m:
                    m.remove(entity)
        elif service == "join":
            if self.ignore_joins:
                self.ignore_joins -= 1
                return
            held = next((g for g, m in self.members.items() if entity in m), entity)
            for m in data["group_members"]:
                if self.state_of[m] == "off":
                    self.state_of[m] = "idle"
                if m not in self.members.setdefault(held, []):
                    self.members[held].append(m)

    def count(self, service: str) -> int:
        return sum(1 for s, _ in self.calls if s == service)


@pytest.fixture
def ha(monkeypatch: pytest.MonkeyPatch) -> FakeHA:
    fake = FakeHA()
    monkeypatch.setattr(Calibrator, "ha", property(lambda _: fake))
    monkeypatch.setattr(GroupGuard, "ha", property(lambda _: fake))
    monkeypatch.setattr(groups_mod.restore_groups, "__defaults__", (4, 0.0))
    return fake


def make_bridge(cfg: BridgeConfig | None = None) -> Any:
    bridge = SimpleNamespace(cfg=cfg or BridgeConfig(), zones={}, save=lambda: None, ip="x")
    bridge.native = NativeGroups(bridge)  # type: ignore[arg-type]
    bridge.calibrator = Calibrator(bridge)
    bridge.groups = GroupGuard(bridge)
    return bridge


def test_snapshot_knows_groups_and_leaders_only() -> None:
    def p(e: str, members: list[str], kind: str = "player") -> dict[str, Any]:
        return {"entity_id": e, "music_assistant": True, "player_type": kind, "group_members": members}
    assert group_snapshot([p(G, [A, B], "group"), p(SHIELD, [SHIELD, A]), p(A, [SHIELD, A]), p(B, [B])]) == {
        G: [A, B], SHIELD: [A]}


async def test_calibration_leaves_own_group_intact(ha: FakeHA) -> None:
    cal = make_bridge().calibrator
    await cal.start([SHIELD, A, B], SHIELD)
    assert cal.busy
    await cal.stop()
    assert not cal.busy and ha.count("unjoin") == 0
    assert sorted(ha.members[G]) == sorted([SHIELD, A, B])


async def test_calibration_restores_other_groups_and_removes_guests(ha: FakeHA) -> None:
    ha.members = {G: [A, B]}  # the Shield is no member: A and B are borrowed from the group
    cal = make_bridge().calibrator
    await cal.start([SHIELD, A], SHIELD)
    await cal.stop()
    assert sorted(ha.members[G]) == [A, B]
    assert A not in ha.members.get(SHIELD, [])


async def test_restore_retries_but_never_switches_players_on(ha: FakeHA) -> None:
    ha.members[G] = []
    ha.state_of[SHIELD] = "off"
    ha.ignore_joins = 1
    missing = await groups_mod.restore_groups(ha, {G: [SHIELD, A, B]})  # type: ignore[arg-type]
    assert sorted(ha.members[G]) == [A, B] and missing == {G: [SHIELD]}
    assert ha.state_of[SHIELD] == "off" and ha.count("join") == 2


async def test_closed_page_stops_and_silent_player_is_joined_again(ha: FakeHA, monkeypatch) -> None:
    async def fast_sleep(_: float, real=cal_mod.asyncio.sleep) -> None:
        await real(0)
    monkeypatch.setattr(cal_mod, "SOUND_AFTER_S", 0.0)
    monkeypatch.setattr(cal_mod.asyncio, "sleep", fast_sleep)
    cal = make_bridge().calibrator
    await cal.start([SHIELD, A], SHIELD)
    ha.state_of[SHIELD] = "playing"
    joins = ha.count("join")
    for _ in range(50):
        await fast_sleep(0)
    assert cal.sound == {SHIELD: True, A: False}
    assert cal.status()["run"]["sound"][A] is False
    assert ha.count("join") - joins == cal_mod.MAX_REJOINS
    cal._last_seen = time.monotonic() - cal_mod.ABANDONED_S - 1
    await cal._watcher
    assert cal.run is None and sorted(ha.members[G]) == sorted([SHIELD, A, B])


async def test_guard_waits_restores_and_backs_off(ha: FakeHA) -> None:
    bridge = make_bridge(BridgeConfig(guard_groups={G: [SHIELD, A, B]}))
    guard = bridge.groups
    assert await guard.check(G) == []  # complete
    ha.members[G] = [B]
    ha.state_of[SHIELD] = "off"
    assert await guard.check(G) == []  # first sighting: maybe someone is editing the group
    ha.state_of[G] = "playing"
    assert await guard.check(G) == []
    ha.state_of[G] = "idle"
    ha.state_of[A] = "playing"  # busy with its own music
    assert await guard.check(G) == []
    ha.state_of[A] = "idle"
    ha.ignore_joins = 1
    assert await guard.check(G) == [A]
    assert await guard.check(G) == []  # did not work: not again right away
    guard._tries[G] = (1, 0.0)
    assert await guard.check(G) == [A]
    assert sorted(ha.members[G]) == [A, B] and ha.state_of[SHIELD] == "off"
    ha.state_of[SHIELD] = "idle"  # switched on by the user
    guard._tries.clear()
    assert await guard.check(G) == [SHIELD]


async def test_guard_keeps_out_of_a_calibration(ha: FakeHA) -> None:
    bridge = make_bridge(BridgeConfig(guard_groups={G: [A]}))
    ha.members[G] = []
    bridge.calibrator.run = object()
    assert await bridge.groups.check(G) == [] and await bridge.groups.check(G) == []
    bridge.calibrator.run = None
    assert await bridge.groups.guard(G, [A, B]) == [A, B]  # saving in the UI repairs at once
    bridge.groups.unguard(G)
    assert bridge.cfg.guard_groups == {}


def test_old_settings_get_the_idle_timeout_once(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("zones:\n- speaker: A\n  idle_timeout_s: 0\n- speaker: B\n  idle_timeout_s: 60\n", encoding="utf-8")
    cfg = load_config(path, {})
    assert [z.idle_timeout_s for z in cfg.zones] == [300, 60]
    cfg.zones[0].idle_timeout_s = 0  # chosen on purpose from now on
    cfg.guard_groups = {G: [A]}
    save_config(cfg, path)
    again = load_config(path, {})
    assert again.zones[0].idle_timeout_s == 0 and again.guard_groups == {G: [A]}
