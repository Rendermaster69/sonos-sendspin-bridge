"""Zones in one Music Assistant group become one Sonos group, and fall apart again."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sonos_sendspin_bridge.config import BridgeConfig, ZoneConfig, load_config, save_config
from sonos_sendspin_bridge.native import NativeGroups
from sonos_sendspin_bridge.sonos import SonosDirectory
from sonos_sendspin_bridge.timing import PlaybackModel
from sonos_sendspin_bridge.zone import Zone


class Household:
    """The Sonos side: who follows whom."""

    def __init__(self) -> None:
        self.leader_of: dict[str, str] = {}
        self.broken: set[str] = set()


class Room:
    def __init__(self, uid: str, home: Household) -> None:
        self.uid = self.name = uid
        self.ip, self.home, self.uri, self.state, self.plays, self.volume = "", home, "", "STOPPED", 0, None

    async def group_uids(self) -> set[str]:
        head = self.home.leader_of.get(self.uid, self.uid)
        return {head, *(u for u, lead in self.home.leader_of.items() if lead == head)}

    async def join(self, leader: Room) -> None:
        if self.uid in self.home.broken:
            raise RuntimeError("UPnP 800")
        self.home.leader_of[self.uid], self.uri = leader.uid, f"x-rincon:{leader.uid}"

    async def unjoin(self) -> None:
        self.home.leader_of.pop(self.uid, None)
        self.uri = ""

    async def play_stream(self, url: str, title: str, mime: str) -> None:
        self.home.leader_of.pop(self.uid, None)
        self.uri, self.plays, self.state = url, self.plays + 1, "PLAYING"

    async def stop(self) -> None:
        self.state = "STOPPED"

    async def current_uri(self) -> str:
        return self.uri

    async def transport_state(self) -> str:
        return self.state


@pytest.fixture
def house(tmp_path: Path) -> Any:
    cfg = BridgeConfig()
    bridge = SimpleNamespace(cfg=cfg, zones={}, save=lambda: None)
    bridge.native = NativeGroups(bridge)  # type: ignore[arg-type]
    home = Household()
    for name in ("a", "b", "c"):
        zone = Zone(ZoneConfig(speaker=name, name=name, volume_mode="fixed"), data_dir=tmp_path / name,
                    directory=SonosDirectory(), stream_base_url=lambda: "http://x", connection_mode="connect",
                    server_url="ws://127.0.0.1:9/sendspin", listen_port=0, unpaired_access=True,
                    sonos_offset_ms=lambda: cfg.sonos_offset_ms, native=bridge.native)
        zone.speaker = Room(name, home)  # type: ignore[assignment]
        bridge.zones[name] = zone
    return SimpleNamespace(bridge=bridge, native=bridge.native, home=home, **bridge.zones)


def play(zone: Zone, group: str | None) -> None:
    zone._on_group(group or zone.id)
    zone._on_stream_start(SimpleNamespace(payload=SimpleNamespace(player=object())))  # type: ignore[arg-type]


async def settle(house: Any) -> None:
    """One round, and the Sonos rooms that were told to play fetch their stream."""
    await house.native.apply()
    for z in house.bridge.zones.values():
        if z.leader is None and z.connecting and z.model is None:
            z.model = PlaybackModel(44100, 0.0)


async def test_one_group_one_stream(house: Any) -> None:
    house.a.cfg.extra_delay_ms, house.bridge.cfg.native_delay_ms = 99.0, -480.0
    for z in (house.a, house.b, house.c):
        play(z, "g1")
    await settle(house)
    assert house.home.leader_of == {"b": "a", "c": "a"}
    assert [z.speaker.plays for z in (house.a, house.b, house.c)] == [1, 0, 0]
    assert {z.total_delay_ms for z in house.bridge.zones.values()} == {-480.0}  # one delay for all
    assert house.b.status()["follows"] == "a" and house.b.status()["sonos_streaming"]
    # The next song: nothing moves, nothing restarts.
    for z in (house.a, house.b, house.c):
        z._on_stream_end(None)
    await settle(house)
    for z in (house.c, house.b, house.a):
        play(z, "g1")
    await settle(house)
    assert house.home.leader_of == {"b": "a", "c": "a"} and house.a.speaker.plays == 1


async def test_separate_music_stays_separate(house: Any) -> None:
    play(house.a, None)
    play(house.b, "g")
    play(house.c, "g")
    await settle(house)
    assert house.home.leader_of == {"c": "b"} and house.a.speaker.plays == house.b.speaker.plays == 1


async def test_leaving_the_group(house: Any) -> None:
    for z in (house.a, house.b, house.c):
        play(z, "g")
    await settle(house)
    house.c._on_stream_end(None)
    house.c.last_activity = time.monotonic() - 5
    await settle(house)
    assert house.home.leader_of == {"b": "a"} and house.c.leader is None
    # The leader itself leaves: the other room takes over.
    house.a._on_stream_end(None)
    await settle(house)
    assert house.home.leader_of == {} and house.b.leader is None and house.b.speaker.plays == 1


async def test_idle_rooms_are_let_go(house: Any) -> None:
    for z in (house.a, house.b):
        play(z, "g")
    await settle(house)
    for z in (house.a, house.b):
        z._on_stream_end(None)
    assert await house.a.stop_sonos(only_idle=True)
    await settle(house)
    assert house.home.leader_of == {} and house.b.leader is None


async def test_a_room_that_cannot_join_plays_on_its_own(house: Any) -> None:
    house.home.broken.add("b")
    for z in (house.a, house.b, house.c):
        play(z, "g")
    await settle(house)
    await settle(house)
    assert house.home.leader_of == {"c": "a"} and house.b.speaker.plays == 1 and house.a.speaker.plays == 1


async def test_another_source_on_the_sonos_is_respected(house: Any) -> None:
    for z in (house.a, house.b):
        play(z, "g")
    await settle(house)
    house.home.leader_of.clear()  # someone took b out by hand: it comes back
    house.b.speaker.uri = ""
    await settle(house)
    assert house.home.leader_of == {"b": "a"}
    house.home.leader_of.clear()  # someone picked the radio on b
    house.b.speaker.uri, house.b.speaker.state = "x-sonosapi-radio:1", "PLAYING"
    await settle(house)
    await settle(house)
    assert house.b.detached and house.b.speaker.uri.startswith("x-sonosapi") and house.home.leader_of == {}
    play(house.b, "g")  # the next start takes it again
    await settle(house)
    assert house.home.leader_of == {"b": "a"}


async def test_switch_off_and_leftovers(house: Any) -> None:
    house.home.leader_of["c"] = "a"  # left behind by an earlier run of the bridge
    for z in (house.a, house.b):
        play(z, "g")
    await settle(house)
    assert house.home.leader_of == {"b": "a"}
    house.bridge.cfg.native_groups = False
    house.b.cfg.extra_delay_ms = 7.0
    await settle(house)
    assert house.home.leader_of == {} and house.b.speaker.plays == 1 and house.b.total_delay_ms == 7.0
    house.bridge.cfg.native_groups = True
    await settle(house)
    await house.native.set_suspended(True)  # walk-around calibration
    assert house.home.leader_of == {}


def test_settings(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    save_config(BridgeConfig(sonos_offset_ms=-500), path)
    cfg = load_config(path, {})
    assert cfg.native_groups and cfg.native_delay_ms is None
    native = NativeGroups(SimpleNamespace(cfg=cfg, zones={}))  # type: ignore[arg-type]
    assert native.delay_ms() == -500 and not native.status()["measured"]
    native.set_delay(-9999)
    save_config(cfg, path)
    assert load_config(path, {}).native_delay_ms == -5000
