"""Thin async wrapper around SoCo (Sonos UPnP control).

SoCo is blocking, so every call runs in a worker thread. Works with S1 and S2
players; the bridge only needs UPnP (port 1400), which old ZP100s support.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from html import escape
from typing import Any
from collections.abc import Callable

import soco
from soco import SoCo

logger = logging.getLogger(__name__)


@dataclass
class SpeakerInfo:
    name: str
    ip: str
    uid: str
    model: str
    coordinator: str | None
    has_line_in: bool

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _parse_hms(value: str | None) -> int | None:
    if not value or value in ("NOT_IMPLEMENTED", ""):
        return None
    try:
        parts = [int(p) for p in value.split(":")]
    except ValueError:
        return None
    seconds = 0
    for p in parts:
        seconds = seconds * 60 + p
    return seconds


def stream_metadata(uri: str, title: str, artist: str = "Sendspin bridge", mime: str = "audio/wav") -> str:
    """DIDL-Lite metadata so the Sonos treats our endless stream as a track."""
    return (
        '<DIDL-Lite xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:upnp="urn:schemas-upnp-org:metadata-1-0/upnp/" '
        'xmlns:r="urn:schemas-rinconnetworks-com:metadata-1-0/" '
        'xmlns="urn:schemas-upnp-org:metadata-1-0/DIDL-Lite/">'
        '<item id="sendspin-bridge" parentID="0" restricted="true">'
        f"<dc:title>{escape(title)}</dc:title>"
        f"<dc:creator>{escape(artist)}</dc:creator>"
        "<upnp:class>object.item.audioItem.musicTrack</upnp:class>"
        f'<res protocolInfo="http-get:*:{mime}:*">{escape(uri)}</res>'
        "</item></DIDL-Lite>"
    )


class SonosDirectory:
    """Finds speakers by room name or IP, with a small cache."""

    def __init__(self, static_ips: list[str] | None = None, interface_addr: str | None = None) -> None:
        self.static_ips = static_ips or []
        self.interface_addr = interface_addr
        self._by_name: dict[str, SoCo] = {}
        self._last_scan = 0.0
        self._lock = asyncio.Lock()

    async def scan(self, force: bool = False) -> list[SoCo]:
        async with self._lock:
            if not force and self._by_name and time.monotonic() - self._last_scan < 300:
                return list(self._by_name.values())
            found = await asyncio.to_thread(self._scan_blocking)
            self._by_name = {d.player_name.lower(): d for d in found}
            self._last_scan = time.monotonic()
            return found

    def _scan_blocking(self) -> list[SoCo]:
        devices: dict[str, SoCo] = {}
        try:
            for d in soco.discover(timeout=4, interface_addr=self.interface_addr) or []:
                devices[d.ip_address] = d
        except Exception as err:  # noqa: BLE001 - discovery must never crash the bridge
            logger.warning("Sonos discovery failed: %s", err)
        for ip in self.static_ips:
            if ip not in devices:
                try:
                    d = SoCo(ip)
                    _ = d.player_name
                    devices[ip] = d
                except Exception as err:  # noqa: BLE001
                    logger.warning("Sonos at %s not reachable: %s", ip, err)
        return list(devices.values())

    async def resolve(self, name_or_ip: str) -> SoCo | None:
        key = name_or_ip.strip()
        if key and all(c.isdigit() or c == "." for c in key):
            return SoCo(key)
        for force in (False, True):
            await self.scan(force=force)
            dev = self._by_name.get(key.lower())
            if dev is not None:
                return dev
        return None

    async def describe(self) -> list[SpeakerInfo]:
        devices = await self.scan(force=True)
        return await asyncio.to_thread(lambda: [self._info(d) for d in devices])

    @staticmethod
    def _info(d: SoCo) -> SpeakerInfo:
        try:
            info = d.get_speaker_info()
            model = info.get("model_name", "?")
        except Exception:  # noqa: BLE001
            model = "?"
        try:
            coord = d.group.coordinator.player_name if d.group else None
        except Exception:  # noqa: BLE001
            coord = None
        try:
            has_line_in = bool(d.has_line_in()) if hasattr(d, "has_line_in") else False
        except Exception:  # noqa: BLE001
            has_line_in = "ZP" in model or "CONNECT" in model.upper() or "PORT" in model.upper()
        return SpeakerInfo(d.player_name, d.ip_address, d.uid, model, coord, has_line_in)


class SonosSpeaker:
    """One Sonos player (the coordinator of a zone)."""

    def __init__(self, device: SoCo) -> None:
        self.device = device

    @property
    def name(self) -> str:
        return self.device.player_name

    @property
    def ip(self) -> str:
        return self.device.ip_address

    async def _run(self, fn: Callable[[], Any]) -> Any:
        return await asyncio.to_thread(fn)

    async def play_stream(self, uri: str, title: str, mime: str = "audio/wav") -> None:
        meta = stream_metadata(uri, title, mime=mime)

        def _play() -> None:
            if not self.device.is_coordinator:
                self.device.unjoin()  # a room in someone else's group does not take a stream
            self.device.avTransport.SetAVTransportURI(
                [("InstanceID", 0), ("CurrentURI", uri), ("CurrentURIMetaData", meta)]
            )
            self.device.play()

        await self._run(_play)

    async def stop(self) -> None:
        await self._run(self.device.stop)

    async def position_poll(self, now_us: Callable[[], int]) -> tuple[int, int, int | None, str]:
        """Return (t_before_us, t_after_us, rel_seconds, track_uri)."""

        def _poll() -> tuple[int, int, int | None, str]:
            t0 = now_us()
            res = self.device.avTransport.GetPositionInfo([("InstanceID", 0)])
            t1 = now_us()
            return t0, t1, _parse_hms(res.get("RelTime")), res.get("TrackURI", "") or ""

        return await self._run(_poll)

    async def transport_state(self) -> str:
        info = await self._run(self.device.get_current_transport_info)
        return info.get("current_transport_state", "")

    async def current_uri(self) -> str:
        res = await self._run(lambda: self.device.avTransport.GetPositionInfo([("InstanceID", 0)]))
        return res.get("TrackURI", "") or ""

    async def get_volume(self) -> tuple[int, bool]:
        return await self._run(lambda: (int(self.device.volume), bool(self.device.mute)))

    async def set_volume(self, volume: int) -> None:
        v = max(0, min(100, int(volume)))
        await self._run(lambda: setattr(self.device, "volume", v))

    async def set_mute(self, muted: bool) -> None:
        await self._run(lambda: setattr(self.device, "mute", bool(muted)))

    @property
    def uid(self) -> str:
        return self.device.uid

    async def join(self, leader: SonosSpeaker) -> None:
        await self._run(lambda: self.device.join(leader.device))

    async def unjoin(self) -> None:
        await self._run(self.device.unjoin)

    async def group_uids(self) -> set[str]:
        """Every room in this room's Sonos group, itself included."""

        def _read() -> set[str]:
            group = self.device.group
            return {m.uid for m in group.members} if group else {self.device.uid}

        return await self._run(_read)

    async def group_with(self, members: list[SoCo]) -> None:
        def _join() -> None:
            for m in members:
                if m.uid == self.device.uid:
                    continue
                try:
                    if m.group is None or m.group.coordinator.uid != self.device.uid:
                        m.join(self.device)
                except Exception as err:  # noqa: BLE001
                    logger.warning("Could not group %s with %s: %s", m.player_name, self.name, err)

        await self._run(_join)

    async def play_line_in_of(self, source: SoCo) -> None:
        """Play the line-in of ``source`` (another Sonos, or this one) on this speaker."""
        uri = f"x-rincon-stream:{source.uid}"
        await self._run(lambda: self.device.play_uri(uri, title="Line-in"))

    async def set_line_in_level(self, left: int, right: int) -> None:
        def _set() -> None:
            self.device.audioIn.SetLineInLevel(
                [("DesiredLeftLineInLevel", int(left)), ("DesiredRightLineInLevel", int(right))]
            )

        await self._run(_set)
