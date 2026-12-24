"""Let Sonos keep its own rooms in sync.

Every zone is a separate player in Music Assistant. When several of them play in the
same Music Assistant group they all get the same audio, so one Sonos (the leader)
fetches our stream and the others join it as a native Sonos group. Sonos keeps the
rooms of a group together far tighter than we can by measuring each one, and a single
delay is left to tune: all Sonos against the other players.

A zone that plays on its own, or that cannot join, fetches its own stream as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import Bridge
    from .zone import Zone

logger = logging.getLogger(__name__)

SETTLE_S = 0.15  # the zones of a group start and stop within a few ms of each other
LEFT_AFTER_S = 1.0  # stopped this long while its leader plays on: really taken out of the group
CHECK_S = 10.0
JOIN_RETRY_S = 60.0
MAX_LOSSES = 3  # a group that loses the stream this often in a minute plays apart
APART_S = 600.0


class NativeGroups:
    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge
        self.suspended = False
        """The walk-around calibration measures every Sonos on its own."""
        self.apart: dict[str, float] = {}
        """Music Assistant groups that kept losing the stream as one Sonos group: until when
        their rooms play on their own."""
        self._wake = asyncio.Event()
        self._lock = asyncio.Lock()
        self._task: asyncio.Task | None = None

    @property
    def enabled(self) -> bool:
        return self.bridge.cfg.native_groups and not self.suspended

    def delay_ms(self) -> float | None:
        """The one delay of all Sonos together; None = every zone has its own."""
        if not self.enabled:
            return None
        cfg = self.bridge.cfg
        return cfg.sonos_offset_ms if cfg.native_delay_ms is None else cfg.native_delay_ms

    def set_delay(self, ms: float) -> None:
        self.bridge.cfg.native_delay_ms = round(max(-5000.0, min(5000.0, float(ms))), 2)

    # -- lifecycle ---------------------------------------------------------------------

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="native-groups")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        for zone in list(self.bridge.zones.values()):
            await self.release(zone)

    def request(self) -> None:
        """Something changed (music started or stopped, another group): look again soon."""
        self._wake.set()

    def trouble(self, zone: Zone) -> None:
        """``zone`` lost its stream. Sync is nice, but music that plays comes first."""
        followers = [z for z in self.bridge.zones.values() if z.leader is zone]
        if followers and zone.group_id and zone.recent_losses >= MAX_LOSSES:
            self.apart[zone.group_id] = time.monotonic() + APART_S
            logger.warning("[%s] lost the stream %d times in a minute as a Sonos group: every room plays on its own "
                           "for now", zone.id, zone.recent_losses)
            self.request()

    async def set_suspended(self, suspended: bool) -> None:
        if self.suspended != suspended:
            self.suspended = suspended
            await self.apply()

    async def release(self, zone: Zone) -> None:
        if zone.leader is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(zone.unfollow(), 5.0)

    async def _loop(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), CHECK_S)
                await asyncio.sleep(SETTLE_S)
            self._wake.clear()
            try:
                await self.apply()
            except Exception:  # noqa: BLE001 - keep going, the next round tries again
                logger.exception("Grouping the Sonos rooms failed")

    # -- who plays with whom -------------------------------------------------------------

    def plan(self) -> dict[str, list[str]]:
        """Leader zone id -> the zones that should follow it, for everything playing now."""
        zones = {zid: z for zid, z in self.bridge.zones.items()
                 if z.stream_active and z.cfg.takeover and not z.detached}
        for group, until in list(self.apart.items()):
            # Grouping again costs a short silence, so not in the middle of the music.
            if time.monotonic() > until and not any(z.group_id == group for z in zones.values()):
                del self.apart[group]
        together: dict[Any, list[str]] = {}
        for zid, z in zones.items():
            # Software volume is baked into the stream, and zones with fixed extra rooms
            # already are a Sonos group: those play on their own.
            can = (self.enabled and z.group_id and z.cfg.volume_mode != "software" and not z.cfg.members
                   and z.group_id not in self.apart and time.monotonic() >= z.join_blocked_until)
            key = (z.group_id, z.rate, z.cfg.codec) if can else zid
            together.setdefault(key, []).append(zid)
        out = {}
        for ids in together.values():
            # Whoever already leads keeps doing so: changing costs a short silence.
            leader = max(ids, key=lambda i: (sum(self.bridge.zones[f].leader is zones[i] for f in self.bridge.zones),
                                             zones[i].leader is None and zones[i].session_writer_running,
                                             -list(zones).index(i)))
            out[leader] = [i for i in ids if i != leader]
        return out

    async def apply(self) -> None:
        async with self._lock:
            zones = self.bridge.zones
            plan = self.plan()
            leader_of = {f: lead for lead, followers in plan.items() for f in followers}
            for zid, z in list(zones.items()):
                if z.leader is not None and not self._may_stay(zid, z, leader_of):
                    try:
                        await z.unfollow()
                    except Exception as err:  # noqa: BLE001
                        logger.warning("[%s] could not leave the Sonos group: %s", zid, err)
            await asyncio.gather(*(self._start_group(zones[lead], [zones[f] for f in followers])
                                   for lead, followers in plan.items()))

    def _may_stay(self, zid: str, z: Zone, leader_of: dict[str, str]) -> bool:
        lead = z.leader
        assert lead is not None
        if self.bridge.zones.get(lead.id) is not lead or not self.enabled:
            return False
        if zid in leader_of:
            return True  # follow() moves it when the leader changed
        if z.stream_active:
            return False  # plays on its own or leads now
        if lead.stream_active:
            if time.monotonic() - z.last_activity > LEFT_AFTER_S:
                return False
            asyncio.get_running_loop().call_later(LEFT_AFTER_S + 0.1, self.request)
            return True
        # Nothing plays: stay together for the next song, until the leader lets go.
        return lead.session_writer_running or lead.connecting

    async def _start_group(self, leader: Zone, followers: list[Zone]) -> None:
        try:
            await self._send_away_strangers(leader, followers)
        except Exception as err:  # noqa: BLE001
            logger.debug("[%s] could not read the Sonos group: %s", leader.id, err)
        joined = await asyncio.gather(*(self._follow(f, leader) for f in followers))
        for z in [leader, *(f for f, ok in zip(followers, joined, strict=True) if not ok and not f.detached)]:
            # Only once per start: afterwards the zone itself guards its stream, and leaves the
            # Sonos alone when someone picks another source.
            if z.wants_start:
                if z.session_writer_running or await z.ensure_sonos_playing():
                    z.wants_start = False
                else:
                    z.join_blocked_until = time.monotonic() + JOIN_RETRY_S  # do not let others wait for it
                    self.request()

    async def _follow(self, zone: Zone, leader: Zone) -> bool:
        try:
            changed = await zone.follow(leader)
        except Exception as err:  # noqa: BLE001
            zone.join_blocked_until = time.monotonic() + JOIN_RETRY_S
            zone.leader = None
            logger.warning("[%s] cannot join %s, playing on its own: %s", zone.id, leader.id, err)
            return False
        if changed:
            logger.info("[%s] plays along with %s (Sonos group)", zone.id, leader.id)
        return zone.leader is leader

    async def _send_away_strangers(self, leader: Zone, followers: list[Zone]) -> None:
        """Rooms of ours that hang on to the leader without belonging there, for example
        because the bridge was restarted in between."""
        if leader.speaker is None:
            return
        uids = await leader.speaker.group_uids()
        for z in self.bridge.zones.values():
            if z is leader or z in followers or z.speaker is None or z.speaker.uid not in uids:
                continue
            if z.leader is None and not z.detached:
                logger.info("[%s] taken out of the Sonos group of %s", z.id, leader.id)
                await z.speaker.unjoin()

    def status(self) -> dict[str, Any]:
        cfg = self.bridge.cfg
        groups: dict[str, list[str]] = {}
        for z in self.bridge.zones.values():
            if z.leader is not None:
                groups.setdefault(z.leader.cfg.name, []).append(z.cfg.name)
        return {"enabled": cfg.native_groups, "suspended": self.suspended,
                "delay_ms": cfg.sonos_offset_ms if cfg.native_delay_ms is None else cfg.native_delay_ms,
                "apart": bool(self.apart),
                "measured": cfg.native_delay_ms is not None,
                "groups": [{"leader": k, "followers": v} for k, v in groups.items()]}
