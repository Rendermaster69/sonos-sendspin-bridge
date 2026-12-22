"""Keeps Music Assistant groups complete.

Music Assistant drops a player from a (dynamic) group when it is switched off or
unavailable, or when something ungroups it, and does not put it back. An empty group
cannot play, so Spotify Connect then throws you off that group. For the groups you ask
it to guard, the bridge puts missing players back while the group is idle.

Joining a player that is off makes Music Assistant switch it on, so players that are
off (a TV, a Shield) are never touched.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

from .homeassistant import HomeAssistant, HomeAssistantError

if TYPE_CHECKING:
    from .app import Bridge

logger = logging.getLogger(__name__)

NOT_READY = ("off", "standby", "unavailable", "unknown", None)
BUSY = ("playing", "paused", "buffering")
CHECK_S = 30.0
MAX_BACKOFF_S = 900.0


def group_snapshot(players: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Members of every group player and every ad-hoc sync leader."""
    out = {}
    for p in players:
        eid, members = p["entity_id"], p["group_members"]
        if not p["music_assistant"] or not members:
            continue
        # Followers of an ad-hoc group report their leader's list: only keep the leader's own.
        if p.get("player_type") == "group" or (len(members) > 1 and members[0] == eid):
            out[eid] = [m for m in members if m != eid]
    return out


async def restore_groups(ha: HomeAssistant, wanted: dict[str, list[str]], rounds: int = 4,
                         pause_s: float = 1.5) -> dict[str, list[str]]:
    """Put missing members back. Returns what is still missing (players that are off included)."""
    missing: dict[str, list[str]] = {}
    for attempt in range(rounds):
        players = {p["entity_id"]: p for p in await ha.media_players()}
        missing = {}
        todo = False
        for group, members in wanted.items():
            if group not in players:
                continue
            lost = [m for m in members if m not in players[group]["group_members"]]
            if not lost:
                continue
            missing[group] = lost
            ready = [m for m in lost if m in players and players[m]["state"] not in NOT_READY]
            if ready and attempt < rounds - 1:
                todo = True
                try:
                    await ha.call("media_player", "join", {"entity_id": group, "group_members": ready})
                    logger.info("Group %s: put back %s", group, ", ".join(ready))
                except HomeAssistantError as err:
                    logger.warning("Group %s: could not put back %s: %s", group, ", ".join(ready), err)
        if not todo:
            break
        await asyncio.sleep(pause_s)
    return missing


class GroupGuard:
    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge
        self.error: str | None = None
        self._task: asyncio.Task | None = None
        self._seen_missing: dict[str, set[str]] = {}
        self._tries: dict[str, tuple[int, float]] = {}  # group -> (failed attempts, next attempt)

    @property
    def ha(self) -> HomeAssistant:
        return HomeAssistant(self.bridge.cfg.ha_url, self.bridge.cfg.ha_token)

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="group-guard")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(CHECK_S)
            if not self.bridge.cfg.guard_groups or not self.ha.configured:
                continue
            for group in list(self.bridge.cfg.guard_groups):
                try:
                    await self.check(group)
                    self.error = None
                except HomeAssistantError as err:
                    self.error = str(err)
                    logger.debug("Group guard: %s", err)
                except Exception:  # noqa: BLE001 - the guard must survive anything
                    logger.exception("Group guard failed for %s", group)

    async def check(self, group: str) -> list[str]:
        """One look at a group; returns the players that were put back."""
        wanted = self.bridge.cfg.guard_groups.get(group, [])
        if self.bridge.calibrator.busy:
            return []  # the calibration regroups players itself, and restores them after
        st = await self.ha.state(group)
        members = st.get("attributes", {}).get("group_members") or []
        lost = {m for m in wanted if m not in members}
        # Seen missing twice in a row: do not fight someone who is changing the group right now.
        lost_before, self._seen_missing[group] = self._seen_missing.get(group, set()), lost
        if not lost:
            self._tries.pop(group, None)
            return []
        failed, next_try = self._tries.get(group, (0, 0.0))
        if st.get("state") in (*BUSY, "unavailable", "unknown") or time.monotonic() < next_try:
            return []
        ready = []
        for m in sorted(lost & lost_before):
            state = (await self.ha.state(m)).get("state")
            if state not in NOT_READY and state not in BUSY:
                ready.append(m)
        if not ready:
            return []
        if self.bridge.calibrator.busy:
            return []
        logger.info("Group %s misses %s: putting back", group, ", ".join(ready))
        # Counted as failed until the next check sees them in the group.
        self._tries[group] = (failed + 1, time.monotonic() + min(MAX_BACKOFF_S, CHECK_S * 2**failed))
        await self.ha.call("media_player", "join", {"entity_id": group, "group_members": ready})
        return ready

    # -- web UI --------------------------------------------------------------------------

    async def overview(self) -> dict[str, Any]:
        if not self.ha.configured:
            return {"groups": [], "players": [], "error": "Vul eerst Home Assistant in (HA_URL en HA_TOKEN)."}
        try:
            found = [p for p in await self.ha.media_players() if p["music_assistant"]]
        except HomeAssistantError as err:
            return {"groups": [], "players": [], "error": str(err)}
        guard = self.bridge.cfg.guard_groups
        rooms = {z.cfg.speaker.strip().lower() for z in self.bridge.zones.values()}
        groups = [{"id": p["entity_id"], "name": p["name"], "state": p["state"], "members": p["group_members"],
                   "wanted": guard.get(p["entity_id"])} for p in found if p["player_type"] == "group"]
        players = [{"id": p["entity_id"], "name": p["name"], "state": p["state"]}
                   for p in found if p["player_type"] != "group" and p["name"].strip().lower() not in rooms]
        return {"groups": groups, "players": players, "error": None}

    async def guard(self, group: str, members: list[str]) -> list[str]:
        """Start guarding a group (or change its players). Returns the players put back right away."""
        members = [m for m in dict.fromkeys(members) if m]
        if not members:
            raise ValueError("Kies minstens één speler.")
        if not group.startswith("media_player.") or not all(m.startswith("media_player.") for m in members):
            raise ValueError("Onbekende groep of speler.")
        self.bridge.cfg.guard_groups[group] = members
        self.bridge.save()
        self._tries.pop(group, None)
        self._seen_missing[group] = set(members)
        try:
            return await self.check(group)
        except HomeAssistantError as err:
            raise ValueError(f"Bewaard, maar terugzetten lukte niet: {err}") from err

    def unguard(self, group: str) -> None:
        if self.bridge.cfg.guard_groups.pop(group, None) is not None:
            self.bridge.save()
        self._tries.pop(group, None)
        self._seen_missing.pop(group, None)
