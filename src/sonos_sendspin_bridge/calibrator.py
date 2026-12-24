"""Runs a calibration walk: start the track on a group, solo one player at a time, apply.

Players come from Home Assistant (every media player it knows; only Music
Assistant players can play in sync) plus the bridge's own zones. The bridge
silences its zones itself, other players through Home Assistant.
"""

from __future__ import annotations

import asyncio
import logging
import re
import statistics
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from .calibration import PairResult
from .groups import group_snapshot, restore_groups
from .homeassistant import FEATURE_VOLUME_MUTE, FEATURE_VOLUME_SET, HomeAssistant, HomeAssistantError
from .session import CalibrationRun, PlayerInfo

if TYPE_CHECKING:
    from .app import Bridge
    from .zone import Zone

logger = logging.getLogger(__name__)

ZONE_PREFIX = "zone:"
ABANDONED_S = 300.0  # the phone page checks in every few seconds; gone this long = closed
SOUND_AFTER_S = 8.0  # a player should have started by then; otherwise join it again
MAX_REJOINS = 3


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


class Calibrator:
    def __init__(self, bridge: Bridge) -> None:
        self.bridge = bridge
        self.run: CalibrationRun | None = None
        self.ha_players: list[dict[str, Any]] = []
        self.ha_error: str | None = None
        self._saved: dict[str, dict[str, Any]] = {}
        self._muted: set[str] = set()
        self._started_on: str | None = None
        self._joined: list[str] = []
        self._groups_before: dict[str, list[str]] = {}
        """Members of every group before we touched anything, to put them back exactly."""
        self._lock = asyncio.Lock()
        self._restoring = False
        self._last_seen = 0.0
        self._watcher: asyncio.Task | None = None
        self.sound: dict[str, bool | None] = {}
        """Per player: does it get the track? None = cannot tell."""
        self.mode = "walk"
        """walk = one player at a time, room by room; bench = the reference and one Sonos at once."""
        self.bench_result: PairResult | None = None
        self._bench_total = 0.0
        self.recordings: deque[dict[str, Any]] = deque(maxlen=6)
        """The latest bench recordings, to find out why one failed. Memory only."""

    @property
    def busy(self) -> bool:
        return self.run is not None or self._restoring

    def touch(self) -> None:
        """The phone page is still there."""
        self._last_seen = time.monotonic()

    @property
    def ha(self) -> HomeAssistant:
        return HomeAssistant(self.bridge.cfg.ha_url, self.bridge.cfg.ha_token)

    def track_url(self, rate: int = 48000) -> str:
        return f"http://{self.bridge.ip}:{self.bridge.cfg.http_port}/media/calibration-{rate}.wav"

    def _zone_for(self, name: str) -> str | None:
        n = _norm(name)
        for zid, zone in self.bridge.zones.items():
            zn = _norm(zone.cfg.name)
            if n == zn or n == _norm(zid) or (zn and zn in n):
                return zid
        return None

    async def players(self) -> list[dict[str, Any]]:
        """Everything we can find: HA media players and the bridge's zones."""
        self.ha_error = None
        found: list[dict[str, Any]] = []
        if self.ha.configured:
            try:
                self.ha_players = await self.ha.media_players()
            except HomeAssistantError as err:
                self.ha_error = str(err)
                self.ha_players = []
        else:
            self.ha_players = []
            self.ha_error = "Home Assistant is niet ingesteld: alleen de Sonos-zones van de bridge zijn beschikbaar."
        zones_seen = set()
        rooms = {_norm(z.cfg.speaker) for z in self.bridge.zones.values()}
        for p in self.ha_players:
            zid = self._zone_for(p["name"]) if p["music_assistant"] else None
            if zid:
                zones_seen.add(zid)
            found.append({"id": p["entity_id"], "name": p["name"], "state": p["state"],
                          "music_assistant": p["music_assistant"], "zone_id": zid, "via": "ha",
                          "same_sonos": zid is None and _norm(p["name"]) in rooms})
        for zid, zone in self.bridge.zones.items():
            if zid not in zones_seen:
                found.append({"id": ZONE_PREFIX + zid, "name": zone.cfg.name, "state": None,
                              "music_assistant": True, "zone_id": zid, "via": "bridge"})
        return found

    def _info(self, p: dict[str, Any]) -> PlayerInfo:
        zid = p.get("zone_id")
        total = self.bridge.zones[zid].total_delay_ms if zid in self.bridge.zones else None
        return PlayerInfo(p["id"], p["name"], zid, total)

    # -- start / stop --------------------------------------------------------------------

    async def start(self, player_ids: list[str], reference: str, autoplay: bool = True,
                    mode: str = "walk") -> dict[str, Any]:
        async with self._lock:
            await self._stop_locked()
            player_ids = [p for p in dict.fromkeys(player_ids) if p]
            if not reference:
                raise ValueError("Kies een referentie. Ververs de pagina als je deze melding na een update ziet.")
            known = {p["id"]: p for p in await self.players()}
            if reference not in known:
                raise ValueError(f"Onbekende referentie: {reference}")
            missing = [p for p in player_ids if p not in known]
            if missing:
                raise ValueError(f"Onbekende speler(s): {', '.join(missing)}")
            if reference not in player_ids:
                player_ids = [reference, *player_ids]
            if mode == "bench":
                sonos = [p for p in player_ids if known[p]["zone_id"]]
                if known[reference]["zone_id"] or len(sonos) != 1 or len(player_ids) != 2:
                    raise ValueError("Kies één Sonos en één andere speler als referentie.")
            self.mode, self.bench_result = mode, None
            # Room by room every Sonos needs a timing of its own; on the bench they stay together.
            await self.bridge.native.set_suspended(mode == "walk")
            infos = {pid: self._info(known[pid]) for pid in player_ids}
            logger.info("Calibration start (%s): reference %s, players %s", mode, reference, player_ids)
            for zone in self.bridge.zones.values():
                zone.set_pattern(mode == "bench")
            self._saved.clear()
            self._muted.clear()
            self._groups_before = group_snapshot(self.ha_players)
            self.sound = {}
            self.touch()
            self.run = CalibrationRun(infos, reference)
            note = None
            if autoplay:
                note = await self._autoplay(reference, [p for p in player_ids if p != reference], known)
            # Sonos zones in the group: make sure the Sonos is pulling our stream.
            zones = [self.bridge.zones[i.zone_id] for i in infos.values() if i.zone_id in self.bridge.zones]
            if mode == "walk":
                await asyncio.gather(*(z.ensure_sonos_playing() for z in zones), return_exceptions=True)
            else:
                self.bridge.native.request()
            self._watcher = asyncio.create_task(self._watch(self.run), name="calibration-watch")
            return {"note": note}

    async def _autoplay(self, leader: str, others: list[str], known: dict[str, dict[str, Any]]) -> str | None:
        if not self.ha.configured:
            return "Start de kalibratietrack zelf in Music Assistant op een groep met deze spelers."
        if leader.startswith(ZONE_PREFIX):
            return ("Deze referentie staat niet in Home Assistant; start de kalibratietrack zelf in Music Assistant "
                    "op de groep.")
        joinable = [p for p in others if not p.startswith(ZONE_PREFIX) and known[p]["music_assistant"]]
        try:
            if joinable:
                current = next((p["group_members"] for p in self.ha_players if p["entity_id"] == leader), [])
                self._joined = [p for p in joinable if p not in current]
                await self.ha.call("media_player", "join", {"entity_id": leader, "group_members": joinable})
            await self.ha.call("media_player", "play_media", {
                "entity_id": leader, "media_content_id": self.track_url(), "media_content_type": "music",
                "enqueue": "replace"})
            self._started_on = leader
        except HomeAssistantError as err:
            logger.warning("Calibration autoplay failed: %s", err)
            return f"Automatisch afspelen lukte niet ({err}). Start de kalibratietrack zelf in Music Assistant."
        not_in_ha = [p for p in others if p.startswith(ZONE_PREFIX)]
        if not_in_ha:
            names = ", ".join(known[p]["name"] for p in not_in_ha)
            return f"Niet gevonden in Home Assistant, zet ze zelf in de groep: {names}."
        return None

    async def stop(self) -> None:
        async with self._lock:
            await self._stop_locked()

    async def _stop_locked(self) -> None:
        if self.run is None:
            return
        await self._apply_solo(None)
        for zone in self.bridge.zones.values():
            zone.set_pattern(False)
        await self._mute_other_rooms(None)
        leader, joined, before = self._started_on, self._joined, self._groups_before
        self._started_on, self._joined, self._groups_before = None, [], {}
        self._restoring = True
        self.run = None
        self.sound = {}
        try:
            if leader and self.ha.configured:
                await self._try_call("media_stop", leader)
                for p in joined:
                    # Together with the leader in one of your own groups: unjoining would take
                    # it out of that group.
                    if not any({leader, p} <= {g, *members} for g, members in before.items()):
                        await self._try_call("unjoin", p)
                missing = await restore_groups(self.ha, before)
                for group, lost in missing.items():
                    logger.warning("Group %s still misses %s (switched off?)", group, ", ".join(lost))
        except HomeAssistantError as err:
            logger.warning("Calibration: could not restore the groups: %s", err)
        finally:
            self._restoring = False
            await self.bridge.native.set_suspended(False)

    async def _mute_other_rooms(self, listen: str | None) -> None:
        """On the bench only one Sonos room may sound. None = all back to normal."""
        async def one(zid: str, zone: Zone) -> None:
            try:
                await zone.set_room_mute(listen is not None and zid != listen and zone.stream_active)
            except Exception as err:  # noqa: BLE001
                logger.warning("Calibration: could not (un)mute %s: %s", zid, err)

        await asyncio.gather(*(one(zid, z) for zid, z in self.bridge.zones.items()))

    async def _try_call(self, service: str, entity: str) -> None:
        try:
            await self.ha.call("media_player", service, {"entity_id": entity})
        except HomeAssistantError as err:
            logger.warning("Calibration stop: %s %s: %s", service, entity, err)

    # -- watching a run --------------------------------------------------------------------

    async def _watch(self, run: CalibrationRun) -> None:
        """Checks that every player gets the track, and cleans up when the phone is gone."""
        rejoins = 0
        next_rejoin = time.monotonic() + SOUND_AFTER_S
        while self.run is run:
            await asyncio.sleep(2.0)
            if self.run is not run:
                return
            try:
                if time.monotonic() - self._last_seen > ABANDONED_S:
                    logger.info("Calibration page is gone: stopping and restoring the groups")
                    await self.stop()
                    return
                sound = await self._check_sound(run)
                if self.run is not run:
                    return
                self.sound = sound
                if self.mode == "bench":
                    await self._mute_other_rooms(self.bench_zone_id)
                silent = [p for p, ok in sound.items() if ok is False and p != run.reference
                          and not p.startswith(ZONE_PREFIX)]
                if (silent and self._started_on and sound.get(run.reference) and rejoins < MAX_REJOINS
                        and time.monotonic() > next_rejoin):
                    # Music Assistant skips players that were not ready yet at the first join.
                    rejoins += 1
                    next_rejoin = time.monotonic() + SOUND_AFTER_S
                    logger.warning("Calibration: no sound on %s, joining again (%d/%d)",
                                   ", ".join(silent), rejoins, MAX_REJOINS)
                    async with self._lock:
                        if self.run is run:
                            await self.ha.call("media_player", "join", {
                                "entity_id": run.reference, "group_members": silent})
            except HomeAssistantError as err:
                logger.warning("Calibration check: %s", err)
            except Exception:  # noqa: BLE001 - keep watching: this also does the cleanup
                logger.exception("Calibration check failed")

    async def _check_sound(self, run: CalibrationRun) -> dict[str, bool | None]:
        states: dict[str, Any] = {}
        if self.ha.configured and any(i.zone_id is None for i in run.players.values()):
            states = {p["entity_id"]: p["state"] for p in await self.ha.media_players()}
        out: dict[str, bool | None] = {}
        for pid, info in run.players.items():
            zone = self.bridge.zones.get(info.zone_id or "")
            if zone is not None:
                out[pid] = zone.stream_active
            else:
                out[pid] = states[pid] == "playing" if pid in states else None
        return out

    # -- solo ----------------------------------------------------------------------------

    async def solo(self, player: str | None) -> float:
        """Only ``player`` stays audible. Returns how long to wait (ms) before recording."""
        async with self._lock:
            if self.run is None:
                raise ValueError("Er loopt geen kalibratie.")
            if player is not None and player not in self.run.players:
                raise ValueError(f"Onbekende speler: {player}")
            return await self._apply_solo(player)

    async def _apply_solo(self, player: str | None) -> float:
        run = self.run
        assert run is not None
        settle = 1500.0
        for pid, info in run.players.items():
            mute = player is not None and pid != player
            if info.zone_id in self.bridge.zones:
                zone = self.bridge.zones[info.zone_id]
                if zone.cal_muted != mute:
                    zone.set_calibration_mute(mute)
                    # Our silence reaches the Sonos after its buffer has played out.
                    settle = max(settle, zone.lead_time_ms + 1500.0)
            elif not pid.startswith(ZONE_PREFIX) and self.ha.configured:
                try:
                    if await self._ha_mute(pid, mute):
                        settle = max(settle, 2500.0)
                except HomeAssistantError as err:
                    logger.warning("Calibration: could not (un)mute %s: %s", pid, err)
        run.solo = player
        return settle

    async def _ha_mute(self, entity: str, mute: bool) -> bool:
        if mute == (entity in self._muted):
            return False
        if mute and entity not in self._saved:
            # Only the first time: later on HA may still report our own mute.
            st = await self.ha.state(entity)
            attrs = st.get("attributes", {})
            self._saved[entity] = {"muted": attrs.get("is_volume_muted"), "volume": attrs.get("volume_level"),
                                   "features": int(attrs.get("supported_features") or 0)}
        saved = self._saved.get(entity, {})
        features = saved.get("features", 0)
        if features & FEATURE_VOLUME_MUTE:
            await self.ha.call("media_player", "volume_mute",
                               {"entity_id": entity, "is_volume_muted": mute or bool(saved.get("muted"))})
        elif features & FEATURE_VOLUME_SET and saved.get("volume") is not None:
            await self.ha.call("media_player", "volume_set",
                               {"entity_id": entity, "volume_level": 0.0 if mute else saved["volume"]})
        else:
            raise HomeAssistantError("speler kan niet gedempt worden")
        if mute:
            self._muted.add(entity)
        else:
            self._muted.discard(entity)
        return True

    async def explain_failure(self, player: str) -> str:
        """Why a measurement may have heard nothing: is the player playing at all?"""
        assert self.run is not None
        info = self.run.players[player]
        zone = self.bridge.zones.get(info.zone_id or "")
        if zone is not None:
            if not zone.stream_active:
                return " Deze Sonos krijgt geen geluid van Music Assistant: zit hij in de groep die de track speelt?"
            if not zone.timing_ready:
                return " De timing van deze Sonos lag nog niet vast; wacht even en meet opnieuw."
            return ""
        if self.ha.configured and not player.startswith(ZONE_PREFIX):
            try:
                state = (await self.ha.state(player)).get("state")
            except HomeAssistantError:
                return ""
            if state != "playing":
                return f" Volgens Home Assistant speelt deze speler niet (status: {state})."
        return ""

    # -- bench: two players at once ----------------------------------------------------------

    @property
    def bench_zone_id(self) -> str | None:
        if self.run is None or self.mode != "bench":
            return None
        return next((i.zone_id for i in self.run.players.values() if i.zone_id), None)

    def _bench_zone(self) -> Zone:
        zone = self.bridge.zones.get(self.bench_zone_id or "")
        if zone is None:
            raise ValueError("Er loopt geen meting vanaf de bank.")
        return zone

    def bench_measured(self, result: PairResult, total_ms: float) -> None:
        """Remember a measurement and the delay that was in use while it was recorded."""
        self.bench_result, self._bench_total = result, total_ms

    def keep_recording(self, raw: bytes, rate: int, result: PairResult) -> None:
        self.recordings.append({"id": int(time.time()), "rate": rate, "raw": raw, "result": result.as_dict()})

    def apply_bench(self) -> dict[str, Any]:
        zone, result = self._bench_zone(), self.bench_result
        if result is None or not result.ok or result.offset_ms is None:
            raise ValueError("Er is nog geen bruikbare meting.")
        self.bench_result = None  # describes the old delay: never apply it twice
        total = max(-5000.0, min(5000.0, self._bench_total - result.offset_ms))
        if self.bridge.native.enabled:
            self.bridge.native.set_delay(total)
        else:
            zone.set_extra_delay(round(total - self.bridge.cfg.sonos_offset_ms, 2))
            zone.cfg.calibrated = True
        zone.snap()
        logger.info("Bench calibration applied: %s %.1f -> %.1f ms", zone.id if not self.bridge.native.enabled
                    else "all Sonos", self._bench_total, total)
        self.bridge.save()
        return {"old_ms": round(self._bench_total, 1), "new_ms": round(total, 1)}

    # -- apply -----------------------------------------------------------------------------

    def apply(self) -> dict[str, Any]:
        if self.run is None:
            raise ValueError("Er loopt geen kalibratie.")
        plan = self.run.plan()
        if not plan.ok:
            raise ValueError(plan.message)
        cfg = self.bridge.cfg
        measured = {self.run.players[pid].zone_id: entry["new_total_ms"]
                    for pid, entry in plan.players.items()
                    if "new_total_ms" in entry and self.run.players[pid].zone_id in self.bridge.zones}
        if not measured:
            raise ValueError("Er is nog geen Sonos-zone gemeten.")
        ref_zone = self.run.players[self.run.reference].zone_id
        # Zones with a delay of their own keep it; zones never tuned follow the shared offset,
        # because the Sonos players share most of their latency.
        targets = {zid: z.total_delay_ms for zid, z in self.bridge.zones.items()
                   if z.cfg.calibrated or z.cfg.extra_delay_ms != 0 or zid == ref_zone}
        targets.update(measured)
        cfg.sonos_offset_ms = round(max(-5000.0, min(5000.0, statistics.median(targets.values()))), 2)
        if cfg.native_groups:
            self.bridge.native.set_delay(cfg.sonos_offset_ms)  # Sonos in one group share one delay
        for zid, total in targets.items():
            zone = self.bridge.zones[zid]
            zone.set_extra_delay(round(total - cfg.sonos_offset_ms, 2))
            zone.cfg.calibrated = True
        for info in self.run.players.values():
            if info.zone_id in self.bridge.zones:
                info.total_delay_ms = self.bridge.zones[info.zone_id].total_delay_ms
        changed = {zid: round(z.total_delay_ms, 2) for zid, z in self.bridge.zones.items()}
        logger.info("Calibration applied: total delays %s", changed)
        self.bridge.save()
        # Old measurements describe the old delays: start fresh for a check round.
        self.run.segments.clear()
        return {"changed": changed, "plan": plan.as_dict()}

    def status(self) -> dict[str, Any]:
        return {
            "ha_configured": self.ha.configured,
            "ha_error": self.ha_error,
            "track": self.track_url(),
            "mode": self.mode,
            "native": self.bridge.native.status(),
            "run": {**self.run.as_dict(), "sound": self.sound,
                    "age_s": round(time.time() - self.run.started)} if self.run else None,
        }
