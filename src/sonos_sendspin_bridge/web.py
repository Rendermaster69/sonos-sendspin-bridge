"""Web UI and JSON API."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hmac
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from aiohttp import WSMsgType, web
from aiosendspin.clock import RawMonotonicClock

from .audio import calibration_track, test_tone, to_wav_bytes
from .calibration import analyze_measurement
from .config import BridgeConfig, zone_from_dict
from .sonos import SonosSpeaker

if TYPE_CHECKING:
    from .app import Bridge

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
PUBLIC_PREFIXES = ("/stream/", "/media/", "/healthz")
GLOBAL_KEYS = [f.name for f in dataclasses.fields(BridgeConfig) if f.name != "zones"]
SECRET_KEYS = ("ha_token", "ui_password")
NO_RESTART_KEYS = ("ma_url", "ha_url", "ha_token", "ui_password", "log_level", "sonos_offset_ms")
CLOCK = RawMonotonicClock()  # the clock every Sendspin client (zone) uses


@lru_cache(maxsize=4)
def _calibration_wav(rate: int) -> bytes:
    return to_wav_bytes(calibration_track(rate), rate)


@lru_cache(maxsize=4)
def _tone_wav(rate: int) -> bytes:
    return to_wav_bytes(test_tone(rate, 10.0), rate)


def build_app(bridge: Bridge) -> web.Application:
    @web.middleware
    async def auth(request: web.Request, handler: Any) -> web.StreamResponse:
        password = bridge.cfg.ui_password
        if password and not request.path.startswith(PUBLIC_PREFIXES):
            header = request.headers.get("Authorization", "")
            ok = False
            if header.startswith("Basic "):
                try:
                    _, _, given = base64.b64decode(header[6:]).decode().partition(":")
                    ok = hmac.compare_digest(given, password)
                except (ValueError, UnicodeDecodeError):
                    ok = False
            if not ok:
                return web.Response(status=401, headers={"WWW-Authenticate": 'Basic realm="Sonos bridge"'})
        return await handler(request)

    app = web.Application(middlewares=[auth], client_max_size=64 * 1024 * 1024)
    routes = web.RouteTableDef()

    def zone_or_404(request: web.Request):
        zone = bridge.zones.get(request.match_info["zone"])
        if zone is None:
            raise web.HTTPNotFound(text="Onbekende of uitgeschakelde zone")
        return zone

    async def body(request: web.Request) -> dict[str, Any]:
        try:
            data = await request.json()
        except ValueError as err:
            raise web.HTTPBadRequest(text="Ongeldige JSON") from err
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="JSON-object verwacht")
        return data

    # -- pages ---------------------------------------------------------------------

    @routes.get("/")
    async def index(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "index.html")

    @routes.get("/healthz")
    async def healthz(_: web.Request) -> web.Response:
        return web.Response(text="ok")

    @routes.get("/calibrate")
    async def calibrate_page(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "calibrate.html")

    @routes.get("/static/{name}")
    async def static_file(request: web.Request) -> web.FileResponse:
        path = (STATIC / request.match_info["name"]).resolve()
        if path.parent != STATIC.resolve() or not path.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    # -- streams the Sonos (and Music Assistant) fetch --------------------------------

    @routes.route("*", r"/stream/{zone}.{ext:(wav|flac)}")
    async def stream(request: web.Request) -> web.StreamResponse:
        zone = bridge.zones.get(request.match_info["zone"])
        if zone is None:
            raise web.HTTPNotFound()
        return await zone.serve(request)

    @routes.get("/media/calibration-{rate:\\d+}.wav")
    async def calibration_media(request: web.Request) -> web.Response:
        rate = int(request.match_info["rate"])
        if rate not in (44100, 48000):
            raise web.HTTPNotFound()
        data = await asyncio.to_thread(_calibration_wav, rate)
        return web.Response(body=data, content_type="audio/wav")

    @routes.get("/media/tone-{rate:\\d+}.wav")
    async def tone_media(request: web.Request) -> web.Response:
        rate = int(request.match_info["rate"])
        if rate not in (44100, 48000):
            raise web.HTTPNotFound()
        return web.Response(body=await asyncio.to_thread(_tone_wav, rate), content_type="audio/wav")

    # -- status and config -------------------------------------------------------------

    @routes.get("/api/status")
    async def status(_: web.Request) -> web.Response:
        zones = []
        for index, zc in enumerate(bridge.cfg.zones):
            zone = bridge.zones.get(zc.zone_id)
            entry = zone.status() if zone else {"id": zc.zone_id, "name": zc.name, "speaker": zc.speaker}
            entry["enabled"] = zc.enabled
            entry["listen_port"] = bridge.listen_port_for(index, zc)
            entry["config"] = dataclasses.asdict(zc)
            zones.append(entry)
        return web.json_response(
            {
                "version": bridge.version,
                "ip": bridge.ip,
                "http_port": bridge.cfg.http_port,
                "https_port": bridge.cfg.https_port,
                "connection_mode": bridge.cfg.connection_mode,
                "ma_url": bridge.cfg.ma_url,
                "zones": zones,
            }
        )

    @routes.get("/api/config")
    async def get_config(_: web.Request) -> web.Response:
        data = {k: getattr(bridge.cfg, k) for k in GLOBAL_KEYS}
        for key in SECRET_KEYS:
            data[key] = "********" if data[key] else ""
        return web.json_response(data)

    @routes.put("/api/config")
    async def put_config(request: web.Request) -> web.Response:
        data = await body(request)
        restart = False
        for key, value in data.items():
            if key not in GLOBAL_KEYS or (key in SECRET_KEYS and value == "********"):
                continue
            current = getattr(bridge.cfg, key)
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, int):
                value = int(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, list):
                value = [v.strip() for v in (value.split(",") if isinstance(value, str) else value) if v.strip()]
            if value != current:
                setattr(bridge.cfg, key, value)
                getattr(bridge.cfg, "_file_values", {}).pop(key, None)
                restart = restart or key not in NO_RESTART_KEYS
        try:
            bridge.cfg.validate()
        except ValueError as err:
            raise web.HTTPBadRequest(text=str(err)) from err
        bridge.save()
        if restart:
            await bridge.restart_zones()
        logging.getLogger().setLevel(bridge.cfg.log_level.upper())
        return web.json_response({"ok": True, "restarted": restart, "note": "Poorten wijzigen vereist een herstart van de container."})

    @routes.post("/api/zones")
    async def add_zone(request: web.Request) -> web.Response:
        try:
            zc = zone_from_dict(await body(request))
        except (TypeError, ValueError) as err:
            raise web.HTTPBadRequest(text=str(err)) from err
        bridge.cfg.zones.append(zc)
        try:
            bridge.cfg.validate()
        except ValueError as err:
            bridge.cfg.zones.remove(zc)
            raise web.HTTPBadRequest(text=str(err)) from err
        bridge.save()
        await bridge.start_zones()
        return web.json_response({"ok": True, "id": zc.zone_id})

    @routes.put("/api/zones/{zone}")
    async def update_zone(request: web.Request) -> web.Response:
        zone_id = request.match_info["zone"]
        index = next((i for i, z in enumerate(bridge.cfg.zones) if z.zone_id == zone_id), None)
        if index is None:
            raise web.HTTPNotFound()
        merged = dataclasses.asdict(bridge.cfg.zones[index]) | await body(request)
        try:
            zc = zone_from_dict(merged)
        except (TypeError, ValueError) as err:
            raise web.HTTPBadRequest(text=str(err)) from err
        old = bridge.cfg.zones[index]
        bridge.cfg.zones[index] = zc
        try:
            bridge.cfg.validate()
        except ValueError as err:
            bridge.cfg.zones[index] = old
            raise web.HTTPBadRequest(text=str(err)) from err
        bridge.save()
        live = bridge.zones.get(zone_id)
        light = {"extra_delay_ms", "max_volume", "volume_mode", "idle_timeout_s", "keep_alive", "takeover",
                 "auto_measure", "members"}
        changed = {k for k in merged if getattr(old, k, None) != getattr(zc, k, None)}
        if live is not None and changed <= light and zc.zone_id == zone_id:
            live.cfg = zc  # applied on the fly, no reconnect
        else:
            await bridge.stop_zones(only=zone_id)
            await bridge.start_zones()
        return web.json_response({"ok": True, "id": zc.zone_id})

    @routes.delete("/api/zones/{zone}")
    async def delete_zone(request: web.Request) -> web.Response:
        zone_id = request.match_info["zone"]
        await bridge.stop_zones(only=zone_id)
        bridge.cfg.zones = [z for z in bridge.cfg.zones if z.zone_id != zone_id]
        bridge.save()
        return web.json_response({"ok": True})

    # -- zone actions ----------------------------------------------------------------

    @routes.post("/api/zones/{zone}/delay")
    async def set_delay(request: web.Request) -> web.Response:
        zone = zone_or_404(request)
        data = await body(request)
        if "extra_delay_ms" in data:
            zone.set_extra_delay(float(data["extra_delay_ms"]))
        elif "adjust_ms" in data:
            zone.set_extra_delay(zone.cfg.extra_delay_ms + float(data["adjust_ms"]))
        bridge.save()
        return web.json_response({"ok": True, "extra_delay_ms": zone.cfg.extra_delay_ms})

    @routes.post("/api/zones/{zone}/sonos/start")
    async def sonos_start(request: web.Request) -> web.Response:
        ok = await zone_or_404(request).ensure_sonos_playing(force=True)
        return web.json_response({"ok": ok})

    @routes.post("/api/zones/{zone}/sonos/stop")
    async def sonos_stop(request: web.Request) -> web.Response:
        await zone_or_404(request).stop_sonos()
        return web.json_response({"ok": True})

    @routes.post("/api/zones/{zone}/relock")
    async def relock(request: web.Request) -> web.Response:
        zone_or_404(request).relock()
        return web.json_response({"ok": True})

    @routes.post("/api/zones/{zone}/tone")
    async def tone(request: web.Request) -> web.Response:
        zone = zone_or_404(request)
        if not zone.session_writer_running:
            await zone.ensure_sonos_playing()
        zone.play_test_tone()
        return web.json_response({"ok": True})

    # -- walk-around calibration -----------------------------------------------------------

    def calibration_status() -> dict[str, Any]:
        session = bridge.calibration
        zones = []
        for zid, zone in bridge.zones.items():
            st = zone.status()
            zones.append({
                "id": zid,
                "name": zone.cfg.name,
                "speaker": zone.cfg.speaker,
                "sonos_streaming": st["sonos_streaming"],
                "measured": st["measured"],
                "lock_unavailable": bool(st["lock"].get("unavailable")),
                "uncertainty_ms": st["lock"].get("uncertainty_ms"),
                "calibrating": zone.calibrating,
                "extra_delay_ms": zone.cfg.extra_delay_ms,
                "total_delay_ms": round(zone.total_delay_ms, 1),
            })
        out: dict[str, Any] = {
            "active": bool(session and session.active),
            "sonos_offset_ms": bridge.cfg.sonos_offset_ms,
            "zones": zones,
            "track": {
                "44100": f"http://{bridge.ip}:{bridge.cfg.http_port}/media/calibration-44100.wav",
                "48000": f"http://{bridge.ip}:{bridge.cfg.http_port}/media/calibration-48000.wav",
            },
            "session": session.as_dict() if session else None,
            "plan": None,
        }
        if session is not None:
            out["plan"] = session.plan(bridge.zone_infos(), bridge.cfg.sonos_offset_ms).as_dict()
        return out

    @routes.get("/api/calibration")
    async def calibration_get(_: web.Request) -> web.Response:
        return web.json_response(calibration_status())

    @routes.post("/api/calibration/start")
    async def calibration_start(request: web.Request) -> web.Response:
        data = await body(request) if request.can_read_body else {}
        seconds = max(60.0, min(3600.0, float(data.get("seconds", 1200))))
        await bridge.start_calibration(seconds)
        return web.json_response(calibration_status())

    @routes.post("/api/calibration/stop")
    async def calibration_stop(_: web.Request) -> web.Response:
        await bridge.stop_calibration()
        return web.json_response(calibration_status())

    @routes.post("/api/calibration/measure")
    async def calibration_measure(request: web.Request) -> web.Response:
        """Body: little-endian float32 mono samples. Query: kind (reference|room), rate,
        t0 (bridge time of the first sample, µs), upf (bridge µs per sample), epoch, zone."""
        session = bridge.calibration
        if session is None or not session.active:
            raise web.HTTPConflict(text="Er loopt geen kalibratie; start die eerst.")
        q = request.query
        try:
            kind = q.get("kind", "room")
            rate = int(q["rate"])
            t0 = float(q["t0"])
            upf = float(q["upf"])
        except (KeyError, ValueError) as err:
            raise web.HTTPBadRequest(text="rate, t0 en upf zijn verplicht") from err
        if kind not in ("reference", "room") or not 8000 <= rate <= 192000 or not 0.5e6 / rate < upf < 2e6 / rate:
            raise web.HTTPBadRequest(text="Ongeldige meting")
        zone = q.get("zone") or None
        if zone is not None and zone not in session.zone_ids:
            raise web.HTTPBadRequest(text="Onbekende zone")
        raw = await request.read()
        samples = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
        span = len(samples) * upf
        schedules = session.schedules(t0 - 2e6, t0 + span + 0.5e6)
        results = await asyncio.to_thread(analyze_measurement, samples, rate, t0, upf, schedules)
        measurement = session.add(kind, q.get("epoch", ""), results, zone)
        bridge.extend_calibration()
        return web.json_response({"measurement": measurement.as_dict(), "status": calibration_status()})

    @routes.delete("/api/calibration/measurements/{mid:\\d+}")
    async def calibration_forget(request: web.Request) -> web.Response:
        if bridge.calibration is not None:
            bridge.calibration.remove(int(request.match_info["mid"]))
        return web.json_response(calibration_status())

    @routes.post("/api/calibration/apply")
    async def calibration_apply(_: web.Request) -> web.Response:
        session = bridge.calibration
        if session is None:
            raise web.HTTPConflict(text="Er loopt geen kalibratie.")
        plan = session.plan(bridge.zone_infos(), bridge.cfg.sonos_offset_ms)
        if not plan.ok or plan.sonos_offset_ms is None:
            raise web.HTTPConflict(text=plan.message)
        bridge.cfg.sonos_offset_ms = round(plan.sonos_offset_ms, 1)
        for zid, entry in plan.zones.items():
            zone = bridge.zones.get(zid)
            if zone is not None and entry["status"] in ("referentie", "gemeten"):
                zone.set_extra_delay(entry["new_extra_ms"])
                zc = bridge.cfg.zone(zid)
                if zc is not None:
                    zc.extra_delay_ms = zone.cfg.extra_delay_ms
        bridge.save()
        # Measurements were relative to the old delays; start fresh for a check round.
        session.measurements.clear()
        return web.json_response({"applied": plan.as_dict(), "status": calibration_status()})

    @routes.get("/api/calibration/clock")
    async def calibration_clock(request: web.Request) -> web.WebSocketResponse:
        """Clock sync for the phone: echo its timestamp with ours (µs, the bridge clock)."""
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                c = json.loads(msg.data)["c"]
            except (ValueError, KeyError, TypeError):
                continue
            await ws.send_str(json.dumps({"c": c, "s": CLOCK.now_us()}))
        return ws

    # -- Sonos helpers ----------------------------------------------------------------

    @routes.get("/api/sonos")
    async def sonos_list(_: web.Request) -> web.Response:
        speakers = await bridge.directory.describe()
        return web.json_response([s.as_dict() for s in speakers])

    @routes.post("/api/linein")
    async def line_in(request: web.Request) -> web.Response:
        """Play the line-in (aux / mic preamp) of one Sonos on other Sonos rooms."""
        data = await body(request)
        source = await bridge.directory.resolve(str(data.get("source", "")))
        if source is None:
            raise web.HTTPBadRequest(text="Bron-Sonos niet gevonden")
        targets = [t for name in data.get("targets", []) if (t := await bridge.directory.resolve(str(name)))]
        if not targets:
            targets = [source]
        lead = SonosSpeaker(targets[0])
        try:
            if "level" in data:
                await SonosSpeaker(source).set_line_in_level(int(data["level"]), int(data["level"]))
            await lead.group_with(targets[1:])
            await lead.play_line_in_of(source)
        except Exception as err:  # noqa: BLE001
            raise web.HTTPBadGateway(text=f"Sonos weigerde: {err}") from err
        return web.json_response({"ok": True, "playing_on": [t.player_name for t in targets]})

    @routes.post("/api/linein/stop")
    async def line_in_stop(request: web.Request) -> web.Response:
        data = await body(request)
        device = await bridge.directory.resolve(str(data.get("target", "")))
        if device is None:
            raise web.HTTPBadRequest(text="Sonos niet gevonden")
        await SonosSpeaker(device).stop()
        return web.json_response({"ok": True})

    app.add_routes(routes)
    return app
