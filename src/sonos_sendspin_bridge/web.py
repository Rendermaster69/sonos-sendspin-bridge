"""Web UI and JSON API."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hmac
import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from aiohttp import web

from .audio import calibration_track, test_tone, to_wav_bytes
from .calibration import analyze_recording
from .config import BridgeConfig, zone_from_dict
from .sonos import SonosSpeaker

if TYPE_CHECKING:
    from .app import Bridge

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
PUBLIC_PREFIXES = ("/stream/", "/media/", "/healthz")
GLOBAL_KEYS = [f.name for f in dataclasses.fields(BridgeConfig) if f.name != "zones"]
SECRET_KEYS = ("ha_token", "ui_password")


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
            elif isinstance(current, list):
                value = [v.strip() for v in (value.split(",") if isinstance(value, str) else value) if v.strip()]
            if value != current:
                setattr(bridge.cfg, key, value)
                getattr(bridge.cfg, "_file_values", {}).pop(key, None)
                restart = restart or key not in ("ma_url", "ha_url", "ha_token", "ui_password", "log_level")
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

    @routes.post("/api/zones/{zone}/calibration/arm")
    async def arm(request: web.Request) -> web.Response:
        zone = zone_or_404(request)
        zone.arm_calibration()
        return web.json_response({"ok": True, "seconds": 90})

    @routes.post("/api/zones/{zone}/calibration/disarm")
    async def disarm(request: web.Request) -> web.Response:
        zone_or_404(request).disarm_calibration()
        return web.json_response({"ok": True})

    @routes.post("/api/zones/{zone}/calibration/analyze")
    async def analyze(request: web.Request) -> web.Response:
        """Body: raw little-endian float32 mono samples. Query: rate, apply=1."""
        zone = zone_or_404(request)
        rate = int(request.query.get("rate", "48000"))
        raw = await request.read()
        samples = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4")
        result = await asyncio.to_thread(analyze_recording, samples, rate)
        out = result.as_dict()
        if result.ok and result.offset_ms is not None and request.query.get("apply") == "1":
            # Sonos too late -> play earlier (lower extra delay), and vice versa.
            zone.set_extra_delay(zone.cfg.extra_delay_ms - result.offset_ms)
            bridge.save()
            out["applied_extra_delay_ms"] = zone.cfg.extra_delay_ms
        return web.json_response(out)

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
