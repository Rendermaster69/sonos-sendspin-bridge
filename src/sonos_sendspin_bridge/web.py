"""Web UI and JSON API."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import hmac
import json
import logging
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from aiohttp import web

from .audio import TRACK_SECONDS, calibration_pcm, test_tone, to_wav_bytes, wav_header
from .calibration import analyze_recording, compare_players
from .config import BridgeConfig, zone_from_dict
from .sonos import SonosSpeaker

if TYPE_CHECKING:
    from .app import Bridge

logger = logging.getLogger(__name__)
LOG_LINES: deque[str] = deque(maxlen=2000)


class LogBuffer(logging.Handler):
    """Keeps the last log lines for /api/logs."""

    def emit(self, record: logging.LogRecord) -> None:
        LOG_LINES.append(self.format(record))


STATIC = Path(__file__).parent / "static"
NO_CACHE = {"Cache-Control": "no-cache"}
PUBLIC_PREFIXES = ("/stream/", "/media/", "/healthz")
GLOBAL_KEYS = [f.name for f in dataclasses.fields(BridgeConfig)
               if f.name not in ("zones", "guard_groups", "settings_version", "native_groups", "native_delay_ms")]
SECRET_KEYS = ("ha_token", "ui_password")
NO_RESTART_KEYS = ("ma_url", "ha_url", "ha_token", "ui_password", "log_level", "sonos_offset_ms")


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
        return web.FileResponse(STATIC / "index.html", headers=NO_CACHE)

    @routes.get("/healthz")
    async def healthz(_: web.Request) -> web.Response:
        return web.Response(text="ok")

    @routes.get("/calibrate")
    async def calibrate_page(_: web.Request) -> web.FileResponse:
        return web.FileResponse(STATIC / "calibrate.html", headers=NO_CACHE)

    @routes.get("/static/{name}")
    async def static_file(request: web.Request) -> web.FileResponse:
        path = (STATIC / request.match_info["name"]).resolve()
        if path.parent != STATIC.resolve() or not path.is_file():
            raise web.HTTPNotFound()
        # Always revalidate: after an update the phone must not keep running old scripts.
        return web.FileResponse(path, headers=NO_CACHE)

    # -- streams the Sonos (and Music Assistant) fetch --------------------------------

    @routes.route("*", r"/stream/{zone}.{ext:(wav|flac)}")
    async def stream(request: web.Request) -> web.StreamResponse:
        zone = bridge.zones.get(request.match_info["zone"])
        if zone is None:
            raise web.HTTPNotFound()
        return await zone.serve(request)

    @routes.route("*", "/media/calibration-{rate:\\d+}.wav")
    async def calibration_media(request: web.Request) -> web.StreamResponse:
        rate = int(request.match_info["rate"])
        if rate not in (44100, 48000):
            raise web.HTTPNotFound()
        frames = rate * TRACK_SECONDS
        header = wav_header(rate, frames)
        size = len(header) + frames * 2
        start = 0
        rng = request.headers.get("Range", "")
        if rng.startswith("bytes="):
            with contextlib.suppress(ValueError):
                start = max(0, min(size, int(rng[6:].split("-")[0] or 0)))
        resp = web.StreamResponse(status=206 if start else 200, headers={
            "Content-Type": "audio/wav", "Accept-Ranges": "bytes", "Content-Length": str(size - start)})
        if start:
            resp.headers["Content-Range"] = f"bytes {start}-{size - 1}/{size}"
        await resp.prepare(request)
        if request.method == "HEAD":
            return resp
        pos = start
        if pos < len(header):
            await resp.write(header[pos:])
            pos = len(header)
        frame = (pos - len(header)) // 2
        skip = (pos - len(header)) % 2
        while frame < frames:
            count = min(rate, frames - frame)
            chunk = (await asyncio.to_thread(calibration_pcm, rate, frame, count)).tobytes()
            try:
                await resp.write(chunk[skip:])
            except ConnectionError:
                return resp  # the player stopped or is only probing the file
            skip = 0
            frame += count
        await resp.write_eof()
        return resp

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
                "native": bridge.native.status(),
                "zones": zones,
            }
        )

    @routes.get("/api/logs")
    async def logs(_: web.Request) -> web.Response:
        return web.Response(text="\n".join(LOG_LINES))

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

    cal = bridge.calibrator

    def calibration_status() -> dict[str, Any]:
        out = cal.status()
        out["zones"] = [{
            "id": zid, "name": z.cfg.name, "sonos_streaming": z.status()["sonos_streaming"],
            "stream_active": z.stream_active, "measured": z.status()["measured"],
            "total_delay_ms": round(z.total_delay_ms, 1), "muted": z.cal_muted,
            "timing_ready": z.timing_ready, "timing_locked": z.timing_locked,
            "beeps": z.beeping,
        } for zid, z in bridge.zones.items()]
        return out

    def bad_request(err: Exception) -> web.HTTPBadRequest:
        return web.HTTPBadRequest(text=json.dumps({"error": str(err)}), content_type="application/json")

    @routes.get("/api/calibration")
    async def calibration_get(_: web.Request) -> web.Response:
        cal.touch()
        return web.json_response(calibration_status())

    @routes.get("/api/calibration/players")
    async def calibration_players(_: web.Request) -> web.Response:
        players = await cal.players()
        return web.json_response({"players": players, "ha_error": cal.ha_error})

    @routes.post("/api/calibration/start")
    async def calibration_start(request: web.Request) -> web.Response:
        data = await body(request)
        try:
            out = await cal.start(list(data.get("players") or []), str(data.get("reference") or ""),
                                  bool(data.get("autoplay", True)),
                                  "bench" if data.get("mode") == "bench" else "walk")
        except ValueError as err:
            raise bad_request(err) from err
        return web.json_response({**out, "status": calibration_status()})

    @routes.post("/api/calibration/solo")
    async def calibration_solo(request: web.Request) -> web.Response:
        data = await body(request)
        cal.touch()
        try:
            settle = await cal.solo(data.get("player") or None)
        except ValueError as err:
            raise bad_request(err) from err
        return web.json_response({"settle_ms": settle, "status": calibration_status()})

    @routes.post("/api/calibration/segment")
    async def calibration_segment(request: web.Request) -> web.Response:
        run = cal.run
        if run is None:
            raise bad_request(ValueError("Er loopt geen kalibratie."))
        cal.touch()
        q = request.query
        try:
            rate = int(q["rate"])
            start_s = float(q["start"])
            player, recording = q["player"], q.get("recording", "")
        except (KeyError, ValueError) as err:
            raise bad_request(ValueError(f"Ongeldige parameters: {err}")) from err
        if player not in run.players or not 8000 <= rate <= 192000:
            raise bad_request(ValueError("Onbekende speler of samplerate."))
        raw = await request.read()
        if len(raw) % 4 or len(raw) > 4 * rate * 30:
            raise bad_request(ValueError("Opname heeft een vreemde lengte."))
        samples = np.frombuffer(raw, dtype="<f4")
        result = await asyncio.to_thread(analyze_recording, samples, rate, start_s)
        if cal.run is not run:
            raise bad_request(ValueError("De kalibratie is intussen gestopt."))
        # The page compensates for audio its phone loses. The beeps tell whether it noticed all of it.
        noticed = result.apply_noticed_losses(q.get("lost", ""), start_s)
        # The page listens on when a measurement is not good enough yet; only the last try counts.
        more = not result.ok and q.get("final", "1") == "0"
        if not result.ok and not more:
            result.message += await cal.explain_failure(player)
        logger.info("Calibration segment %s: ok=%s matched=%d found=%d expected=%d level=%.0f dB, %.0f s of recording "
                    "%r%s, interruptions: %r, lost %.0f ms (page noticed %.0f), misfit ms: %s (%s)", player, result.ok, len(result.arrivals), result.found,
                    result.expected, result.level_db, len(samples) / rate, recording[:12], " (listening on)" if more else "",
                    q.get("interruptions", "-")[:40], result.lost_ms, noticed, result.misfit_ms, result.message)
        if more:
            return web.json_response({"segment": result.as_dict(), "more": True, "status": calibration_status()})
        seg = run.add(player, recording, start_s, result)
        return web.json_response({"segment": seg.as_dict(), "more": False, "status": calibration_status()})

    @routes.post("/api/calibration/bench")
    async def calibration_bench(request: web.Request) -> web.Response:
        run, zone = cal.run, bridge.zones.get(cal.bench_zone_id or "")
        if run is None or zone is None:
            raise bad_request(ValueError("Er loopt geen meting vanaf de bank."))
        cal.touch()
        total = zone.total_delay_ms
        try:
            rate = int(request.query["rate"])
        except (KeyError, ValueError) as err:
            raise bad_request(ValueError("Ongeldige samplerate.")) from err
        raw = await request.read()
        if not 8000 <= rate <= 192000 or len(raw) % 4 or len(raw) > 4 * rate * 35:
            raise bad_request(ValueError("Opname heeft een vreemde lengte."))
        result = await asyncio.to_thread(compare_players, np.frombuffer(raw, dtype="<f4"), rate)
        cal.keep_recording(raw, rate, result)
        if cal.run is not run:
            raise bad_request(ValueError("De meting is intussen gestopt."))
        cal.bench_measured(result, total)
        logger.info("Bench measurement of %s: %s", zone.id, result.as_dict())
        return web.json_response({**result.as_dict(), "total_ms": round(total, 1)})

    @routes.get("/api/calibration/recordings")
    async def recordings(_: web.Request) -> web.Response:
        return web.json_response([{k: v for k, v in r.items() if k != "raw"} for r in cal.recordings])

    @routes.delete("/api/calibration/recordings")
    async def recordings_forget(_: web.Request) -> web.Response:
        cal.recordings.clear()
        return web.json_response({"ok": True})

    @routes.get("/api/calibration/recordings/{rid:\\d+}.f32")
    async def recording(request: web.Request) -> web.Response:
        rec = next((r for r in cal.recordings if r["id"] == int(request.match_info["rid"])), None)
        if rec is None:
            raise web.HTTPNotFound()
        return web.Response(body=rec["raw"], content_type="application/octet-stream")

    @routes.post("/api/calibration/bench/apply")
    async def calibration_bench_apply(_: web.Request) -> web.Response:
        cal.touch()
        try:
            return web.json_response(cal.apply_bench())
        except ValueError as err:
            raise bad_request(err) from err

    @routes.delete("/api/calibration/segments/{sid:\\d+}")
    async def calibration_forget(request: web.Request) -> web.Response:
        if cal.run is not None:
            cal.run.remove(int(request.match_info["sid"]))
        return web.json_response(calibration_status())

    @routes.post("/api/calibration/apply")
    async def calibration_apply(_: web.Request) -> web.Response:
        try:
            out = cal.apply()
        except ValueError as err:
            raise bad_request(err) from err
        return web.json_response({**out, "status": calibration_status()})

    @routes.post("/api/calibration/stop")
    async def calibration_stop(_: web.Request) -> web.Response:
        await cal.stop()
        return web.json_response(calibration_status())

    # -- all Sonos as one group ----------------------------------------------------------------

    @routes.post("/api/native")
    async def native_set(request: web.Request) -> web.Response:
        data = await body(request)
        native = bridge.native
        try:
            if "delay_ms" in data:
                native.set_delay(float(data["delay_ms"]))
            elif "adjust_ms" in data:
                native.set_delay(native.status()["delay_ms"] + float(data["adjust_ms"]))
        except (TypeError, ValueError) as err:
            raise bad_request(ValueError("Getal verwacht.")) from err
        if "enabled" in data and bool(data["enabled"]) != bridge.cfg.native_groups:
            bridge.cfg.native_groups = bool(data["enabled"])
            native.request()
        bridge.save()
        return web.json_response(native.status())

    # -- group guard -----------------------------------------------------------------------

    @routes.get("/api/groups")
    async def groups_get(_: web.Request) -> web.Response:
        return web.json_response(await bridge.groups.overview())

    @routes.put("/api/groups/{group}")
    async def groups_put(request: web.Request) -> web.Response:
        members = (await body(request)).get("members")
        if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
            raise bad_request(ValueError("Lijst met spelers verwacht."))
        try:
            restored = await bridge.groups.guard(request.match_info["group"], members)
        except ValueError as err:
            raise bad_request(err) from err
        return web.json_response({"ok": True, "restored": restored})

    @routes.delete("/api/groups/{group}")
    async def groups_delete(request: web.Request) -> web.Response:
        bridge.groups.unguard(request.match_info["group"])
        return web.json_response({"ok": True})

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
