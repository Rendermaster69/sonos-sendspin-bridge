"""Smoke test of the web UI, API and HTTPS calibration server."""

from __future__ import annotations

import base64
import socket
import ssl
from pathlib import Path

from aiohttp import ClientSession

from sonos_sendspin_bridge.app import Bridge
from aiohttp import web
from test_bench import couch
from test_measure_calibration import RATE, record

AUTH = {"Authorization": "Basic " + base64.b64encode(b"admin:geheim").decode()}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_web_api(tmp_path: Path) -> None:
    http, https, sendspin = free_port(), free_port(), free_port()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"http_port: {http}\nhttps_port: {https}\nbase_port: {sendspin}\nadvertise_ip: 127.0.0.1\n"
        "connection_mode: connect\nma_sendspin_url: ws://127.0.0.1:9/sendspin\n",
        encoding="utf-8",
    )
    bridge = Bridge(cfg, tmp_path)
    await bridge.start()
    base = f"http://127.0.0.1:{http}"
    try:
        async with ClientSession() as s:
            async with s.get(base + "/") as r:
                assert r.status == 200 and "Sonos Sendspin Bridge" in await r.text()
            async with s.get(base + "/static/app.js") as r:
                assert r.status == 200
            async with s.get(base + "/media/calibration-44100.wav") as r:
                assert r.status == 200 and (await r.read())[:4] == b"RIFF"

            async with s.post(base + "/api/zones", json={"speaker": "127.0.0.1", "name": "Test zone",
                                                         "volume_mode": "fixed", "takeover": False}) as r:
                assert r.status == 200, await r.text()
                zone_id = (await r.json())["id"]
            async with s.get(base + "/api/status") as r:
                st = await r.json()
                assert st["zones"][0]["id"] == zone_id and st["zones"][0]["sendspin"]["connected"] is False

            async with s.post(f"{base}/api/zones/{zone_id}/delay", json={"extra_delay_ms": 40}) as r:
                assert (await r.json())["extra_delay_ms"] == 40
            async with s.post(f"{base}/api/zones/{zone_id}/delay", json={"adjust_ms": -10}) as r:
                assert (await r.json())["extra_delay_ms"] == 30
            async with s.put(f"{base}/api/zones/{zone_id}", json={"max_volume": 60}) as r:
                assert r.status == 200
            assert bridge.zones[zone_id].cfg.max_volume == 60  # applied without restart

            # Walk-around calibration with a fake Home Assistant.
            ha_calls: list[tuple[str, dict]] = []
            states = [
                {"entity_id": "media_player.shield", "state": "idle",
                 "attributes": {"friendly_name": "Shield", "mass_player_type": "player", "supported_features": 12,
                                "is_volume_muted": False, "volume_level": 0.4}},
                {"entity_id": "media_player.test_zone", "state": "idle",
                 "attributes": {"friendly_name": "Test zone", "mass_player_type": "player", "supported_features": 12}},
                {"entity_id": "media_player.tv", "state": "off", "attributes": {"friendly_name": "TV"}},
                {"entity_id": "light.x", "state": "on", "attributes": {}},
            ]

            async def ha_states(request: web.Request) -> web.Response:
                assert request.headers["Authorization"] == "Bearer tok"
                eid = request.match_info.get("eid")
                return web.json_response(next(x for x in states if x["entity_id"] == eid) if eid else states)

            async def ha_service(request: web.Request) -> web.Response:
                ha_calls.append((request.match_info["svc"], await request.json()))
                return web.json_response([])

            ha_app = web.Application()
            ha_app.router.add_get("/api/states", ha_states)
            ha_app.router.add_get("/api/states/{eid}", ha_states)
            ha_app.router.add_post("/api/services/media_player/{svc}", ha_service)
            ha_runner = web.AppRunner(ha_app)
            await ha_runner.setup()
            ha_port = free_port()
            await web.TCPSite(ha_runner, "127.0.0.1", ha_port).start()
            try:
                async with s.put(base + "/api/config", json={"ha_url": f"127.0.0.1:{ha_port}", "ha_token": "tok"}) as r:
                    assert r.status == 200
                async with s.get(base + "/api/calibration/players") as r:
                    players = {p["id"]: p for p in (await r.json())["players"]}
                assert players["media_player.test_zone"]["zone_id"] == zone_id
                assert not players["media_player.tv"]["music_assistant"] and "light.x" not in players

                async with s.post(base + "/api/calibration/start", json={
                        "players": ["media_player.shield", "media_player.test_zone"],
                        "reference": "media_player.shield"}) as r:
                    assert r.status == 200, await r.text()
                assert ("join", {"entity_id": "media_player.shield",
                                 "group_members": ["media_player.test_zone"]}) in ha_calls
                play = next(d for svc, d in ha_calls if svc == "play_media")
                assert play["media_content_id"].endswith("/media/calibration-48000.wav")

                walk = [("media_player.shield", 0.0, 5.0), ("media_player.test_zone", 23.4, 40.0),
                        ("media_player.shield", 0.0, 200.0)]
                for i, (player, off, start) in enumerate(walk):
                    async with s.post(base + "/api/calibration/solo", json={"player": player}) as r:
                        assert (await r.json())["settle_ms"] >= 1500
                    zone_muted = bridge.zones[zone_id].cal_muted
                    assert zone_muted == (player != "media_player.test_zone")
                    sig = record(3.71, off, start, seed=i).astype("<f4").tobytes()
                    q = f"player={player}&recording=r1&start={start}&rate={RATE}"
                    async with s.post(f"{base}/api/calibration/segment?{q}", data=sig) as r:
                        out = await r.json()
                        assert r.status == 200 and out["segment"]["ok"], out
                # Not good enough yet: the page listens on, and nothing is stored.
                q = f"player=media_player.shield&recording=r1&start=300&rate={RATE}"
                quiet = bytes(4 * 7 * RATE)
                for final, more, count in (("0", True, 3), ("1", False, 4)):
                    async with s.post(f"{base}/api/calibration/segment?{q}&final={final}", data=quiet) as r:
                        res = await r.json()
                    assert res["more"] is more and len(res["status"]["run"]["segments"]) == count
                assert ("volume_mute", {"entity_id": "media_player.shield", "is_volume_muted": True}) in ha_calls
                plan = out["status"]["run"]["plan"]
                entry = plan["players"]["media_player.test_zone"]
                assert abs(entry["offset_ms"] - 23.4) < 0.3 and abs(entry["new_total_ms"] - 6.6) < 0.3
                async with s.post(base + "/api/calibration/apply") as r:
                    assert r.status == 200, await r.text()
                assert abs(bridge.zones[zone_id].total_delay_ms - 6.6) < 0.3
                async with s.post(base + "/api/calibration/stop") as r:
                    assert (await r.json())["run"] is None
                assert not bridge.zones[zone_id].cal_muted
                assert ("volume_mute", {"entity_id": "media_player.shield", "is_volume_muted": False}) in ha_calls
                assert ("media_stop", {"entity_id": "media_player.shield"}) in ha_calls
                assert ("unjoin", {"entity_id": "media_player.test_zone"}) in ha_calls

                # From the couch: the reference and one Sonos at once.
                zone = bridge.zones[zone_id]
                before = zone.total_delay_ms
                async with s.post(base + "/api/calibration/bench/apply") as r:
                    assert r.status == 400
                async with s.post(base + "/api/calibration/start", json={
                        "players": ["media_player.shield", "media_player.test_zone"],
                        "reference": "media_player.shield", "mode": "bench"}) as r:
                    st = (await r.json())["status"]
                    assert st["mode"] == "bench" and st["zones"][0]["beeps"] is False
                assert zone.pattern is not None
                sig = couch(-80.0, seed=3).astype("<f4").tobytes()
                async with s.post(f"{base}/api/calibration/bench?rate={RATE}", data=sig) as r:
                    out = await r.json()
                    assert out["ok"] and abs(out["offset_ms"] + 80) < 0.3, out
                async with s.get(base + "/api/calibration/recordings") as r:
                    kept = await r.json()
                    assert len(kept) == 1 and kept[0]["result"]["ok"]
                async with s.get(f"{base}/api/calibration/recordings/{kept[0]['id']}.f32") as r:
                    assert await r.read() == sig
                async with s.delete(base + "/api/calibration/recordings") as r:
                    assert r.status == 200 and not bridge.calibrator.recordings
                async with s.post(base + "/api/calibration/bench/apply") as r:
                    assert r.status == 200
                assert abs(zone.total_delay_ms - before - 80) < 0.3 and bridge.cfg.native_delay_ms is not None
                async with s.post(base + "/api/calibration/stop") as r:
                    assert (await r.json())["run"] is None
                assert zone.pattern is None

                async with s.post(base + "/api/native", json={"delay_ms": -450}) as r:
                    assert (await r.json())["delay_ms"] == -450 and zone.total_delay_ms == -450
                async with s.post(base + "/api/native", json={"adjust_ms": "x"}) as r:
                    assert r.status == 400
                async with s.post(base + "/api/native", json={"enabled": False}) as r:
                    assert (await r.json())["enabled"] is False
                async with s.get(base + "/api/status") as r:
                    assert (await r.json())["native"]["delay_ms"] == -450

                async with s.get(base + "/api/groups") as r:
                    out = await r.json()
                assert out["groups"] == [] and {p["id"] for p in out["players"]} == {
                    "media_player.shield", "media_player.test_zone"}
                async with s.put(base + "/api/groups/media_player.shield", json={"members": []}) as r:
                    assert r.status == 400
                async with s.put(base + "/api/groups/media_player.shield", json={"members": ["media_player.test_zone"]}) as r:
                    assert (await r.json())["restored"] == ["media_player.test_zone"]
                async with s.delete(base + "/api/groups/media_player.shield") as r:
                    assert r.status == 200 and bridge.cfg.guard_groups == {}
            finally:
                await ha_runner.cleanup()
            async with s.get(base + "/media/calibration-48000.wav", headers={"Range": "bytes=1000-"}) as r:
                assert r.status == 206 and r.headers["Content-Range"].startswith("bytes 1000-")
                assert len(await r.content.read(4096)) == 4096

            async with s.get(base + "/static/recorder-worklet.js") as r:
                assert r.status == 200

            async with s.put(base + "/api/config", json={"ui_password": "geheim", "ha_token": "abc", "ha_url": ""}) as r:
                assert r.status == 200
            async with s.get(base + "/api/status") as r:
                assert r.status == 401
            async with s.get(base + "/api/config", headers=AUTH) as r:
                data = await r.json()
                assert data["ha_token"] == "********"
            async with s.get(base + "/media/tone-48000.wav") as r:
                assert r.status == 200  # media stays public for the Sonos and MA

            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            async with s.get(f"https://127.0.0.1:{https}/calibrate", ssl=ctx, headers=AUTH) as r:
                assert r.status == 200 and "calibrate.js" in await r.text()
            async with s.get(f"https://127.0.0.1:{https}/static/calibrate.js", ssl=ctx, headers=AUTH) as r:
                assert r.status == 200 and "getUserMedia" in await r.text()

            async with s.delete(f"{base}/api/zones/{zone_id}", headers=AUTH) as r:
                assert r.status == 200
        saved = cfg.read_text(encoding="utf-8")
        assert "geheim" in saved and "zones: []" in saved
    finally:
        await bridge.stop()
