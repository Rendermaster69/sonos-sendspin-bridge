"""Smoke test of the web UI, API and HTTPS calibration server."""

from __future__ import annotations

import base64
import socket
import ssl
from pathlib import Path

import numpy as np
from aiohttp import ClientSession

from sonos_sendspin_bridge.app import Bridge
from sonos_sendspin_bridge.audio import chirp_a, chirp_b
from sonos_sendspin_bridge.web import CLOCK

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

            # Walk-around calibration: start, clock sync, one reference measurement, apply.
            async with s.post(base + "/api/calibration/start", json={"seconds": 300}) as r:
                st = await r.json()
                assert r.status == 200 and st["active"] and st["zones"][0]["id"] == zone_id
            async with s.ws_connect(base + "/api/calibration/clock") as ws:
                await ws.send_json({"c": 1.5})
                msg = await ws.receive_json()
                assert msg["c"] == 1.5 and abs(msg["s"] - CLOCK.now_us()) < 1e6

            session = bridge.calibration
            assert session is not None
            rate, t0, upf = 48000, CLOCK.now_us() + 5e6, 1e6 / 48000
            rng = np.random.default_rng(1)
            ref_times = t0 - 1.5e6 + np.cumsum(rng.uniform(0.7e6, 1.3e6, 10))
            sonos_times = t0 - 1.2e6 + np.cumsum(rng.uniform(0.7e6, 1.3e6, 10))
            for t in ref_times:
                session.log_reference(float(t))
            for t in sonos_times:
                session.log_emission(zone_id, float(t), True)
            sig = rng.normal(0, 0.01, rate * 7)
            for times, tpl, err_ms in ((ref_times, chirp_a(rate), 61.0), (sonos_times, chirp_b(rate), 18.5)):
                for t in times:
                    i = round((t + (err_ms + 120.0) * 1000 - t0) / upf)
                    if 0 <= i and i + len(tpl) < len(sig):
                        sig[i : i + len(tpl)] += tpl * 0.3
            query = f"kind=reference&rate={rate}&t0={t0}&upf={upf}&epoch=e1"
            async with s.post(f"{base}/api/calibration/measure?{query}", data=sig.astype("<f4").tobytes()) as r:
                out = await r.json()
                assert r.status == 200, out
                m = out["measurement"]
                assert m["zone"] == zone_id and m["results"]["reference"]["ok"]
                plan = out["status"]["plan"]
                assert plan["ok"] and abs(plan["zones"][zone_id]["new_total_ms"] - 42.5) < 0.3
            async with s.post(base + "/api/calibration/apply") as r:
                assert r.status == 200
            assert abs(bridge.cfg.sonos_offset_ms - 12.5) < 0.3  # zone keeps its own +30
            assert abs(bridge.zones[zone_id].total_delay_ms - 42.5) < 0.3
            async with s.post(base + "/api/calibration/stop") as r:
                assert not (await r.json())["active"]
            async with s.get(base + "/static/recorder-worklet.js") as r:
                assert r.status == 200

            async with s.put(base + "/api/config", json={"ui_password": "geheim", "ha_token": "abc"}) as r:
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
        assert "geheim" in saved and "zones: []" in saved and "sonos_offset_ms: 12." in saved
    finally:
        await bridge.stop()
