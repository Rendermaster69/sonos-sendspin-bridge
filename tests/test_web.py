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

            # Calibration upload: Sonos chirp 25 ms after the reference chirp.
            rate = 48000
            sig = np.random.default_rng(0).normal(0, 0.01, rate * 6)
            for k in range(5):
                i = int((0.4 + k) * rate)
                j = i + int(0.025 * rate)
                sig[i : i + len(chirp_a(rate))] += chirp_a(rate) * 0.4
                sig[j : j + len(chirp_b(rate))] += chirp_b(rate) * 0.3
            body = sig.astype("<f4").tobytes()
            async with s.post(f"{base}/api/zones/{zone_id}/calibration/analyze?rate={rate}&apply=1", data=body) as r:
                res = await r.json()
                assert res["ok"] and abs(res["offset_ms"] - 25) < 1
                assert abs(res["applied_extra_delay_ms"] - 5) < 1  # 30 - 25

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
                assert r.status == 200 and "getUserMedia" in await r.text()

            async with s.delete(f"{base}/api/zones/{zone_id}", headers=AUTH) as r:
                assert r.status == 200
        saved = cfg.read_text(encoding="utf-8")
        assert "geheim" in saved and "zones: []" in saved
    finally:
        await bridge.stop()
