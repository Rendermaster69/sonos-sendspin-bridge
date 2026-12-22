"""The bridge: zones, the HTTP(S) servers and their lifecycle."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
from pathlib import Path

from aiohttp import web

from . import __version__
from .config import BridgeConfig, ZoneConfig, load_config, save_config
from .calibrator import Calibrator
from .groups import GroupGuard
from .native import NativeGroups
from .sonos import SonosDirectory
from .tls import ssl_context
from .zone import Zone

logger = logging.getLogger(__name__)


def detect_ip(probe: str = "192.168.0.1") -> str:
    """The local IP the OS would use to reach the LAN (no packets are sent)."""
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect((probe, 1400))
        return s.getsockname()[0]
    return "127.0.0.1"


class Bridge:
    def __init__(self, config_path: Path, data_dir: Path) -> None:
        self.config_path = config_path
        self.data_dir = data_dir
        self.cfg: BridgeConfig = load_config(config_path)
        self.directory = SonosDirectory(self.cfg.sonos_ips, self.cfg.interface_addr or None)
        self.zones: dict[str, Zone] = {}
        self._runners: list[web.AppRunner] = []
        self._zone_lock = asyncio.Lock()
        self.version = __version__
        self.calibrator = Calibrator(self)
        self.groups = GroupGuard(self)
        self.native = NativeGroups(self)

    # -- addresses -------------------------------------------------------------------

    @property
    def ip(self) -> str:
        if self.cfg.advertise_ip:
            return self.cfg.advertise_ip
        probe = self.cfg.sonos_ips[0] if self.cfg.sonos_ips else "192.168.0.1"
        return detect_ip(probe)

    def stream_base_url(self) -> str:
        return f"http://{self.ip}:{self.cfg.http_port}"

    def listen_port_for(self, index: int, zone: ZoneConfig) -> int:
        return zone.listen_port or self.cfg.base_port + index

    # -- zones -----------------------------------------------------------------------

    def _make_zone(self, index: int, zc: ZoneConfig) -> Zone:
        return Zone(
            zc,
            data_dir=self.data_dir / "zones" / zc.zone_id,
            directory=self.directory,
            stream_base_url=self.stream_base_url,
            connection_mode=self.cfg.connection_mode,
            server_url=self.cfg.ma_sendspin_url,
            listen_port=self.listen_port_for(index, zc),
            unpaired_access=self.cfg.unpaired_access,
            sonos_offset_ms=lambda: self.cfg.sonos_offset_ms,
            native=self.native,
        )

    async def start_zones(self) -> None:
        async with self._zone_lock:
            for index, zc in enumerate(self.cfg.zones):
                if not zc.enabled or zc.zone_id in self.zones:
                    continue
                zone = self._make_zone(index, zc)
                try:
                    await zone.start()
                    self.zones[zc.zone_id] = zone
                    logger.info("Zone '%s' started (Sonos: %s)", zc.name, zc.speaker)
                except Exception as err:  # noqa: BLE001
                    logger.exception("Zone '%s' failed to start: %s", zc.name, err)

    async def stop_zones(self, only: str | None = None) -> None:
        async with self._zone_lock:
            for zone_id in list(self.zones):
                if only is not None and zone_id != only:
                    continue
                await self.native.release(self.zones[zone_id])
                zone = self.zones.pop(zone_id)
                with contextlib.suppress(Exception):
                    if zone.owned and not zone.cfg.keep_alive:
                        await zone.stop_sonos()
                await zone.stop()
        self.native.request()

    async def restart_zones(self) -> None:
        await self.stop_zones()
        self.directory = SonosDirectory(self.cfg.sonos_ips, self.cfg.interface_addr or None)
        await self.start_zones()

    def save(self) -> None:
        save_config(self.cfg, self.config_path)

    async def start(self) -> None:
        from .web import build_app  # local import: web imports app types

        self.data_dir.mkdir(parents=True, exist_ok=True)
        if not self.config_path.exists():
            self.save()
        app = build_app(self)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "0.0.0.0", self.cfg.http_port).start()
        self._runners.append(runner)
        logger.info("Web UI: http://%s:%d", self.ip, self.cfg.http_port)
        if self.cfg.https_port:
            try:
                ctx = await asyncio.to_thread(ssl_context, self.data_dir / "tls", self.ip)
                runner_tls = web.AppRunner(build_app(self), access_log=None)
                await runner_tls.setup()
                await web.TCPSite(runner_tls, "0.0.0.0", self.cfg.https_port, ssl_context=ctx).start()
                self._runners.append(runner_tls)
                logger.info("Calibration page: https://%s:%d/calibrate", self.ip, self.cfg.https_port)
            except Exception as err:  # noqa: BLE001
                logger.warning("HTTPS disabled: %s", err)
        await self.start_zones()
        self.groups.start()
        self.native.start()

    async def stop(self) -> None:
        await self.groups.stop()
        await self.calibrator.stop()
        await self.native.stop()
        await self.stop_zones()
        for runner in self._runners:
            await runner.cleanup()
        self._runners.clear()


async def run(config_path: Path, data_dir: Path) -> None:
    bridge = Bridge(config_path, data_dir)
    await bridge.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    import signal

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, RuntimeError):
            loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
    finally:
        await bridge.stop()
