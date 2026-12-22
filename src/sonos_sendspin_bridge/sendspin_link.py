"""One Sendspin player identity per zone, connected to Music Assistant.

Follows the reference daemon from the ``sendspin`` CLI: a persistent Noise
identity and pairing store per player, and either 'listen' mode (advertise via
mDNS, Music Assistant connects to us) or 'connect' mode (we dial the server).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aiohttp import ClientError, web
from aiosendspin.client import ClientListener, PairingSupport, SendspinClient
from aiosendspin.models.core import DeviceInfo, ServerCommandPayload, StreamStartMessage
from aiosendspin.models.player import ClientHelloPlayerSupport, SupportedAudioFormat
from aiosendspin.models.types import AudioCodec, PlayerCommand, Roles
from aiosendspin.noise import FileClientPairingStore, HandshakeAbortedError, Identity, b64url_decode, b64url_encode

from . import __version__

logger = logging.getLogger(__name__)


@dataclass
class LinkHandlers:
    on_chunk: Callable[[int, bytes, Any], None]
    on_stream_start: Callable[[StreamStartMessage], None]
    on_stream_end: Callable[[list[str] | None], None]
    on_stream_clear: Callable[[list[str] | None], None]
    on_command: Callable[[ServerCommandPayload], None]
    on_disconnect: Callable[[], None]
    on_group: Callable[[str], None]


def _load_identity(path: Path) -> Identity:
    try:
        data = json.loads(path.read_text())
        return Identity.from_private_bytes(b64url_decode(data["private_key"]))
    except FileNotFoundError:
        pass
    except (json.JSONDecodeError, KeyError, ValueError, OSError) as err:
        logger.warning("Identity file %s unreadable (%s); generating a new identity", path, err)
    identity = Identity.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"private_key": b64url_encode(identity.private_bytes)}))
    return identity


class SendspinLink:
    def __init__(
        self,
        *,
        name: str,
        data_dir: Path,
        sample_rate: int,
        mode: str,
        server_url: str,
        listen_port: int,
        unpaired_access: bool,
        lead_time_ms: float,
        handlers: LinkHandlers,
    ) -> None:
        self.name = name
        self.data_dir = data_dir
        self.sample_rate = sample_rate
        self.mode = mode
        self.server_url = server_url
        self.listen_port = listen_port
        self.unpaired_access = unpaired_access
        self.lead_time_ms = lead_time_ms
        self.handlers = handlers
        self.client: SendspinClient | None = None
        self.pairing_code: str | None = None
        self.last_error: str | None = None
        self._listener: ClientListener | None = None
        self._task: asyncio.Task | None = None
        self._state_path = data_dir / "player-state.json"
        self._state: dict[str, Any] = {"volume": 50, "muted": False, "output_delay_ms": 0.0}

    # -- persisted player state (volume, mute, MA output delay) --------------

    def _load_state(self) -> None:
        with contextlib.suppress(FileNotFoundError, json.JSONDecodeError, OSError):
            self._state.update(json.loads(self._state_path.read_text()))

    def save_state(self, **changes: Any) -> None:
        self._state.update(changes)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state))
        tmp.replace(self._state_path)

    @property
    def volume(self) -> int:
        return int(self._state.get("volume", 50))

    @property
    def muted(self) -> bool:
        return bool(self._state.get("muted", False))

    # -- lifecycle ------------------------------------------------------------

    async def start(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._load_state()
        identity = await asyncio.to_thread(_load_identity, self.data_dir / "identity.json")
        store = await FileClientPairingStore.open(self.data_dir / "pairing-store.json")
        pairing_config = await store.get_pairing_config()
        if pairing_config.unpaired_access_enabled != self.unpaired_access:
            await store.store_pairing_config(replace(pairing_config, unpaired_access_enabled=self.unpaired_access))

        fmt = SupportedAudioFormat(codec=AudioCodec.PCM, channels=2, sample_rate=self.sample_rate, bit_depth=16)
        client = SendspinClient(
            identity=identity,
            client_name=self.name,
            roles=[Roles.PLAYER],
            pairing_store=store,
            pairing_support=PairingSupport(pairing_code_display=self._show_pairing_code, offer_static_pairing_code=True),
            device_info=DeviceInfo(product_name="Sonos via Sendspin bridge", manufacturer="Sonos", software_version=__version__),
            player_support=ClientHelloPlayerSupport(supported_formats=[fmt], buffer_capacity=32_000_000),
            output_delay_ms=float(self._state.get("output_delay_ms", 0.0)),
            required_lead_time_ms=self.lead_time_ms,
            min_buffer_ms=self.lead_time_ms,
            state_supported_commands=[PlayerCommand.VOLUME, PlayerCommand.MUTE, PlayerCommand.SET_OUTPUT_DELAY],
            initial_volume=self.volume,
            initial_muted=self.muted,
        )
        client.add_audio_chunk_listener(self._on_chunk)
        client.add_stream_start_listener(self.handlers.on_stream_start)
        client.add_stream_end_listener(self.handlers.on_stream_end)
        client.add_stream_clear_listener(self.handlers.on_stream_clear)
        client.add_server_command_listener(self.handlers.on_command)
        client.add_disconnect_listener(self.handlers.on_disconnect)
        client.add_group_update_listener(lambda p: self.handlers.on_group(p.group_id) if p.group_id else None)
        client.add_output_delay_listener(lambda ms: self.save_state(output_delay_ms=ms))
        self.client = client

        if self.mode == "connect":
            self._task = asyncio.create_task(self._connect_loop(), name=f"sendspin-{self.name}")
        else:
            self._listener = ClientListener(
                client_id=identity.peer_id,
                on_connection=self._handle_incoming,
                port=self.listen_port,
                client_name=self.name,
            )
            await self._listener.start()
            logger.info("[%s] waiting for Music Assistant on port %d (mDNS)", self.name, self.listen_port)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        if self.client is not None:
            with contextlib.suppress(Exception):
                await self.client.disconnect()
        if self._listener is not None:
            await self._listener.stop()

    def _on_chunk(self, server_ts_us: int, data: bytes, fmt: Any, _send_ahead_us: int) -> None:
        self.handlers.on_chunk(server_ts_us, data, fmt)

    async def _show_pairing_code(self, pairing_code: str | None, *, grouped: str | None) -> None:
        self.pairing_code = grouped
        if grouped:
            logger.warning("[%s] Pairing required: enter code %s in Music Assistant", self.name, grouped)

    async def _handle_incoming(self, ws: web.WebSocketResponse) -> None:
        client = self.client
        assert client is not None
        logger.info("[%s] server connecting", self.name)
        try:
            await client.attach_websocket(ws)
        except Exception as err:  # noqa: BLE001
            self.last_error = str(err)
            logger.warning("[%s] connection ended: %s", self.name, err)

    async def _connect_loop(self) -> None:
        assert self.client is not None
        backoff = 1.0
        while True:
            try:
                await self.client.connect(self.server_url)
                logger.info("[%s] connected to %s", self.name, self.server_url)
                self.last_error = None
                backoff = 1.0
                done = asyncio.Event()
                unsubscribe = self.client.add_disconnect_listener(done.set)
                await done.wait()
                unsubscribe()
            except (TimeoutError, OSError, ClientError, RuntimeError, HandshakeAbortedError) as err:
                self.last_error = f"{type(err).__name__}: {err}"
                logger.warning("[%s] connection error (%s), retry in %.0fs", self.name, err, backoff)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60.0)

    # -- runtime --------------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self.client is not None and self.client.connected

    @property
    def server_name(self) -> str | None:
        info = self.client.server_info if self.client else None
        return info.name if info else None

    def set_lead_time(self, lead_ms: float) -> None:
        self.lead_time_ms = lead_ms
        if self.client is not None:
            self.client.set_required_lead_time_ms(lead_ms)
            self.client.set_min_buffer_ms(lead_ms)

    async def report_volume(self, volume: int, muted: bool) -> None:
        self.save_state(volume=volume, muted=muted)
        if self.connected and self.client is not None:
            with contextlib.suppress(Exception):
                await self.client.send_player_state(available=True, volume=volume, muted=muted)
