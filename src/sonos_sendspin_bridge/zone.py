"""A zone: one Sendspin player in Music Assistant, played by one Sonos (group)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from aiohttp import web
from aiosendspin.models.core import ServerCommandPayload, StreamStartMessage
from aiosendspin.models.types import PlayerCommand

from .audio import (
    apply_gain,
    pcm_to_int16,
    test_tone,
    volume_to_gain,
    wav_stream_header,
)
from .bench import PatternSource
from .buffer import ContentBuffer
from .config import ZoneConfig
from .measure import PositionLock
from .sendspin_link import LinkHandlers, SendspinLink
from .sonos import SonosDirectory, SonosSpeaker
from .timing import ContentCursor, PlaybackModel

if TYPE_CHECKING:
    from .native import NativeGroups

logger = logging.getLogger(__name__)

BLOCK_MS = 20
WAV_DATA_BYTES = 0x7FFFFF00  # what the WAV header announces (about 3 hours)
STALL_S = 8.0  # playback position stuck this long while we stream = the Sonos hangs
RESTART_BACKOFF_S = 10.0
CONNECT_GRACE_S = 8.0  # how long a Sonos may take to fetch the stream after we told it to play
WRITE_STUCK_S = 3.0  # the Sonos has not taken any audio for this long: it is not playing this connection
LOSS_WINDOW_S = 60.0


@dataclass(eq=False)
class Connection:
    """One HTTP request of the Sonos for our stream, with its own place in the music.

    A Sonos may open several at once for one play command: one it plays, others it only
    probes with and drops. We cannot know which is which, so every one gets a complete
    stream of its own until the Sonos closes it.
    """

    token: str
    model: PlaybackModel
    cursor: ContentCursor
    t_conn_us: int
    position: int | None = None
    """Content index of the block being sent."""
    writing_since: float | None = None
    closed: bool = False
    """Ended by us."""

    @property
    def stuck(self) -> bool:
        return self.writing_since is not None and time.monotonic() - self.writing_since > WRITE_STUCK_S


class Zone:
    def __init__(
        self,
        cfg: ZoneConfig,
        *,
        data_dir: Path,
        directory: SonosDirectory,
        stream_base_url: Callable[[], str],
        connection_mode: str,
        server_url: str,
        listen_port: int,
        unpaired_access: bool,
        sonos_offset_ms: Callable[[], float] | None = None,
        native: NativeGroups | None = None,
    ) -> None:
        self.cfg = cfg
        self._sonos_offset_ms = sonos_offset_ms or (lambda: 0.0)
        self.native = native
        self.leader: Zone | None = None
        """The zone whose Sonos feeds ours, as one Sonos group. None = we fetch our own stream."""
        self.group_id: str | None = None
        """Our group in Music Assistant."""
        self.join_blocked_until = 0.0
        self.wants_start = False
        """Music started and our Sonos still has to be told to play."""
        self._rejoins = 0
        self.detached = False
        """Someone picked another source on this Sonos: leave it alone until the next start."""
        self.id = cfg.zone_id
        self.rate = cfg.sample_rate
        self.directory = directory
        self.stream_base_url = stream_base_url
        self.buffer = ContentBuffer(self.rate)
        self.cursor = ContentCursor(hard_threshold=int(self.rate * 0.025))
        self.lock = PositionLock()
        self.model: PlaybackModel | None = None
        self.speaker: SonosSpeaker | None = None
        self.stream_active = False
        self.connections: list[Connection] = []
        self.session_token = ""
        """Part of the address of the latest play command; tells old connections from new."""
        self._primary: Connection | None = None
        self._last_closed: float | None = None
        """When the Sonos dropped its last connection since the latest play command."""
        self._losses: deque[float] = deque(maxlen=20)
        self._reconnecting = False
        self.session_started: float | None = None
        self.owned = False
        self.last_activity = time.monotonic()
        self.last_error: str | None = None
        self.cal_muted = False
        """Silenced by the calibration while another player is measured."""
        self.pattern: PatternSource | None = None
        """Bench measurement: play our own beeps instead of those in the track."""
        self.room_muted = False
        self._timing_changed = time.monotonic()
        self._startup_ms: float | None = None
        """Start latency measured on an earlier connection: a better guess than the default."""
        self._progress: tuple[float, int] | None = None  # (when it last moved, position in s)
        self._gap_open = False
        # underruns: gaps in the middle of a stream (the end of a stream is not one).
        self.stats: dict[str, Any] = {"underruns": 0, "blocks": 0, "bytes": 0, "sonos_starts": 0, "recoveries": 0}
        self._tone: np.ndarray | None = None
        self._tone_pos = 0
        self._data_event = asyncio.Event()
        self._sonos_lock = asyncio.Lock()
        self._tasks: list[asyncio.Task] = []
        self._rate_warned = False
        self._last_sonos_volume: int | None = None
        self._t_conn_us: int | None = None
        self._last_restart = 0.0
        self._last_start = -1000.0
        """When we last told the Sonos to play; it needs a moment to connect."""
        self._headroom_us = 0.0
        self.link = SendspinLink(
            name=cfg.name,
            data_dir=data_dir,
            sample_rate=self.rate,
            mode=connection_mode,
            server_url=server_url,
            listen_port=listen_port,
            unpaired_access=unpaired_access,
            lead_time_ms=self.lead_time_ms,
            handlers=LinkHandlers(
                on_chunk=self._on_chunk,
                on_stream_start=self._on_stream_start,
                on_stream_end=self._on_stream_end,
                on_stream_clear=self._on_stream_clear,
                on_command=self._on_command,
                on_disconnect=self._on_disconnect,
                on_group=self._on_group,
            ),
        )

    # -- helpers ----------------------------------------------------------------

    @property
    def total_delay_ms(self) -> float:
        """One delay for all Sonos when they sync themselves, otherwise the shared Sonos
        offset plus this zone's own fine-tuning."""
        together = self.native.delay_ms() if self.native is not None else None
        if together is not None:
            return together
        return float(self._sonos_offset_ms()) + self.cfg.extra_delay_ms

    @property
    def lead_time_ms(self) -> float:
        # Playing earlier (negative delay) needs the content that much sooner.
        early = math.ceil(max(0.0, -self.total_delay_ms) / 100.0) * 100
        return float(self.cfg.prefill_ms + self.cfg.lead_margin_ms + early)

    @property
    def timing_ready(self) -> bool:
        """The timing is measured and has been steady long enough to be heard."""
        if self.leader is not None:
            return self.leader.timing_ready
        model = self.model
        if model is None or not self.stream_active:
            return False
        if self.cfg.auto_measure and not self.lock.unavailable:
            est = self.lock.estimate()
            if est is None or est.edges < 12 or est.uncertainty_ms > 20.0:
                return False
        if abs(self.cursor.error) > self.rate * 0.002:
            return False  # still sliding towards a new estimate
        return time.monotonic() - self._timing_changed > self.cfg.prefill_ms / 1000.0 + 1.5

    def now_us(self) -> int:
        client = self.link.client
        return client.now_us() if client is not None else time.monotonic_ns() // 1000

    @property
    def stream_path(self) -> str:
        return f"/stream/{self.id}.{'flac' if self.cfg.codec == 'flac' else 'wav'}"

    def _is_our_uri(self, uri: str) -> bool:
        return self.stream_path in uri

    # -- lifecycle --------------------------------------------------------------

    async def start(self) -> None:
        await self.link.start()
        self._tasks.append(asyncio.create_task(self._monitor_loop(), name=f"monitor-{self.id}"))
        self._tasks.append(asyncio.create_task(self._position_loop(), name=f"position-{self.id}"))

    async def stop(self) -> None:
        self._close_connections()
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t
        await self.link.stop()

    # -- Sendspin events ----------------------------------------------------------

    def _on_chunk(self, server_ts_us: int, data: bytes, fmt: Any) -> None:
        pcm = fmt.pcm_format
        if pcm.sample_rate != self.rate and not self._rate_warned:
            self._rate_warned = True
            logger.warning("[%s] server sent %d Hz, expected %d Hz", self.id, pcm.sample_rate, self.rate)
        frames = pcm_to_int16(data, pcm.bit_depth, pcm.channels)
        self.buffer.add(server_ts_us, frames)
        if self.pattern is not None:
            self.pattern.feed(round(self.buffer.ts_to_index(server_ts_us)), frames)
        self._data_event.set()

    def _on_stream_start(self, message: StreamStartMessage) -> None:
        if message.payload.player is None:
            return
        self._forget_content()
        self._gap_open = False
        if self.pattern is not None:
            self.pattern.reset()
        self.stream_active = True
        self.last_activity = time.monotonic()
        logger.info("[%s] stream start", self.id)
        self.detached = False
        self.wants_start = True
        self._rejoins = 0
        if self.native is not None:
            self.native.request()  # decides who fetches the stream, and starts it
        elif self.cfg.takeover:
            asyncio.get_running_loop().create_task(self.ensure_sonos_playing())

    def _on_stream_end(self, roles: list[str] | None) -> None:
        if roles is not None and "player" not in roles:
            return
        self.stream_active = False
        self._forget_content()
        self._gap_open = False
        self.last_activity = time.monotonic()
        logger.info("[%s] stream end", self.id)
        self._topology_changed()

    def _on_stream_clear(self, roles: list[str] | None) -> None:
        if roles is None or "player" in roles:
            if self.pattern is not None:
                self.pattern.reset()
            self._forget_content()

    def _on_disconnect(self) -> None:
        self.stream_active = False
        self.last_activity = time.monotonic()
        self._forget_content()
        self._topology_changed()

    def _forget_content(self) -> None:
        self.buffer.clear()
        self.cursor.reset()
        for conn in self.connections:
            conn.cursor.reset()
            conn.position = None

    def _on_group(self, group_id: str) -> None:
        if group_id != self.group_id:
            self.group_id = group_id
            self._topology_changed()

    def _topology_changed(self) -> None:
        if self.native is not None:
            self.native.request()

    def _on_command(self, payload: ServerCommandPayload) -> None:
        cmd = payload.player
        if cmd is None:
            return
        volume, muted = self.link.volume, self.link.muted
        if cmd.command == PlayerCommand.VOLUME and cmd.volume is not None:
            volume = cmd.volume
        elif cmd.command == PlayerCommand.MUTE and cmd.mute is not None:
            muted = cmd.mute
        elif cmd.command in (PlayerCommand.SET_OUTPUT_DELAY, PlayerCommand.SET_STATIC_DELAY):
            logger.info("[%s] Music Assistant set output delay to %s ms", self.id, cmd.output_delay_ms)
            return
        else:
            return
        self.link.save_state(volume=volume, muted=muted)
        asyncio.get_running_loop().create_task(self._apply_volume(volume, muted))

    async def _apply_volume(self, volume: int, muted: bool) -> None:
        try:
            if self.cfg.volume_mode == "sonos" and self.speaker is not None:
                target = round(volume * self.cfg.max_volume / 100)
                await self.speaker.set_volume(target)
                await self.speaker.set_mute(muted or self.room_muted)
                self._last_sonos_volume = target
            await self.link.report_volume(volume, muted)
        except Exception as err:  # noqa: BLE001
            self.last_error = f"volume: {err}"
            logger.warning("[%s] could not set volume: %s", self.id, err)

    # -- Sonos control ------------------------------------------------------------

    async def resolve_speaker(self) -> SonosSpeaker | None:
        if self.speaker is None:
            device = await self.directory.resolve(self.cfg.speaker)
            if device is None:
                self.last_error = f"Sonos '{self.cfg.speaker}' niet gevonden"
                logger.warning("[%s] %s", self.id, self.last_error)
                return None
            self.speaker = SonosSpeaker(device)
        return self.speaker

    @property
    def connecting(self) -> bool:
        """Just told to play: the Sonos needs a moment to fetch the stream."""
        now = time.monotonic()
        if self._last_closed is not None and now - self._last_closed > 1.0 and not self.connections:
            return False  # it came and went
        return now - self._last_start < CONNECT_GRACE_S

    async def follow(self, leader: Zone) -> bool:
        """Play along with ``leader`` as one Sonos group. True when something changed."""
        async with self._sonos_lock:
            mine, lead = await self.resolve_speaker(), await leader.resolve_speaker()
            if mine is None or lead is None:
                raise RuntimeError(self.last_error or leader.last_error or "Sonos niet gevonden")
            if self.leader is leader:
                if mine.uid in await lead.group_uids():
                    return False
                uri = await mine.current_uri()
                if uri and not uri.startswith("x-rincon:") and not self._is_our_uri(uri) \
                        and await mine.transport_state() == "PLAYING":
                    logger.info("[%s] another source was picked on the Sonos: leaving it alone", self.id)
                    self.leader, self.detached = None, True
                    return True
                self._rejoins += 1
                if self._rejoins > 3:
                    raise RuntimeError("de Sonos blijft niet in de groep")
            self._close_connections()  # our own stream ends here
            self._last_start = -1000.0
            await mine.join(lead)
            self.leader = leader
            self.wants_start = False
            self.last_error = None
        if self.cfg.volume_mode == "sonos":
            await self._apply_volume(self.link.volume, self.link.muted)
        return True

    async def unfollow(self) -> None:
        async with self._sonos_lock:
            if self.leader is None:
                return
            logger.info("[%s] leaves the Sonos group of %s", self.id, self.leader.id)
            self.leader = None
            self.wants_start = self.stream_active
            if self.speaker is not None:
                await self.speaker.unjoin()

    async def ensure_sonos_playing(self, force: bool = False) -> bool:
        if self.leader is not None:
            return await self.leader.ensure_sonos_playing(force)
        starts = self.stats["sonos_starts"]
        async with self._sonos_lock:
            if self.stats["sonos_starts"] != starts:
                return True  # someone else restarted it while we waited: do not cut that off
            speaker = await self.resolve_speaker()
            if speaker is None:
                return False
            try:
                # Just told to play and still connecting counts too: a second play command
                # would only cut off the first.
                if (not force and (self.session_writer_running or self.connecting)
                        and self._is_our_uri(await speaker.current_uri())):
                    return True
                if self.cfg.members:
                    members = [d for m in self.cfg.members if (d := await self.directory.resolve(m)) is not None]
                    await speaker.group_with(members)
                self.session_token = secrets.token_hex(4)
                url = f"{self.stream_base_url()}{self.stream_path}?s={self.session_token}"
                mime = "audio/flac" if self.cfg.codec == "flac" else "audio/wav"
                self._last_start = time.monotonic()
                self._last_closed = None
                await speaker.play_stream(url, title=self.cfg.name, mime=mime)
                self._last_start = time.monotonic()
                self.stats["sonos_starts"] += 1
                self.owned = True
                self.last_error = None
                logger.info("[%s] Sonos %s playing %s", self.id, speaker.name, url)
                if self.cfg.volume_mode == "sonos":
                    await self._apply_volume(self.link.volume, self.link.muted)
                return True
            except Exception as err:  # noqa: BLE001
                self._last_start = -1000.0
                self.last_error = f"Sonos starten mislukt: {err}"
                logger.warning("[%s] %s", self.id, self.last_error)
                return False

    async def stop_sonos(self, only_idle: bool = False) -> bool:
        """Let go of the Sonos. With ``only_idle`` not when music started in the meantime."""
        if self.leader is not None:
            await self.unfollow()
            return True
        async with self._sonos_lock:
            if only_idle and self.stream_active:
                return False
            self._close_connections()
            self._last_start = -1000.0
            if self.speaker is not None:
                with contextlib.suppress(Exception):
                    if not only_idle or self._is_our_uri(await self.speaker.current_uri()):
                        await self.speaker.stop()
            self.owned = False
            self._topology_changed()
            return True

    @property
    def session_writer_running(self) -> bool:
        return self.model is not None

    def set_calibration_mute(self, muted: bool) -> None:
        """Silence this zone (timing keeps running) while another player is measured."""
        self.cal_muted = muted

    def set_pattern(self, on: bool) -> None:
        self.pattern = PatternSource(self.rate) if on else None

    @property
    def beeping(self) -> bool:
        """Bench measurement: our Sonos knows where in the track it is, so it beeps."""
        source = self.leader or self
        return source.pattern is not None and source.pattern.track_start is not None

    async def set_room_mute(self, muted: bool) -> None:
        """Mute the Sonos itself: rooms in one Sonos group all play the same stream."""
        if self.room_muted == muted or self.speaker is None:
            return
        await self.speaker.set_mute(muted or (self.link.muted and self.cfg.volume_mode == "sonos"))
        self.room_muted = muted

    @property
    def timing_locked(self) -> bool:
        """The start of the stream is known as precisely as it gets."""
        source = self.leader or self
        return source.lock.unavailable or not source.cfg.auto_measure or source.lock.locked

    def snap(self) -> None:
        """Go to a changed delay at once instead of sliding there sample by sample."""
        source = self.leader or self
        for conn in source.connections:
            conn.cursor.reset()
        source._timing_changed = time.monotonic()

    def play_test_tone(self, seconds: float = 3.0, freq: float = 440.0) -> None:
        self._tone = test_tone(self.rate, seconds, freq)
        self._tone_pos = 0

    def relock(self) -> None:
        self.lock.reset()

    def set_extra_delay(self, ms: float) -> None:
        self.cfg.extra_delay_ms = max(-5000.0, min(5000.0, float(ms)))

    # -- the stream the Sonos plays -------------------------------------------------

    async def serve(self, request: web.Request) -> web.StreamResponse:
        mime = "audio/flac" if self.cfg.codec == "flac" else "audio/wav"
        headers = {"Content-Type": mime, "Cache-Control": "no-cache, no-store", "Connection": "close"}
        if request.method == "HEAD":
            return web.Response(headers=headers)
        token = request.query.get("s", "")
        if self.session_token and token != self.session_token:
            logger.info("[%s] Sonos asked for an earlier stream: refused", self.id)
            return web.Response(status=410)
        t_conn = self.now_us()
        guess_ms = self.cfg.startup_latency_ms if self._startup_ms is None else self._startup_ms
        # Until the measurement locks, send as far ahead as the default guess would:
        # the Sonos needs that first burst to start playing.
        self._headroom_us = max(0.0, self.cfg.startup_latency_ms - guess_ms) * 1000.0
        conn = Connection(token, PlaybackModel(self.rate, p0_us=t_conn + guess_ms * 1000.0), self._new_cursor(), t_conn)
        self._close_connections(keep_token=token)
        self.connections.append(conn)
        self._choose_primary()
        self.session_started = time.monotonic()
        self.owned = True
        resp = web.StreamResponse(headers=headers)
        encoder: asyncio.subprocess.Process | None = None
        pump: asyncio.Task | None = None
        why = "ended by us"
        try:
            await resp.prepare(request)
            logger.info("[%s] Sonos connected from %s (%d open, range %s)", self.id, request.remote,
                        len(self.connections), request.headers.get("Range", "-"))
            if self.cfg.codec == "flac":
                encoder, pump = await self._start_flac(resp)
            else:
                await resp.write(wav_stream_header(self.rate))
            await self._write_loop(conn, resp, encoder)
        except (ConnectionResetError, ConnectionError, asyncio.CancelledError, RuntimeError) as err:
            why = type(err).__name__
        finally:
            if encoder is not None:
                with contextlib.suppress(Exception):
                    encoder.kill()
            if pump is not None:
                pump.cancel()
            if conn in self.connections:
                self.connections.remove(conn)
            self._choose_primary()
            logger.info("[%s] Sonos stream closed after %.1f s (%s, %d still open)", self.id,
                        (self.now_us() - t_conn) / 1e6, why, len(self.connections))
            if not self.connections and not conn.closed:
                self.owned = False
                self._last_closed = time.monotonic()
                asyncio.get_running_loop().create_task(self._after_sonos_disconnect())
        return resp

    def _new_cursor(self) -> ContentCursor:
        return ContentCursor(hard_threshold=self.cursor.hard_threshold,
                             max_slip_per_block=self.cursor.max_slip_per_block)

    def _close_connections(self, keep_token: str | None = None) -> None:
        """End our streams, except those of the play command ``keep_token``."""
        for conn in self.connections:
            if keep_token is None or conn.token != keep_token:
                conn.closed = True
        self.connections = [c for c in self.connections if not c.closed]
        self._choose_primary()

    def _choose_primary(self) -> None:
        """The connection whose timing we show and measure: the oldest one that takes audio."""
        flowing = [c for c in self.connections if not c.stuck]
        if self._primary in flowing:
            return
        new = next(iter(flowing or self.connections), None)
        if new is self._primary and new is not None:
            return
        self._primary = new
        self.model = new.model if new is not None else None
        if new is not None:
            jumps, slips = self.cursor.jumps, self.cursor.slips
            self.cursor = new.cursor
            self.cursor.jumps += jumps
            self.cursor.slips += slips
            self._t_conn_us = new.t_conn_us
            self._timing_changed = time.monotonic()
            self._progress = None
            self.lock.reset()

    @property
    def recent_losses(self) -> int:
        """How often the Sonos lost our stream in the last minute, while music was playing."""
        now = time.monotonic()
        return sum(1 for t in self._losses if now - t < LOSS_WINDOW_S)

    async def _after_sonos_disconnect(self) -> None:
        """The Sonos dropped our stream by itself: reconnect, unless someone picked another source.

        Without music there is no hurry: the next song starts it again.
        """
        if self._reconnecting or self.leader is not None or not self.stream_active:
            return
        self._reconnecting = True
        try:
            wait = min(8.0, 1.0 * 2 ** self.recent_losses)
            for _ in range(5):
                await asyncio.sleep(wait)
                if (self.connections or self.speaker is None or self.leader is not None or not self.stream_active
                        or self._sonos_lock.locked()):
                    return
                if not self._is_our_uri(await self.speaker.current_uri()):
                    return
                if await self.speaker.transport_state() != "TRANSITIONING":
                    break
                wait = 1.0  # still trying by itself
            if self.connections:
                return
            logger.info("[%s] Sonos dropped the stream, reconnecting", self.id)
            await self._recover()
        except Exception as err:  # noqa: BLE001 - the monitor loop keeps an eye on it too
            logger.debug("[%s] reconnect failed: %s", self.id, err)
        finally:
            self._reconnecting = False

    async def _start_flac(self, resp: web.StreamResponse) -> tuple[asyncio.subprocess.Process, asyncio.Task]:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "s16le", "-ar", str(self.rate), "-ac", "2", "-i", "pipe:0",
            "-f", "flac", "-compression_level", "0", "-frame_size", "1024", "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        )

        async def _pump() -> None:
            assert proc.stdout is not None
            while data := await proc.stdout.read(16384):
                await resp.write(data)

        return proc, asyncio.create_task(_pump())

    async def _write_loop(
        self, conn: Connection, resp: web.StreamResponse, encoder: asyncio.subprocess.Process | None
    ) -> None:
        block = self.rate * BLOCK_MS // 1000
        model = conn.model
        n = 0
        while not conn.closed:
            prefill_us = self.cfg.prefill_ms * 1000.0
            write_at = model.audible_time_us(n) - prefill_us - (0.0 if model.measured else self._headroom_us)
            delay = (write_at - self.now_us()) / 1e6
            if delay > 0:
                await asyncio.sleep(delay)
            frames = await self._render_block(n, block, conn)
            data = frames.astype("<i2").tobytes()
            conn.writing_since = time.monotonic()
            if encoder is not None:
                assert encoder.stdin is not None
                encoder.stdin.write(data)
                await encoder.stdin.drain()
            else:
                await resp.write(data)
            conn.writing_since = None
            n += block
            self.stats["blocks"] += 1
            self.stats["bytes"] += len(data)

    async def _render_block(self, n: int, count: int, conn: Connection) -> np.ndarray:
        model, cursor = conn.model, conn.cursor
        primary = conn is self._primary
        client = self.link.client
        audible = model.audible_time_us(n)
        if not (self.stream_active and client is not None and client.is_time_synchronized()):
            cursor.reset()
            conn.position = None
            silence = np.zeros((count, 2), dtype=np.int16)
            return self._mix_tone(silence) if primary else silence
        server_t = client.compute_server_time(int(audible - self.total_delay_ms * 1000.0))
        before = (cursor.position, cursor.jumps)
        start = cursor.plan(self.buffer.ts_to_index(server_t))
        conn.position = start
        if primary and (before[0] is None or cursor.jumps != before[1]):
            self._timing_changed = time.monotonic()
        end = start + count
        # Data should already be here (we asked for lead time); if the stream has
        # begun but this block is not complete yet, wait while the Sonos still has
        # enough queued.
        deadline = audible - min(300_000.0, self.cfg.prefill_ms * 500.0)
        missing = False
        while self.stream_active:
            first, last = self.buffer.start_index, self.buffer.end_index
            if first is None or last is None or end <= last or end <= first:
                break
            remaining = (deadline - self.now_us()) / 1e6
            if remaining <= 0:
                missing = True
                break
            self._data_event.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._data_event.wait(), timeout=min(remaining, 0.05))
        frames, covered = self.buffer.read(start, count)
        # A gap only counts once audio continues after it: the end of a stream
        # (nothing more coming until stream/end arrives) is not a dropout.
        if not primary:
            pass
        elif missing:
            self._gap_open = True
        elif self._gap_open and covered == count:
            self._gap_open = False
            self.stats["underruns"] += 1
        cursor.advance(count)
        # Keep what the slowest connection still needs, but do not wait for one that is stuck.
        needed = [c.position for c in self.connections if c.position is not None and not c.stuck]
        self.buffer.discard_before(min([start, *needed]) - self.rate)
        if self.cal_muted:
            return np.zeros_like(frames)
        if self.pattern is not None:
            frames = self.pattern.render(start, count)
        if self.cfg.volume_mode == "software":
            frames = apply_gain(frames, volume_to_gain(self.link.volume, self.link.muted))
        return frames

    def _mix_tone(self, frames: np.ndarray) -> np.ndarray:
        if self._tone is None:
            return frames
        chunk = self._tone[self._tone_pos : self._tone_pos + len(frames)]
        frames[: len(chunk)] = chunk
        self._tone_pos += len(frames)
        if self._tone_pos >= len(self._tone):
            self._tone = None
        return frames

    # -- background loops -----------------------------------------------------------

    async def _position_loop(self) -> None:
        """Poll the Sonos position around its second ticks to measure latency/drift."""
        while True:
            try:
                model = self.model
                if not (self.cfg.auto_measure and model is not None and self.speaker is not None):
                    await asyncio.sleep(0.5)
                    continue
                at = self.lock.next_poll_at(self.now_us())
                wait = (at - self.now_us()) / 1e6
                if wait > 0:
                    await asyncio.sleep(wait)
                if model is not self.model:
                    continue
                t0, t1, rel, uri = await self.speaker.position_poll(self.now_us)
                if not self._is_our_uri(uri):
                    continue
                if await self._check_stall(rel):
                    continue
                self.lock.add_poll(t0, t1, rel)
                est = self.lock.estimate()
                if self.lock.locked and est is not None and self._t_conn_us is not None:
                    latency = (est.p0_us - self._t_conn_us) / 1000.0
                    if 0.0 <= latency <= 3000.0:
                        self._startup_ms = latency
                if est is not None and model is self.model:
                    # p0 and period come as a pair: apply both (period is nominal until drift is fitted).
                    # They belong to the connection the Sonos really plays, so give them to all.
                    for m in {id(m): m for m in (model, *(c.model for c in self.connections))}.values():
                        if abs(est.p0_us - m.p0_us) < 15_000_000:
                            m.update(p0_us=est.p0_us, rate=self.rate * 1_000_000.0 / est.period_us)
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.debug("[%s] position poll failed: %s", self.id, err)
                await asyncio.sleep(1.0)

    async def _check_stall(self, rel: int | None) -> bool:
        """Restart a Sonos that hangs. Without this it stays silent until the TCP
        connection times out, which can take a minute. Returns True when restarted."""
        now = time.monotonic()
        if rel is None:
            return False
        if self._progress is None or rel != self._progress[1]:
            self._progress = (now, rel)
            return False
        stuck = now - self._progress[0]
        # A position that never moved can also be a Sonos that does not report it.
        if rel == 0 or stuck < STALL_S or not self.stream_active or self.speaker is None:
            return False
        if now - self._last_restart < RESTART_BACKOFF_S:
            return False
        state = await self.speaker.transport_state()
        if state == "PAUSED_PLAYBACK":
            return False  # paused on purpose
        logger.warning("[%s] Sonos stuck at %d s for %.0f s (%s), restarting the stream",
                       self.id, rel, stuck, state)
        await self._recover()
        return True

    async def _recover(self) -> None:
        now = time.monotonic()
        self._last_restart = now
        self._progress = None
        self.stats["recoveries"] += 1
        self._losses.append(now)
        if self.native is not None:
            self.native.trouble(self)
        await self.ensure_sonos_playing(force=True)

    async def _check_lost_stream(self) -> None:
        """Music is playing but the Sonos has no connection to us: keep trying, unless
        someone picked another source on the Sonos."""
        if (self.model is not None or self.leader is not None or self.speaker is None
                or not self.stream_active or not self.cfg.takeover
                or self._reconnecting or self._sonos_lock.locked()  # being started right now
                or time.monotonic() - max(self._last_restart, self._last_start) < RESTART_BACKOFF_S
                or time.monotonic() - self.last_activity < CONNECT_GRACE_S):
            return
        if self._is_our_uri(await self.speaker.current_uri()):
            logger.warning("[%s] Sonos lost the stream while music is playing, reconnecting", self.id)
            await self._recover()
        elif self.native is not None and not self.wants_start and not self.detached:
            logger.info("[%s] another source was picked on the Sonos: leaving it alone", self.id)
            self.detached = True
            self._topology_changed()

    async def _monitor_loop(self) -> None:
        """Idle handling, Sonos ownership and volume changes made on the Sonos itself."""
        while True:
            await asyncio.sleep(3.0)
            try:
                if self.speaker is None:
                    await self.resolve_speaker()
                    continue
                if self.link.lead_time_ms != self.lead_time_ms:
                    self.link.set_lead_time(self.lead_time_ms)
                self._choose_primary()
                await self._check_lost_stream()
                idle_for = time.monotonic() - max(self.last_activity, self._last_start)
                model = self.model
                if model is not None:
                    # Restart before the Sonos reaches the end the WAV header announced,
                    # preferably during silence.
                    played_s = (self.now_us() - model.p0_us) / 1e6
                    left_s = WAV_DATA_BYTES / (self.rate * 4) - played_s
                    if left_s < 20 or (left_s < 900 and not self.stream_active):
                        logger.info("[%s] renewing the Sonos stream (%.0f s left)", self.id, left_s)
                        self._last_restart = time.monotonic()
                        await self.ensure_sonos_playing(force=True)
                        continue
                if self.session_writer_running and not self.stream_active:
                    limit = self.cfg.idle_timeout_s if self.cfg.keep_alive else 15
                    if limit and idle_for > limit:
                        logger.info("[%s] idle for %.0fs, stopping Sonos stream", self.id, idle_for)
                        await self.stop_sonos(only_idle=True)
                        continue
                if self.cfg.volume_mode == "sonos" and (self.session_writer_running or self.leader is not None):
                    vol, muted = await self.speaker.get_volume()
                    if self._last_sonos_volume is not None and vol != self._last_sonos_volume and self.cfg.max_volume:
                        mapped = min(100, round(vol * 100 / self.cfg.max_volume))
                        await self.link.report_volume(mapped, muted)
                    self._last_sonos_volume = vol
            except asyncio.CancelledError:
                raise
            except Exception as err:  # noqa: BLE001
                logger.debug("[%s] monitor error: %s", self.id, err)

    # -- status -----------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        source = self.leader or self  # the Sonos that fetches the stream has the timing
        model = source.model
        latency_ms = None
        if model is not None and source._t_conn_us is not None:
            latency_ms = round((model.p0_us - source._t_conn_us) / 1000.0)
        lock = source.lock.status()
        return {
            "id": self.id,
            "name": self.cfg.name,
            "speaker": self.cfg.speaker,
            "speaker_ip": self.speaker.ip if self.speaker else None,
            "members": self.cfg.members,
            "sendspin": {
                "connected": self.link.connected,
                "server": self.link.server_name,
                "pairing_code": self.link.pairing_code,
                "time_synced": bool(self.link.client and self.link.client.is_time_synchronized()),
                "output_delay_ms": self.link.client.output_delay_ms if self.link.client else None,
                "lead_time_ms": self.lead_time_ms,
                "error": self.link.last_error,
            },
            "stream_active": self.stream_active,
            "sonos_streaming": source.session_writer_running,
            "recent_losses": source.recent_losses,
            "follows": self.leader.cfg.name if self.leader is not None else None,
            "measured": bool(model and model.measured),
            "drift_ppm": round(model.drift_ppm, 1) if model else None,
            "sonos_latency_ms": latency_ms,
            "prefill_ms": self.cfg.prefill_ms,
            "lock": lock,
            "volume": self.link.volume,
            "muted": self.link.muted,
            "extra_delay_ms": self.cfg.extra_delay_ms,
            "total_delay_ms": round(self.total_delay_ms, 1),
            "calibration_muted": self.cal_muted,
            "timing_ready": self.timing_ready,
            "cursor": {"jumps": self.cursor.jumps, "slips": self.cursor.slips},
            "stats": self.stats,
            "error": self.last_error,
        }
