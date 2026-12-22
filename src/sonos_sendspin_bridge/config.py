"""Configuration: a YAML file in /config, overridable by environment variables."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VALID_VOLUME_MODES = ("sonos", "software", "fixed")
VALID_CODECS = ("wav", "flac")
VALID_RATES = (44100, 48000)


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "zone"


@dataclass
class ZoneConfig:
    """One Sendspin player in Music Assistant, played by one Sonos (or Sonos group)."""

    speaker: str
    """Room name or IP of the Sonos that plays the stream (the group coordinator)."""
    name: str = ""
    """Player name shown in Music Assistant. Default: '<speaker> (Sonos bridge)'."""
    members: list[str] = field(default_factory=list)
    """Extra Sonos rooms to group (natively, by Sonos) with ``speaker`` while playing."""
    enabled: bool = True
    listen_port: int = 0
    """Sendspin listener port in 'listen' mode. 0 = base_port + zone index."""
    extra_delay_ms: float = 0.0
    """Your own fine-tuning: positive plays the Sonos later, negative earlier."""
    calibrated: bool = False
    """Set by the calibration. Zones that were never calibrated follow the shared Sonos offset."""
    prefill_ms: int = 1500
    """Audio kept queued inside the Sonos. Lower = less delay, higher = fewer dropouts."""
    startup_latency_ms: int = 600
    """First guess of the Sonos start latency, used until the measurement locks."""
    lead_margin_ms: int = 400
    """Extra lead time asked from Music Assistant on top of the prefill."""
    auto_measure: bool = True
    """Measure latency and clock drift from the Sonos playback position."""
    volume_mode: str = "sonos"
    """sonos = Sonos hardware volume, software = scale samples, fixed = ignore volume."""
    max_volume: int = 100
    keep_alive: bool = True
    """Keep the Sonos stream running (silent) between songs, for instant sync."""
    idle_timeout_s: int = 300
    """Stop the Sonos stream after this many idle seconds (0 = never)."""
    takeover: bool = True
    """Grab the Sonos when Music Assistant starts playing on this player."""
    codec: str = "wav"
    sample_rate: int = 44100

    def __post_init__(self) -> None:
        if not self.name:
            self.name = f"{self.speaker} (Sonos bridge)"
        if self.volume_mode not in VALID_VOLUME_MODES:
            raise ValueError(f"volume_mode must be one of {VALID_VOLUME_MODES}")
        if self.codec not in VALID_CODECS:
            raise ValueError(f"codec must be one of {VALID_CODECS}")
        if int(self.sample_rate) not in VALID_RATES:
            raise ValueError(f"sample_rate must be one of {VALID_RATES}")
        self.sample_rate = int(self.sample_rate)
        self.max_volume = max(0, min(100, int(self.max_volume)))
        self.prefill_ms = max(200, min(10_000, int(self.prefill_ms)))
        self.extra_delay_ms = max(-5_000.0, min(5_000.0, float(self.extra_delay_ms)))

    @property
    def zone_id(self) -> str:
        return slugify(self.name)


@dataclass
class BridgeConfig:
    zones: list[ZoneConfig] = field(default_factory=list)
    connection_mode: str = "listen"
    """listen = Music Assistant finds the players via mDNS (recommended);
    connect = the bridge dials ma_sendspin_url."""
    ma_sendspin_url: str = "ws://127.0.0.1:8927/sendspin"
    base_port: int = 8930
    http_port: int = 8786
    https_port: int = 8787
    """HTTPS (self-signed) for the phone calibration page; 0 disables it."""
    advertise_ip: str = ""
    """IP the Sonos players use to reach this container. Empty = auto-detect."""
    sonos_ips: list[str] = field(default_factory=list)
    """Static Sonos IPs, for networks where discovery does not work."""
    interface_addr: str = ""
    unpaired_access: bool = True
    """Let Music Assistant connect without a pairing code."""
    ui_password: str = ""
    """Optional password for the web UI (user name: admin)."""
    ma_url: str = ""
    """Music Assistant web URL, shown as a link and used for future features."""
    ha_url: str = ""
    ha_token: str = ""
    """Home Assistant URL and long-lived token (reserved for HA features)."""
    log_level: str = "INFO"
    sonos_offset_ms: float = 0.0
    """Delay correction shared by every Sonos zone (ms), on top of each zone's own
    extra delay. Set by the calibration; positive plays the Sonos later."""
    native_groups: bool = True
    """Zones that play in the same Music Assistant group become one Sonos group, so Sonos
    keeps them in sync itself."""
    native_delay_ms: float | None = None
    """The one delay of all Sonos together while ``native_groups`` is on (ms). None = not
    measured yet: use sonos_offset_ms."""
    guard_groups: dict[str, list[str]] = field(default_factory=dict)
    """Music Assistant groups to keep complete: Home Assistant entity id -> its players."""
    settings_version: int = 2
    """Only used to update settings files written by older versions."""

    def zone(self, zone_id: str) -> ZoneConfig | None:
        return next((z for z in self.zones if z.zone_id == zone_id), None)

    def validate(self) -> None:
        if self.connection_mode not in ("listen", "connect"):
            raise ValueError("connection_mode must be 'listen' or 'connect'")
        self.sonos_offset_ms = max(-5_000.0, min(5_000.0, float(self.sonos_offset_ms)))
        if self.native_delay_ms is not None:
            self.native_delay_ms = max(-5_000.0, min(5_000.0, float(self.native_delay_ms)))
        ids = [z.zone_id for z in self.zones]
        if len(ids) != len(set(ids)):
            raise ValueError("Zone names must be unique")


ENV_MAP: dict[str, str] = {
    "CONNECTION_MODE": "connection_mode",
    "MA_SENDSPIN_URL": "ma_sendspin_url",
    "BASE_PORT": "base_port",
    "WEB_PORT": "http_port",
    "HTTPS_PORT": "https_port",
    "ADVERTISE_IP": "advertise_ip",
    "SONOS_IPS": "sonos_ips",
    "INTERFACE_ADDR": "interface_addr",
    "UNPAIRED_ACCESS": "unpaired_access",
    "UI_PASSWORD": "ui_password",
    "MA_URL": "ma_url",
    "HA_URL": "ha_url",
    "HA_TOKEN": "ha_token",
    "LOG_LEVEL": "log_level",
}


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, list):
        return [v.strip() for v in value.split(",") if v.strip()]
    return value


def load_config(path: Path, env: dict[str, str] | None = None) -> BridgeConfig:
    env = dict(os.environ if env is None else env)
    data: dict[str, Any] = {}
    if path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    zones_raw = data.pop("zones", []) or []
    if zones_raw and int(data.get("settings_version") or 1) < 2:
        # Version 1 never let go of the Sonos, so every room looked busy all day.
        for z in zones_raw:
            if not z.get("idle_timeout_s"):
                z["idle_timeout_s"] = 300
        data["settings_version"] = 2
    known = {f.name for f in fields(BridgeConfig)} - {"zones"}
    cfg = BridgeConfig(**{k: v for k, v in data.items() if k in known})
    zone_fields = {f.name for f in fields(ZoneConfig)}
    cfg.zones = [ZoneConfig(**{k: v for k, v in z.items() if k in zone_fields}) for z in zones_raw]
    # Environment variables win, so Unraid template settings always apply. The
    # file values are remembered so saving from the UI never writes secrets from
    # the environment (like HA_TOKEN) into config.yaml.
    file_values: dict[str, Any] = {}
    for env_key, attr in ENV_MAP.items():
        raw = env.get(env_key) or env.get(f"BRIDGE_{env_key}")
        if raw not in (None, ""):
            file_values[attr] = getattr(cfg, attr)
            setattr(cfg, attr, _coerce(raw, getattr(cfg, attr)))
    cfg._file_values = file_values  # type: ignore[attr-defined]
    # Quick start: SONOS_ZONES="Woonkamer,Zolder" creates zones when the file has none.
    quick = env.get("SONOS_ZONES", "")
    if not cfg.zones and quick:
        cfg.zones = [ZoneConfig(speaker=s.strip()) for s in quick.split(",") if s.strip()]
    cfg.validate()
    return cfg


def save_config(cfg: BridgeConfig, path: Path) -> None:
    cfg.validate()
    data = asdict(cfg)
    data.update(getattr(cfg, "_file_values", {}))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        "# Sonos Sendspin Bridge configuration. Edited by the web UI too.\n"
        + yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    tmp.replace(path)


def zone_from_dict(data: dict[str, Any]) -> ZoneConfig:
    zone_fields = {f.name for f in fields(ZoneConfig)}
    return ZoneConfig(**{k: v for k, v in data.items() if k in zone_fields})
