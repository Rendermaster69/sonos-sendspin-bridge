"""Unit tests for buffer, timing, audio helpers and config."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sonos_sendspin_bridge.audio import pcm_to_int16, volume_to_gain, wav_stream_header
from sonos_sendspin_bridge.buffer import ContentBuffer
from sonos_sendspin_bridge.config import ZoneConfig, load_config, save_config
from sonos_sendspin_bridge.timing import ContentCursor, PlaybackModel

RATE = 48000


def ramp(start: int, n: int) -> np.ndarray:
    v = (np.arange(start, start + n) % 30000).astype(np.int16)
    return np.stack([v, v], axis=1)


def test_buffer_read_back_exact_and_gaps() -> None:
    buf = ContentBuffer(RATE)
    # 1 second at 48 kHz = 1e6 µs, so sample index == ts * 0.048.
    buf.add(1_000_000, ramp(48_000, 960))
    buf.add(1_020_000, ramp(48_960, 960))
    frames, covered = buf.read(48_000, 1920)
    assert covered == 1920
    assert np.array_equal(frames, ramp(48_000, 1920))
    # Reading across the end gives silence for the missing part.
    frames, covered = buf.read(49_500, 1000)
    assert covered == 420
    assert not frames[420:].any()


def test_buffer_overlap_replaces_old_data() -> None:
    buf = ContentBuffer(RATE)
    buf.add(0, ramp(0, 2000))
    new = np.full((500, 2), 7, dtype=np.int16)
    buf.add(round(1000 / RATE * 1e6), new)
    frames, _ = buf.read(900, 700)
    assert (frames[100:600] == 7).all()
    assert np.array_equal(frames[:100], ramp(900, 100))
    assert np.array_equal(frames[600:], ramp(1500, 100))


def test_buffer_discard_and_prune() -> None:
    buf = ContentBuffer(RATE, max_seconds=1.0)
    for i in range(100):
        buf.add(i * 20_000, ramp(i * 960, 960))
    assert buf.start_index is not None and buf.end_index == 96_000
    assert buf.end_index - buf.start_index <= RATE + 960
    buf.discard_before(90_000)
    assert buf.start_index >= 89_000


def test_cursor_is_bit_exact_then_slips_then_jumps() -> None:
    cur = ContentCursor(hard_threshold=100)
    assert cur.plan(1000.2) == 1000
    cur.advance(960)
    assert cur.plan(1960.4) == 1960  # error < 1: no change
    cur.advance(960)
    assert cur.plan(2921.6) == 2921  # error 1.6: slip by one sample
    cur.advance(960)
    assert cur.plan(5000.0) == 5000  # big error: jump
    assert cur.jumps == 1 and cur.slips == 1


def test_playback_model_mapping() -> None:
    m = PlaybackModel(RATE, p0_us=1_000_000)
    assert m.audible_time_us(RATE) == pytest.approx(2_000_000)
    m.update(rate=RATE * (1 + 100e-6))
    assert m.drift_ppm == pytest.approx(100, rel=1e-6)
    assert m.sample_at(m.audible_time_us(12345)) == pytest.approx(12345)


def test_pcm_conversion_24bit_and_mono() -> None:
    # 24-bit little endian: value 0x123456 -> int16 0x1234
    data = bytes([0x56, 0x34, 0x12, 0x56, 0x34, 0x12])
    out = pcm_to_int16(data, 24, 2)
    assert out.shape == (1, 2) and out[0, 0] == 0x1234
    mono = pcm_to_int16(np.array([100, -100], dtype="<i2").tobytes(), 16, 1)
    assert mono.shape == (2, 2) and mono[1, 1] == -100


def test_wav_header_and_gain() -> None:
    header = wav_stream_header(44100)
    assert header[:4] == b"RIFF" and header[8:12] == b"WAVE" and len(header) == 44
    assert volume_to_gain(100, False) == 1.0
    assert volume_to_gain(80, True) == 0.0


def test_config_roundtrip_and_env(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "connection_mode: listen\nzones:\n  - speaker: Woonkamer\n    extra_delay_ms: 25\n"
        "  - speaker: Zolder\n    members: [Slaapkamer]\n",
        encoding="utf-8",
    )
    cfg = load_config(path, env={"HA_TOKEN": "secret", "BASE_PORT": "9000"})
    assert [z.zone_id for z in cfg.zones] == ["woonkamer-sonos-bridge", "zolder-sonos-bridge"]
    assert cfg.zones[0].extra_delay_ms == 25 and cfg.zones[1].members == ["Slaapkamer"]
    assert cfg.ha_token == "secret" and cfg.base_port == 9000
    save_config(cfg, path)
    text = path.read_text(encoding="utf-8")
    assert "secret" not in text  # env secrets are not written to disk
    again = load_config(path, env={})
    assert again.base_port == 8930 and again.zones[1].speaker == "Zolder"


def test_config_quick_zones_and_validation(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.yaml", env={"SONOS_ZONES": "Woonkamer, Zolder"})
    assert [z.speaker for z in cfg.zones] == ["Woonkamer", "Zolder"]
    with pytest.raises(ValueError):
        ZoneConfig(speaker="x", codec="mp3")
