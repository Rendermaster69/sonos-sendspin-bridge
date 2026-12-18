"""PCM helpers: WAV headers, format conversion, gain and calibration signals."""

from __future__ import annotations

import struct

import numpy as np

# A WAV stream never ends, so we announce the largest size most decoders accept.
_STREAM_DATA_SIZE = 0x7FFFFF00


def wav_stream_header(sample_rate: int, channels: int = 2, bits: int = 16) -> bytes:
    """Return a RIFF/WAVE header for an endless PCM stream."""
    block_align = channels * bits // 8
    byte_rate = sample_rate * block_align
    return (
        b"RIFF"
        + struct.pack("<I", _STREAM_DATA_SIZE + 36)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, byte_rate, block_align, bits)
        + b"data"
        + struct.pack("<I", _STREAM_DATA_SIZE)
    )


def pcm_to_int16(pcm: bytes | bytearray, bit_depth: int, channels: int, out_channels: int = 2) -> np.ndarray:
    """Convert little-endian PCM bytes to an int16 array shaped (frames, out_channels)."""
    if bit_depth == 16:
        data = np.frombuffer(pcm, dtype="<i2")
    elif bit_depth == 24:
        raw = np.frombuffer(pcm, dtype=np.uint8)
        usable = len(raw) - len(raw) % 3
        raw = raw[:usable].reshape(-1, 3).astype(np.int32)
        val = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
        val = np.where(val & 0x800000, val - 0x1000000, val)
        data = (val >> 8).astype(np.int16)
    elif bit_depth == 32:
        data = (np.frombuffer(pcm, dtype="<i4") >> 16).astype(np.int16)
    else:
        raise ValueError(f"Unsupported bit depth {bit_depth}")
    usable = len(data) - len(data) % channels
    frames = data[:usable].reshape(-1, channels)
    if channels == out_channels:
        return frames.astype(np.int16, copy=False)
    if channels == 1:
        return np.repeat(frames, out_channels, axis=1).astype(np.int16)
    # Downmix anything else to the first out_channels channels.
    return frames[:, :out_channels].astype(np.int16)


def apply_gain(frames: np.ndarray, gain: float) -> np.ndarray:
    """Scale int16 frames by a linear gain with clipping."""
    if gain >= 0.9999:
        return frames
    if gain <= 0.0:
        return np.zeros_like(frames)
    return np.clip(frames.astype(np.float32) * gain, -32768, 32767).astype(np.int16)


def volume_to_gain(volume: int, muted: bool) -> float:
    """Sendspin volume (perceived loudness 0-100) to linear gain, per spec: (v/100)^1.5."""
    if muted:
        return 0.0
    return (max(0, min(100, volume)) / 100.0) ** 1.5


def chirp(sample_rate: int, duration_s: float, f_start: float, f_end: float) -> np.ndarray:
    """Return a Hann-windowed linear chirp as float32 in [-1, 1]."""
    n = max(8, round(sample_rate * duration_s))
    t = np.arange(n) / sample_rate
    k = (f_end - f_start) / duration_s
    phase = 2 * np.pi * (f_start * t + 0.5 * k * t * t)
    return (np.sin(phase) * np.hanning(n)).astype(np.float32)


# Two chirps that are easy to tell apart with a matched filter. The calibration
# track (played by Music Assistant on every player) contains chirp A; during a
# calibration the bridge replaces it with chirp B on its Sonos output, so a single
# microphone can hear which device is which.
CHIRP_A = (900.0, 5200.0)
CHIRP_B = (5200.0, 900.0)
CHIRP_SECONDS = 0.04
CALIBRATION_PERIOD_S = 1.0


def chirp_a(sample_rate: int) -> np.ndarray:
    return chirp(sample_rate, CHIRP_SECONDS, *CHIRP_A)


def chirp_b(sample_rate: int) -> np.ndarray:
    return chirp(sample_rate, CHIRP_SECONDS, *CHIRP_B)


def calibration_track(sample_rate: int, seconds: int = 90, amplitude: float = 0.5) -> np.ndarray:
    """Stereo int16 track: 2 s silence, then chirp A every CALIBRATION_PERIOD_S."""
    total = sample_rate * seconds
    out = np.zeros(total, dtype=np.float32)
    a = chirp_a(sample_rate) * amplitude
    period = round(sample_rate * CALIBRATION_PERIOD_S)
    start = 2 * sample_rate
    for pos in range(start, total - len(a), period):
        out[pos : pos + len(a)] += a
    pcm = np.clip(out * 32767, -32768, 32767).astype(np.int16)
    return np.stack([pcm, pcm], axis=1)


def test_tone(sample_rate: int, seconds: float, freq: float = 440.0, amplitude: float = 0.2) -> np.ndarray:
    """Stereo int16 sine with short fades, for 'does this speaker work' checks."""
    n = round(sample_rate * seconds)
    t = np.arange(n) / sample_rate
    sig = np.sin(2 * np.pi * freq * t) * amplitude
    fade = min(n // 2, round(sample_rate * 0.02))
    if fade:
        ramp = np.linspace(0, 1, fade)
        sig[:fade] *= ramp
        sig[-fade:] *= ramp[::-1]
    pcm = (sig * 32767).astype(np.int16)
    return np.stack([pcm, pcm], axis=1)


def to_wav_bytes(frames: np.ndarray, sample_rate: int) -> bytes:
    """A complete (finite) WAV file from int16 stereo frames."""
    data = frames.astype("<i2").tobytes()
    channels = frames.shape[1]
    header = (
        b"RIFF"
        + struct.pack("<I", len(data) + 36)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, sample_rate * channels * 2, channels * 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    return header + data
