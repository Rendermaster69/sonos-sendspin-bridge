"""PCM helpers: WAV headers, format conversion, gain and calibration signals."""

from __future__ import annotations

import struct
from functools import lru_cache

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


# Two chirps that are easy to tell apart with a matched filter (crosstalk < 8 %).
# Chirp A is in the calibration track that Music Assistant plays on every player.
# Chirp B (the same, downwards) is what the Sonos plays instead during a bench
# measurement, so a phone hears both players at once and can tell them apart.
CHIRP_A = (900.0, 5200.0, 0.04)
TRACK_SEED = 20261218
TRACK_SECONDS = 1500
"""25 minutes: long enough to walk past every room without the track repeating."""


def chirp_a(sample_rate: int) -> np.ndarray:
    f0, f1, seconds = CHIRP_A
    return chirp(sample_rate, seconds, f0, f1)


def chirp_b(sample_rate: int) -> np.ndarray:
    f0, f1, seconds = CHIRP_A
    return chirp(sample_rate, seconds, f1, f0)


def jittered_intervals(rng: np.random.Generator, count: int) -> np.ndarray:
    """Gaps between calibration chirps: 0.7-1.3 s, never periodic, so a few seconds of
    chirps tell exactly where in the track they are."""
    return rng.uniform(0.7, 1.3, count)


@lru_cache(maxsize=4)
def calibration_onsets_s(seconds: int = TRACK_SECONDS) -> np.ndarray:
    """Where the chirps start in the calibration track (seconds)."""
    rng = np.random.default_rng(TRACK_SEED)
    times = 2.0 + np.concatenate([[0.0], np.cumsum(jittered_intervals(rng, int(seconds) + 2))])
    return times[times < seconds - 0.5]


@lru_cache(maxsize=4)
def bench_onsets_s(seconds: int = TRACK_SECONDS) -> np.ndarray:
    """Where the Sonos beeps come in a bench measurement: between those of the track, with
    a jitter of their own, so the two rarely sound at once."""
    a = calibration_onsets_s(seconds)
    rng = np.random.default_rng(TRACK_SEED + 1)
    return (a[:-1] + a[1:]) / 2 + rng.uniform(-0.1, 0.1, len(a) - 1)


def pattern_pcm(sample_rate: int, start_s: float, count: int, amplitude: float = 0.5) -> np.ndarray:
    """``count`` int16 mono samples of the Sonos beeps from track second ``start_s``."""
    out = np.zeros(count, dtype=np.float32)
    b = chirp_b(sample_rate) * amplitude
    onsets = bench_onsets_s()
    first = np.searchsorted(onsets, start_s - len(b) / sample_rate - 0.001)
    last = np.searchsorted(onsets, start_s + count / sample_rate)
    for t in onsets[first:last]:
        pos = round((t - start_s) * sample_rate)
        lo, hi = max(0, pos), min(count, pos + len(b))
        if hi > lo:
            out[lo:hi] += b[lo - pos : hi - pos]
    return np.clip(out * 32767, -32768, 32767).astype(np.int16)


def calibration_pcm(sample_rate: int, start: int, count: int, seconds: int = TRACK_SECONDS,
                    amplitude: float = 0.5) -> np.ndarray:
    """Mono int16 samples ``start .. start+count`` of the calibration track."""
    total = sample_rate * seconds
    count = max(0, min(count, total - start))
    out = np.zeros(count, dtype=np.float32)
    a = chirp_a(sample_rate) * amplitude
    for t in calibration_onsets_s(seconds):
        pos = round(t * sample_rate) - start
        if pos >= count or pos + len(a) <= 0:
            continue
        lo, hi = max(0, pos), min(count, pos + len(a))
        out[lo:hi] += a[lo - pos : hi - pos]
    return np.clip(out * 32767, -32768, 32767).astype(np.int16)


def calibration_track(sample_rate: int, seconds: int = TRACK_SECONDS, amplitude: float = 0.5) -> np.ndarray:
    """The whole track, mono int16, shape (n, 1). Mind the size for long tracks."""
    return calibration_pcm(sample_rate, 0, sample_rate * seconds, seconds, amplitude).reshape(-1, 1)


def wav_header(sample_rate: int, frames: int, channels: int = 1) -> bytes:
    data = frames * channels * 2
    return (b"RIFF" + struct.pack("<I", 36 + data) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, channels, sample_rate, sample_rate * channels * 2, channels * 2, 16) +
            b"data" + struct.pack("<I", data))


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
