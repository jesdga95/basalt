"""Decode a bounded recording in memory and resample it to the tower's 16 kHz input."""
from __future__ import annotations

import io
import struct
import wave

from serve.engine.audio import AudioError

MAX_SECONDS = 30
RATE = 16000


def _check(rate, channels, frames):
    if not 8000 <= rate <= 96000 or channels not in (1, 2):
        raise AudioError(400, "expected mono or stereo audio at 8 to 96 kHz")
    if frames > MAX_SECONDS * rate:
        raise AudioError(413, f"audio exceeds {MAX_SECONDS} seconds")
    if frames < rate // 10:
        raise AudioError(400, "expected at least 100 ms of audio")


def _pcm(data):
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as reader:
        channels, width, rate, frames = reader.getparams()[:4]
        if width not in (1, 2, 3, 4):
            raise AudioError(400, "expected 8, 16, 24 or 32 bit PCM")
        _check(rate, channels, frames)
        buf = reader.readframes(frames)
        if len(buf) != frames * channels * width:
            raise AudioError(400, "truncated WAV data")
    if width == 1:
        x = np.frombuffer(buf, "u1").astype("f4") - 128
    elif width == 3:
        b = np.frombuffer(buf, "u1").reshape(-1, 3).astype("i4")
        x = ((b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)) >> 8
    else:
        x = np.frombuffer(buf, f"<i{width}")
    return rate, x.astype("f4").reshape(-1, channels) / float(1 << (8 * width - 1))


def _compressed(data):
    try:
        import soundfile as sf
    except (ImportError, OSError):
        raise AudioError(400, "expected PCM WAV; install soundfile for compressed or float audio") from None

    try:
        with sf.SoundFile(io.BytesIO(data)) as reader:
            if reader.format not in ("WAV", "WAVEX", "FLAC", "MP3", "OGG") or (
                    reader.format == "OGG" and reader.subtype != "VORBIS"):
                raise AudioError(400, "expected WAV, MP3, FLAC or Ogg Vorbis")
            rate = reader.samplerate
            _check(rate, reader.channels, reader.frames)
            samples = reader.read(rate * MAX_SECONDS + 1, dtype="float32", always_2d=True)
            if len(samples) != reader.frames:
                raise AudioError(400, "truncated audio file")
            return rate, samples
    except (sf.SoundFileError, ValueError, OSError, OverflowError):
        raise AudioError(400, "invalid or unsupported audio file") from None


def _resample(x, rate):
    """Polyphase windowed sinc. Bound scratch space even at 96 kHz."""
    import math
    import numpy as np

    if rate == RATE:
        return x
    step = math.gcd(rate, RATE)
    phases = RATE // step
    cutoff = min(1., RATE / rate)
    radius = math.ceil(16 / cutoff)
    taps = np.arange(-radius, radius + 1)
    x = np.pad(x, radius + 1)
    out = np.empty(((len(x) - 2 * (radius + 1)) * RATE + rate - 1) // rate, "f4")
    for start in range(0, len(out), 4096):
        rows = out[start:start + 4096]
        idx, phase = np.divmod(np.arange(start, start + len(rows)) * (rate // step), phases)
        unique, inv = np.unique(phase, return_inverse=True)
        distance = taps - unique[:, None] / phases
        weights = np.sinc(distance * cutoff) * np.sinc(distance / radius)
        weights[np.abs(distance) >= radius] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        rows[:] = np.einsum("ij,ij->i", x[idx[:, None] + radius + 1 + taps], weights[inv])
    return out


def waveform(data: bytes):
    import numpy as np

    try:
        rate, x = _pcm(data)
    except (wave.Error, struct.error, EOFError, ValueError, OverflowError):
        rate, x = _compressed(data)
    if not np.isfinite(x).all():
        raise AudioError(400, "expected finite audio samples")
    np.clip(x, -1, 1, out=x)
    return _resample(x.mean(axis=1), rate)
