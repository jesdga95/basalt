"""Decode bounded recordings to mono 16 kHz without materializing long files."""
from __future__ import annotations

import io
import struct
import wave
from contextlib import closing

from serve.engine.audio import AudioError

MAX_SECONDS = 30
UPLOAD_SECONDS = 30 * 60
RATE = 16000


def _check(rate, channels, frames, limit):
    if not 8000 <= rate <= 96000 or channels not in (1, 2):
        raise AudioError(400, "expected mono or stereo audio at 8 to 96 kHz")
    if frames > limit * rate:
        raise AudioError(413, f"audio exceeds {limit} seconds")
    if frames * 10 < rate:
        raise AudioError(400, "expected at least 100 ms of audio")


def _pcm(reader, frames):
    import numpy as np

    channels, width = reader.getnchannels(), reader.getsampwidth()
    if width not in (1, 2, 3, 4):
        raise AudioError(400, "expected 8, 16, 24 or 32 bit PCM")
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
    return x.astype("f4").reshape(-1, channels) / float(1 << (8 * width - 1))


def _compressed(data, limit, check):
    try:
        import soundfile as sf
    except (ImportError, OSError):
        raise AudioError(400, "expected PCM WAV; install soundfile for compressed or float audio") from None

    try:
        with sf.SoundFile(io.BytesIO(data)) as reader:
            if reader.format not in ("WAV", "WAVEX", "FLAC", "MP3", "OGG") or (
                    reader.format == "OGG" and reader.subtype != "VORBIS"):
                raise AudioError(400, "expected WAV, MP3, FLAC or Ogg Vorbis")
            _check(reader.samplerate, reader.channels, reader.frames, limit)
            yield from _blocks(lambda n: reader.read(n, dtype="float32", always_2d=True),
                               reader.samplerate, reader.frames, check)
    except (sf.SoundFileError, ValueError, OSError, OverflowError):
        raise AudioError(400, "invalid or unsupported audio file") from None


def _recording(data, limit, check):
    try:
        reader = wave.open(io.BytesIO(data), "rb")
    except (wave.Error, struct.error, EOFError, ValueError, OverflowError):
        yield from _compressed(data, limit, check)
        return
    with reader:
        channels, _, rate, frames = reader.getparams()[:4]
        _check(rate, channels, frames, limit)
        yield from _blocks(lambda n: _pcm(reader, n), rate, frames, check)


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


def _blocks(read, rate, frames, check):
    import numpy as np

    def mono(n):
        if check is not None:
            check()
        x = read(n)
        if len(x) != n:
            raise AudioError(400, "truncated audio file")
        if not np.isfinite(x).all():
            raise AudioError(400, "expected finite audio samples")
        np.clip(x, -1, 1, out=x)
        return x.mean(axis=1)

    if frames <= MAX_SECONDS * rate:
        yield _resample(mono(frames), rate)
        return

    # Whole seconds keep the fractional resampling phase exact for any input rate.
    # Carry one second either side so the sinc filter never pads an interior edge.
    block = 10 * rate
    prefix = 0
    carry = np.empty(0, dtype="f4")
    while frames:
        count = min(frames, block + rate + prefix - len(carry))
        buf = np.concatenate((carry, mono(count)))
        frames -= count
        out = _resample(buf, rate)
        start = RATE if prefix else 0
        if not frames:
            yield out[start:]
            return
        yield out[start:start + 10 * RATE]
        carry = buf[-2 * rate:]
        prefix = rate


def waveform(data: bytes):
    with closing(_recording(data, MAX_SECONDS, None)) as blocks:
        return next(blocks)


def _cut(samples):
    """Prefer the centre of a sustained pause near 24s; otherwise retain acoustic context."""
    import numpy as np

    step = RATE // 50
    frames = samples[:28 * RATE].reshape(-1, step)
    power = np.mean(frames * frames, axis=1)
    quiet = power <= max(1e-9, float(power.max()) * .001)
    edges = np.flatnonzero(np.diff(quiet, prepend=False, append=False))
    target = 24 * RATE
    candidates = []
    for a, b in edges.reshape(-1, 2):
        if b - a >= 12 and b >= 12 * 50 + 6:
            mid = min(max((a + b) // 2, 12 * 50), b - 6)
            candidates.append(int(mid * step))
    if candidates:
        return min(candidates, key=lambda n: abs(n - target)), 0
    return target, RATE


def windows(data, check):
    """Yield (start sample, end sample, signal, left context, right context) in time order."""
    import numpy as np

    start = left = 0
    pending = np.empty(0, dtype="f4")
    with closing(_recording(data, UPLOAD_SECONDS, check)) as blocks:
        for block in blocks:
            pending = np.concatenate((pending, block)) if len(pending) else block
            while len(pending) > MAX_SECONDS * RATE:
                length, right = _cut(pending[left:])
                yield start, start + length, pending[:left + length + right], left, right
                start += length
                pending = pending[left + length - right:]
                left = right
    yield start, start + len(pending) - left, pending, left, 0
