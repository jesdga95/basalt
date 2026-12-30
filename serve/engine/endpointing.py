"""Per-microphone activity and turn boundaries for mono 16 kHz PCM16 LE."""
from __future__ import annotations

import math
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field

from serve.engine.waveform import RATE

FRAME = RATE // 50
LIMIT = 24 * RATE
TRAIL = RATE // 10


@dataclass(frozen=True, slots=True)
class Started:
    start: int


@dataclass(frozen=True, slots=True)
class Turn:
    start: int
    end: int
    pcm: bytes = field(repr=False)
    reason: str
    speech_samples: int


class Endpoint:
    """Sample offsets count all input, including silence and discarded audio.

    threshold is AC RMS relative to full scale; None tracks the idle noise floor.
    With silence_ms=None the gate measures activity but never discards samples.
    """

    def __init__(self, silence_ms=500, prefix_ms=300, threshold=None):
        if silence_ms is not None and (type(silence_ms) is not int or not 1 <= silence_ms <= 10000):
            raise ValueError("silence_ms must be 1..10000 or None")
        if type(prefix_ms) is not int or not 0 <= prefix_ms <= 5000:
            raise ValueError("prefix_ms must be 0..5000")
        if threshold is not None and (type(threshold) not in (int, float) or not 0 <= threshold <= 1):
            raise ValueError("threshold must be 0..1 or None")
        self._silence = None if silence_ms is None else silence_ms * RATE // 1000
        self._prefix = prefix_ms * RATE // 1000
        self._threshold = threshold
        self._noise = .006
        self.position = 0
        self.clear()

    def clear(self):
        """Discard pending audio without rewinding the microphone clock."""
        self.active = False
        self._continuing = False
        self._pcm = bytearray()
        self._partial = self._speech = self._quiet = 0

    def _measure(self):
        n = self._partial
        self._partial = 0
        x = struct.unpack_from(f"<{n}h", self._pcm, -2 * n)
        # Subtract DC before measuring; the integer variance avoids cancellation.
        level = math.sqrt(n * math.sumprod(x, x) - sum(x) ** 2) / (32768 * n)
        gate = self._threshold
        if gate is None:
            gate = max(.006, 3 * self._noise)
        if (self.active and self._silence is not None) or self._continuing:
            gate *= .6
        if level > 0 and level >= gate:
            self._speech += n
            self._quiet = 0
        else:
            self._quiet += n
            if not self.active:
                self._speech = 0
                # A muted input does not measure the room's noise floor.
                if self._threshold is None and level > 0:
                    # Follow a quieter room quickly. A rising voice must not train
                    # the onset threshold upwards as fast as the voice itself.
                    rate = .1 if level < self._noise else .01
                    self._noise += rate * (level - self._noise)
        if not self.active:
            # Keep the onset as well as the pre-roll while debouncing short spikes.
            keep = 2 * (self._prefix + self._speech)
            del self._pcm[:max(0, len(self._pcm) - keep)]
            self.active = self._speech >= (1 if self._continuing else 3 * FRAME)
            self._continuing = False

    def _finish(self, reason):
        start = self.position - len(self._pcm) // 2
        trim = 0 if self._silence is None else max(0, self._quiet - TRAIL)
        end = self.position - trim
        pcm = bytes(memoryview(self._pcm)[:2 * (end - start)])
        turn = Turn(start, end, pcm, reason, self._speech)
        # Only unclaimed silence can become pre-roll for the next turn.
        keep = min(self._prefix, trim) if reason == "silence" else 0
        previous = self._pcm
        self.clear()
        # A hard cut through speech needs no second 60 ms onset.
        self._continuing = reason == "limit" and self._silence is not None and not trim
        if keep:
            self._pcm = previous[-2 * keep:]
        return turn

    def feed(self, data: bytes) -> Iterator[Started | Turn]:
        """Consume a whole-sample packet. Frame boundaries do not follow packets."""
        if len(data) % 2:
            raise ValueError("PCM16 requires whole samples")
        offset = 0
        while offset < len(data):
            if self._silence is None and not self.active:
                self.active = True
                yield Started(self.position)
            n = min(FRAME - self._partial, LIMIT - len(self._pcm) // 2, (len(data) - offset) // 2)
            self._pcm.extend(data[offset:offset + 2 * n])
            offset += 2 * n
            self.position += n
            self._partial += n
            if self._partial < FRAME and len(self._pcm) < 2 * LIMIT:
                continue
            was_active = self.active
            self._measure()
            if not was_active and self.active:
                yield Started(self.position - len(self._pcm) // 2)
            if self.active and self._silence is not None and self._quiet >= self._silence:
                yield self._finish("silence")
            elif len(self._pcm) == 2 * LIMIT or (self._silence is not None
                    and len(self._pcm) >= 2 * (LIMIT - 2 * RATE) and self._quiet >= 12 * FRAME):
                yield self._finish("limit")

    def commit(self) -> Turn | None:
        """Finish an active turn, including the final incomplete frame."""
        if not self.active:
            self.clear()
            return None
        if self._partial:
            self._measure()
        return self._finish("commit")
