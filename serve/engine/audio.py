"""Map CTC hypotheses onto the host's byte vocabulary and embedding rows."""
from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path

from serve.util.lazy import Lazy

AUDIO_BYTES = 25 * 1024 * 1024


class AudioError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def prefix_beam(scores, blank: int, width: int = 8):
    """Sum CTC paths, distinguishing a repeat after blank from a held emission."""
    import numpy as np

    if not np.isfinite(scores).all():
        raise AudioError(500, "non-finite acoustic output")
    beam = {(): (1., 0.)}
    for row in scores:
        candidates = np.argpartition(row, -min(width, len(row)))[-width:]
        scale = float(row.max())
        probs = {int(i): float(np.exp(float(row[i]) - scale)) for i in candidates if i != blank}
        skip = float(np.exp(float(row[blank]) - scale))
        out = {}
        for prefix, (rest, active) in beam.items():
            total = rest + active
            repeat = prefix[-1] if prefix else None
            out[prefix] = (total * skip, out.get(prefix, (0., 0.))[1] + active * probs.get(repeat, 0.))
            for token, prob in probs.items():
                longer = prefix + (token,)
                old = out.get(longer, (0., 0.))
                out[longer] = (old[0], old[1] + prob * (rest if token == repeat else total))
        best = sorted(out, key=lambda p: sum(out[p]), reverse=True)[:width]
        norm = sum(out[best[0]])
        beam = {p: (out[p][0] / norm, out[p][1] / norm) for p in best if sum(out[p])}
    return beam


def codebook(tok, pieces: list[str]) -> list[tuple[int, ...]]:
    """Map donor BPE bytes, even fragments of UTF-8, without parsing them as template controls."""
    from tools.tokenizer import UNICODE_TO_BYTE

    table = []
    for piece in pieces:
        if not piece or any(c not in UNICODE_TO_BYTE for c in piece):
            raise ValueError("invalid speech vocabulary")
        parts = [piece] if piece in tok.ids else tok._bpe(piece)
        if any(p in tok.special_tokens or p not in tok.ids for p in parts):
            parts = list(piece)
        if any(p in tok.special_tokens or p not in tok.ids for p in parts):
            raise ValueError("speech model needs a complete ordinary byte vocabulary")
        table.append(tuple(tok.ids[p] for p in parts))
    return table


class SpeechRow(int):
    """An ordinary host token ID with a sparse posterior for its input embedding."""

    def __new__(cls, token, weights):
        row = super().__new__(cls, token)
        row.weights = weights
        return row


def project_rows(beam, rows):
    """Marginalize CTC hypotheses that agree on all host token boundaries."""
    def expand(seq):
        return [rows[i] for i in seq if i < len(rows)]

    best = expand(next(iter(beam)))
    layout = [len(r) for r in best]
    columns = [{} for n in layout for _ in range(n)]
    for seq, (rest, active) in beam.items():
        parts = expand(seq)
        if [len(r) for r in parts] != layout:
            continue
        for acc, token in zip(columns, (t for part in parts for t in part)):
            acc[token] = acc.get(token, 0.) + rest + active

    result = []
    for acc in columns:
        first = next(iter(acc))
        # Drop negligible mass so high-confidence rows use Basalt's ordinary embedding fast path.
        kept = {t: p for t, p in acc.items() if t == first or p >= 0.001}
        mass = sum(kept.values())
        result.append(first if len(kept) == 1 else SpeechRow(first, tuple((t, p / mass) for t, p in kept.items())))
    return tuple(result)


class Audio:
    """One lazy memory mapping per model. Only the acoustic tensors are paged in by audio."""

    def __init__(self, path: str, tok):
        # Short clips use narrow matrix products. Set the default before NumPy initializes OpenBLAS.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
        self.path = Path(path)
        self._tok = tok
        self.weights = None
        self.turn = threading.Lock()

    @property
    def tok(self):
        return self._tok.get() if isinstance(self._tok, Lazy) else self._tok

    @contextmanager
    def _turn(self, data):
        if not data:
            raise AudioError(400, "empty audio file")
        if len(data) > AUDIO_BYTES:
            raise AudioError(413, "audio exceeds the request limit")
        if not self.turn.acquire(blocking=False):
            raise AudioError(429, "speech encoder busy; retry later")
        try:
            yield
        except (OSError, KeyError, ValueError, MemoryError) as e:
            raise AudioError(500, "cannot project audio with this model") from e
        finally:
            self.turn.release()

    def _scores(self, samples, left=0, right=0):
        from serve.engine.acoustic import is_glm, logits
        from tools.audio_pack import load_audio

        if self.weights is None:
            tensors, pieces = load_audio(self.path)
            self.rows = codebook(self.tok, pieces)
            self.weights = tensors
        scores = logits(samples, self.weights)
        glm = is_glm(self.weights)
        if scores.shape[1] != len(self.rows) + (1 if glm else 2):
            raise ValueError("CTC vocabulary and head disagree")
        # Only the centre owns emissions. Context is exactly one whole frontend second.
        fps = 50 if glm else 13
        scores = scores[fps if left else 0:len(scores) - (fps if right else 0)]
        return scores

    def project(self, data: bytes) -> tuple[int, ...]:
        from serve.engine.waveform import waveform

        with self._turn(data):
            scores = self._scores(waveform(data))
            return project_rows(prefix_beam(scores, len(self.rows)), self.rows)

    def _text(self, labels):
        return self.tok.decode([t for i in labels if i < len(self.rows) for t in self.rows[i]])

    def _best(self, samples, left=0, right=0):
        scores = self._scores(samples, left, right)
        return scores, next(iter(prefix_beam(scores, len(self.rows))))

    def _recognize(self, samples, left, right, start, end, timed):
        scores, labels = self._best(samples, left, right)
        if timed:
            from serve.engine.acoustic import is_glm
            from serve.engine.audio_timing import timed_text
            return timed_text(scores, labels, len(self.rows), self._text, is_glm(self.weights), start, end)
        return [(start, end, self._text(labels))]

    def transcribe(self, data: bytes) -> str:
        from serve.engine.waveform import waveform

        with self._turn(data):
            return self._text(self._best(waveform(data))[1])

    def transcribe_pcm(self, data: bytes) -> str:
        """One already bounded microphone turn, mono signed little-endian PCM at 16 kHz."""
        import numpy as np
        from serve.engine.waveform import MAX_SECONDS, RATE

        if len(data) % 2 or len(data) > 2 * RATE * MAX_SECONDS:
            raise AudioError(400, "invalid PCM turn length")
        with self._turn(data):
            samples = np.frombuffer(data, "<i2").astype("f4") / 32768
            if len(samples) < RATE // 10:
                samples = np.pad(samples, (0, RATE // 10 - len(samples)))
            return self._text(self._best(samples)[1])

    def segments(self, data: bytes, check, *, timed=False):
        """Yield elapsed seconds and final spans. Close this iterator on disconnect."""
        from serve.engine.waveform import RATE, windows

        with self._turn(data):
            for start, end, samples, left, right in windows(data, check):
                check()
                spans = self._recognize(samples, left, right, start / RATE, end / RATE, timed)
                check()
                yield end / RATE, spans


def attach_rows(ids, embeddings):
    """Append only uncertain rows, after vision pad expansion fixes the absolute positions."""
    import struct
    import tempfile

    records = bytearray()
    for pos, token in enumerate(ids):
        if isinstance(token, SpeechRow):
            records.extend(struct.pack("<4s4i", b"SVE2", pos, token, len(token.weights), 0))
            for candidate, probability in token.weights:
                records.extend(struct.pack("<if", candidate, probability))
            ids[pos] = int(token)
    if not records:
        return
    if hasattr(embeddings.path, "append_speech"):
        embeddings.path.append_speech(records)
    elif embeddings.path is not None:
        with open(embeddings.path, "ab") as out:
            out.write(records)
        if hasattr(embeddings.path, "speech"):
            embeddings.path.speech = records
    else:
        with tempfile.NamedTemporaryFile(prefix="basalt-speech-", suffix=".sve", delete=False) as out:
            embeddings.path = Path(out.name)
            out.write(records)
