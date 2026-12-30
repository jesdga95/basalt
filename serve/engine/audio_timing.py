"""Locate a decoded CTC sequence on its original acoustic frames."""
from __future__ import annotations

import unicodedata

import numpy as np


def alignment(scores, labels, blank):
    """Viterbi over alternating blanks and labels. Repeated labels require a blank."""
    states = np.full(2 * len(labels) + 1, blank, dtype=np.intp)
    states[1::2] = labels
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = states[2:] != states[:-2]
    prev = np.full(len(states), -np.inf, dtype=np.float64)
    prev[0] = 0.
    trace = np.empty((len(scores), len(states)), dtype=np.uint8)
    moves = np.full((3, len(states)), -np.inf)
    for row, back in zip(scores, trace):
        moves[0] = prev
        moves[1, 1:] = prev[:-1]
        moves[2, 2:] = prev[:-2]
        moves[2, ~skip] = -np.inf
        back[:] = moves.argmax(axis=0)
        prev = moves.max(axis=0) + row[states]
    pos = len(states) - 1
    if pos and prev[pos - 1] > prev[pos]:
        pos -= 1
    if not np.isfinite(prev[pos]):
        raise ValueError("no valid CTC alignment")
    spans = [[len(scores), 0] for _ in labels]
    for frame in reversed(range(len(scores))):
        if pos % 2:
            span = spans[pos // 2]
            span[0] = frame
            span[1] = max(span[1], frame + 1)
        pos -= int(trace[frame, pos])
    return spans


def timed_text(scores, labels, blank, decode, glm, start, end):
    """Cut on pauses or word boundaries without changing the decoded byte sequence."""
    def stamp(frame):
        # The last of Qwen's 13 positions in each second has only 40 ms.
        offset = frame / 50 if glm else frame // 13 + (frame % 13) * .08
        return min(end, round(start + offset, 6))

    spans = alignment(scores, labels, blank)
    text = decode(labels)
    if not text:
        return []
    parts = []
    first = 0
    for i, (_, b) in enumerate(spans):
        last = i + 1 == len(spans)
        if not last and stamp(spans[i + 1][0]) - stamp(b) < .48:
            if stamp(b) - stamp(spans[first][0]) < 6:
                continue
            following = decode(labels[i + 1:i + 2])
            if not following or not (following[0].isspace() or unicodedata.east_asian_width(following[0]) in ("W", "F")):
                continue
        fragment = decode(labels[first:i + 1])
        if not last and (not fragment.strip() or fragment.endswith("\ufffd")):
            continue
        if fragment:
            parts.append((stamp(spans[first][0]), stamp(b), fragment))
        first = i + 1
    if "".join(p[2] for p in parts) != text:
        return [(start, end, text)]
    return parts
