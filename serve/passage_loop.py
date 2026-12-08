"""The passage-loop guard: a thinking that keeps writing the same passage over and over.

`thinking-loop-tokens` sees one token repeated in a row. This sees a repeated stretch of any length up to about a
third of the ring: it keeps the last `thinking-loop-passage` thinking tokens and scores the share of their 16-token
windows that the ring already holds twice. Writing a file out twice (a draft, then the final version) stays below the
bar; a loop that restates the same passage fills the ring with windows seen three times and more.
"""
from __future__ import annotations

import collections

WINDOW = 16          # tokens per window: a repeat shorter than this is ordinary text
SEEN_BEFORE = 2      # a window counts once the ring already holds it this many times
EVERY = 256          # thinking tokens between two scores
COVERAGE = 40.0      # the share of repeated windows, in percent, that ends the thinking


class PassageLoop:
    """The last `ring` thinking tokens and the count of each 16-token window in them. The repeated share is kept as
    tokens come and go; it is read every EVERY tokens once the ring is half full."""

    def __init__(self, ring: int):
        self.ring = ring
        self.tokens: collections.deque[int] = collections.deque()
        self.windows: collections.deque[tuple] = collections.deque()
        self.counts: dict[tuple, int] = {}
        self.repeated = 0               # sum over the windows of max(0, count - SEEN_BEFORE)
        self.since = 0

    def push(self, t: int) -> float | None:
        """Take one thinking token; the score, in percent, when this token's check finds the loop."""
        self.tokens.append(t)
        if len(self.tokens) > self.ring:
            self.tokens.popleft()
            old = self.windows.popleft()
            c = self.counts[old]
            if c > SEEN_BEFORE:
                self.repeated -= 1
            if c == 1:
                del self.counts[old]
            else:
                self.counts[old] = c - 1
        if len(self.tokens) >= WINDOW:
            key = tuple(self.tokens[i] for i in range(len(self.tokens) - WINDOW, len(self.tokens)))
            c = self.counts.get(key, 0)
            if c >= SEEN_BEFORE:
                self.repeated += 1
            self.counts[key] = c + 1
            self.windows.append(key)
        self.since += 1
        if self.since < EVERY:
            return None
        self.since = 0
        if 2 * len(self.tokens) < self.ring:
            return None
        s = self.score()
        return s if s >= COVERAGE else None

    def score(self) -> float:
        """The share of the ring's windows held more than SEEN_BEFORE times, in percent."""
        return 100.0 * self.repeated / len(self.windows) if self.windows else 0.0
