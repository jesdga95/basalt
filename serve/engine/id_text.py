"""The engine reads a prompt's token ids as text, and a chat sends nearly the same ones with every call."""
from __future__ import annotations


class IdText:
    """Writes ids as `1,2,3`, taking the blocks a prompt shares with one of the last few from that one's text."""

    BLOCK = 1024
    KEPT = 4

    def __init__(self):
        self._kept: tuple[tuple[list, list[str]], ...] = ()

    def __call__(self, ids) -> str:
        ids, n = list(ids), self.BLOCK
        blocks: list[str] = []
        kept = self._kept
        for entry in self._kept:
            old, texts = entry
            k = 0
            while len(blocks) < len(texts) > k and ids[k * n:(k + 1) * n] == old[k * n:(k + 1) * n]:
                k += 1
            if k > len(blocks):
                blocks = texts[:k]
                if k >= len(texts) - 1:         # the chat's last call: one text a chat
                    kept = tuple(e for e in self._kept if e is not entry)
        for at in range(len(blocks) * n, len(ids), n):
            blocks.append(",".join([str(int(t)) for t in ids[at:at + n]]))
        if len(ids) >= n:
            self._kept = ((ids, blocks), *kept[:self.KEPT - 1])
        return ",".join(blocks)


write_ids = IdText()      # the engines share it: a chat finds its own last text
