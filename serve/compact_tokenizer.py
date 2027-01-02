"""Optional compact merge table for the server. Export and conversion keep the reference tokenizer."""
from __future__ import annotations

import sys
from functools import lru_cache, partial
from collections.abc import Mapping, Sequence
from operator import index

import regex

from tokenizer import BYTE_TO_UNICODE, Tokenizer


class Spellings(Sequence):
    def __init__(self, vocabulary):
        self.vocabulary = vocabulary

    def __len__(self):
        return len(self.vocabulary)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self.vocabulary.spelling(k) for k in range(*i.indices(len(self)))]
        i = index(i)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return self.vocabulary.spelling(i)


class TokenIds(Mapping):
    def __init__(self, tokens):
        self.tokens = tokens

    def __len__(self):
        return len(self.tokens)

    def __iter__(self):
        return iter(self.tokens)

    def __getitem__(self, token):
        if isinstance(token, str):
            try:
                i = self.tokens.vocabulary.lookup(token)
            except UnicodeEncodeError:
                i = None
            if i is not None:
                return i
        raise KeyError(token)


class MergeRanks(Mapping):
    """Expose the reference's pair keys without retaining a Python tuple for each rank."""

    def __init__(self, table, tokens, ids):
        self.table = table
        self.tokens = tokens
        self.ids = ids

    def __len__(self):
        return len(self.table)

    def __iter__(self):
        return (pair for pair, _ in self.items())

    def items(self):
        for i in range(len(self)):
            left, right, rank = self.table.item(i)
            yield (self.tokens[left], self.tokens[right]), rank

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise KeyError(key)
        left, right = self.ids.get(key[0]), self.ids.get(key[1])
        if left is not None and right is not None:
            rank = self.table.rank(left, right)
            if rank is not None:
                return rank
        raise KeyError(key)


@lru_cache(maxsize=1)
def _qwen_splitter(native):
    # The regex library supplies Unicode categories, including new scripts. Deduplicate
    # pages of 256 characters so the shared table contains no user text or vocabulary.
    pats = [regex.compile(p) for p in (r"[\p{L}\p{M}]+", r"\p{N}+", r"\s+")]
    pages = {}
    index = bytearray()
    for plane in range(17):
        raw = native.unicode_plane(plane)
        table = bytearray(65536)
        for k, pat in enumerate(pats, 1):
            for m in pat.finditer(raw, concurrent=False):
                table[m.start():m.end()] = bytes((k,)) * (m.end() - m.start())
        for i in range(0, len(table), 256):
            page = bytes(table[i:i + 256])
            index.append(pages.setdefault(page, len(pages)))
    return native.QwenSplitter(bytes(index) + b"".join(pages))


class CompactTokenizer(Tokenizer):
    backend = "rust"

    def __init__(self, tokens, raw, types, pre, native, vocab=None):
        alphabet = "".join(BYTE_TO_UNICODE[i] for i in range(256))
        if vocab is not None:
            super().__init__(tokens, [], types, pre, vocab_ids=TokenIds(tokens))
            table = native.Table(vocab, raw, alphabet, vocab.longest)
            if not table.complete:
                raise ValueError("incomplete byte alphabet")
            self.vocabulary = vocab
            self._piece_encoder = partial(table.packed_piece, vocab, [None] * len(vocab))
            self.token_bytes = vocab.token_bytes
        else:
            super().__init__(tokens, [], types, pre)
            table = native.Table(self.ids, raw, alphabet, max(map(len, tokens), default=0))
            if table.complete:
                self._piece_encoder = partial(table.piece, self.ids, self.special_tokens, tuple(self.ids.values()))
        self.ranks = MergeRanks(table, tokens, self.ids)
        self._merge = table.encode
        self._run_plan = table.run_plan
        self._digits = tuple((self.ids[str(i)],) for i in range(10)) if table.complete else None
        self._splitter = _qwen_splitter(native) if pre == "qwen4" else None

    def decode(self, ids, errors="replace"):
        if hasattr(self, "vocabulary") and isinstance(ids, (list, tuple)):
            return self.vocabulary.join(ids).decode("utf-8", errors=errors)
        return super().decode(ids, errors=errors)

    def _split(self, text: str) -> list[str]:
        if self._splitter is not None:
            try:
                # A temporary byte string avoids caching a second UTF-8 image on the prompt.
                return self._splitter(text.encode("utf-8"))
            except UnicodeEncodeError:
                pass  # An isolated surrogate must follow the reference path.
        return super()._split(text)

    def _encode_plain(self, text):
        if self._digits is None or not 512 <= len(text) <= 1 << 20:
            return super()._encode_plain(text)
        plan = self._run_plan(text)
        if plan is None:
            return super()._encode_plain(text)
        out = []
        runs, order, tail = plan
        encode = super()._encode_plain
        blocks = list(self._digits)
        for run in runs:
            # Keep the lookahead before a number, including trailing whitespace.
            # The pattern isolates each ASCII digit, so remove only the sentinel.
            ids = encode(run + "0")
            if ids[-1:] != [self._digits[0][0]]:
                return encode(text)
            ids.pop()
            blocks.append(ids)
        for index in order:
            out.extend(blocks[index])
        if tail:
            out.extend(encode(tail))
        return out

    def _bpe(self, word):
        if isinstance(word, str):
            result = self._merge(word, self.HEAP_MIN)
            if result is not None:
                return list(map(self.tokens.__getitem__, result))
        return super()._bpe(word)


def try_build(tokens, raw, types, pre):
    """Leave validation to the reference implementation if the extension cannot handle this input."""
    try:
        import _basalt_compact_bpe as native
        if native.API_VERSION != 4:
            raise ValueError("unsupported compact BPE version")
        return CompactTokenizer(tokens, raw, types, pre, native)
    except ModuleNotFoundError as e:
        if e.name != "_basalt_compact_bpe":
            print("[server] warning: compact BPE dependency unavailable, using Python", file=sys.stderr)
    except (ImportError, OSError, AttributeError, ValueError, TypeError, OverflowError, RuntimeError) as e:
        print(f"[server] warning: compact BPE unavailable ({type(e).__name__}), using Python", file=sys.stderr)
    return None


def try_packed(files, types, pre):
    """Use one byte store for whole-piece lookup, ranks and decoding if every spelling is reversible."""
    try:
        import _basalt_compact_bpe as native
        if native.API_VERSION != 4 or not hasattr(native, "Vocabulary") or not isinstance(types, list):
            return None
        alphabet = "".join(BYTE_TO_UNICODE[i] for i in range(256))
        vocab = native.Vocabulary(files["vocab.json"], bytes(types), alphabet)
        return CompactTokenizer(Spellings(vocab), files["merges.txt"], types, pre, native, vocab)
    except (ImportError, OSError, AttributeError, ValueError, TypeError, OverflowError, RuntimeError):
        return None
