"""The tokenizer of a tiktoken-encoded checkpoint (Qwen4: tiktoken.model, no tokenizer.json) as checkpoint.tokenizer_kv builds
it, against tiktoken's own algorithm: a synthetic vocabulary whose ranks do not follow the merge structure (a part of an entry
can rank above the entry), and, given the real checkpoint (BASALT_QWEN4_DIR), golden ids made with tokenization_qwen4.py.

    python3 -m unittest discover -s tools/convert -p 'test_tiktoken_tokenizer.py'
    BASALT_QWEN4_DIR=<checkpoint dir> python3 -m unittest discover -s tools/convert -p 'test_tiktoken_tokenizer.py'
"""
import base64
import json
import os
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import tiktoken_tokenizer as TT  # noqa: E402

try:
    import regex
    import tokenizer as T  # noqa: E402
except ImportError:      # the Python tokenizer needs the regex package
    regex = T = None

SPLIT = C.QWEN35_HF_SPLIT
SPECIALS = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<|fim_prefix|>": 5}
TEXT = ("the quick brown fox jumps over the lazy dog, 1234567890 times. def f(x):\n    return x  # comment\n\n"
        "Привет мир 你好世界 こんにちは  café naïve ünïcode \U0001f600\U0001f680 it's we'll they'd "
        "<think>reason</think> <|im_start|>user\r\nhi<|im_end|>\n\n\n   tabs\t\tand   spaces   \n")


def synthetic_ranks(seed: int = 3, entries: int = 1500) -> dict[bytes, int]:
    """The 256 bytes first, then substrings of TEXT in a random order: most entries have a split into entries, and either
    part may rank above the entry."""
    rng = random.Random(seed)
    raw = TEXT.encode()
    subs = set()
    while len(subs) < entries:
        i = rng.randrange(len(raw) - 1)
        sub = raw[i:i + rng.choice((2, 2, 3, 4, 5, 6, 8))]
        if sub.decode("utf-8", "replace") not in SPECIALS:     # a special's literal is no entry
            subs.add(sub)
    order = sorted(subs)
    rng.shuffle(order)
    return {t: r for r, t in enumerate([bytes([b]) for b in range(256)] + order)}


def write_checkpoint(d: Path, ranks: dict[bytes, int], split=SPLIT) -> types.SimpleNamespace:
    base = len(ranks)
    (d / "tiktoken.model").write_bytes(b"".join(base64.b64encode(t) + b" %d\n" % r for t, r in ranks.items()))
    added = {str(base + i): {"content": name, "special": name != "<|fim_prefix|>"} for name, i in SPECIALS.items()}
    cfg = {"added_tokens_decoder": added, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None,
           "add_bos_token": False, "pretokenize_regex": split}
    (d / "tokenizer_config.json").write_text(json.dumps(cfg))
    (d / "generation_config.json").write_text(json.dumps({"bos_token_id": base}))
    return types.SimpleNamespace(dir=d, text={"vocab_size": base + 12})


def tiktoken_encode(ranks, specials, text: str, allow_special: bool) -> list[int]:
    """tiktoken's encode: split on the split regex, a piece that is an entry is that token, else the lowest-ranked adjacent pair
    whose concatenation is an entry merges first (leftmost on a tie); special literals only when allowed."""
    rx = regex.compile(SPLIT)
    lit = regex.compile("|".join(regex.escape(s) for s in specials)) if allow_special else None
    out, pos = [], 0
    chunks = []
    if lit:
        for m in lit.finditer(text):
            chunks.append((text[pos:m.start()], None))
            chunks.append((None, specials[m.group(0)]))
            pos = m.end()
    chunks.append((text[pos:], None))
    for plain, special in chunks:
        if special is not None:
            out.append(special)
            continue
        for piece in rx.findall(plain):
            raw = piece.encode()
            if raw in ranks:
                out.append(ranks[raw])
                continue
            parts = [bytes([b]) for b in raw]
            while len(parts) > 1:
                best = min(((ranks.get(parts[i] + parts[i + 1], 1 << 60), i) for i in range(len(parts) - 1)))
                if best[0] == 1 << 60:
                    break
                parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]
            out.extend(ranks[p] for p in parts)
    return out


def corpus(seed: int = 11, n: int = 400) -> list[str]:
    rng = random.Random(seed)
    frags = TEXT.split(" ") + [" ", "  ", "\n", "\n\n", "\t", "\r\n", "1", "23", "'s", "!", "...", "é", "́", "😀", "<think>",
                               "<|im_end|>", "<|im_start|", "<|fim_prefix|>"]
    return [TEXT, "", " ", "\n\n\n", "x" * 300] + ["".join(rng.choice(frags) + rng.choice(("", " ", " ")) for _ in range(rng.choice((3, 20, 120))))
                                                    for _ in range(n)]


@unittest.skipIf(T is None, "the regex package is missing")
class SyntheticTiktokenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ranks = synthetic_ranks()
        cls.base = len(cls.ranks)
        cls.ck = write_checkpoint(Path(cls.tmp.name), cls.ranks)
        cls.kv = C.tokenizer_kv(cls.ck)
        cls.tk = T.Tokenizer(cls.kv["tokenizer.ggml.tokens"], cls.kv["tokenizer.ggml.merges"], cls.kv["tokenizer.ggml.token_type"],
                             cls.kv["tokenizer.ggml.pre"])
        cls.specials = {name: cls.base + i for name, i in SPECIALS.items()}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_metadata(self):
        kv = self.kv
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen4")
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), self.base + 12)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], self.specials["<|im_end|>"])
        self.assertEqual(kv["tokenizer.ggml.padding_token_id"], self.specials["<|endoftext|>"])
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"], self.base)
        self.assertFalse(kv["tokenizer.ggml.add_bos_token"])
        types_ = kv["tokenizer.ggml.token_type"]
        self.assertEqual(set(types_[:self.base]), {C.NORMAL})
        # every id past the entries is a control token: the named ones, and the reserved slots under tokenization_qwen4.py's names
        self.assertEqual(set(types_[self.base:]), {C.CONTROL})
        for name, i in self.specials.items():
            self.assertEqual(kv["tokenizer.ggml.tokens"][i], name)
        self.assertEqual(kv["tokenizer.ggml.tokens"][self.base + 6], f"<|reserved_token_{self.base + 6}|>")

    def test_merges_hold_every_split(self):
        merges = set(self.kv["tokenizer.ggml.merges"])
        inverted = 0
        for tok, r in self.ranks.items():
            for i in range(1, len(tok)):
                a, b = tok[:i], tok[i:]
                if a in self.ranks and b in self.ranks:
                    self.assertIn(f"{TT.spell(a)} {TT.spell(b)}", merges)
                    inverted += max(self.ranks[a], self.ranks[b]) > r
        self.assertGreater(inverted, 0, "the fixture must have a part ranking above its entry")

    def test_ids_equal_tiktoken(self):
        compared = 0
        for text in corpus():
            for allow in (False, True):
                want = tiktoken_encode(self.ranks, self.specials, text, allow)
                got = self.tk.encode(text, parse_special=allow)
                self.assertEqual(got, want, (text[:80], allow))
                self.assertEqual(self.tk.decode(got), text)
                compared += len(want)
        self.assertGreater(compared, 10000)

    def test_a_split_per_entry_is_not_enough(self):
        """The lowest-ranked split of each entry only (what a Hugging Face tokenizer.json of a tiktoken vocabulary can carry)
        tokenizes differently from tiktoken on this vocabulary; the merge list built here does not."""
        one = []
        for tok, r in sorted(self.ranks.items(), key=lambda kv: kv[1]):
            splits = [(tok[:i], tok[i:]) for i in range(1, len(tok)) if tok[:i] in self.ranks and tok[i:] in self.ranks]
            if splits:
                a, b = min(splits, key=lambda p: (max(self.ranks[p[0]], self.ranks[p[1]]), self.ranks[p[0]], self.ranks[p[1]]))
                one.append(f"{TT.spell(a)} {TT.spell(b)}")
        reduced = T.Tokenizer(self.kv["tokenizer.ggml.tokens"], one, self.kv["tokenizer.ggml.token_type"], "qwen4")
        texts = corpus()
        self.assertTrue(any(reduced.encode(t) != self.tk.encode(t) for t in texts))

    def test_wrong_split_regex_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            ck = write_checkpoint(Path(tmp), self.ranks, split=r"\s+")
            with self.assertRaises(C.S.ConvertError):
                C.tokenizer_kv(ck)

    def test_ranks_must_be_the_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            ranks = dict(self.ranks)
            ranks[b"zz"] = 5000
            write_checkpoint(Path(tmp), ranks)
            with self.assertRaises(C.S.ConvertError):
                TT.read_ranks(Path(tmp) / "tiktoken.model")

    def test_a_line_that_is_not_base64_and_a_rank_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (b"!!notbase64 3\n", b"YQ== three\n", b"YQ==\n"):
                (Path(tmp) / "tiktoken.model").write_bytes(bad)
                with self.assertRaises(C.S.ConvertError) as cm:
                    TT.read_ranks(Path(tmp) / "tiktoken.model")
                self.assertIn("not a `base64-token rank` line", str(cm.exception))


GOLDEN = HERE / "testdata" / "qwen4_tokenizer_golden.json"


@unittest.skipUnless(T is not None and os.environ.get("BASALT_QWEN4_DIR"), "needs BASALT_QWEN4_DIR (the Qwen4 checkpoint's tokenizer files) and regex")
class RealVocabularyTest(unittest.TestCase):
    """Ids made with tokenization_qwen4.py (tiktoken, allowed_special='all' or disallowed_special=()) for the golden file's
    segments; the first case is the checkpoint README's chat encoding, whose ids the README prints."""

    def test_golden_ids(self):
        d = Path(os.environ["BASALT_QWEN4_DIR"])
        cfg = json.loads((d / "config.json").read_text())
        ck = types.SimpleNamespace(dir=d, text=cfg.get("text_config", cfg))
        kv = C.tokenizer_kv(ck)
        tk = T.Tokenizer(kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.merges"], kv["tokenizer.ggml.token_type"], kv["tokenizer.ggml.pre"])
        for c in json.loads(GOLDEN.read_text()):
            got = [i for text, special in c["segments"] for i in tk.encode(text, parse_special=special)]   # a segment at a time, as the encoder does
            self.assertEqual(got, c["ids"], c["segments"][0][0][:60])
            self.assertEqual(tk.decode(got), "".join(t for t, _ in c["segments"]))


if __name__ == "__main__":
    unittest.main()
