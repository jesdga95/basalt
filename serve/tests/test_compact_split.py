"""Qwen4's compact splitter against the installed regex library."""
import importlib.util
import itertools
import json
import random
import unittest

from serve.server import tokenizer_of
import tokenizer as ref
from serve.tests.test_compact_bpe import MODULE, pack


@unittest.skipUnless(importlib.util.find_spec(MODULE), "build the optional compact BPE module")
class CompactSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokens = [ref.BYTE_TO_UNICODE[i] for i in range(256)] + ["ab", "aa", "aaaa", "abc", "<|end|>"]
        rules = ["a b", "a a", "aa aa", "ab c"]
        types = [1] * (len(tokens) - 1) + [3]
        files = pack(tokens, rules)
        files["token_type.json"] = json.dumps(types).encode()
        cls.actual = tokenizer_of(files)
        cls.expected = ref.Tokenizer(tokens, rules, types, pre="qwen4")

    def compare(self, text):
        pieces = self.actual._split(text)
        self.assertEqual(pieces, self.expected._split(text))
        self.assertEqual("".join(pieces), text)

    def test_every_scalar(self):
        self.assertIsNotNone(self.actual._splitter)
        for start in range(0, 0x110000, 4096):
            text = "".join(chr(i) for i in range(start, start + 4096) if not 0xD800 <= i < 0xE000)
            self.compare(text)
            self.compare(" ".join(text))

    def test_lookahead_and_leading_marks(self):
        for text in ("", "a\ud800b", "\udfff", "  ", "  3", "\n\r \n \t  !!", "a\u0300?\u0300",
                     "\u0300\u0301\u0300", "'s'S't'T're'rE'vE'VE'm'M'll'lL'd'D", "\x00\u200d💬\ufe0f",
                     " " * 8192 + "!\r\n" + "\t" * 8192 + "a"):
            self.compare(text)
        for seq in itertools.product("a'再\u0301!9\t \r\n\u00a0", repeat=4):
            self.compare("".join(seq))

    def test_ids_across_cuts_and_specials(self):
        rng = random.Random(545)
        for _ in range(400):
            alphabet = ["abc", "aa", "a", "b", "¤", "'rE", "!", " ", "\r\n", "\t", "<|end|>",
                        "ёж", "ام", "字", "\u0300", "🙂", "\x00", "\u0378", "\U0010ffff"]
            text = "".join(rng.choices(alphabet, k=80))
            cuts = rng.sample(range(1, len(text)), 5)
            plain = [(15, 50)]
            self.compare(text)
            for special in (True, False):
                self.assertEqual(self.actual.encode(text, special, plain, cuts),
                                 self.expected.encode(text, special, plain, cuts))

    def test_numeric_fields_preserve_whitespace_and_boundaries(self):
        for suffix in ("  ", "\t ", "\n", "\r\n ", "\t\n  ", "’", "'re", "Ω", "ᄀ", "🥝", "a\u0300", ""):
            for salt in (0, 3):
                text = "".join(f"ab {i + salt}\tСобытие {suffix}{(i+salt) % 17} <t>" for i in range(95))
                with self.subTest(suffix=suffix, salt=salt):
                    self.assertIsNotNone(self.actual._run_plan(text))
                    self.assertEqual(self.actual.encode(text), self.expected.encode(text))
                    wrapped = text + "<|end|>" + text + "99"
                    for special in (True, False):
                        self.assertEqual(self.actual.encode(wrapped, special, cuts=[31, 783]),
                                         self.expected.encode(wrapped, special, cuts=[31, 783]))

    def test_large_and_unique_runs(self):
        for text in ("א" * 17000, "a 1" * 7000, "9" * 68000, "   🐿 " * 9200):
            self.compare(text)
        self.assertIsNone(self.actual._run_plan("a" * 512))
        self.assertIsNone(self.actual._run_plan("9" * 68000))
        self.assertIsNone(self.actual._run_plan("".join(chr(0x410+i) + "0" for i in range(650))))
        for text in ("a 1" * 7000, "9" * 68000):
            self.assertEqual(self.actual.encode(text), self.expected.encode(text))

    def test_invalid_unicode_tables_and_bytes(self):
        import _basalt_compact_bpe as native
        for table in (b"", b"\xff" * 0x2000, b"\0" * 0x1100 + b"\4" * 256):
            with self.assertRaises(ValueError):
                native.QwenSplitter(table)
        with self.assertRaises(ValueError):
            self.actual._splitter(b"\xff")
