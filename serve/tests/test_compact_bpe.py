"""Server tokenizer selection and parity. Build tools/compact_bpe for the native cases."""
import importlib.util
import json
import random
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from serve.server import tokenizer_of
import tokenizer as ref


MODULE = "_basalt_compact_bpe"
TOKENS = ["a", "b", "ab", "aba", "aa", "aaaa", "ba", "abab", "aaaaaaaa"]
MERGES = ["a b", "ab a", "ab ab", "a a", "aa aa", "aaaa aaaa", "b a", "a b"]


def pack(tokens=TOKENS, rules=MERGES, pre="qwen4", newline="\n"):
    return {"vocab.json": json.dumps({s: i for i, s in enumerate(tokens)}).encode(),
            "merges.txt": newline.join(rules).encode(),
            "token_type.json": json.dumps([1] * len(tokens)).encode(),
            "tokenizer.json": json.dumps({"pre": pre}).encode()}


class ReferenceFallback(unittest.TestCase):
    def test_missing_extension_or_wrong_version(self):
        for module in (None, SimpleNamespace(API_VERSION=99), SimpleNamespace(API_VERSION=4)):
            with self.subTest(module=module), patch.dict(sys.modules, {MODULE: module}):
                tk = tokenizer_of(pack())
                self.assertIs(type(tk), ref.Tokenizer)
                self.assertEqual(tk.ranks["a", "b"], 7)

    def test_cannot_load_native_table(self):
        for reason in (ImportError, OSError, RuntimeError, OverflowError):
            def unavailable(*args):
                raise reason("unavailable")
            module = SimpleNamespace(API_VERSION=4, Table=unavailable)
            with self.subTest(reason=reason), patch.dict(sys.modules, {MODULE: module}):
                self.assertIs(type(tokenizer_of(pack())), ref.Tokenizer)

    def test_other_tokenizers_do_not_import_extension(self):
        def forbidden(*args):
            raise AssertionError("unexpected native call")
        with patch.dict(sys.modules, {MODULE: SimpleNamespace(API_VERSION=4, Table=forbidden)}):
            self.assertIs(type(tokenizer_of(pack(pre="qwen35"))), ref.Tokenizer)

    def test_missing_result_and_invalid_rules(self):
        tk = tokenizer_of(pack(tokens=["a", "b"], rules=["a b"]))
        self.assertIs(type(tk), ref.Tokenizer)
        self.assertEqual(tk._bpe("ab"), ["ab"])
        for bad in ("a  b", "a unknown", "missing b", ""):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "merge 1 "):
                tokenizer_of(pack(rules=["a b", bad]))


@unittest.skipUnless(importlib.util.find_spec(MODULE), "build the optional compact BPE module")
class NativeParity(unittest.TestCase):
    def test_rank_zero_duplicates_and_line_endings(self):
        for newline in ("\n", "\r\n"):
            tk = tokenizer_of(pack(newline=newline))
            self.assertEqual(tk.backend, "rust")
            expected = ref.Tokenizer(TOKENS, MERGES)
            self.assertEqual(list(tk.ranks.items()), list(expected.ranks.items()))
            self.assertEqual(dict(tk.ranks), expected.ranks)
            self.assertIsNone(tk.ranks.get(("b", "unknown")))
            tk = tokenizer_of(pack(rules=MERGES[:-1]))
            self.assertEqual(tk.ranks["a", "b"], 0)

    def test_heap_ties_unknown_symbols_and_parallel_long_words(self):
        tk = tokenizer_of(pack())
        self.assertEqual(tk.backend, "rust")
        expected = ref.Tokenizer(TOKENS, MERGES)
        rng = random.Random(545)
        words = ["", "a", "Ω漢字", "a" * 100000, "aababbab" * 3000]
        words += ["".join(rng.choices("ab", k=n)) for n in (63, 64, 65, 4095, 4096, 4097, 8192)]
        answers = [expected._bpe(w) for w in words]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(tk._bpe, words * 3)), answers * 3)

    def test_byte_path_respects_whole_tokens_and_excluded_literals(self):
        tokens = [ref.BYTE_TO_UNICODE[i] for i in range(256)] + ["ab", "abc", "aa", "aaaa", "aaaaaaaa"]
        rules = ["a b", "a a", "aa aa", "aaaa aaaa"]
        # "abc" is an ordinary whole token with no incoming rule. Marking it as
        # CONTROL excludes that shortcut when the text must be read as plain.
        for kind in (1, 3):
            files = pack(tokens, rules)
            types = [1] * len(tokens)
            types[257] = kind
            files["token_type.json"] = json.dumps(types).encode()
            tk = tokenizer_of(files)
            expected = ref.Tokenizer(tokens, rules, types, pre="qwen4")
            self.assertTrue(hasattr(tk, "_piece_encoder"))
            for text in ("abc", "ab", "aa", " é世界\n", "a" * 4095, "a" * 4096, "a" * 4097):
                for special in (True, False):
                    ids = expected.encode(text, special)
                    self.assertEqual(tk.encode(text, special), ids)
                    self.assertEqual(tk.encode(text, special), ids)
            self.assertEqual(tk.decode(tk.encode("abc")), "abc")

    def test_overlapping_pairs(self):
        tokens = ["a", "b", "aa", "ab", "ba", "bb", "aaa", "aab", "aba", "abb", "baa", "bab", "bba", "bbb"]
        rng = random.Random(27)
        for _ in range(32):
            rules = [s[:i] + " " + s[i:] for s in tokens for i in range(1, len(s))]
            rng.shuffle(rules)
            reference = ref.Tokenizer(tokens, rules)
            candidate = tokenizer_of(pack(tokens, rules))
            self.assertEqual(candidate.backend, "rust")
            for n in (16, 64, 97, 513):
                text = "".join(rng.choices("ab", k=n))
                self.assertEqual(candidate._bpe(text), reference._bpe(text))
