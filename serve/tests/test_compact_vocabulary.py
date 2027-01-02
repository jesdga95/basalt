"""Public Qwen4 vocabulary behaviour through the production server factory."""
import json
import random
import unittest

from serve.server import tokenizer_of
import tokenizer as ref

try:
    import _basalt_compact_bpe as native
except ImportError:
    native = None


RULES = ["a b", "a a", "aa aa", "ab ab", "b a", "a b"]
SPECIAL = {"abc": 3, "abcd": 4, "<|im_end|>": 3, "<think>": 4}


def vocabulary(extra=(), *, escaped=False):
    tokens = [ref.BYTE_TO_UNICODE[i] for i in range(256)]
    tokens += ["ab", "aa", "aaaa", "abab", "ba", "baa", *SPECIAL, *(s for s, _ in extra)]
    rng = random.Random(241)
    rng.shuffle(tokens)                      # Byte numbers and token IDs are independent.
    kinds = {**SPECIAL, **dict(extra)}
    types = [kinds.get(s, 1) for s in tokens]
    entries = [(s, i) for i, s in enumerate(tokens)]
    rng.shuffle(entries)                     # JSON insertion order is independent of both.
    files = {"vocab.json": json.dumps(dict(entries), ensure_ascii=escaped).encode(),
             "merges.txt": "\n".join(RULES).encode(),
             "token_type.json": json.dumps(types).encode(),
             "tokenizer.json": b'{"pre":"qwen4"}'}
    return files, ref.Tokenizer(tokens, RULES, types, pre="qwen4")


class VocabularyFallback(unittest.TestCase):
    def test_outside_byte_alphabet_preserves_reference_behaviour(self):
        for kind in (1, 3, 4):
            with self.subTest(kind=kind):
                files, expected = vocabulary([("漢", kind)])
                tk = tokenizer_of(files)
                self.assertIsNone(getattr(tk, "vocabulary", None))
                self.assertEqual(tk.ids.get("漢"), expected.ids["漢"])
                for parse in (True, False):
                    ids = tk.encode("ab漢abc", parse_special=parse)
                    self.assertEqual(ids, expected.encode("ab漢abc", parse_special=parse))
                    self.assertEqual(tk.decode(ids), "ab漢abc")
                if kind in (3, 4):
                    self.assertEqual(tk.token_bytes(tk.ids["漢"]), "漢".encode())
                else:
                    with self.assertRaises(KeyError):
                        tk.token_bytes(tk.ids["漢"])


@unittest.skipUnless(getattr(native, "API_VERSION", None) == 4 and hasattr(native, "Vocabulary"),
                     "build the optional compact vocabulary module")
class PackedVocabulary(unittest.TestCase):
    def load(self, **kwargs):
        files, expected = vocabulary(**kwargs)
        tk = tokenizer_of(files)
        self.assertEqual(tk.backend, "rust")
        self.assertIsNotNone(getattr(tk, "vocabulary", None))
        return tk, expected

    def test_shuffled_keys_byte_values_and_rank_export(self):
        for escaped in (False, True):
            with self.subTest(escaped=escaped):
                tk, expected = self.load(escaped=escaped)
                self.assertEqual(len(tk.ids), len(expected.tokens))
                self.assertEqual(len(tk.tokens), len(expected.tokens))
                for i, name in enumerate(expected.tokens):
                    self.assertEqual(tk.tokens[i], name)
                    self.assertEqual(tk.ids[name], i)
                    self.assertEqual(tk.ids.get(name, -1), i)
                    self.assertEqual(tk.token_bytes(i), expected.token_bytes(i))
                self.assertEqual(dict(tk.ranks.items()), expected.ranks)
                sentinel = object()
                for key in ("", "unknown", "漢", "a\x00b"):
                    self.assertIsNone(tk.ids.get(key))
                    self.assertIs(tk.ids.get(key, sentinel), sentinel)
                    with self.assertRaises(KeyError):
                        tk.ids[key]

    def test_sequence_indexes_slices_and_invalid_ids(self):
        tk, expected = self.load()
        n = len(expected.tokens)
        for i in (0, n - 1, -1, -n):
            self.assertEqual(tk.tokens[i], expected.tokens[i])
        for sl in (slice(None), slice(3, 10), slice(-7, -1), slice(10, 4),
                   slice(None, None, -1), slice(-1, -n, -5), slice(-n - 2, n + 4, 3)):
            self.assertEqual(list(tk.tokens[sl]), expected.tokens[sl])
        with self.assertRaises(ValueError):
            tk.tokens[::0]
        for i in (-n - 1, n):
            with self.assertRaises(IndexError):
                tk.tokens[i]
        for i in (-1, n, -(1 << 100), 1 << 100):
            with self.assertRaises(IndexError):
                tk.token_bytes(i)
            with self.assertRaises(IndexError):
                tk.decode([0, i, 1])

    def test_control_user_defined_and_ordinary_whole_tokens(self):
        tk, expected = self.load()
        self.assertEqual(tk.special_tokens, expected.special_tokens)
        self.assertEqual(tk.encode("baa"), [tk.ids["baa"]])
        for literal, kind in SPECIAL.items():
            for parse in (False, True):
                with self.subTest(literal=literal, parse=parse):
                    whole = tk.encode(literal, parse_special=parse)
                    self.assertEqual(whole, expected.encode(literal, parse_special=parse))
                    self.assertEqual(whole == [tk.ids[literal]], parse or kind == 4)
                    text = literal + literal
                    options = dict(parse_special=parse, plain=[(0, 1)], cuts=[2])
                    self.assertEqual(tk.encode(text, **options), expected.encode(text, **options))
                    self.assertNotIn(tk.ids[literal], tk.encode(literal, parse_special=parse, plain=[(0, 1)]))

    def test_decode_lists_roundtrip_invalid_utf8_and_reuse(self):
        tk, expected = self.load()
        for text in ("", "aabbabab", "abc abcd <think><|im_end|>", " \x00\r\n\t\"\\",
                     "е́ É عربى 漢字 🐋", ("aaaa abcd 123 🚀\n" * 300)):
            for parse in (False, True):
                want = expected.encode(text, parse_special=parse)
                got = tk.encode(text, parse_special=parse)
                self.assertEqual(got, want)
                self.assertEqual(tk.decode(list(got), errors="strict"), text)
                got.append(-1)
                self.assertEqual(tk.encode(text, parse_special=parse), want)
        byte_ids = [expected.ids[ref.BYTE_TO_UNICODE[b]] for b in range(256)]
        for errors in ("replace", "ignore", "backslashreplace"):
            self.assertEqual(tk.decode(byte_ids, errors=errors), expected.decode(byte_ids, errors=errors))
        with self.assertRaises(UnicodeDecodeError):
            tk.decode(byte_ids, errors="strict")
        rocket = [byte_ids[b] for b in "🚀".encode()]
        self.assertEqual(tk.decode(rocket * 1024), "🚀" * 1024)

    def test_dictionary_order_and_invalid_indices_are_checked(self):
        alphabet = "".join(ref.BYTE_TO_UNICODE[i] for i in range(256))
        for raw in (b'{"a":0,"b":0}', b'{"a":0,"a":1}', b'{"a":0}', b'{"a":1,"b":2}',
                    b'{"a":-1,"b":0}', b'{"a":1,"b":0}x', b'{"a":0,"' + b'b' * 257 + b'":1}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                native.Vocabulary(raw, bytes([1, 1]), alphabet)

    def test_repeated_numeric_ids_share_storage_between_calls(self):
        tk, _ = self.load(extra=[("p" * i, 1) for i in range(2, 251)])
        # Ensure this is outside the interpreter's small integer pool.
        i = next(i for i in range(257, len(tk.tokens)) if tk.tokens[i].startswith("p"))
        a = tk._piece_encoder(tk.token_bytes(i))
        b = tk._piece_encoder(tk.token_bytes(i))
        self.assertEqual(a, [i])
        self.assertIs(a[0], b[0])
