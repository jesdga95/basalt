"""The tokenizer's piece memo changes speed, never ids; the files it extracts are the same bytes on every OS.

    python3 -m unittest tools.test_tokenizer
    BASALT_TOKENIZER_DIR=<pack>/tokenizer python3 -m unittest tools.test_tokenizer   # also the real vocabulary
"""
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tokenizer as T  # noqa: E402

CORPUS = [
    "", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "def f(x):\n\treturn x  # comment\n",
    "你好，世界", "مرحبا", "\U0001f600\U0001f680\U0001f1fa\U0001f1f8",
    "é́ combining", "\x00\x01\x7f control", "1234567890", "MixedCASE_and-dashes", "\r\n\r\n",
    "it's we're I'll they'd", "x" * 500,
    "<|im_start|>system\nYou are an agent.<|im_end|>\n<|im_start|>user\nread a.py<|im_end|>\n",
    "<|im_start|>assistant\n<think>\nI should read the file.\n</think>\n<tool_call>\n<function=read>\n"
    "<parameter=path>a.py</parameter>\n</function>\n</tool_call><|im_end|>\n",
    "<tool_response>\n{\"ok\": true, \"lines\": [1, 2, 3]}\n</tool_response>",
    "int main(int argc, char** argv) {\n    for (int i = 0; i < argc; ++i) printf(\"%s\\n\", argv[i]);\n}\n",
]


def synthetic(texts, n_merges=300, extra=("<think>", "</think>", "<tool_call>", "</tool_call>")):
    """A small byte-level BPE trained on `texts`, with CONTROL and USER_DEFINED literals."""
    import regex
    pre = regex.compile(T.QWEN35_PATTERN)
    words = Counter()
    for t in texts:
        for p in pre.findall(t):
            words[tuple("".join(T.BYTE_TO_UNICODE[b] for b in p.encode()))] += 1
    tokens = [T.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, c in words.items():
            for a, b in zip(w, w[1:]):
                pairs[(a, b)] += c
        if not pairs:
            break
        (a, b), _c = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append("%s %s" % (a, b))
        tokens.append(a + b)
        new = {}
        for w, c in words.items():
            out, i = [], 0
            while i < len(w):
                if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(w[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + c
        words = new
    types = [1] * len(tokens)
    for lit, ty in (("<|im_start|>", 3), ("<|im_end|>", 3)) + tuple((e, 4) for e in extra):
        tokens.append(lit)
        types.append(ty)
    return tokens, merges, types


def make(tokens, merges, types, cap=None):
    tk = T.Tokenizer(tokens, merges, types)
    if cap is not None:
        tk.PIECE_CACHE_MAX = cap
    return tk


class PieceMemo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic(CORPUS * 2)
        real = os.environ.get("BASALT_TOKENIZER_DIR")
        cls.real = None
        if real:
            d = Path(real)
            vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
            toks = [None] * len(vocab)
            for t, i in vocab.items():
                toks[i] = t
            cls.real = (toks, (d / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((d / "token_type.json").read_text(encoding="utf-8")))

    def check_identical(self, data):
        plain = make(*data, cap=0)          # a full memo: nothing is remembered
        memo = make(*data)
        for rounds in range(2):             # cold, then warm
            for s in CORPUS + ["".join(CORPUS)]:
                for special in (False, True):
                    self.assertEqual(memo.encode(s, parse_special=special), plain.encode(s, parse_special=special), s[:40])
        self.assertEqual(plain._piece_ids, {})
        self.assertGreater(len(memo._piece_ids), 0)
        for s in CORPUS:
            self.assertEqual(memo.decode(memo.encode(s)), s)

    def test_identical_synthetic(self):
        self.check_identical(self.data)

    def test_identical_real_vocabulary(self):
        if self.real is None:
            self.skipTest("set BASALT_TOKENIZER_DIR to also check the real vocabulary")
        self.check_identical(self.real)

    def test_plain_span_and_resend(self):
        memo, plain = make(*self.data), make(*self.data, cap=0)
        s = "<think>x</think> <tool_call>"
        span = [(0, 7)]
        self.assertEqual(memo.encode(s, plain=span), plain.encode(s, plain=span))
        conv = "".join(CORPUS)
        first = memo.encode(conv, parse_special=True)
        self.assertEqual(memo.encode(conv + "more", parse_special=True)[:len(first) - 1], first[:-1])

    def test_goes_on_from_the_last_encoding(self):
        memo, plain = make(*self.data), make(*self.data)
        plain.KEPT_MIN = 1 << 40                             # never kept
        mark = max(memo.special_tokens, key=len)
        turn = mark + "hello world " * 12
        conv = turn * 40
        n = len(conv)
        memo.encode(conv, parse_special=True).append(-1)     # the caller's list is its own
        for text, plains, cuts in ((conv + turn, (), ()),
                                   (conv[:n // 2] + "x" + conv[n // 2:], (), ()),                     # an edit
                                   (conv[:20 * len(turn) + len(mark) - 1] + "x" + turn, (), ()),      # cut inside a literal
                                   (conv + turn, [(10 * len(turn), 10 * len(turn) + 3)], ()),         # a literal is text now
                                   (conv + turn, (), [5 * len(turn) + len(mark) + 2]), (conv, (), ())):
            self.assertEqual(memo.encode(text, parse_special=True, plain=plains, cuts=cuts),
                             plain.encode(text, parse_special=True, plain=plains, cuts=cuts))
        for k in range(1, 4):
            memo.encode(conv + turn * k, parse_special=True)
        self.assertEqual(len(memo._resume(conv + turn * 4, memo._special_re, [], [])[1]), 43)
        self.assertEqual(sum(e[0].startswith(conv) for e in memo._kept), 1)     # a growing chat holds one place
        for i in range(20):
            memo.encode(str(i) + conv, parse_special=True)
        self.assertEqual(len(memo._kept), memo.KEPT_TEXTS)

    def test_the_longest_shared_start_wins(self):
        memo, plain = make(*self.data), make(*self.data)
        plain.KEPT_MIN = 1 << 30
        mark = max(memo.special_tokens, key=len)
        start = mark + "hello " * 480 + mark + "user " * 10 + mark
        for tag in "ABC":
            memo.encode(start + tag + mark + "result " * 40 + mark, parse_special=True)
        for tag, n in (("A", 4), ("X", 2)):
            text = start + tag + mark + "result " * 40 + mark + "more"
            self.assertEqual(len(memo._resume(text, memo._special_re, [], [])[1]), n)
            self.assertEqual(memo.encode(text, parse_special=True), plain.encode(text, parse_special=True))

    def test_empty_literal_is_not_a_resume_point(self):
        data = synthetic(CORPUS * 2, extra=("",))
        memo, plain = make(*data), make(*data)
        plain.KEPT_MIN = 1 << 30
        text = "z" * 2048
        expected = plain.encode(text)
        self.assertEqual(len(expected), 4097)
        for _ in range(3):
            self.assertEqual(memo.encode(text), expected)

        # A real control token can still be reused alongside the empty literal.
        chat = "<|im_start|>" + text
        for suffix in ("", "more", "edited"):
            self.assertEqual(memo.encode(chat + suffix, parse_special=True),
                             plain.encode(chat + suffix, parse_special=True))
        self.assertEqual(len(memo._resume(chat, memo._special_re, [], [])[1]), 1)

    def test_marks_are_bounded_and_still_used(self):
        mark, memo, plain = "<|im_end|>", make(*self.data), make(*self.data)
        memo.KEPT_MARKS, plain.KEPT_MIN = 128, 1 << 30
        text = ("hello world" + mark) * 1000
        for more in ("", "one more" + mark, "and another"):
            text += more
            self.assertEqual(memo.encode(text, parse_special=True), plain.encode(text, parse_special=True))
            self.assertEqual(len(memo._kept[0][4]), 128)
        self.assertEqual(len(memo._resume(text, memo._special_re, [], [])[1]), 128)
        memo._kept, memo.KEPT_CHARS = (), 1024                      # a text too long to keep collects none
        memo.encode(text, parse_special=True)
        self.assertEqual(memo._kept, ())

    def test_bounded(self):
        memo = make(*self.data, cap=5)
        plain = make(*self.data, cap=0)
        for s in CORPUS:
            self.assertEqual(memo.encode(s), plain.encode(s))
        self.assertLessEqual(len(memo._piece_ids), 5)

    def test_long_runs_do_not_stay_in_the_memo(self):
        memo, plain = make(*self.data), make(*self.data, cap=0)
        for n in range(4096, 4104):
            text = "a" * n
            self.assertEqual(memo.encode(text), plain.encode(text))
        self.assertFalse(any(len(piece) >= 4096 for piece in memo._piece_ids))
        memo.encode("short")
        self.assertTrue(memo._piece_ids)

    def test_keep_only_reusable_prefix_of_a_long_last_turn(self):
        memo, fresh = make(*self.data), make(*self.data)
        fresh.KEPT_MIN = 1 << 60
        head = "<|im_start|>" + "shared prefix " * 180 + "<|im_end|>"
        for suffix in ("x", "y", "x"):
            text = head + "a" * 80 + suffix * 10000
            plain = [(len(head) + 60, len(head) + 100)]
            cuts = [len(head) + 30]
            self.assertEqual(memo.encode(text, True, plain, cuts), fresh.encode(text, True, plain, cuts))
            kept, _, spans, boundaries, marks, ids = memo._kept[0]
            self.assertEqual(kept, text[:len(head) + memo._longest_special])
            self.assertEqual((spans, boundaries), ([], []))
            self.assertEqual(marks[-1], (len(head), len(ids)))
            self.assertEqual(memo._resume(text, memo._special_re, plain, cuts)[0], ids)
        self.assertEqual(len(memo._kept), 1)

    def test_edits_before_a_capped_mark_recheck_spans_and_cuts(self):
        memo, fresh = make(*self.data), make(*self.data)
        memo.KEPT_MARKS, fresh.KEPT_MIN = 4, 1 << 60
        turn = "hello world " * 50 + "<|im_end|>"
        text = turn * 20
        edge = 4 * len(turn)
        for pos in (edge + 1, edge - 10, 5, edge):
            plain = [(pos, pos + 2), (edge + 3000, edge + 3001)]
            cuts = [pos + 1, edge + 2000]
            self.assertEqual(memo.encode(text, True, plain, cuts), fresh.encode(text, True, plain, cuts))
            kept, _, spans, boundaries, marks, ids = memo._kept[0]
            end, count = marks[-1]
            self.assertEqual((len(kept), len(ids)), (end + memo._longest_special, count))
            self.assertEqual(spans, [(a, b) for a, b in plain if a < end])
            self.assertEqual(boundaries, [c for c in cuts if c < end])

    def test_piece_memo_keeps_immutable_ids(self):
        memo = make(*self.data)
        memo.encode("hello world")
        self.assertTrue(memo._piece_ids)
        self.assertTrue(all(isinstance(v, tuple) for v in memo._piece_ids.values()))

    def test_cached_lists_not_aliased(self):
        memo = make(*self.data)
        a = memo.encode("hello world")
        a.append(-1)
        self.assertEqual(memo.encode("hello world")[-1] == -1, False)


class Threads(unittest.TestCase):
    """The server encodes prompts on several threads at once."""

    class Scan:
        """A compiled pattern that notes whether each scan was told to hold the GIL."""

        def __init__(self, pattern, seen):
            self.pattern, self.seen = pattern, seen

        def findall(self, text, concurrent=None):
            self.seen.append(concurrent)
            return self.pattern.findall(text, concurrent=concurrent)

        def finditer(self, text, pos=0, concurrent=None):
            self.seen.append(concurrent)
            return self.pattern.finditer(text, pos, concurrent=concurrent)

    def test_every_scan_holds_the_gil(self):
        tokens, merges, types = synthetic(CORPUS)
        for pre in ("qwen35", "mistral5"):                  # one pattern, and several one after the other
            tk, seen = T.Tokenizer(tokens, merges, types, pre=pre), []
            text = "".join(CORPUS)
            want = tk.encode(text, parse_special=True), tk.encode(text)
            tk._res = [self.Scan(rx, seen) for rx in tk._res]
            tk._special_re, tk._always_re = self.Scan(tk._special_re, seen), self.Scan(tk._always_re, seen)
            self.assertEqual((tk.encode(text, parse_special=True), tk.encode(text)), want)
            self.assertGreater(len(seen), 2)
            self.assertEqual(set(seen), {False}, pre)

    def test_threads_get_the_ids_of_one(self):
        data = synthetic(CORPUS * 2)
        texts = ["".join(CORPUS) + str(i) for i in range(16)]
        want = [make(*data).encode(t, parse_special=True) for t in texts]
        shared = make(*data)                                # they also share one memo
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(list(pool.map(lambda t: shared.encode(t, parse_special=True), texts)), want)


class Extract(unittest.TestCase):
    def test_line_endings(self):
        # the engine splits merges.txt on LF: a CR left at a line's end would name a token outside the vocabulary
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.chat_template": "{{ a }}\n{{ b }}\n"}
        with tempfile.TemporaryDirectory() as d:
            T.extract_metadata(md, d)
            for name in ("merges.txt", "tokenizer.json", "chat_template.jinja"):
                data = (Path(d) / "tokenizer" / name).read_bytes()
                self.assertTrue(b"\n" in data and b"\r" not in data, "%s: lines do not end in LF alone" % name)


class PreTokenizer(unittest.TestCase):
    """The pre-tokenizer a pack names is the one it gets: the wrong regex splits a prompt differently from the
    reference engine, and a round trip of the pieces back to text cannot show that."""

    def make(self, pre):
        tokens, merges, types = synthetic(CORPUS)
        return T.Tokenizer(tokens, merges, types, pre=pre)

    def test_deepseek_names_split_as_joyai(self):
        for pre in ("deepseek3", "deepseek-v3"):
            self.assertEqual(self.make(pre)._split("ALPHA-7942"), self.make("joyai-llm")._split("ALPHA-7942"), pre)
            self.assertEqual(self.make(pre)._split("41"), ["41"], pre)

    def test_glm4_split(self):
        tk = self.make("glm4")
        self.assertTrue(tk.ignore_merges)                                     # llama.cpp gives CHATGLM4 ignore_merges
        self.assertEqual(tk._split("1234567890"), ["123", "456", "789", "0"])   # digit runs of at most three
        self.assertEqual(tk._split("it's here"), ["it", "'s", " here"])         # the contraction stays its own piece
        self.assertEqual(tk._split("  blank  "), [" ", " blank", "  "])         # a space run splits at the word

    def test_glm5_is_the_same_pre_tokenizer(self):
        glm4, glm5 = self.make("glm4"), self.make("glm5")
        self.assertTrue(glm5.ignore_merges)
        for text in CORPUS:
            self.assertEqual(glm4._split(text), glm5._split(text), text[:20])

    def test_a_pack_names_the_pattern_it_split_with(self):
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.ggml.pre": "glm4"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "glm4")
        self.assertEqual(cfg["pre_patterns"], T.GLM4_PATTERNS)
        self.assertIn("CHATGLM4", cfg["pre_pattern_source"])

    def test_tekken_matches_mistral5(self):
        m5, tk = self.make("mistral5"), self.make("tekken")
        self.assertTrue(tk.ignore_merges)
        for text in (*CORPUS, "100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "):
            self.assertEqual(m5._split(text), tk._split(text), text[:20])
        self.assertEqual(tk._split("100.86.208.53"), ["100", ".", "86", ".", "208", ".", "53"])
        self.assertEqual(tk._split("2026-12-19"), ["2", "026", "-", "12", "-", "19"])

    def test_tekken_extract_metadata(self):
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.ggml.pre": "tekken"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "tekken")
        self.assertEqual(cfg["pre_patterns"], T.MISTRAL5_PATTERNS)
        self.assertIn("TEKKEN", cfg["pre_pattern_source"])

    def test_gpt4o_matches_inkling2(self):
        ink, g4o = self.make("inkling2"), self.make("gpt-4o")
        self.assertTrue(g4o.ignore_merges)
        for text in (*CORPUS, "100.86.208.53", "2026-12-19", "1234567890", "it's here", "  blank  "):
            self.assertEqual(ink._split(text), g4o._split(text), text[:20])

    def test_gpt4o_extract_metadata(self):
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.ggml.pre": "gpt-4o"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "gpt-4o")
        self.assertEqual(cfg["pre_patterns"], T.INKLING2_PATTERNS)
        self.assertIn("GPT4O", cfg["pre_pattern_source"])

    def test_ernie55_split(self):
        tk = self.make("ernie55")
        self.assertFalse(tk.ignore_merges)
        cases = [
            ("", []),
            ("7", ["7"]),
            ("123", ["123"]),
            ("1234", ["1", "234"]),
            ("12345", ["12", "345"]),
            ("123456", ["123", "456"]),
            ("1234567", ["1", "234", "567"]),
            ("ERNIE 5.5 has 280000 params", ["ERNIE", " ", "5", ".", "5", " has", " ", "280", "000", " params"]),
            ("Hello世界12345!", ["Hello", "世界", "12", "345", "!"]),
            ("foo.bar", ["foo", ".bar"]),
            ("テスト12345", ["テスト", "12", "345"]),
        ]
        for text, want in cases:
            self.assertEqual(tk._split(text), want, text)

    def test_ernie55_extract_metadata(self):
        tokens, merges, types = synthetic(CORPUS)
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": merges,
              "tokenizer.ggml.token_type": types, "tokenizer.ggml.pre": "ernie55"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "ernie55")
        self.assertEqual(cfg["pre_patterns"], T.ERNIE55_PATTERNS)
        self.assertNotIn("pre_pattern", cfg)
        self.assertIn("ernie55", cfg["pre_pattern_source"])
        self.assertNotIn("QWEN35", cfg["pre_pattern_source"])


class Qwen4PreTokenizer(unittest.TestCase):
    """`qwen4`: Qwen3.5's split with ignore_merges (the checkpoint is tiktoken-encoded). Compared with the `tokenizers` library, the
    reference of the checkpoint's own tokenizer.json, on a vocabulary that holds whole words its merges cannot build."""

    TEXTS = [t for t in CORPUS if "<" not in t and "\x00" not in t] + [
        "The quick brown fox, hello world.", "hello hello  world\n\nHello", "tokenizer tokenization tokenizers", "x = a + b * 2"]

    @classmethod
    def setUpClass(cls):
        tokens, merges, types = synthetic(CORPUS * 2)
        spell = lambda w: "".join(T.BYTE_TO_UNICODE[b] for b in w.encode())
        have = set(tokens)
        for w in (" the", "hello", " hello", " world", "Hello", "tokenizer", " tokenization", "quick", " brown"):
            if spell(w) not in have:
                tokens.append(spell(w))
                types.append(1)
        cls.tokens, cls.merges, cls.types = tokens, merges, types

    def test_the_split_is_qwen35s_and_merges_are_ignored(self):
        q4 = T.Tokenizer(self.tokens, self.merges, self.types, pre="qwen4")
        q35 = T.Tokenizer(self.tokens, self.merges, self.types, pre="qwen35")
        self.assertTrue(q4.ignore_merges and not q35.ignore_merges)
        for s in self.TEXTS:
            self.assertEqual(q4._split(s), q35._split(s), s[:30])
        # a whole-word entry no merge sequence builds is one token under ignore_merges, several without
        self.assertEqual(len(q4.encode("hello")), 1)
        self.assertGreater(len(q35.encode("hello")), 1)

    def test_ids_equal_the_tokenizers_library(self):
        try:
            from tokenizers import Regex, Tokenizer, pre_tokenizers
            from tokenizers.models import BPE
        except ImportError:
            self.skipTest("the tokenizers library is not installed")
        vocab = {t: i for i, t in enumerate(self.tokens)}
        ref = Tokenizer(BPE(vocab=vocab, merges=[tuple(m.split(" ")) for m in self.merges], ignore_merges=True))
        ref.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(T.QWEN35_PATTERN), "isolated"),
                                                     pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        ours = T.Tokenizer(self.tokens, self.merges, self.types, pre="qwen4")
        for s in self.TEXTS:
            self.assertEqual(ours.encode(s), ref.encode(s).ids, s[:30])

    def test_a_pack_names_qwen4(self):
        md = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": self.tokens, "tokenizer.ggml.merges": self.merges,
              "tokenizer.ggml.token_type": self.types, "tokenizer.ggml.pre": "qwen4"}
        with tempfile.TemporaryDirectory() as d:
            cfg = T.extract_metadata(md, d)
        self.assertEqual(cfg["pre"], "qwen4")
        self.assertIn("QWEN35", cfg["pre_pattern_source"])


if __name__ == "__main__":
    unittest.main()
