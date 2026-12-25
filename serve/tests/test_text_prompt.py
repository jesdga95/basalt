"""The text prompt: the server sends the rendered prompt as GENT bytes and the engine tokenizes it.

A fake engine speaks the protocol: it reads the GENT header, then exactly nbytes, and answers PT, PP, T and DONE.
"""
from __future__ import annotations

import subprocess
import contextlib
import io
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine
from serve.engine.errors import EngineDied
from serve.prompt import PromptText, primed, tokens_known
from serve.util.text import ByteTokenizer

FAKE = r'''
import sys
def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
info = sys.argv[1] if len(sys.argv) > 1 else "1"
say("INFO engine=fake" + (" text_prompt=1" if info == "1" else ""))
say("READY 4096 stop")
rd = sys.stdin.buffer
held = {}
while True:
    head = rd.readline()
    if not head or head.startswith(b"QUIT"):
        break
    f = head.decode().split()
    if f[0] == "PROMPT":
        body = rd.read(int(f[1]))
        held[1] = len(body.decode().split())
        open(sys.argv[2], "ab").write(head + body + b"|")
        say("PROMPT 1 %d" % held[1])
    elif f[0] == "PFREE":
        held.pop(int(f[1]), None)
        open(sys.argv[2], "ab").write(head + b"|")
    elif f[0] == "GENT":
        nbytes = int([w for w in f[2:] if "=" not in w][0])
        body = rd.read(nbytes)
        open(sys.argv[2], "ab").write(head + body + b"|")
        n = len(body.decode("utf-8", "replace").split())
        clip = "clip=1" in f
        room = 4096 - 8 - n
        if n > 4000:
            say("ERR context_overflow prompt=%d max_new=%s context=4096: prompt (%d tokens) + max_new (%s) exceeds the context (4096)" % (n, f[1], n, f[1]))
            continue
        say("PT %d %d" % (n, min(int(f[1]), room) if clip else int(f[1])))
        say("PP %d %d 0 100" % (n, n))
        say("T 7")
        say("DONE 1 %d 1.0 1.0 stop" % n)
    elif f[0] == "GEN":
        open(sys.argv[2], "ab").write(head + b"|")
        say("T 8")
        n = held[int(f[-1][1:])] if f[-1].startswith("#") else 1
        say("DONE 1 %d 1.0 1.0 stop" % n)
'''


class TextPrompt(unittest.TestCase):
    def test_context_alias_counts_in_the_engine_and_clips_before_decode(self):
        tok = ByteTokenizer()
        prompt = PromptText(tok, "one two", clip=True, context=16)
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d)
            with mock.patch.object(tok, "encode", side_effect=AssertionError("Python tokenization")):
                self.assertEqual([t for t in engine.generate(prompt, 100, {}, threading.Event()) if t is not None], [8])
            self.assertEqual((prompt.n, prompt.max_new), (2, 6))
            engine.close()
            self.assertIn(b"GEN 6 clip=1 #1", seen.read_bytes())
            self.assertIn(b"PFREE 1", seen.read_bytes())

    def test_context_alias_rejects_overflow_and_releases_the_held_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d)
            prompt = PromptText(ByteTokenizer(), "one two", context=16)
            with self.assertRaisesRegex(ValueError, "context \\(16\\)"):
                list(engine.generate(prompt, 100, {}, threading.Event()))
            engine.close()
            self.assertNotIn(b"GEN ", seen.read_bytes())
            self.assertIn(b"PFREE 1", seen.read_bytes())

    def test_context_alias_cancelled_before_decode_releases_the_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d)
            gen = engine.generate(PromptText(ByteTokenizer(), "one", context=32), 8, {}, threading.Event())
            self.assertIsNone(next(gen))
            gen.close()
            engine.close()
            self.assertNotIn(b"GEN ", seen.read_bytes())
            self.assertIn(b"PFREE 1", seen.read_bytes())

    def test_context_alias_never_decodes_a_handle_from_a_previous_engine(self):
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d)
            gen = engine.generate(PromptText(ByteTokenizer(), "one", context=32), 8, {}, threading.Event())
            self.assertIsNone(next(gen))
            engine.gen += 1
            with self.assertRaises(EngineDied):
                list(gen)
            self.assertEqual(engine.prompt_permits, {})
            engine.close()
            self.assertNotIn(b"GEN ", seen.read_bytes())
            self.assertNotIn(b"PFREE ", seen.read_bytes())

    def engine(self, d: str, text_prompt: bool = True) -> tuple[ProcessEngine, Path]:
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE, encoding="utf-8")
        seen = Path(d) / "seen.bin"
        real = subprocess.Popen
        with mock.patch.object(subprocess, "Popen", lambda cmd, **kw: real(
                [sys.executable, str(script), "1" if text_prompt else "0", str(seen), *cmd[1:]], **kw)):
            engine = ProcessEngine("basalt", [])
        self.addCleanup(engine.close)
        return engine, seen

    def test_the_engine_gets_the_text_with_its_byte_count_and_plain_spans(self):
        tok = ByteTokenizer()
        text = "héllo <think> world\n<|im_end|>"
        start = text.index("<think>")
        prompt = PromptText(tok, text, [(start, start + 7)], clip=True)
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d)
            self.assertEqual(engine.info.get("text_prompt"), 1)
            got = list(engine.generate(prompt, 100, {}, threading.Event()))
            self.assertEqual([t for t in got if t is not None], [7])
            raw = seen.read_bytes()
        nbytes = len(text.encode())
        a = len("héllo ".encode())
        self.assertEqual(raw, f"GENT 100 clip=1 {nbytes} plain={a}:{a + 7}\n".encode() + text.encode() + b"|")
        self.assertEqual((prompt.n, prompt.max_new), (4, 100))
        self.assertTrue(tokens_known(prompt))

    def test_clip_cuts_the_cap_to_the_room_and_the_server_never_sends_ids(self):
        prompt = PromptText(ByteTokenizer(), "a b c", clip=True)
        prompt.asked_max_new = 100000
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            engine, _ = self.engine(d)
            with contextlib.redirect_stdout(out):
                list(engine.generate(prompt, 100000, {}, threading.Event()))
        self.assertEqual(prompt.max_new, 4096 - 8 - 3)
        self.assertEqual(out.getvalue().count("shortened to"), 1)
        self.assertIn("max_tokens 100000 shortened to 4085", out.getvalue())

    def test_an_overflow_comes_back_in_the_servers_words(self):
        prompt = PromptText(ByteTokenizer(), " ".join(["w"] * 4001))
        with tempfile.TemporaryDirectory() as d:
            engine, _ = self.engine(d)
            with self.assertRaises(ValueError) as cm:
                list(engine.generate(prompt, 16, {}, threading.Event()))
        self.assertIn("request exceeds the context window", str(cm.exception))
        self.assertIn("prompt (4001 tokens) + max tokens (16)", str(cm.exception))

    def test_an_engine_that_takes_only_ids_gets_a_GEN_from_the_same_prompt(self):
        prompt = PromptText(ByteTokenizer(), "hi", clip=True)
        with tempfile.TemporaryDirectory() as d:
            engine, seen = self.engine(d, text_prompt=False)
            list(engine.generate(prompt, 100000, {}, threading.Event()))
            raw = seen.read_bytes()
        self.assertEqual(raw, b"GEN 4086 " + b"104,105\n|")
        self.assertEqual(prompt.n, 2)

    def test_ids_and_the_forced_opening_are_tokenized_like_the_id_path(self):
        tok = ByteTokenizer()
        body, tail = "x<|im_start|>y", "<|im_end|>z"
        prompt = PromptText(tok, body + tail, [], tail)
        self.assertEqual(prompt.ids(), tok.encode(body, parse_special=True) + tok.encode(tail, parse_special=True))
        self.assertEqual(prompt + [1], prompt.ids() + [1])
        self.assertEqual(len(prompt), len(prompt.ids()))

    def test_primed_waits_for_the_count_and_replays_what_it_read(self):
        prompt = PromptText(ByteTokenizer(), "hi")

        def events():
            yield "role"
            yield None
            prompt.set_counted(2, 10)
            yield None
            yield "late"
        items = list(primed(events(), prompt))
        self.assertEqual(items, ["role", None, None, "late"])

        def failing():
            yield "role"
            raise ValueError("over the context")
        with self.assertRaises(ValueError):
            primed(failing(), PromptText(ByteTokenizer(), "hi"))
        self.assertIs(primed(iter(()), [1, 2]).__class__, iter(()).__class__)

    def test_byte_spans_handles_ascii_non_ascii_unsorted_overlapping_and_edge_indices(self):
        tok = ByteTokenizer()
        self.assertEqual(PromptText(tok, "hello", []).byte_spans(), [])
        cases = [
            ("plain ascii <think> and </think> text",
             [(12, 19), (24, 32), (0, 0), (19, 12), (10, 26), (-4, 100), (-100, -1), (32, 24)]),
            ("héllo 你好 🚀 <think> wörld </think> 終わり",
             [(18, 11), (0, 1), (11, 18), (6, 12), (25, 33), (25, 33), (10, 10), (-5, 200), (-999, 3), (34, 37)]),
            ("🚀" * 20, [(15, 20), (0, 5), (3, 12), (10, 10), (-3, -1)]),
        ]
        for body, plain in cases:
            with self.subTest(body=body[:20]):
                expected = [(len(body[:a].encode("utf-8")), len(body[:b].encode("utf-8"))) for a, b in plain]
                self.assertEqual(PromptText(tok, body, plain).byte_spans(), expected)


if __name__ == "__main__":
    unittest.main()
