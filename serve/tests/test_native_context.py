"""Opt-in sparse QSA retrieval, sustained generation and cache boundary."""
import os
import time
import unittest

import pytest

from serve.models.qwen4 import Qwen4Template
from serve.native_amd import NativeEngine
from serve.native_tokenizer import load_tokenizer


@unittest.skipUnless(os.getenv("ANDESITE_NATIVE_EXE") and os.getenv("ANDESITE_NATIVE_SHARD"),
                     "requires native worker and split GGUF")
class NativeContext(unittest.TestCase):
    def check_retrieval(self, context, steps, repetitions):
        shard = os.environ["ANDESITE_NATIVE_SHARD"]
        tok = load_tokenizer(shard)
        command = [os.environ["ANDESITE_NATIVE_EXE"], "--qwen4-worker"]
        if shaders := os.getenv("ANDESITE_NATIVE_SHADERS"):
            command.append(shaders)
        worker = NativeEngine([*command, shard, str(context)])
        self.addCleanup(worker.close)

        def request(line):
            worker._send(line)
            return worker._receive(480)

        def prompt(ids):
            return request("P " + " ".join(map(str, ids)))

        text = Qwen4Template().render([dict(role="user", content=(
            "The secret word is violet. Remember it.\nBACKGROUND\n"
            f"Repeat the secret word {repetitions} times separated by spaces. Start immediately."
        ))], enable_thinking=False)
        a, b = [tok.encode(s, parse_special=True) for s in text.split("BACKGROUND")]
        filler = tok.encode(" The courtyard was quiet. A breeze stirred the leaves beside the garden wall.\n" * context)
        prompt_cells = context - steps
        ids = a + filler[:prompt_cells - len(a) - len(b)] + b
        self.assertEqual(len(ids), prompt_cells)
        # Leave one unpooled cell at the end of the first request.
        start = time.monotonic()
        self.assertTrue(prompt(ids[:2049]).endswith(" 0"))
        reply = prompt(ids)
        first = time.monotonic()
        self.assertTrue(reply.endswith(" 2049"), reply)
        self.assertEqual(prompt(ids), reply.rsplit(" ", 1)[0] + f" {prompt_cells}")
        tokens = []
        decode = time.monotonic()
        for i in range(steps + 1):
            self.assertTrue(reply.startswith("T "), reply)
            token = int(reply.split()[1])
            tokens.append(token)
            if i < steps:
                reply = request(f"N {token}")
        elapsed = time.monotonic() - decode
        answer = tok.decode(tokens)
        print(f"{context} cells, prefill {prompt_cells / (first - start):.2f} "
              f"decode {steps / elapsed:.2f} tk/s", tokens, repr(answer), flush=True)
        self.assertEqual(request(f"N {token}"), "E context full")
        self.assertTrue(prompt(ids[:5]).endswith(" 0"))
        self.assertEqual(request("R"), "OK")
        worker.proc.stdin.close()
        self.assertEqual(worker.proc.wait(timeout=30), 0)
        self.assertTrue(answer.lower().startswith("violet"), answer)
        self.assertFalse(set(tokens) & tok.eos_ids)

    def test_sparse_retrieval(self):
        self.check_retrieval(4096, 32, 50)

    @pytest.mark.timeout(900)
    def test_8k_retrieval(self):
        self.check_retrieval(8192, 128, 200)
