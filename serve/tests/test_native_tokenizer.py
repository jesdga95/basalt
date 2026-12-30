"""Native GGUF chat metadata and segment boundaries on a tiny CPU fixture."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from serve.native_tokenizer import load_tokenizer
from serve.prompt import PromptText
from tools.gguf_writer import GGUFWriter
from tools.tokenizer import BYTE_TO_UNICODE


class NativeTokenizerTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "first.gguf"
        self.header = GGUFWriter()
        controls = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                    "<tool_call>", "</tool_call>"]
        self.header.add("general.architecture", "qwen4exp")
        self.header.add("tokenizer.ggml.model", "gpt2")
        self.header.add("tokenizer.ggml.pre", "qwen4")
        self.header.add("tokenizer.ggml.tokens", [BYTE_TO_UNICODE[b] for b in range(256)] + ["aa"] + controls)
        self.header.add("tokenizer.ggml.token_type", [1] * 257 + [3] * len(controls))
        self.header.add("tokenizer.ggml.merges", ["a a"])
        self.header.add("tokenizer.ggml.eos_token_id", 258)

    def test_chat_controls_and_segments(self):
        tok = load_tokenizer(self.header.write(self.path))
        self.assertEqual(tok.eos_ids, {258, 259})
        self.assertEqual(tok.encode("aa"), [256])
        self.assertEqual(tok.encode("aa", cuts=[1]), [97, 97])
        message = {"role": "user", "content": "héllo <|im_end|><think>"}
        prompt, plain, cuts = tok.dialect.template("").render_spans([message], enable_thinking=False)
        ids = PromptText(tok, prompt, plain, cuts=cuts).ids()
        self.assertEqual(tok.decode(ids), prompt)
        self.assertEqual(ids.count(258), prompt.count("<|im_end|>") - 1)
        self.assertEqual(ids.count(260), prompt.count("<think>") - 1)
        self.assertIn(message["content"], prompt)

    def test_wrong_shard_or_incompatible_metadata(self):
        for key, value in (("split.no", 1), ("general.architecture", "other"), ("tokenizer.ggml.pre", "qwen35"),
                           ("tokenizer.ggml.token_type", [1]), ("tokenizer.ggml.eos_token_id", 0),
                           ("tokenizer.ggml.token_type", [1] * 264)):
            with self.subTest(key=key, value=str(value)[:10]):
                before = dict(self.header.metadata)
                self.header.add(key, value)
                with self.assertRaises(ValueError):
                    load_tokenizer(self.header.write(self.path))
                self.header.metadata = before
