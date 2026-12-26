"""CPU checks for the bilingual long-context probe."""
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_extraction as probe


def count(text):
    return len(re.findall(r"[A-Za-zÀ-ÿ]+|[^\s]", text))


class Extraction(unittest.TestCase):
    def test_bulletin(self):
        reference = None
        for lang in ("en", "pt-BR"):
            for target in (4096, 32768):
                text, size, expected = probe.bulletin(count, target, lang, 3)
                self.assertEqual(count(text), size)
                self.assertLessEqual(abs(size - target), 100)
                self.assertEqual(len(expected), 5)
                self.assertEqual(list(expected.values()).count(None), 1)
                if reference is None:
                    reference = expected
                self.assertEqual(expected, reference)
                records, question = text.split("\n\n")
                for code, pair in expected.items():
                    lines = [s for s in records.splitlines() if code in s]
                    self.assertEqual(question.count(code), 1)
                    self.assertEqual(sum("2024." in s for s in lines), 1)
                    self.assertEqual(sum("2026." in s for s in lines), 1)
                    present = [s for s in lines if "2025." in s]
                    self.assertEqual(len(present), int(pair is not None))
                    if pair:
                        self.assertIn(pair[0], present[0])
                        self.assertEqual(re.findall(r"\d+", present[0])[-1], str(pair[1]))
                        self.assertNotIn(pair[0], question)
                        self.assertNotIn(str(pair[1]), question)

    def test_fields(self):
        ref = {"AB-001": ["123.456", 987654], "CD-002": None}
        self.assertFalse(probe.mistakes(json.dumps(ref), ref))
        for value, reason in ((["123.457", 987654], ["article"]), (["123.456", 1000000], ["approved"]),
                              (None, "null for present grant")):
            got = probe.mistakes(json.dumps({**ref, "AB-001": value}), ref)
            self.assertEqual(got, {"AB-001": reason})
        got = probe.mistakes('{"Ab-001": null, "CD-002": ["001.123", 123456]}', ref)
        self.assertEqual(got, {"AB-001": "missing key", "Ab-001": "unexpected key", "CD-002": "invented grant"})

    def test_format(self):
        ref = {"AB-001": ["001.020", 1]}
        exact = json.dumps(ref)
        for text in ("", "[" + exact + "]", "```json\n" + exact + "\n```", exact + " extra",
                     exact[:-1] + ', "AB-001": ["001.020", 1]}'):
            self.assertIn("response", probe.mistakes(text, ref))
        self.assertIn("expected", probe.mistakes('{"AB-001": {}}', {"AB-001": None})["AB-001"])
        for value in ({"article": "001.020", "approved": 1}, ["001.020", True], ["001.020", 1.0]):
            self.assertIn("expected", probe.mistakes(json.dumps({"AB-001": value}), ref)["AB-001"])

    def test_server_counts_and_length_stop(self):
        def post(path, **args):
            if path == "/tokenize":
                self.assertFalse(args["parse_special"])
                return {"tokens": range(count(args["content"]))}
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(args["temperature"], 0)
            self.assertEqual(args["reasoning_effort"], "none")
            n = count(args["messages"][0]["content"])
            return {"model": "test", "choices": [{"message": {"content": "{"}, "finish_reason": "length"}],
                    "usage": {"prompt_tokens": n + 10, "prompt_tokens_details": {"cached_tokens": 3}}}

        row = probe.probe(post, 4096, "en", 3)
        self.assertEqual(row["prompt_tokens"], row["tokens"] + 10)
        self.assertEqual(row["cached_tokens"], 3)
        self.assertEqual(row["errors"], {"finish": "length"})
