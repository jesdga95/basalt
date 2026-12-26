"""Exercise qualification assertions and transcripts against the real scheduler without a device."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer


spec = importlib.util.spec_from_file_location("session_prefix_gpu", Path(__file__).resolve().parents[2] /
                                             "tests/program/session_prefix_gpu.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class SessionPrefixQualification(unittest.TestCase):
    def test_prompt_lengths_exact_shared_boundaries_and_vocabulary_validation(self):
        self.assertEqual(runner.repeat_ids([1, 2, 3], 8), [1, 2, 3, 1, 2, 3, 1, 2])
        prompts = runner.shared_prompts(list(range(8)), 16384)
        self.assertEqual([len(ids) for ids in prompts], [16384 + 512] * 6)
        self.assertTrue(all(ids[:16384] == prompts[0][:16384] for ids in prompts))
        self.assertEqual(len({ids[16384] for ids in prompts}), 6)
        sections = {"meta": json.dumps({"gguf_kv": {"general.architecture": "test"}}),
                    "tokenizer/vocab.json": json.dumps({str(i): i for i in range(8)}),
                    "tokenizer/token_type.json": json.dumps([1] * 7 + [3])}
        model = mock.Mock(read=mock.Mock(side_effect=sections.__getitem__))
        with mock.patch.object(runner, "ModelFile", return_value=model), \
                mock.patch.object(runner, "fixture_ids", return_value="0,1,2,3,4,5,6,7"):
            seed, _ = runner.fixture_seed("pack")
            self.assertEqual(seed, list(range(7)))
        with mock.patch.object(runner, "ModelFile", return_value=model), \
                mock.patch.object(runner, "fixture_ids", return_value="0,999"):
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                runner.fixture_seed("pack")

    def test_exact_wire_comparison_checks_tokens_top_ids_values_and_zero_sign(self):
        row = {"tokens": [7], "logprobs": [{"pick": -0.25, "top": [(7, -0.25), (8, -0.0)]}]}
        self.assertEqual(runner.compare(row, row), {"identical": True, "max_abs_logprob_delta": 0.0})
        other = {"tokens": [7], "logprobs": [{"pick": -0.25, "top": [(7, -0.25), (8, 0.0)]}]}
        self.assertFalse(runner.compare(row, other)["identical"])
        other["logprobs"][0]["top"][1] = (9, -0.0)
        self.assertFalse(runner.compare(row, other)["identical"])
        other["logprobs"][0]["pick"] = -0.5
        self.assertEqual(runner.compare(row, other)["max_abs_logprob_delta"], 0.25)

    def test_mock_completions_without_native_probabilities_cannot_pass_qualification(self):
        engine = MockEngine(ByteTokenizer(), "ok", batch=6)
        engine.close = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "native top-five"):
            runner.run_wave(engine, [[1, 2, 3]])
        engine.close.assert_called_once_with()

    def test_complete_qualification_uses_real_scheduling_and_records_every_protocol_line(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            script = directory / "engine.py"
            script.write_text(FAKE_BATCH, encoding="utf-8")
            real, engines = subprocess.Popen, []

            def factory(label, reference):
                args = ["--max-running", "6", "--ready", "200000", "--slotcache", "--continuous", "--prefix",
                        "--log", str(directory / f"{label}.requests")]
                if not reference:
                    args.append("--reuse")
                engine = runner.RecordedEngine("basalt", args, directory, label)
                engines.append(engine)
                return engine

            report = {}
            try:
                with mock.patch.object(subprocess, "Popen",
                                       lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                    self.assertTrue(runner.qualify(factory, list(range(97, 105)), report), report["failures"])
                self.assertEqual(len(report["cases"]), 21)
                self.assertEqual([case["full_reads"] for case in report["cases"][:7]], [1, 0, 0, 0, 0, 0, 1])
                transcript = [json.loads(line) for line in (directory / "cold.protocol.jsonl").read_text().splitlines()]
                self.assertTrue(any(row["direction"] == "stdin" and row["text"].startswith("PHEAD ") for row in transcript))
                self.assertTrue(any(row["direction"] == "stdout" and row["text"].startswith("PHEAD ") for row in transcript))
                self.assertTrue(any(row["direction"] == "stdout" and row["text"].startswith("P ") for row in transcript))
                self.assertTrue(all(engine.wire.closed for engine in engines))
            finally:
                for engine in engines:
                    engine.close()


if __name__ == "__main__":
    unittest.main()
