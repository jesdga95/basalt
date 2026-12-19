"""The decode fixtures are one prompt each, ending where the model starts answering.

    python3 -m unittest tools.test_bench_fixtures
"""
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "data" / "bench"
# DeepSeek-V4.1 chat mode (thinking off): BOS, <User>, the text, <Assistant>, </think>; no end-of-sentence token
DEEPSEEK_BOS, DEEPSEEK_USER, DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END, DEEPSEEK_EOS = 0, 128803, 128804, 128822, 1


def ids(path: Path) -> list[int]:
    lines = [l for l in path.read_text().splitlines() if l.strip()]
    assert len(lines) == 1, f"{path}: one prompt per file"
    return [int(x) for x in lines[0].split(",")]


class Fixtures(unittest.TestCase):
    def test_every_decode_fixture_is_one_prompt_of_token_ids(self):
        for d in [BENCH, *sorted(p for p in BENCH.iterdir() if p.is_dir())]:
            for name in ("conv", "struct", "prose"):
                with self.subTest(dir=d.name, fixture=name):
                    self.assertTrue(all(i >= 0 for i in ids(d / f"{name}.ids")))

    def test_minicpm5_fixtures(self):
        root = BENCH / "minicpm5"
        # BOS and user header, then the assistant generation prompt with thinking disabled.
        start = [0, 130072, 8448, 220]
        end = [130073, 220, 130072, 130071, 220, 8, 130063, 9, 130063]
        before, body, after = (list(map(int, line.split(",")))
                               for line in (root / "prefill.ids").read_text().splitlines())
        self.assertEqual(before, start + [37554, 990])  # Document and newline
        self.assertEqual(len(body), 15459)  # The shared 40,000-character document
        for name in ("conv", "struct", "prose", "prefill"):
            with self.subTest(fixture=name):
                t = before + body + after if name == "prefill" else ids(root / f"{name}.ids")
                self.assertTrue(all(0 <= token < 130560 for token in t))
                self.assertEqual(t[:len(start)], start)
                self.assertEqual(t[-len(end):], end)
                self.assertGreater(len(t), len(start) + len(end))
                self.assertFalse({0, 1, 8, 9, 130072, 130073}.intersection(t[len(start):-len(end)]))

    def test_deepseek_fixtures_end_at_the_generation_header(self):
        for name in ("conv", "struct", "prose"):
            with self.subTest(fixture=name):
                t = ids(BENCH / "deepseek41" / f"{name}.ids")
                self.assertEqual(t[:2], [DEEPSEEK_BOS, DEEPSEEK_USER])
                self.assertEqual(t[-2:], [DEEPSEEK_ASSISTANT, DEEPSEEK_THINK_END])
                self.assertNotIn(DEEPSEEK_EOS, t)


if __name__ == "__main__":
    unittest.main()
