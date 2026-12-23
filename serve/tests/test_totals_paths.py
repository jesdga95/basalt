import math
import unittest
from pathlib import Path

from serve.totals import totals_add_saved, totals_path_for_model, totals_path_of


class TotalsPaths(unittest.TestCase):
    def test_each_model_gets_a_lowercase_file_without_spaces(self):
        base = totals_path_of("", "/m/basalt_config.json")
        # serve/totals.py builds the paths with Path, whose separators follow the platform, so compare through Path too.
        self.assertEqual(totals_path_for_model(base, "Qwen 3.8 FN"), str(Path("/m/basalt_config.totals.qwen3.8fn.json")))
        self.assertEqual(totals_path_for_model(base, "DeepSeek V4.1 Flash"), str(Path("/m/basalt_config.totals.deepseekv4.1flash.json")))
        self.assertEqual(totals_path_for_model(base, "Inkling 2 Mini"), str(Path("/m/basalt_config.totals.inkling2mini.json")))

    def test_a_name_without_ascii_letters_or_digits_keeps_its_own(self):
        for name, slug in (("Квен Макс", "квенмакс"), ("千问", "千问"), ("千.问", "千问"), ("千问３", "千问３")):
            self.assertEqual(totals_path_for_model("/m/c.totals.json", name), str(Path(f"/m/c.totals.{slug}.json")))

    def test_a_name_with_both_keeps_the_ascii_ones_only(self):
        self.assertEqual(totals_path_for_model("/m/c.totals.json", "千问 3.8"), str(Path("/m/c.totals.3.8.json")))

    def test_a_name_with_nothing_to_keep_fails(self):
        for name in (" / ", "..", "\U0001f642"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                totals_path_for_model("/m/c.totals.json", name)

    def test_totals_add_saved_ignores_oversized_saved_integers(self):
        live = {"since": 1000, "requests": 5, "written": 30}
        saved = {"since": -(10**400), "requests": 10**400, "written": 2}
        self.assertEqual(
            totals_add_saved(live, saved),
            {"since": 1000, "requests": 5, "written": 32},
        )

    def test_totals_add_saved_ignores_bool_and_non_finite_values(self):
        base = {"since": 1000, "requests": 5, "prompt": 100, "reused": 20, "written": 30,
                "prompt_ms": 10.0, "decode_ms": 20.0}
        saved = {
            "since": float("-inf"),
            "requests": True,
            "prompt": float("nan"),
            "reused": float("inf"),
            "written": False,
            "prompt_ms": 2.5,
            "decode_ms": float("-inf"),
        }
        out = totals_add_saved(dict(base), saved)
        self.assertEqual(out["since"], 1000)
        self.assertEqual(out["requests"], 5)
        self.assertEqual(out["prompt"], 100)
        self.assertEqual(out["reused"], 20)
        self.assertEqual(out["written"], 30)
        self.assertEqual(out["prompt_ms"], 12.5)
        self.assertEqual(out["decode_ms"], 20.0)
        # bool since is ignored; finite earlier since is applied
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": False})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": float("nan")})["since"], 1000)
        self.assertEqual(totals_add_saved({"since": 1000}, {"since": 500})["since"], 500)
        self.assertTrue(all(math.isfinite(v) for v in out.values()))


if __name__ == "__main__":
    unittest.main()
