"""Tests of the PR label rules.

    python3 -m pytest tools/test_pr_label_rules.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pr_label_rules as rl  # noqa: E402


def pr(title="", body="", labels=(), updated=None):
    import datetime
    return {
        "title": title,
        "body": body,
        "labels": [{"name": l} for l in labels],
        "updated_at": updated or datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


class Area(unittest.TestCase):
    def test_title_prefix_becomes_the_label(self):
        r = rl.rules_for(pr(title="serve: --health-loading answers 503"), [])
        self.assertEqual(r, {"serve": True})

    def test_unknown_area_is_no_label(self):
        self.assertEqual(rl.rules_for(pr(title="qwen4exp: wire rejection sampling"), []), {})

    def test_area_moves_with_the_title(self):
        # "convert" is already on the PR, so only the stale "serve" comes off; the title names no other area.
        r = rl.rules_for(pr(title="convert: --exl3 takes the pack", labels=["serve", "convert"]), [])
        self.assertEqual(r, {"serve": False})

    def test_area_relabelled(self):
        r = rl.rules_for(pr(title="serve: a fix", labels=["convert"]), [])
        self.assertEqual(r, {"serve": True, "convert": False})

    def test_no_colon_no_label(self):
        self.assertEqual(rl.rules_for(pr(title="Fix Qwen4 tool selection with required tool_choice"), []), {})


class Model(unittest.TestCase):
    def test_files_under_a_model_label_it(self):
        files = ["src/models/qwen4exp/kernels/qsa.cu", "include/basalt/models/qwen4exp/x.hpp"]
        r = rl.rules_for(pr(title="qwen4exp: settle cache_regrow"), files)
        self.assertEqual(r.get("model/qwen4exp"), True)

    def test_model_label_drops_when_files_move(self):
        # the title names no area, and the model label goes because no changed file is under a model
        r = rl.rules_for(pr(title="a fix in the loader", labels=["model/qwen4exp"]), ["src/core/x.cpp"])
        self.assertEqual(r, {"model/qwen4exp": False})

    def test_shared_code_labels_no_model(self):
        self.assertNotIn("model/qwen4exp", rl.rules_for(pr(title="core: x"), ["src/core/x.cpp"]))

    def test_two_models_two_labels(self):
        files = ["src/models/qwen4exp/a.cu", "src/models/deepseek41/b.cu"]
        r = rl.rules_for(pr(), files)
        self.assertEqual(r.get("model/qwen4exp"), True)
        self.assertEqual(r.get("model/deepseek41"), True)


class Windows(unittest.TestCase):
    def test_body_naming_windows_gets_the_label(self):
        r = rl.rules_for(pr(title="qwen4exp: KV over NVMe", body="verified on Windows 11, MSVC 19.44"), [])
        self.assertEqual(r, {"windows": True})

    def test_no_mention_no_label(self):
        r = rl.rules_for(pr(title="x: y", body="Linux only"), [])
        self.assertNotIn("windows", [l for l, v in r.items() if v])


class Stale(unittest.TestCase):
    def test_old_pr_gets_the_label(self):
        r = rl.rules_for(pr(updated="2026-11-01T00:00:00Z"), [], days=14)
        self.assertEqual(r.get("stale-pr"), True)

    def test_fresh_pr_does_not(self):
        r = rl.rules_for(pr(), [], days=14)
        self.assertNotIn("stale-pr", [l for l, v in r.items() if v])

    def test_label_removed_when_it_moves(self):
        import datetime
        recent = datetime.datetime.now(datetime.timezone.utc).isoformat()
        r = rl.rules_for(pr(updated=recent, labels=["stale-pr"]), [], days=14)
        self.assertEqual(r.get("stale-pr"), False)


class Community(unittest.TestCase):
    def test_community_prs_get_nothing_from_these_rules(self):
        r = rl.rules_for(pr(title="community: add a run", body="Windows 11"), ["src/models/qwen4exp/x.cu"])
        self.assertEqual(r, {})


if __name__ == "__main__":
    unittest.main()