"""The Ornith-1.5 checkpoint's reader: which qwen3_5_moe checkpoints go to it, and the name it gives the pack.

checkpoint_ornith.stores_experts_one_by_one decides from the shard index's names, and only the model's own layers decide: a checkpoint
whose next-token block (`mtp.layers.N`) keeps its experts per expert while its layers have them fused is still the
fused kind.  The pack's default name is the model card's title, the name the engine reports for the model.
"""
import json
import tempfile
import types
import unittest
from pathlib import Path

import checkpoint_ornith as O
import model_sections as S


def index_dir(names) -> tempfile.TemporaryDirectory:
    d = tempfile.TemporaryDirectory()
    (Path(d.name) / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {n: "model-00001-of-00001.safetensors" for n in names}}), encoding="utf-8")
    return d


FUSED = ["model.language_model.layers.0.mlp.experts.gate_up_proj", "model.language_model.layers.0.mlp.experts.down_proj"]
PER_EXPERT = ["model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
              "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale"]
MTP_PER_EXPERT = ["mtp.layers.0.mlp.experts.0.gate_proj.weight", "mtp.layers.0.mlp.experts.0.up_proj.weight"]


class OrnithRoute(unittest.TestCase):
    def check(self, names, want):
        with index_dir(names) as d:
            self.assertEqual(O.stores_experts_one_by_one(Path(d)), want)

    def test_per_expert_layers(self):
        self.check(PER_EXPERT + MTP_PER_EXPERT, True)

    def test_per_expert_layers_without_a_language_model_prefix(self):
        self.check(["model.layers.3.mlp.experts.0.gate_proj.weight_scale"], True)

    def test_bf16_layers_one_by_one(self):
        self.check(["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"], False)

    def test_fused_layers(self):
        self.check(FUSED, False)

    def test_fused_layers_with_a_per_expert_next_token_block(self):
        self.check(FUSED + MTP_PER_EXPERT, False)

    def test_no_index(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(O.stores_experts_one_by_one(Path(d)))


class OrnithName(unittest.TestCase):
    def name(self, readme):
        with tempfile.TemporaryDirectory() as d:
            if readme is not None:
                (Path(d) / "README.md").write_text(readme, encoding="utf-8")
            plan = types.SimpleNamespace(ck=types.SimpleNamespace(dir=Path(d)))
            return O.OrnithPlan.default_name(plan)

    def test_the_card_title(self):
        card = "---\nlicense: mit\n---\n\n# Ornith-1.5-35B-A3B\n\nText.\n# reasoning_content holds the trace\n"
        self.assertEqual(self.name(card), "Ornith-1.5-35B-A3B")
        self.assertEqual(self.name("# Ornith-1.5-122B\n"), "Ornith-1.5-122B")

    def test_no_title_needs_a_name(self):
        for card in (None, "# Some other model\n", "## Ornith-1.5-35B-A3B\n"):
            with self.assertRaises(S.ConvertError):
                self.name(card)


if __name__ == "__main__":
    unittest.main()
