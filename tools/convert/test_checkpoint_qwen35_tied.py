"""Tests for checkpoint_qwen35.py on a dense checkpoint with a tied output head and 16 GDN value heads (Qwen3.5-0.8B's
and 2B's geometry), on test_checkpoint_qwen35.py's fixtures.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen35_tied.py'"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
import test_checkpoint_qwen35 as T  # noqa: E402
from test_checkpoint import needs_regex, write_safetensors  # noqa: E402

EMBED = "model.language_model.embed_tokens.weight"


def write(d: Path, tied, head: bool, **fixture) -> T.Fixture:
    """The fixture's checkpoint with tie_word_embeddings `tied` in both configs, its lm_head the token embedding's
    values (`head`) or absent."""
    d.mkdir(exist_ok=True)
    fx = T.Fixture(d, **fixture)
    for k in [k for k in fx.tens if k.startswith("lm_head.")]:
        del fx.tens[k]
    if head:
        fx.tens["lm_head.weight"] = fx.tens[EMBED]
    write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
    cfg = json.loads((d / "config.json").read_text())
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = tied
    (d / "config.json").write_text(json.dumps(cfg))
    return fx


class Qwen35CompressedTensors16HeadTest(T.Qwen35CompressedTensorsTest):
    """The compressed-tensors checkpoint with 16 GDN value heads."""

    V_HEADS = 16


@needs_regex
class Qwen35TiedHeadTest(unittest.TestCase):
    def convert(self, t: Path, name: str, *args) -> T.Pack:
        out = t / f"{name}.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(t / name), "--out", str(out),
                            "--workers", "2", "--force", *args], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return T.Pack(out, t)

    def test_tied_head_is_the_token_embedding(self):
        # the same pack tensors as an untied checkpoint whose lm_head holds the embedding's values
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fx = write(t / "tied", True, head=False, ct=True, v_heads=16)
            write(t / "untied", False, head=True, ct=True, v_heads=16)
            for args, kind in (((), "F8_E4M3"), (("--head", "nvfp4"), "NVFP4_PLANES")):
                with self.subTest(head=kind):
                    a, b = self.convert(t, "tied", *args), self.convert(t, "untied", *args)
                    self.assertEqual(a.meta["tensors"]["output.weight"]["type"], kind)
                    self.assertEqual(set(a.meta["tensors"]), set(b.meta["tensors"]))
                    for n in a.meta["tensors"]:
                        self.assertEqual(a.raw(n), b.raw(n), n)
                    self.assertEqual(a.raw("token_embd.weight"), fx.tens[EMBED][2])

    def test_16_value_heads_keep_the_checkpoint_order(self):
        # value head h meets key head h, so the GGUF head order is the checkpoint's
        np.testing.assert_array_equal(S.gdn_block_source(16), np.arange(16))
        L = "model.language_model.layers.0.linear_attn."
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t / "ck").mkdir()
            fx = T.Fixture(t / "ck", v_heads=16)
            p = self.convert(t, "ck")
        self.assertEqual(p.meta["gguf_kv"]["qwen35.ssm.time_step_rank"], 16)
        self.assertEqual(p.meta["gguf_kv"]["qwen35.ssm.inner_size"], 2048)
        for hf, g in (("in_proj_qkv", "attn_qkv"), ("in_proj_z", "attn_gate"), ("out_proj", "ssm_out")):
            self.assertEqual(p.raw(f"blk.0.{g}.weight"), fx.fp8[L + hf + ".weight"][0].tobytes(), g)
        for hf, g in (("in_proj_a", "ssm_alpha"), ("in_proj_b", "ssm_beta")):
            np.testing.assert_array_equal(p.bf16(f"blk.0.{g}.weight"), fx.v[L + hf + ".weight"])


class Qwen35TiedConfigTest(unittest.TestCase):
    """What the plan makes of tie_word_embeddings (headers only, so no conversion runs)."""

    def plan(self, tied, head: bool, edit=None):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            write(d, tied, head, ct=True)
            cfg = json.loads((d / "config.json").read_text())
            if edit:
                edit(cfg)
            (d / "config.json").write_text(json.dumps(cfg))
            return Q.Plan(C.Checkpoint(d))

    def test_the_head_reads_the_embedding(self):
        t = self.plan(True, head=False).tensors
        self.assertEqual((t["output.weight"].src, t["output.weight"].form), (EMBED, "F8Q"))
        self.assertEqual((t["token_embd.weight"].src, t["token_embd.weight"].form), (EMBED, "BF16"))

    def test_no_field_is_an_untied_head(self):
        def drop(cfg):
            del cfg["tie_word_embeddings"], cfg["text_config"]["tie_word_embeddings"]
        self.assertEqual(self.plan(False, head=True, edit=drop).tensors["output.weight"].src, "lm_head.weight")
        with self.assertRaisesRegex(S.ConvertError, r"lacks 1 tensors.*output\.weight"):
            self.plan(False, head=False, edit=drop)

    def test_contradictions_are_refused(self):
        with self.assertRaisesRegex(S.ConvertError, r"tie_word_embeddings is True.*lm_head\.weight"):
            self.plan(True, head=True)
        with self.assertRaisesRegex(S.ConvertError, r"lacks 1 tensors.*output\.weight"):
            self.plan(False, head=False)
        with self.assertRaisesRegex(S.ConvertError, "disagrees"):
            self.plan(True, head=False, edit=lambda c: c.update(tie_word_embeddings=False))
        with self.assertRaisesRegex(S.ConvertError, "expected bool"):
            self.plan("yes", head=False)

    def test_a_packed_head_beside_a_tied_config_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx = T.Fixture(d, ct=True)
            del fx.tens["lm_head.weight"]
            fx.fp4w("lm_head.weight", T.VOCAB, T.H)
            write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)
            cfg = json.loads((d / "config.json").read_text())
            (d / "config.json").write_text(json.dumps(dict(cfg, tie_word_embeddings=True)))
            with self.assertRaisesRegex(S.ConvertError, r"tie_word_embeddings is True.*lm_head\.weight_packed"):
                Q.Plan(C.Checkpoint(d))


if __name__ == "__main__":
    unittest.main()
