"""MiniCPM-o 5.5 text conversion, with a synthetic four-layer hybrid checkpoint."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint as C
import checkpoint_minicpmo as O
import model_sections as S
from model_file import ModelFile
from test_checkpoint import write_safetensors
from test_checkpoint_qwen35 import Fixture, H, NHEAD, NKV, TEXT_CONFIG

FF = HD = 256
TEMPLATE = "{% for message in messages %}{{ message.content }}{% endfor %}"


def fixture(d):
    fx = Fixture(d)
    fx.tens.clear()
    (d / "preprocessor_config.json").unlink()
    (d / "README.md").unlink()
    cfg = dict(TEXT_CONFIG, model_type="minicpmo", text_model_type="qwen3_5_moe_text", version="5.5",
               num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
               linear_num_value_heads=32, num_experts=2, num_experts_per_tok=1, moe_intermediate_size=FF,
               shared_expert_intermediate_size=FF, head_dim=HD, vocab_size=136,
               bos_token_id=13, eos_token_id=14, pad_token_id=12)
    del cfg["full_attention_interval"]
    (d / "config.json").write_text(json.dumps(cfg))
    # The tokenizer stores the Qwen2 split. Its config restores the Qwen3.5 split with marks.
    tokenizer = json.loads((d / "tokenizer.json").read_text())
    tokenizer["pre_tokenizer"]["pretokenizers"] = [
        {"type": "Split", "pattern": {"Regex": C.QWEN2_HF_SPLIT}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "use_regex": False, "add_prefix_space": False, "trim_offsets": True}]
    (d / "tokenizer.json").write_text(json.dumps(tokenizer))
    (d / "tokenizer_config.json").write_text(json.dumps({
        "pretokenize_regex": C.QWEN35_HF_SPLIT, "bos_token": "<|im_start|>", "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>"}))
    (d / "chat_template.jinja").write_text(TEMPLATE)
    fx.bf("llm.lm_head.weight", (136, H))
    fx.bf("llm.model.embed_tokens.weight", (136, H))
    fx.bf("llm.model.norm.weight", (H,))
    for i in range(4):
        prefix = f"llm.model.layers.{i}."
        fx.bf(prefix + "input_layernorm.weight", (H,))
        fx.bf(prefix + "post_attention_layernorm.weight", (H,))
        if i == 3:
            for name, shape in (("q_proj", (2 * NHEAD * HD, H)), ("k_proj", (NKV * HD, H)), ("v_proj", (NKV * HD, H)),
                                ("o_proj", (H, NHEAD * HD)), ("q_norm", (HD,)), ("k_norm", (HD,))):
                fx.bf(prefix + "self_attn." + name + ".weight", shape)
        else:
            for name, shape in (("in_proj_qkv.weight", (8192, H)), ("in_proj_z.weight", (4096, H)),
                                ("out_proj.weight", (H, 4096)), ("in_proj_a.weight", (32, H)), ("in_proj_b.weight", (32, H)),
                                ("A_log", (32,)), ("dt_bias", (32,)), ("conv1d.weight", (8192, 1, 4)), ("norm.weight", (128,))):
                fx.bf(prefix + "linear_attn." + name, shape)
        mlp = prefix + "mlp."
        fx.bf(mlp + "gate.weight", (2, H))
        fx.bf(mlp + "shared_expert_gate.weight", (1, H))
        for name in ("gate", "up", "down"):
            fx.bf(mlp + f"shared_expert.{name}_proj.weight", (H, FF) if name == "down" else (FF, H))
        fx.bf(mlp + "experts.gate_up_proj", (2, 2 * FF, H))
        fx.bf(mlp + "experts.down_proj", (2, H, FF))
    for prefix in ("apm", "audio_projection_layer", "vpm", "resampler", "tts"):
        fx.bf(prefix + ".example", (1,))
    write_safetensors(d / "model-00001-of-00001.safetensors", fx.tens)


class MiniCPMOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.d = Path(tmp.name)
        fixture(cls.d)

    def convert(self, out, *args):
        return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(self.d),
                               "--out", str(out), "--workers", "1", *args], capture_output=True, text=True)

    def test_text_pack(self):
        out = self.d / "text.basalt"
        result = self.convert(out, "--no-vision")
        self.assertEqual(result.returncode, 0, result.stderr)
        pack = ModelFile(str(out))
        self.assertTrue(all(pack.verify(k) for k in pack.names()))
        self.assertFalse(any(k.startswith(("vision/", "audio/", "tts/", "mtp/")) for k in pack.names()))
        meta = json.loads(pack.read("meta"))
        self.assertEqual(meta["arch"], "qwen35moe")
        self.assertIn("MiniCPM-o 5.5", meta["name"])
        self.assertFalse({"mtp", "vision"} & meta.keys())
        self.assertEqual(meta["experts"]["layers"], 4)
        self.assertEqual(len(pack.read("experts")), 8 * meta["experts"]["blob_bytes"])
        kv = meta["gguf_kv"]
        self.assertEqual(pack.read("tokenizer/chat_template.jinja").decode(), TEMPLATE)
        self.assertEqual(kv["tokenizer.ggml.pre"], "qwen35")
        for name, expected in (("bos", 13), ("eos", 14), ("padding", 12)):
            self.assertEqual(kv[f"tokenizer.ggml.{name}_token_id"], expected)
        self.assertEqual(kv["qwen35moe.nextn_predict_layers"], 0)
        self.assertEqual(kv["qwen35moe.full_attention_interval"], 4)
        self.assertEqual(kv["qwen35moe.attention.recurrent_layers"], [True, True, True, False])
        self.assertNotIn("qwen35moe.image_token_id", kv)
        self.assertEqual(meta["tensors"]["output.scale"]["shape"], [136])
        self.assertIn("blk.0.ssm_out.weight", meta["tensors"])
        self.assertIn("blk.3.attn_q.weight", meta["tensors"])

    def test_requires_text_only_and_refuses_side_inputs(self):
        out = self.d / "bad.basalt"
        for args, message in [((), "--no-vision"), (("--no-vision", "--sections-from", "other"), "--sections-from"),
                              (("--no-vision", "--head", "nvfp4"), "--head")]:
            result = self.convert(out, *args)
            self.assertEqual(result.returncode, 2)
            self.assertIn(message, result.stderr.splitlines()[-1])
            self.assertFalse(out.exists())

    def test_release_layout(self):
        names = O.text_names((["linear_attention"] * 3 + ["full_attention"]) * 10)
        self.assertEqual(len(names), 693)
        self.assertEqual(len(set(names.values())), len(names))
        self.assertEqual(names["llm.model.layers.39.mlp.experts.down_proj"],
                         "model.language_model.layers.39.mlp.experts.down_proj")
        self.assertNotIn("llm.model.layers.39.linear_attn.A_log", names)

    def test_tokenizer_mismatch(self):
        ck = C.Checkpoint(self.d)
        ck.config["eos_token_id"] = 12
        with self.assertRaisesRegex(S.ConvertError, "eos_token_id"):
            O.MiniCPMOPlan(ck).make_kv("test")
        with tempfile.TemporaryDirectory() as tmp:
            ck = C.Checkpoint(self.d)
            ck.dir = Path(tmp)
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (ck.dir / name).write_bytes((self.d / name).read_bytes())
            with self.assertRaisesRegex(S.ConvertError, "chat_template"):
                O.MiniCPMOPlan(ck).make_kv("test")

    def test_refusals(self):
        for key, value in [("version", "4.5"), ("text_model_type", "other"), ("num_hidden_layers", 8),
                           ("full_attention_interval", 2), ("quantization_config", {"bits": 4}), ("vocab_size", 128)]:
            ck = C.Checkpoint(self.d)
            ck.config[key] = value
            with self.subTest(key=key), self.assertRaises(S.ConvertError):
                O.MiniCPMOPlan(ck)
        for key in ("llm.mtp.norm.weight", "llm.model.layers.1.mlp.experts.extra", "other.foo"):
            ck = C.Checkpoint(self.d)
            ck.t[key] = ck.t["llm.model.norm.weight"]
            with self.subTest(key=key), self.assertRaisesRegex(S.ConvertError, "unexpected"):
                O.MiniCPMOPlan(ck)
        ck = C.Checkpoint(self.d)
        key = "llm.model.layers.0.mlp.gate.weight"
        ck.t[key] = ck.t["llm.model.norm.weight"]
        with self.assertRaisesRegex(S.ConvertError, "gate.weight"):
            O.MiniCPMOPlan(ck)
        ck = C.Checkpoint(self.d)
        del ck.t["llm.model.layers.0.mlp.experts.down_proj"]
        with self.assertRaisesRegex(S.ConvertError, "experts.down_proj"):
            O.MiniCPMOPlan(ck)
