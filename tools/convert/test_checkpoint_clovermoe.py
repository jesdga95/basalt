"""Tests for checkpoint_clovermoe.py (convert.py --checkpoint DIR) on a tiny synthetic clover_moe checkpoint: a GDN and an
attention layer at the real GDN head geometry with narrow matrices, two experts a layer, and the block-diffusion draft
tensors in files of their own; and on the same checkpoint without those files.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_clovermoe.py'"""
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
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex, write_safetensors  # noqa: E402

H, FF, VOCAB, HEAD_DIM = 256, 64, 128, 64
KH, VH, S = 16, 32, 128
QK, QKV, VALUE = 2 * KH * S, 2 * KH * S + VH * S, VH * S
GDN, DRAFT = "model.layers.0.linear_attn.", ("conv_right_weight", "bd_softmax_logit_scale", "bd_softmax_history_bias", "bd_softmax_history_c")
HEADS = np.array([2 * (h % KH) + h // KH for h in range(VH)])   # the pack's value head h, which meets key head h % KH, in the checkpoint
CONFIG = {
    "model_type": "clover_moe", "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"], "hidden_size": H,
    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": HEAD_DIM, "rms_norm_eps": 1e-6, "max_position_embeddings": 4096,
    "vocab_size": VOCAB, "attn_output_gate": True, "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
    "linear_num_key_heads": KH, "linear_num_value_heads": VH, "linear_key_head_dim": S, "linear_value_head_dim": S,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 2, "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": FF,
    "shared_expert_intermediate_size": FF, "mask_token_id": 9, "moe_block_coreset_enabled": True, "moe_block_coreset_top_p": 0.875,
}


def write_checkpoint(d: Path, draft: bool, config: dict = CONFIG) -> dict:
    """The checkpoint in `d`; its tensors' values by name."""
    rng, values, tens = np.random.default_rng(3), {}, {}

    def bf(name, *shape):
        x = values[name] = (rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    bf("model.embed_tokens.weight", VOCAB, H)
    bf("model.norm.weight", H)
    bf("lm_head.weight", VOCAB, H)
    for l in range(2):
        p = f"model.layers.{l}."
        bf(p + "input_layernorm.weight", H)
        bf(p + "post_attention_layernorm.weight", H)
        bf(p + "mlp.gate.weight", 2, H)
        bf(p + "mlp.shared_expert_gate.weight", 1, H)
        for n, shape in (("gate_proj", (FF, H)), ("up_proj", (FF, H)), ("down_proj", (H, FF))):
            bf(p + f"mlp.shared_expert.{n}.weight", *shape)
        bf(p + "mlp.experts.gate_up_proj", 2, 2 * FF, H)
        bf(p + "mlp.experts.down_proj", 2, H, FF)
    for n, shape in (("in_proj_qkv.weight", (QKV, H)), ("in_proj_z.weight", (VALUE, H)), ("out_proj.weight", (H, VALUE)),
                     ("in_proj_a.weight", (VH, H)), ("in_proj_b.weight", (VH, H)), ("A_log", (VH,)), ("dt_bias", (VH,)),
                     ("conv1d.weight", (QKV, 1, 4)), ("norm.weight", (S,))):
        bf(GDN + n, *shape)
    a = "model.layers.1.self_attn."
    for n, shape in (("q_proj", (4 * HEAD_DIM, H)), ("k_proj", (HEAD_DIM, H)), ("v_proj", (HEAD_DIM, H)), ("o_proj", (H, 2 * HEAD_DIM)),
                     ("q_norm", (HEAD_DIM,)), ("k_norm", (HEAD_DIM,))):
        bf(a + n + ".weight", *shape)
    write_safetensors(d / "model-00001-of-00001.safetensors", tens)
    if draft:
        tens.clear()
        bf(GDN + DRAFT[0], QKV, 1, 3)
        write_safetensors(d / "bd_gdn_conv_right_weight.safetensors", tens)
        tens.clear()
        for n in DRAFT[1:]:
            bf(GDN + n, VH)
        write_safetensors(d / "bd_gdn_softmax_scalars.safetensors", tens)
    (d / "config.json").write_text(json.dumps(config))
    words = list("abcdefgh")
    special = ["<|mask|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    (d / "tokenizer.json").write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(words)}, "merges": [["a", "b"]]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}, {"type": "ByteLevel"}]},
        "added_tokens": [{"id": len(words) + 1 + i, "content": t, "special": True} for i, t in enumerate(special)]}))
    (d / "tokenizer_config.json").write_text(json.dumps(
        {"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "add_bos_token": False, "chat_template": "{{ messages }}"}))
    return values


def convert(ck: Path, out: Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out), "--workers", "2"],
                          capture_output=True, text=True)


class Pack:
    def __init__(self, path: Path):
        mf = ModelFile(str(path))
        self.meta, self.gguf = json.loads(mf.read("meta")), mf.read("gguf")

    def f32(self, name):
        t = self.meta["tensors"][name]
        assert t["type"] == "F32", (name, t["type"])
        return np.frombuffer(self.gguf[t["offset"]:t["offset"] + t["bytes"]], "<f4").reshape(list(reversed(t["shape"])))


@needs_regex
class CloverMoeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        cls.packs = []
        for draft in (True, False):
            ck, out = t / f"ck{int(draft)}", t / f"p{int(draft)}.basalt"
            ck.mkdir()
            cls.v = write_checkpoint(ck, draft) if draft else (write_checkpoint(ck, draft), cls.v)[1]
            r = convert(ck, out)
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            cls.packs.append(Pack(out))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_runs_as_qwen35moe(self):
        for p in self.packs:
            kv = p.meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen35moe")
            self.assertEqual((kv["qwen35moe.expert_count"], kv["qwen35moe.expert_used_count"]), (2, 1))
            self.assertEqual(kv["qwen35moe.rope.dimension_sections"], [8, 0, 0, 0])    # text only: every rotated pair by one position

    def test_draft_tensors_in_the_pack_head_order(self):
        p, right = self.packs[0], self.v[GDN + DRAFT[0]][:, 0]
        got = p.f32("blk.0.ssm_bd_conv_right.weight")
        np.testing.assert_array_equal(got[:QK], right[:QK])
        np.testing.assert_array_equal(got[QK:].reshape(VH, S, 3), right[QK:].reshape(VH, S, 3)[HEADS])
        for n, name in zip(DRAFT[1:], ("ssm_bd_logit_scale", "ssm_bd_history_bias", "ssm_bd_history_c")):
            np.testing.assert_array_equal(p.f32("blk.0." + name), self.v[GDN + n][HEADS])

    def test_draft_metadata(self):
        kv = self.packs[0].meta["gguf_kv"]
        self.assertEqual(kv["qwen35.block_draft.mask_token_id"], 9)
        self.assertEqual(kv["qwen35.block_draft.coreset_top_p"], 0.875)

    def test_sampling_defaults(self):
        t = Path(self.tmp.name)
        for i, (gen, want) in enumerate((
                ({"do_sample": False, "temperature": 1.0, "top_k": None, "top_p": 1.0}, {"temp": 0.0, "top_p": 1.0}),   # the release's
                ({"do_sample": True, "temperature": 0.5, "top_k": 20}, {"temp": 0.5, "top_k": 20}))):
            d = t / f"gen{i}"
            d.mkdir()
            write_checkpoint(d, False)
            (d / "generation_config.json").write_text(json.dumps(gen))
            r = convert(d, t / f"gen{i}.basalt")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            kv = Pack(t / f"gen{i}.basalt").meta["gguf_kv"]
            self.assertEqual({k.rsplit(".", 1)[1]: v for k, v in kv.items() if k.startswith("general.sampling.")}, want)

    def test_without_the_draft_files(self):
        with_draft, plain = (p.meta for p in self.packs)
        self.assertFalse([k for k in plain["gguf_kv"] if "block_draft" in k])
        extra = set(with_draft["tensors"]) - set(plain["tensors"])
        self.assertEqual(extra, {"blk.0.ssm_bd_conv_right.weight", "blk.0.ssm_bd_logit_scale", "blk.0.ssm_bd_history_bias", "blk.0.ssm_bd_history_c"})
        self.assertFalse(set(plain["tensors"]) - set(with_draft["tensors"]))

    def test_no_coreset_when_the_checkpoint_turns_it_off(self):
        t = Path(self.tmp.name)
        (t / "off").mkdir()
        write_checkpoint(t / "off", True, dict(CONFIG, moe_block_coreset_enabled=False))
        r = convert(t / "off", t / "off.basalt")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(Pack(t / "off.basalt").meta["gguf_kv"]["qwen35.block_draft.coreset_top_p"], 0.0)

    def test_a_partial_set_of_draft_tensors_is_refused(self):
        t = Path(self.tmp.name)
        (t / "part").mkdir()
        write_checkpoint(t / "part", True)
        (t / "part" / "bd_gdn_softmax_scalars.safetensors").unlink()
        r = convert(t / "part", t / "part.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("ssm_bd_logit_scale", r.stdout + r.stderr)
        self.assertFalse((t / "part.basalt").exists())


if __name__ == "__main__":
    unittest.main()
