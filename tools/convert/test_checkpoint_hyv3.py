"""End-to-end test for tools/convert/checkpoint_hyv3.py: a synthetic mini Hy-MT3 checkpoint (a dense layer, then a mixture-of-experts
layer; BF16 tensors), converted with convert.py --checkpoint, then every section checked: the expert blobs as [gate | up | down]
Q8_0 rows, the layout, the Q8_0 projections against their BF16 values, the F32 norms and router, the BF16 embedding, the
metadata and the tokenizer's pre-tokenizer name; and what the converter refuses.
"""
from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_hyv3 as H3  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from test_checkpoint_ernie55 import f32_to_bf16, write_safetensors  # noqa: E402

H, NH, NKV, HD = 256, 2, 1, 128
FF_DENSE, FF_EXP, N_EXP, TOPK = 64, 64, 4, 2
VOCAB, LAYERS = 64, 2


def make_checkpoint(root: pathlib.Path, rng, drop=(), extra=()):
    root.mkdir(parents=True)
    cfg = {"model_type": "hy_v3", "architectures": ["HYV3ForCausalLM"], "num_hidden_layers": LAYERS, "first_k_dense_replace": 1,
           "hidden_size": H, "intermediate_size": FF_DENSE, "moe_intermediate_size": FF_EXP, "num_attention_heads": NH,
           "num_key_value_heads": NKV, "head_dim": HD, "num_experts": N_EXP, "num_experts_per_tok": TOPK, "num_shared_experts": 1,
           "rope_theta": 11158840.0, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096, "vocab_size": VOCAB,
           "route_norm": True, "router_scaling_factor": 2.826, "moe_router_use_sigmoid": True}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    added = [{"id": 0, "content": "<s>", "special": True}, {"id": 1, "content": "<eos:abc>", "special": True}]
    vocab = {f"t{i}": i for i in range(VOCAB)}
    for a in added:
        vocab.pop(f"t{a['id']}")
        vocab[a["content"]] = a["id"]
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0", "added_tokens": added,
                                                     "model": {"type": "BPE", "vocab": vocab, "merges": ["t20 t21"]}}), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "<eos:abc>", "pad_token": "<s>"}), encoding="utf-8")
    (root / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")
    t, ref = {}, {}

    def bf16(name, shape, scale=0.1):
        x = rng.normal(0, scale, size=shape).astype(np.float32)
        t[name] = ("BF16", f32_to_bf16(x).reshape(shape))
        ref[name] = S._bf16_to_f32(f32_to_bf16(x)).reshape(shape)

    def f32(name, shape):
        x = rng.normal(0, 0.1, size=shape).astype("<f4")
        t[name] = ("F32", x)
        ref[name] = x

    bf16("model.embed_tokens.weight", (VOCAB, H))
    bf16("model.norm.weight", (H,))
    bf16("lm_head.weight", (VOCAB, H))
    for l in range(LAYERS):
        p = f"model.layers.{l}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            bf16(p + n + ".weight", (H,))
        bf16(p + "self_attn.q_proj.weight", (NH * HD, H))
        bf16(p + "self_attn.k_proj.weight", (NKV * HD, H))
        bf16(p + "self_attn.v_proj.weight", (NKV * HD, H))
        bf16(p + "self_attn.o_proj.weight", (H, NH * HD))
        bf16(p + "self_attn.q_norm.weight", (HD,))
        bf16(p + "self_attn.k_norm.weight", (HD,))
        if l == 0:
            bf16(p + "mlp.gate_proj.weight", (FF_DENSE, H))
            bf16(p + "mlp.up_proj.weight", (FF_DENSE, H))
            bf16(p + "mlp.down_proj.weight", (H, FF_DENSE))
        else:
            bf16(p + "mlp.router.gate.weight", (N_EXP, H))
            f32(p + "mlp.expert_bias", (N_EXP,))
            bf16(p + "mlp.shared_mlp.gate_proj.weight", (FF_EXP, H))
            bf16(p + "mlp.shared_mlp.up_proj.weight", (FF_EXP, H))
            bf16(p + "mlp.shared_mlp.down_proj.weight", (H, FF_EXP))
            for e in range(N_EXP):
                bf16(p + f"mlp.experts.{e}.gate_proj.weight", (FF_EXP, H))
                bf16(p + f"mlp.experts.{e}.up_proj.weight", (FF_EXP, H))
                bf16(p + f"mlp.experts.{e}.down_proj.weight", (H, FF_EXP))
    for n in drop:
        t.pop(n)
    for n in extra:
        bf16(n, (4,))
    write_safetensors(root / "model-00001-of-00001.safetensors", t)
    return ref


def run_convert(root, out):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out), "--workers", "2"],
                          capture_output=True, text=True, check=False)


def tensor(mf, meta, name):
    e = meta["tensors"][name]
    off, _ = mf.section("gguf")
    with open(mf.path, "rb") as f:
        f.seek(off + e["offset"])
        return e, f.read(e["bytes"])


class Hyv3CheckpointTest(unittest.TestCase):
    @needs_regex
    def test_end_to_end(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini.basalt"
            ref = make_checkpoint(root, rng)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(meta["arch"], "hyv3")
            self.assertEqual(kv["general.architecture"], "hy_v3")
            self.assertEqual(meta["geometry"]["layer_kinds"], "DE")
            self.assertAlmostEqual(kv["hy_v3.expert_weights_scale"], 2.826, places=5)
            self.assertEqual((kv["hy_v3.expert_count"], kv["hy_v3.expert_used_count"], kv["hy_v3.expert_shared_count"]), (N_EXP, TOPK, 1))
            self.assertEqual((kv["hy_v3.feed_forward_length"], kv["hy_v3.expert_feed_forward_length"]), (FF_DENSE, FF_EXP))
            self.assertEqual(kv["tokenizer.ggml.pre"], "hunyuan-dense")
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 1)

            # the experts: [gate | up | down] Q8_0 rows, the layout listing the one MoE layer
            ck = H3.Checkpoint(root)
            ex = H3.Experts(ck, "DE")
            self.assertEqual(ex.blob, 3 * FF_EXP * (H // 32) * 34)
            lines = [ln for ln in mf.read("experts.layout").decode().splitlines() if not ln.startswith("#")]
            self.assertEqual(lines, [f"1 8 8 0 {ex.blob}"])
            blobs = mf.read("experts")
            self.assertEqual(len(blobs), N_EXP * ex.blob)
            for e in range(N_EXP):
                p = f"model.layers.1.mlp.experts.{e}."
                want = b"".join(S.q8_0(ref[p + r + "_proj.weight"].reshape(-1)) for r in ("gate", "up", "down"))
                self.assertEqual(blobs[e * ex.blob:(e + 1) * ex.blob], want, f"expert {e}")

            # the projections: Q8_0 of the BF16 values, under the GGUF names and shapes
            for name, src in (("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
                              ("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"),
                              ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight"),
                              ("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"),
                              ("blk.1.ffn_gate_shexp.weight", "model.layers.1.mlp.shared_mlp.gate_proj.weight"),
                              ("blk.1.ffn_down_shexp.weight", "model.layers.1.mlp.shared_mlp.down_proj.weight"),
                              ("output.weight", "lm_head.weight")):
                e, raw = tensor(mf, meta, name)
                rows, cols = ref[src].shape
                self.assertEqual((e["type"], e["shape"]), ("Q8_0", [cols, rows]), name)
                self.assertEqual(raw, S.q8_0(ref[src].reshape(-1)), name)
            # the small ones: F32 norms, router and correction bias; the embedding stays BF16
            for name, shape, src in (("blk.0.attn_q_norm.weight", [HD], "model.layers.0.self_attn.q_norm.weight"),
                                     ("blk.1.ffn_norm.weight", [H], "model.layers.1.post_attention_layernorm.weight"),
                                     ("blk.1.ffn_gate_inp.weight", [H, N_EXP], "model.layers.1.mlp.router.gate.weight"),
                                     ("blk.1.exp_probs_b.bias", [N_EXP], "model.layers.1.mlp.expert_bias"),
                                     ("output_norm.weight", [H], "model.norm.weight")):
                e, raw = tensor(mf, meta, name)
                self.assertEqual((e["type"], e["shape"]), ("F32", shape), name)
                np.testing.assert_allclose(np.frombuffer(raw, "<f4"), ref[src].reshape(-1), rtol=1e-6, err_msg=name)
            e, _ = tensor(mf, meta, "token_embd.weight")
            self.assertEqual((e["type"], e["shape"]), ("BF16", [H, VOCAB]))

    def test_a_missing_tensor_and_an_unknown_one_are_refused(self):
        rng = np.random.default_rng(12)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "a"
            make_checkpoint(root, rng, drop=("model.layers.1.self_attn.k_norm.weight",))
            with self.assertRaises(Exception) as cm:
                H3.Plan(H3.Checkpoint(root))
            self.assertIn("blk.1.attn_k_norm.weight", str(cm.exception))
            root = pathlib.Path(td) / "b"
            make_checkpoint(root, rng, extra=("model.layers.0.self_attn.rotary.inv_freq",))
            with self.assertRaises(Exception) as cm:
                H3.Plan(H3.Checkpoint(root))
            self.assertIn("rotary.inv_freq", str(cm.exception))

    def test_another_model_type_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
            (root / "x.safetensors").write_bytes(b"")
            with self.assertRaises(Exception) as cm:
                H3.Checkpoint(root)
            self.assertIn("hy_v3", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
