"""End-to-end tests for tools/convert/checkpoint_nemotronh.py: a synthetic mini Nemotron-H checkpoint (a Mamba-2, a MoE, an
attention and a second MoE layer; projections in FP8, BF16 and NVFP4; NVFP4 routed experts; MTP layers that are left out),
converted with convert.py --checkpoint, then every section checked: the expert blobs bit for bit, the Q8_0 projections
against their decoded values, the Mamba-2 constants, the shapes and names the GGUF path writes, the metadata. A second
checkpoint in the 3.5 VL layout (`nemotron_h_omni`, `language_model.` tensors) with BF16 experts checks the rounding path.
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

import checkpoint as C  # noqa: E402
import checkpoint_nemotronh as N  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from test_checkpoint_ernie55 import dequant_q8_0, f32_to_bf16, write_safetensors  # noqa: E402

H, LATENT, FF, SH_FF, N_EXP, TOPK = 64, 64, 64, 64, 4, 2
HEADS, HDIM, GROUPS, STATE, KERNEL = 4, 16, 2, 8, 4
INNER = HEADS * HDIM
CONV = INNER + 2 * GROUPS * STATE
IN_ROWS = 2 * INNER + 2 * GROUPS * STATE + HEADS
NH, NKV, HD = 4, 2, 16
VOCAB = 64
PATTERN = "ME*E"


def nvfp4_tensors(rng, rows, cols):
    codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(0x20, 0x50, size=(rows, cols // 16), dtype=np.uint8)
    s2 = np.array([rng.uniform(1e-4, 1e-2)], dtype="<f4").reshape(())
    return codes, scales, s2


def up_rows(codes, scales):
    """An up part as the pack stores it: zero columns up to the experts' stored width."""
    w = N.expert_io(codes.shape[1] * 2)
    return C.nvfp4_rows(np.pad(codes, ((0, 0), (0, w // 2 - codes.shape[1]))), np.pad(scales, ((0, 0), (0, w // 16 - scales.shape[1]))))


def down_rows(codes, scales):
    """A down part as the pack stores it: zero rows up to the experts' stored width."""
    w = N.expert_io(codes.shape[0])
    return C.nvfp4_rows(np.pad(codes, ((0, w - codes.shape[0]), (0, 0))), np.pad(scales, ((0, w - scales.shape[0]), (0, 0))))


def nvfp4_values(codes, scales, s2):
    v = np.empty((codes.shape[0], codes.shape[1] * 2), np.float32)
    v[:, 0::2], v[:, 1::2] = N.E2M1[codes & 0x0F], N.E2M1[codes >> 4]
    return v * np.repeat(N.E4M3[scales], 16, axis=1) * np.float32(s2)


def make_checkpoint(root: pathlib.Path, rng, omni=False, bf16_experts=False, mtp=False, kind_lists=False, pruned=None):
    root.mkdir(parents=True)
    text = {"model_type": "nemotron_h", "architectures": ["NemotronHForCausalLM"], "hybrid_override_pattern": PATTERN,
            "num_hidden_layers": len(PATTERN), "hidden_size": H, "vocab_size": VOCAB, "max_position_embeddings": 4096,
            "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "layer_norm_epsilon": 1e-5,
            "rope_theta": 10000, "conv_kernel": KERNEL, "ssm_state_size": STATE, "n_groups": GROUPS,
            "mamba_num_heads": HEADS, "mamba_head_dim": HDIM, "n_routed_experts": N_EXP, "num_experts_per_tok": TOPK,
            "moe_intermediate_size": FF, "moe_latent_size": LATENT, "moe_shared_expert_intermediate_size": SH_FF,
            "n_shared_experts": 1, "norm_topk_prob": True, "routed_scaling_factor": 5.0, "n_group": 1, "topk_group": 1,
            "intermediate_size": FF}
    if mtp:
        text.update({"num_nextn_predict_layers": 1, "mtp_hybrid_override_pattern": "*E"})
    if kind_lists:   # the 3.5 configs: the kinds as lists of names, under newer transformers' names and without the count
        names = {"M": "linear_attention", "E": "moe", "*": "full_attention", "-": "mlp"}
        del text["num_hidden_layers"]
        text["layers_block_type"] = [names[c] for c in text.pop("hybrid_override_pattern")]
        if mtp:
            text["mtp_layers_block_type"] = [names[c] for c in text.pop("mtp_hybrid_override_pattern")]
    pruned = pruned or {}
    if pruned:   # a pruned checkpoint: some main-stack layers hold fewer experts
        text["num_experts_per_layer"] = {str(l): pruned.get(l, N_EXP) for l, k in enumerate(PATTERN) if k == "E"}
    cfg = {"model_type": "nemotron_h_omni", "llm_config": text} if omni else text
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.95}), encoding="utf-8")
    added = [{"id": 0, "content": "<unk>", "special": True}, {"id": 1, "content": "<s>", "special": True},
             {"id": 2, "content": "</s>", "special": True}, {"id": 10, "content": "<|im_start|>", "special": True},
             {"id": 11, "content": "<|im_end|>", "special": True}]
    vocab = {f"t{i}": i for i in range(VOCAB)}
    for a in added:
        vocab.pop(f"t{a['id']}")
        vocab[a["content"]] = a["id"]
    (root / "tokenizer.json").write_text(json.dumps({"version": "1.0", "added_tokens": added,
                                                     "model": {"type": "BPE", "vocab": vocab, "merges": ["t20 t21"]}}), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "<|im_end|>", "pad_token": "<|im_end|>",
                                                            "add_bos_token": False}), encoding="utf-8")
    (root / "chat_template.jinja").write_text("{% for m in messages %}<|im_start|>{{ m.content }}<|im_end|>{% endfor %}", encoding="utf-8")
    P = "language_model." if omni else ""
    t, ref, experts = {}, {}, {}

    def bf16(name, shape, scale=0.1):
        x = rng.normal(0, scale, size=shape).astype(np.float32)
        t[P + name] = ("BF16", f32_to_bf16(x).reshape(shape))
        ref[name] = S._bf16_to_f32(f32_to_bf16(x)).reshape(shape)

    def fp8(name, rows, cols):
        c = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)
        c[(c & 0x7F) == 0x7F] = 0x38
        s = np.array([0.01], dtype="<f4").reshape(())
        t[P + name] = ("F8_E4M3", c)
        t[P + name[:-len("weight")] + "weight_scale"] = ("F32", s)
        t[P + name[:-len("weight")] + "input_scale"] = ("F32", np.array([1.0], dtype="<f4").reshape(()))
        ref[name] = N.E4M3[c] * np.float32(0.01)

    def nvfp4(name, rows, cols):
        c, s, s2 = nvfp4_tensors(rng, rows, cols)
        base = name[:-len("weight")]
        t[P + name], t[P + base + "weight_scale"], t[P + base + "weight_scale_2"] = ("U8", c), ("F8_E4M3", s), ("F32", s2)
        ref[name] = nvfp4_values(c, s, s2)
        return c, s, s2

    bf16("backbone.embeddings.weight", (VOCAB, H))
    bf16("backbone.norm_f.weight", (H,))
    bf16("lm_head.weight", (VOCAB, H))
    for l, k in enumerate(PATTERN):
        p = f"backbone.layers.{l}."
        bf16(p + "norm.weight", (H,))
        if k == "M":
            fp8(p + "mixer.in_proj.weight", IN_ROWS, H)
            bf16(p + "mixer.out_proj.weight", (H, INNER))
            bf16(p + "mixer.conv1d.weight", (CONV, 1, KERNEL))
            bf16(p + "mixer.conv1d.bias", (CONV,))
            bf16(p + "mixer.dt_bias", (HEADS,))
            bf16(p + "mixer.A_log", (HEADS,))
            bf16(p + "mixer.D", (HEADS,))
            bf16(p + "mixer.norm.weight", (INNER,))
        elif k == "*":
            for n, rows in (("q_proj", NH * HD), ("k_proj", NKV * HD), ("v_proj", NKV * HD)):
                bf16(p + f"mixer.{n}.weight", (rows, H))
            fp8(p + "mixer.o_proj.weight", H, NH * HD)
        else:
            n_l = pruned.get(l, N_EXP)
            bf16(p + "mixer.gate.weight", (n_l, H))
            t[P + p + "mixer.gate.e_score_correction_bias"] = ("F32", rng.normal(0, 0.1, n_l).astype("<f4"))
            ref[p + "mixer.gate.e_score_correction_bias"] = t[P + p + "mixer.gate.e_score_correction_bias"][1]
            fp8(p + "mixer.fc1_latent_proj.weight", LATENT, H)
            bf16(p + "mixer.fc2_latent_proj.weight", (H, LATENT))
            fp8(p + "mixer.shared_experts.up_proj.weight", SH_FF, H)
            nvfp4(p + "mixer.shared_experts.down_proj.weight", H, SH_FF)
            for e in range(n_l):
                q = p + f"mixer.experts.{e}."
                if bf16_experts:
                    bf16(q + "up_proj.weight", (FF, LATENT))
                    bf16(q + "down_proj.weight", (LATENT, FF))
                else:
                    experts[(l, e)] = (nvfp4(q + "up_proj.weight", FF, LATENT), nvfp4(q + "down_proj.weight", LATENT, FF))
                    for r in ("up_proj", "down_proj"):
                        t[P + q + r + ".input_scale"] = ("F32", np.array([1.0], dtype="<f4").reshape(()))
    if mtp:   # the MTP block: attention behind eh_proj, then a MoE of BF16 experts and the shared head's norm
        q = "mtp.layers.0."
        bf16(q + "eh_proj.weight", (H, 2 * H))
        for n in ("enorm", "hnorm", "norm"):
            bf16(q + n + ".weight", (H,))
        for n, rows in (("q_proj", NH * HD), ("k_proj", NKV * HD), ("v_proj", NKV * HD)):
            bf16(q + f"mixer.{n}.weight", (rows, H))
        bf16(q + "mixer.o_proj.weight", (H, NH * HD))
        q = "mtp.layers.1."
        bf16(q + "norm.weight", (H,))
        bf16(q + "final_layernorm.weight", (H,))
        t[P + q + "mixer.gate.weight"] = ("BF16", f32_to_bf16(rng.normal(0, 0.1, (N_EXP, H))).reshape(N_EXP, H))
        t[P + q + "mixer.gate.e_score_correction_bias"] = ("F32", rng.normal(0, 0.1, N_EXP).astype("<f4"))
        bf16(q + "mixer.fc1_latent_proj.weight", (LATENT, H))
        bf16(q + "mixer.fc2_latent_proj.weight", (H, LATENT))
        bf16(q + "mixer.shared_experts.up_proj.weight", (SH_FF, H))
        bf16(q + "mixer.shared_experts.down_proj.weight", (H, SH_FF))
        for e in range(N_EXP):
            bf16(q + f"mixer.experts.{e}.up_proj.weight", (FF, LATENT))
            bf16(q + f"mixer.experts.{e}.down_proj.weight", (LATENT, FF))
    else:
        bf16("mtp.layers.0.mixer.q_proj.weight", (NH * HD, H))      # a config without next-n layers: not written
    write_safetensors(root / "model-00001-of-00001.safetensors", t)
    return ref, experts


def run_convert(root, out):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out), "--workers", "2"],
                          capture_output=True, text=True, check=False)


def tensor(mf, meta, name):
    e = meta["tensors"][name]
    off, _ = mf.section("gguf")
    with open(mf.path, "rb") as f:
        f.seek(off + e["offset"])
        return e, f.read(e["bytes"])


class NemotronHCheckpointTest(unittest.TestCase):
    @needs_regex
    def test_end_to_end(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini.basalt"
            ref, experts = make_checkpoint(root, rng)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(meta["arch"], "nemotronh")
            self.assertEqual(kv["general.architecture"], "nemotron_h_moe")
            self.assertEqual(meta["geometry"]["layer_kinds"], PATTERN)
            self.assertEqual(kv["nemotron_h_moe.feed_forward_length"], [0, FF, 0, FF])
            self.assertEqual(kv["nemotron_h_moe.attention.head_count_kv"], [0, 0, NKV, 0])
            self.assertEqual(kv["nemotron_h_moe.ssm.inner_size"], INNER)
            self.assertEqual(kv["nemotron_h_moe.moe_latent_size"], LATENT)
            self.assertEqual(kv["nemotron_h_moe.expert_weights_scale"], 5.0)
            self.assertEqual(kv["tokenizer.ggml.pre"], "pixtral")
            self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 11)
            self.assertIn("<|im_start|>", kv["tokenizer.chat_template"])
            self.assertFalse(any(n.startswith("mtp") or ".mtp." in n for n in meta["tensors"]))

            # the experts: [up | down] NVFP4 blocks bit for bit, the FP32 tail, the padding
            ex = N.Experts(N.Checkpoint(root), PATTERN)
            lines = [ln for ln in mf.read("experts.layout").decode().splitlines() if not ln.startswith("#")]
            self.assertEqual(lines, [f"1 40 40 0 {ex.blob}", f"3 40 40 {N_EXP * ex.blob} {ex.blob}"])
            self.assertEqual(ex.blob % N.BLOB_ALIGN, 0)
            blobs = mf.read("experts")
            # the stored width is whole 256-value tiles: up rows padded with zero columns, down with zero rows
            self.assertEqual(ex.width_io, 256)
            up_b, down_b = FF * S.nvfp4_row_bytes(ex.width_io), ex.width_io * S.nvfp4_row_bytes(FF)
            for (l, e), ((uc, us, us2), (dc, ds, ds2)) in experts.items():
                base = (0 if l == 1 else N_EXP * ex.blob) + e * ex.blob
                b = blobs[base:base + ex.blob]
                self.assertEqual(b[:up_b], up_rows(uc, us).tobytes())
                self.assertEqual(b[up_b:up_b + down_b], down_rows(dc, ds).tobytes())
                np.testing.assert_array_equal(np.frombuffer(b[up_b + down_b:up_b + down_b + 16], "<f4"), [us2, us2, ds2, 0])
                self.assertEqual(b[up_b + down_b + 16:], bytes(ex.blob - up_b - down_b - 16))

            # the projections: Q8_0 of the decoded values, under the GGUF names and shapes
            for name, src in (("blk.0.ssm_in.weight", "backbone.layers.0.mixer.in_proj.weight"),
                              ("blk.0.ssm_out.weight", "backbone.layers.0.mixer.out_proj.weight"),
                              ("blk.2.attn_q.weight", "backbone.layers.2.mixer.q_proj.weight"),
                              ("blk.2.attn_output.weight", "backbone.layers.2.mixer.o_proj.weight"),
                              ("blk.1.ffn_latent_down.weight", "backbone.layers.1.mixer.fc1_latent_proj.weight"),
                              ("blk.1.ffn_latent_up.weight", "backbone.layers.1.mixer.fc2_latent_proj.weight"),
                              ("blk.1.ffn_down_shexp.weight", "backbone.layers.1.mixer.shared_experts.down_proj.weight"),
                              ("output.weight", "lm_head.weight")):
                e, raw = tensor(mf, meta, name)
                rows, cols = ref[src].shape
                self.assertEqual((e["type"], e["shape"]), ("Q8_0", [cols, rows]), name)
                self.assertEqual(raw, S.q8_0(ref[src].reshape(-1)), name)

            # the small tensors: F32, and the shapes llama.cpp gives them
            for name, shape, want in (
                    ("blk.0.ssm_a", [1, HEADS], -np.exp(ref["backbone.layers.0.mixer.A_log"])),
                    ("blk.0.ssm_d", [1, HEADS], ref["backbone.layers.0.mixer.D"]),
                    ("blk.0.ssm_conv1d.weight", [KERNEL, CONV], ref["backbone.layers.0.mixer.conv1d.weight"].reshape(CONV, KERNEL)),
                    ("blk.0.ssm_norm.weight", [INNER // GROUPS, GROUPS], ref["backbone.layers.0.mixer.norm.weight"]),
                    ("blk.3.attn_norm.weight", [H], ref["backbone.layers.3.norm.weight"]),
                    ("output_norm.weight", [H], ref["backbone.norm_f.weight"])):
                e, raw = tensor(mf, meta, name)
                self.assertEqual((e["type"], e["shape"]), ("F32", shape), name)
                np.testing.assert_allclose(np.frombuffer(raw, "<f4"), np.asarray(want, np.float32).reshape(-1), rtol=1e-6, err_msg=name)
            e, raw = tensor(mf, meta, "token_embd.weight")
            self.assertEqual((e["type"], e["shape"]), ("BF16", [H, VOCAB]))
            self.assertEqual(e["type"], "BF16")
            e, _ = tensor(mf, meta, "blk.1.ffn_gate_inp.weight")
            self.assertEqual((e["type"], e["shape"]), ("F32", [H, N_EXP]))

    @needs_regex
    def test_the_mtp_block_follows_the_main_stack(self):
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-mtp.basalt"
            ref, _ = make_checkpoint(root, rng, mtp=True)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            n = len(PATTERN)
            # the main stack is unchanged; the block's layers follow it under the next-n names
            self.assertEqual(kv["nemotron_h_moe.block_count"], n)
            self.assertEqual((kv["nemotron_h_moe.nextn_predict_layers"], kv["nemotron_h_moe.nextn_layer_kinds"]), (1, "*E"))
            self.assertEqual(meta["geometry"]["nextn_layer_kinds"], "*E")
            for name, src in ((f"blk.{n}.nextn.eh_proj.weight", "mtp.layers.0.eh_proj.weight"),
                              (f"blk.{n}.attn_q.weight", "mtp.layers.0.mixer.q_proj.weight"),
                              (f"blk.{n + 1}.ffn_latent_down.weight", "mtp.layers.1.mixer.fc1_latent_proj.weight"),
                              (f"blk.{n + 1}.ffn_down_shexp.weight", "mtp.layers.1.mixer.shared_experts.down_proj.weight")):
                e, raw = tensor(mf, meta, name)
                rows, cols = ref[src].shape
                self.assertEqual((e["type"], e["shape"]), ("Q8_0", [cols, rows]), name)
                self.assertEqual(raw, S.q8_0(ref[src].reshape(-1)), name)
            for name, src in ((f"blk.{n}.nextn.enorm.weight", "mtp.layers.0.enorm.weight"),
                              (f"blk.{n}.nextn.hnorm.weight", "mtp.layers.0.hnorm.weight"),
                              (f"blk.{n}.attn_norm.weight", "mtp.layers.0.norm.weight"),
                              (f"blk.{n + 1}.attn_norm.weight", "mtp.layers.1.norm.weight"),
                              (f"blk.{n + 1}.nextn.shared_head_norm.weight", "mtp.layers.1.final_layernorm.weight")):
                e, raw = tensor(mf, meta, name)
                self.assertEqual((e["type"], e["shape"]), ("F32", [H]), name)
                np.testing.assert_allclose(np.frombuffer(raw, "<f4"), ref[src], rtol=1e-6, err_msg=name)
            # the block's BF16 experts, rounded once to NVFP4 after the main stack's
            ex = N.Experts(N.Checkpoint(root), PATTERN, "*E")
            lines = [ln for ln in mf.read("experts.layout").decode().splitlines() if not ln.startswith("#")]
            self.assertEqual(lines[-1], f"{n + 1} 40 40 {2 * N_EXP * ex.blob} {ex.blob}")
            blobs = mf.read("experts")
            up_b = FF * S.nvfp4_row_bytes(ex.width_io)
            codes, sc, s2 = C.nvfp4_quantize(ref["mtp.layers.1.mixer.experts.2.up_proj.weight"])
            b = blobs[2 * N_EXP * ex.blob + 2 * ex.blob:][:up_b]
            self.assertEqual(b, up_rows(codes, sc).tobytes())

    @needs_regex
    def test_layer_kinds_as_lists(self):
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-lists.basalt"
            make_checkpoint(root, rng, mtp=True, kind_lists=True)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            kv = json.loads(ModelFile(str(out)).read("meta"))["gguf_kv"]
            self.assertEqual(kv["nemotron_h_moe.block_count"], len(PATTERN))
            self.assertEqual(kv["nemotron_h_moe.nextn_layer_kinds"], "*E")
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["layers_block_type"][0] = "linear"
            (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            proc = run_convert(root, pathlib.Path(td) / "bad.basalt")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("layers_block_type", proc.stdout + proc.stderr)

    def test_pruned_layers_padded_to_the_expert_count(self):
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-pruned.basalt"
            ref, experts = make_checkpoint(root, rng, pruned={3: N_EXP - 1})
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["gguf_kv"]["nemotron_h_moe.expert_count"], N_EXP)
            # the router: the layer's rows, then zero rows; the bias: the layer's, then one no top-k ever takes
            e, raw = tensor(mf, meta, "blk.3.ffn_gate_inp.weight")
            self.assertEqual((e["type"], e["shape"]), ("F32", [H, N_EXP]))
            w = np.frombuffer(raw, "<f4").reshape(N_EXP, H)
            np.testing.assert_array_equal(w[:N_EXP - 1], ref["backbone.layers.3.mixer.gate.weight"])
            np.testing.assert_array_equal(w[N_EXP - 1], 0)
            e, raw = tensor(mf, meta, "blk.3.exp_probs_b.bias")
            b = np.frombuffer(raw, "<f4")
            np.testing.assert_array_equal(b[:N_EXP - 1], ref["backbone.layers.3.mixer.gate.e_score_correction_bias"])
            self.assertEqual(b[N_EXP - 1], np.float32(N.PAD_BIAS))
            e, raw = tensor(mf, meta, "blk.1.exp_probs_b.bias")
            self.assertEqual(len(np.frombuffer(raw, "<f4")), N_EXP)
            # the experts: the layer's own, then a zero blob with unit scales
            ex = N.Experts(N.Checkpoint(root), PATTERN)
            blobs = mf.read("experts")
            up_b = FF * S.nvfp4_row_bytes(ex.width_io)
            (uc, us, _), _ = experts[(3, N_EXP - 2)]
            base = N_EXP * ex.blob
            self.assertEqual(blobs[base + (N_EXP - 2) * ex.blob:][:up_b], up_rows(uc, us).tobytes())
            last = blobs[base + (N_EXP - 1) * ex.blob:base + N_EXP * ex.blob]
            self.assertEqual(last[:ex.rows_bytes], bytes(ex.rows_bytes))
            np.testing.assert_array_equal(np.frombuffer(last[ex.rows_bytes:ex.rows_bytes + 16], "<f4"), [1, 1, 1, 0])
            self.assertEqual(last[ex.rows_bytes + 16:], bytes(ex.blob - ex.rows_bytes - 16))

    def test_omni_layout_and_bf16_experts(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            root, out = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "mini-vl.basalt"
            ref, _ = make_checkpoint(root, rng, omni=True, bf16_experts=True)
            proc = run_convert(root, out)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["geometry"]["layer_kinds"], PATTERN)
            self.assertIn("rounded once", meta["checkpoint"]["experts"])
            ex = N.Experts(N.Checkpoint(root), PATTERN)
            b = mf.read("experts")[:ex.blob]
            up = ref["backbone.layers.1.mixer.experts.0.up_proj.weight"]
            codes, sc, s2 = C.nvfp4_quantize(up)
            self.assertEqual(b[:FF * S.nvfp4_row_bytes(ex.width_io)], up_rows(codes, sc).tobytes())

    def test_unknown_tensor_and_wrong_pattern_are_refused(self):
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            make_checkpoint(root, rng)
            cfg = json.loads((root / "config.json").read_text())
            cfg["hybrid_override_pattern"] = "ME*"
            (root / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(S.ConvertError):
                N.Plan(N.Checkpoint(root))
            cfg["hybrid_override_pattern"] = PATTERN
            (root / "config.json").write_text(json.dumps(cfg))
            extra = pathlib.Path(td) / "ckpt" / "extra.safetensors"
            write_safetensors(extra, {"backbone.layers.0.mixer.surprise.weight": ("BF16", f32_to_bf16(np.zeros((4, 4))))})
            with self.assertRaises(S.ConvertError):
                N.Plan(N.Checkpoint(root))


if __name__ == "__main__":
    unittest.main()
