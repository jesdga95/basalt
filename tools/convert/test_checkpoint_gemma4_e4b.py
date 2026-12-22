"""Tests for checkpoint_gemma4.py on a tiny E4B-shaped checkpoint: the per-layer embeddings (PLE), the layers that read an
earlier layer's keys and values (num_kv_shared_layers) and their owners in the meta, the E4B clipped-linear vision tower with
standardize=False, and the assistant drafter with an ordered (centroid) head drafted over its whole tied head.

    python3 tools/convert/test_checkpoint_gemma4_e4b.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_gemma4_e4b.py'"""
import json
import multiprocessing
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_gemma4 as G  # noqa: E402
import checkpoint_gemma4_metadata as M  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
from checkpoint_gemma4_config import kv_sources  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from test_checkpoint import write_safetensors  # noqa: E402

rng = np.random.default_rng(11)

# 6 layers, the last 3 reading the keys and values of the last layer of their kind before them (1 full, 2 sliding)
H, FF, VOCAB, HD, HD_FULL, NQ, NKV, PLE = 128, 128, 16, 64, 128, 2, 1, 128
KINDS = ["sliding_attention", "full_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
N, SHARED = len(KINDS), 3
OWNERS = [0, 1, 2, 1, 2, 1]
D_H, D_FF, D_NQ = 128, 256, 2   # the drafter


def bf16_values(shape) -> np.ndarray:
    x = rng.standard_normal(shape).astype(np.float32)
    return (x.view(np.uint32) & 0xFFFF0000).view(np.float32)


def text_config(**over) -> dict:
    tc = {"model_type": "gemma4_text", "num_hidden_layers": N, "hidden_size": H, "intermediate_size": FF,
          "vocab_size": VOCAB, "num_attention_heads": NQ, "num_key_value_heads": NKV, "num_global_key_value_heads": None,
          "head_dim": HD, "global_head_dim": HD_FULL, "layer_types": KINDS, "enable_moe_block": False,
          "attention_k_eq_v": False, "attention_bias": False, "hidden_size_per_layer_input": PLE,
          "vocab_size_per_layer_input": VOCAB, "num_kv_shared_layers": SHARED, "use_double_wide_mlp": False,
          "hidden_activation": "gelu_pytorch_tanh", "tie_word_embeddings": True, "max_position_embeddings": 4096,
          "rms_norm_eps": 1e-6, "sliding_window": 512, "final_logit_softcapping": 30.0,
          "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                              "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}}}
    tc.update(over)
    return tc


class Tensors:
    def __init__(self):
        self.v, self.t = {}, {}

    def add(self, name, sh):
        self.v[name] = bf16_values(sh)
        self.t[name] = ("BF16", sh, (self.v[name].view(np.uint32) >> 16).astype("<u2").tobytes())


def write_e4b(d: Path, shared_kv_weights: bool = False, **over) -> dict:
    """The checkpoint; `shared_kv_weights`: the sharing layers keep the k/v weights transformers ignores on load."""
    G._AMAX.clear()
    G._ROW_AMAX.clear()
    tc = text_config(**over)
    n_ple = tc["hidden_size_per_layer_input"]
    T, P = Tensors(), G.TEXT
    T.add(P + "embed_tokens.weight", (VOCAB, H))
    T.add(P + "norm.weight", (H,))
    if n_ple:
        T.add(P + "embed_tokens_per_layer.weight", (VOCAB, N * n_ple))
        T.add(P + "per_layer_model_projection.weight", (N * n_ple, H))
        T.add(P + "per_layer_projection_norm.weight", (n_ple,))
    for l, kind in enumerate(KINDS):
        L, hd = f"{P}layers.{l}.", HD_FULL if kind == "full_attention" else HD
        T.add(L + "input_layernorm.weight", (H,))
        T.add(L + "self_attn.q_proj.weight", (NQ * hd, H))
        if OWNERS[l] == l or shared_kv_weights:
            T.add(L + "self_attn.k_proj.weight", (NKV * hd, H))
            T.add(L + "self_attn.v_proj.weight", (NKV * hd, H))
            T.add(L + "self_attn.k_norm.weight", (hd,))
        T.add(L + "self_attn.o_proj.weight", (H, NQ * hd))
        T.add(L + "self_attn.q_norm.weight", (hd,))
        for k in ("post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            T.add(L + k + ".weight", (H,))
        T.add(L + "mlp.gate_proj.weight", (FF, H))
        T.add(L + "mlp.up_proj.weight", (FF, H))
        T.add(L + "mlp.down_proj.weight", (H, FF))
        T.add(L + "layer_scalar", (1,))
        if n_ple:
            T.add(L + "per_layer_input_gate.weight", (n_ple, H))
            T.add(L + "per_layer_projection.weight", (H, n_ple))
            T.add(L + "post_per_layer_input_norm.weight", (H,))
    write_safetensors(d / "model-00001-of-00001.safetensors", T.t)
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": tc, "image_token_id": 15}))
    return T.v


def write_drafter(d: Path, ordered: bool = True, **over) -> dict:
    kinds = ["sliding_attention", "full_attention"]
    tc = text_config(num_hidden_layers=2, hidden_size=D_H, intermediate_size=D_FF, num_attention_heads=D_NQ,
                     layer_types=kinds, num_kv_shared_layers=2, hidden_size_per_layer_input=0,
                     vocab_size_per_layer_input=0, final_logit_softcapping=None)
    tc.update(over)
    T, A = Tensors(), G.ASSIST
    T.add(A + "embed_tokens.weight", (VOCAB, D_H))
    T.add(A + "norm.weight", (D_H,))
    T.add("pre_projection.weight", (D_H, 2 * H))
    T.add("post_projection.weight", (H, D_H))
    for l, kind in enumerate(kinds):
        L, hd = f"{A}layers.{l}.", HD_FULL if kind == "full_attention" else HD
        T.add(L + "input_layernorm.weight", (D_H,))
        T.add(L + "self_attn.q_proj.weight", (D_NQ * hd, D_H))
        T.add(L + "self_attn.o_proj.weight", (D_H, D_NQ * hd))
        T.add(L + "self_attn.q_norm.weight", (hd,))
        for k in ("post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            T.add(L + k + ".weight", (D_H,))
        T.add(L + "mlp.gate_proj.weight", (D_FF, D_H))
        T.add(L + "mlp.up_proj.weight", (D_FF, D_H))
        T.add(L + "mlp.down_proj.weight", (D_H, D_FF))
        T.add(L + "layer_scalar", (1,))
    if ordered:   # 4 clusters of 4 tokens
        T.add("masked_embedding.centroids.weight", (4, D_H))
        T.t["masked_embedding.token_ordering"] = ("I64", (VOCAB,), np.arange(VOCAB, dtype="<i8").tobytes())
    write_safetensors(d / "model.safetensors", T.t)
    (d / "config.json").write_text(json.dumps({
        "model_type": "gemma4_assistant", "backbone_hidden_size": H, "use_ordered_embeddings": ordered,
        "num_centroids": 4, "centroid_intermediate_top_k": 2, "text_config": tc}))
    return T.v


class KvSources(unittest.TestCase):
    def test_e4b_reads_layers_22_and_23(self):
        kinds = (["sliding_attention"] * 5 + ["full_attention"]) * 7
        src = kv_sources({"num_hidden_layers": 42, "num_kv_shared_layers": 18, "layer_types": kinds})
        self.assertEqual(src[:24], list(range(24)))
        self.assertEqual(src[24:], [23 if k == "full_attention" else 22 for k in kinds[24:]])

    def test_no_sharing_is_every_layer_its_own(self):
        for shared in (0, None):
            self.assertEqual(kv_sources({"num_hidden_layers": 3, "num_kv_shared_layers": shared,
                                         "layer_types": ["sliding_attention"] * 3}), [0, 1, 2])
        self.assertEqual(kv_sources({"num_hidden_layers": 2, "layer_types": ["full_attention"] * 2}), [0, 1])

    def test_a_kind_with_no_owner_or_every_layer_shared_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "layer 2 reads the keys of a full_attention layer"):
            kv_sources({"num_hidden_layers": 3, "num_kv_shared_layers": 1,
                        "layer_types": ["sliding_attention", "sliding_attention", "full_attention"]})
        with self.assertRaisesRegex(S.ConvertError, "num_kv_shared_layers = 3"):
            kv_sources({"num_hidden_layers": 3, "num_kv_shared_layers": 3, "layer_types": ["sliding_attention"] * 3})


class E4bPlan(unittest.TestCase):
    def plan(self, d: Path, **kw):
        vals = write_e4b(d, **kw)
        return G.Plan(C.Checkpoint(d), None), vals

    def test_sharing_layers_have_no_keys_or_values(self):
        for keep in (False, True):   # the k/v weights transformers ignores on load may be in the checkpoint or not
            with tempfile.TemporaryDirectory() as tmp:
                plan, _ = self.plan(Path(tmp), shared_kv_weights=keep)
                self.assertEqual(plan.kv_src, OWNERS)
                for l in range(N):
                    b, own = f"blk.{l}.", OWNERS[l] == l
                    for n in ("attn_k.weight", "attn_k.scale", "attn_v.weight", "attn_v.scale", "attn_k_norm.weight"):
                        self.assertEqual(b + n in plan.tensors, own, (keep, b + n))
                    for n in ("attn_q.weight", "attn_output.weight", "attn_q_norm.weight", "ffn_down.weight"):
                        self.assertIn(b + n, plan.tensors)

    def test_per_layer_embeddings_forms_and_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, vals = self.plan(Path(tmp))
            t = plan.tensors
            W = N * PLE
            want = {"per_layer_token_embd.weight": ("BF16", [W, VOCAB]), "per_layer_model_proj.weight": ("F8_E4M3", [H, W]),
                    "per_layer_model_proj.scale": ("F32", [1]), "per_layer_proj_norm.weight": ("F32", [PLE])}
            for l in range(N):
                want.update({f"blk.{l}.inp_gate.weight": ("F8_E4M3", [H, PLE]), f"blk.{l}.inp_gate.scale": ("F32", [1]),
                             f"blk.{l}.proj.weight": ("F8_E4M3", [PLE, H]), f"blk.{l}.proj.scale": ("F32", [1]),
                             f"blk.{l}.post_norm.weight": ("F32", [H])})
            for name, (form, ne) in want.items():
                self.assertEqual((t[name].form, t[name].ne), (form, ne), name)
            src = vals[G.TEXT + "embed_tokens_per_layer.weight"]
            self.assertEqual(plan.float_bytes("per_layer_token_embd.weight"), (src.view(np.uint32) >> 16).astype("<u2").tobytes())
            gate = vals[G.TEXT + "layers.4.per_layer_input_gate.weight"]
            sc = G._f8_scale(float(np.abs(gate).max()))
            self.assertEqual(plan.float_bytes("blk.4.inp_gate.scale"), np.array([sc], "<f4").tobytes())
            with multiprocessing.Pool(1) as pool:
                got = b"".join(plan.chunks("blk.4.inp_gate.weight", pool))
            self.assertEqual(got, Q.e4m3_round(gate.astype(np.float64) / np.float64(sc)).tobytes())

    def test_per_layer_embeddings_the_engine_does_not_run_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(S.ConvertError, "per-layer inputs of 64 values"):
                self.plan(Path(tmp), hidden_size_per_layer_input=64)
            with self.assertRaisesRegex(S.ConvertError, "over a vocabulary of 8"):
                self.plan(Path(tmp), vocab_size_per_layer_input=8)

    def test_a_per_layer_tensor_the_plan_misses_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b(d)
            cfg = json.loads((d / "config.json").read_text())
            cfg["text_config"]["hidden_size_per_layer_input"] = 0
            (d / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(S.ConvertError, "no pack counterpart"):
                G.Plan(C.Checkpoint(d), None)


class E4bMeta(unittest.TestCase):
    def kv(self, **over):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "text_config": text_config(**over),
                                                       "image_token_id": 15}))
            (d / "model-00001-of-00001.safetensors").write_bytes(b"")
            ck = mock.Mock(config=json.loads((d / "config.json").read_text()), dir=d)
            ck.text = ck.config["text_config"]
            with mock.patch.object(G, "tokenizer_kv", return_value={}):
                return G.model_kv(ck, None, "Tiny")

    def test_the_owners_and_the_per_layer_width(self):
        kv = self.kv()
        self.assertEqual(kv["gemma4.attention.kv_source"], OWNERS)
        self.assertEqual(kv["gemma4.per_layer_input_length"], PLE)
        self.assertEqual(kv["gemma4.per_layer_embedding_scale"], M._bf16_value(np.sqrt(PLE)))

    def test_a_model_without_them_has_no_new_keys(self):
        kv = self.kv(hidden_size_per_layer_input=0, num_kv_shared_layers=0)
        for k in ("gemma4.attention.kv_source", "gemma4.per_layer_input_length", "gemma4.per_layer_embedding_scale"):
            self.assertNotIn(k, kv)


def write_e4b_vision(d: Path, n_layers: int = 2, clamp_overrides: dict | None = None,
                     drop_keys: set[str] | None = None, extra_tensors: dict | None = None,
                     vision_cfg: dict | None = None) -> dict:
    VH, VHEADS, VHD, VFF, PATCH, POOL, TABLE, TEXT_H = 8, 2, 4, 12, 2, 3, 5, 16
    V = G.VISION
    T = Tensors()
    drop_keys = drop_keys or set()
    clamp_overrides = clamp_overrides or {}

    def add_scalar(name: str, val: float):
        if name in drop_keys:
            return
        arr = np.array(val, dtype=np.float32)
        b16 = (arr.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
        T.v[name] = b16
        T.t[name] = ("BF16", (), (b16.view(np.uint32) >> 16).astype("<u2").tobytes())

    T.add(V + "patch_embedder.input_proj.weight", (VH, 3 * PATCH * PATCH))
    T.add(V + "patch_embedder.position_embedding_table", (2, TABLE, VH))
    T.add("model.embed_vision.embedding_projection.weight", (TEXT_H, VH))
    T.add("model.language_model.norm.weight", (TEXT_H,))
    for l in range(n_layers):
        B = f"{V}encoder.layers.{l}."
        for norm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            T.add(B + norm + ".weight", (VH,))
        T.add(B + "self_attn.q_norm.weight", (VHD,))
        T.add(B + "self_attn.k_norm.weight", (VHD,))
        for proj in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"):
            T.add(B + proj + ".linear.weight", (VH, VH))
        T.add(B + "mlp.gate_proj.linear.weight", (VFF, VH))
        T.add(B + "mlp.up_proj.linear.weight", (VFF, VH))
        T.add(B + "mlp.down_proj.linear.weight", (VH, VFF))
        qkv_in = (-6.0 - l, 6.0 + l)
        gu_in = (-2.5 - l, 2.5 + l)
        for idx, (hf_name, _) in enumerate(G.VISION_CLAMP_LINEARS):
            if hf_name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                imin, imax = qkv_in
            elif hf_name in ("mlp.gate_proj", "mlp.up_proj"):
                imin, imax = gu_in
            else:
                imin, imax = (-4.0 - l - idx, 4.0 + l + idx)
            defaults = {"input_min": imin, "input_max": imax,
                        "output_min": -10.0 - l - idx, "output_max": 10.0 + l + idx}
            for b, val in defaults.items():
                key = f"{B}{hf_name}.{b}"
                add_scalar(key, clamp_overrides.get(key, val))
    for k, sh in (extra_tensors or {}).items():
        T.add(k, sh)
    write_safetensors(d / "model-00001-of-00001.safetensors", T.t)
    vc = {"model_type": "gemma4_vision", "hidden_activation": "gelu_pytorch_tanh", "attention_bias": False,
          "use_clipped_linears": True, "standardize": False, "hidden_size": VH, "patch_size": PATCH,
          "pooling_kernel_size": POOL, "num_attention_heads": VHEADS, "head_dim": VHD, "intermediate_size": VFF,
          "num_hidden_layers": n_layers, "rms_norm_eps": 1e-6, "position_embedding_size": TABLE,
          "default_output_length": 280, "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}
    vc.update(vision_cfg or {})
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "vision_config": vc,
                                               "text_config": {"model_type": "gemma4_text", "hidden_size": TEXT_H}}))
    (d / "processor_config.json").write_text(json.dumps({"image_processor": {
        "patch_size": PATCH, "pooling_kernel_size": POOL, "do_normalize": False, "image_mean": [0.0] * 3,
        "image_std": [1.0] * 3, "max_soft_tokens": 280}}))
    return T.v


class E4bVision(unittest.TestCase):
    def runs(self, vc: dict) -> tuple[bool, bool]:
        from test_checkpoint_gemma4 import Fixture
        with tempfile.TemporaryDirectory() as tmp:
            Fixture(Path(tmp), vision_cfg=vc)
            ck = C.Checkpoint(Path(tmp))
            return G.has_vision(ck), G.runs_vision(ck)

    def test_the_e4b_tower_goes_in(self):
        self.assertEqual(self.runs({"hidden_size": 768, "num_attention_heads": 12, "head_dim": 64,
                                    "use_clipped_linears": True, "standardize": False}), (True, True))

    def test_the_31b_tower_goes_in(self):
        self.assertEqual(self.runs({"hidden_size": 1152, "num_attention_heads": 16, "head_dim": 72}), (True, True))

    def test_an_unsupported_tower_stays_out(self):
        self.assertEqual(self.runs({"hidden_size": 512, "num_attention_heads": 8, "head_dim": 64}), (True, False))

    def test_clipped_linears_and_identity_standardize(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vals = write_e4b_vision(d, n_layers=2)
            ck = C.Checkpoint(d)
            out = d / "mmproj.gguf"
            G.mmproj(ck, out, "TinyE4B")
            g = GGUFFile(out)
            raw = out.read_bytes()
            t = {x.name: x for x in g.tensors}

            def f32_vals(name):
                x = t[name]
                self.assertEqual(x.type_name, "F32", name)
                at = g.data_start + x.offset
                return np.frombuffer(raw[at:at + 4 * x.elements], "<f4")

            # 1 patch + 2 global + 2 identity std + 2 * (13 block + 28 clamp) = 87 tensors
            self.assertEqual(len(t), 1 + 2 + 2 + 2 * (13 + 28))
            self.assertEqual(t["v.std_bias"].shape, [8])
            self.assertEqual(t["v.std_scale"].shape, [8])
            np.testing.assert_array_equal(f32_vals("v.std_bias"), np.zeros(8, dtype=np.float32))
            np.testing.assert_array_equal(f32_vals("v.std_scale"), np.ones(8, dtype=np.float32))

            clamp_count = 0
            for l in range(2):
                for hf_name, gguf_name in G.VISION_CLAMP_LINEARS:
                    for b in G.CLAMP_BOUNDS:
                        gname = f"v.blk.{l}.{gguf_name}.{b}"
                        src_name = f"{G.VISION}encoder.layers.{l}.{hf_name}.{b}"
                        self.assertIn(gname, t)
                        self.assertEqual(t[gname].shape, [1])
                        np.testing.assert_array_equal(f32_vals(gname), np.array([float(vals[src_name])], "<f4"))
                        clamp_count += 1
            self.assertEqual(clamp_count, 56)

            note = G._vision_source_note(ck.config["vision_config"])
            self.assertIn("clamp", note)
            self.assertIn("std_bias/v.std_scale", note)

    def test_missing_clamp_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            missing = G.VISION + "encoder.layers.1.mlp.down_proj.output_max"
            write_e4b_vision(d, n_layers=2, drop_keys={missing})
            with self.assertRaisesRegex(S.ConvertError, "use_clipped_linears.*output_max"):
                G.mmproj(C.Checkpoint(d), d / "mmproj.gguf", "TinyE4B")

    def test_mismatched_qkv_or_gate_up_input_clamps_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_vision(d, n_layers=1, clamp_overrides={
                G.VISION + "encoder.layers.0.self_attn.k_proj.input_max": 99.0})
            with self.assertRaisesRegex(S.ConvertError, "q/k/v input clamp bounds differ"):
                G.mmproj(C.Checkpoint(d), d / "mmproj.gguf", "TinyE4B")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_vision(d, n_layers=1, clamp_overrides={
                G.VISION + "encoder.layers.0.mlp.up_proj.input_min": -99.0})
            with self.assertRaisesRegex(S.ConvertError, "gate/up input clamp bounds differ"):
                G.mmproj(C.Checkpoint(d), d / "mmproj.gguf", "TinyE4B")

    def test_inverted_clamp_and_unexpected_std_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_vision(d, n_layers=1, clamp_overrides={
                G.VISION + "encoder.layers.0.self_attn.o_proj.output_min": 50.0,
                G.VISION + "encoder.layers.0.self_attn.o_proj.output_max": 10.0})
            with self.assertRaisesRegex(S.ConvertError, "inverted clamp bounds"):
                G.mmproj(C.Checkpoint(d), d / "mmproj.gguf", "TinyE4B")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_vision(d, n_layers=1, extra_tensors={G.VISION + "std_bias": (8,)})
            with self.assertRaisesRegex(S.ConvertError, "no pack counterpart.*std_bias"):
                G.mmproj(C.Checkpoint(d), d / "mmproj.gguf", "TinyE4B")


class E4bDrafter(unittest.TestCase):
    def plan(self, **over):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        (d / "model").mkdir()
        (d / "assistant").mkdir()
        write_e4b(d / "model")
        vals = write_drafter(d / "assistant", **over)
        return G.Plan(C.Checkpoint(d / "model"), C.Checkpoint(d / "assistant", single=True)), vals

    def test_an_ordered_head_drafts_over_the_whole_tied_head(self):
        plan, vals = self.plan()
        self.assertTrue(plan.d_ordered)
        head = plan.tensors["assistant.head.weight"]
        self.assertEqual((head.form, head.src, head.ne), ("F8_E4M3", G.ASSIST + "embed_tokens.weight", [D_H, VOCAB]))
        self.assertEqual(plan.tensors["assistant.head.scale"].how, "row_scales")
        self.assertFalse([n for n, t in plan.tensors.items() if "centroid" in t.src or "token_ordering" in t.src])
        emb = vals[G.ASSIST + "embed_tokens.weight"]
        sc = Q.f8q_row_scales(np.abs(emb).max(-1))
        self.assertEqual(plan.float_bytes("assistant.head.scale"), sc.astype("<f4").tobytes())
        with multiprocessing.Pool(1) as pool:
            got = b"".join(plan.chunks("assistant.head.weight", pool))
        self.assertEqual(got, Q.e4m3_round(emb.astype(np.float64) / sc.astype(np.float64)[:, None]).tobytes())
        for l in range(2):   # every drafter layer reads the model's keys: no projection of its own
            self.assertNotIn(f"assistant.blk.{l}.attn_k.weight", plan.tensors)

    def test_a_plain_head_still_converts(self):
        plan, _ = self.plan(ordered=False)
        self.assertFalse(plan.d_ordered)
        self.assertIn("assistant.head.weight", plan.tensors)

    def test_a_drafter_with_per_layer_inputs_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "the drafter has per-layer inputs"):
            self.plan(hidden_size_per_layer_input=PLE)




def write_e4b_audio(d: Path, n_layers: int = 2, clipped: bool = True, clamp_overrides: dict | None = None,
                    drop_keys: set[str] | None = None, extra_tensors: dict | None = None,
                    audio_cfg: dict | None = None) -> dict:
    AH, AHEADS, AFF, AOUT, AC0, AC1, AK, TEXT_H = 16, 2, 32, 24, 8, 4, 5, 16
    AHD = AH // AHEADS
    A = G.AUDIO
    T = Tensors()
    drop_keys = drop_keys or set()
    clamp_overrides = clamp_overrides or {}

    def add_scalar(name: str, val: float):
        if name in drop_keys:
            return
        arr = np.array(val, dtype=np.float32)
        b16 = (arr.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
        T.v[name] = b16
        T.t[name] = ("BF16", (), (b16.view(np.uint32) >> 16).astype("<u2").tobytes())

    T.add(A + "subsample_conv_projection.layer0.conv.weight", (AC0, 1, 3, 3))
    T.add(A + "subsample_conv_projection.layer0.norm.weight", (AC0,))
    T.add(A + "subsample_conv_projection.layer1.conv.weight", (AC1, AC0, 3, 3))
    T.add(A + "subsample_conv_projection.layer1.norm.weight", (AC1,))
    T.add(A + "subsample_conv_projection.input_proj_linear.weight", (AH, AH))
    T.add(A + "output_proj.weight", (AOUT, AH))
    T.add(A + "output_proj.bias", (AOUT,))
    T.add("model.embed_audio.embedding_projection.weight", (TEXT_H, AOUT))
    T.add("model.language_model.norm.weight", (TEXT_H,))
    for l in range(n_layers):
        B = f"{A}layers.{l}."
        for ff in ("feed_forward1", "feed_forward2"):
            T.add(f"{B}{ff}.pre_layer_norm.weight", (AH,))
            T.add(f"{B}{ff}.ffw_layer_1.linear.weight", (AFF, AH))
            T.add(f"{B}{ff}.ffw_layer_2.linear.weight", (AH, AFF))
            T.add(f"{B}{ff}.post_layer_norm.weight", (AH,))
        T.add(B + "norm_pre_attn.weight", (AH,))
        for proj in ("q_proj", "k_proj", "v_proj", "post"):
            T.add(f"{B}self_attn.{proj}.linear.weight", (AH, AH))
        T.add(B + "self_attn.relative_k_proj.weight", (AH, AH))
        T.add(B + "self_attn.per_dim_scale", (AHD,))
        T.add(B + "norm_post_attn.weight", (AH,))
        T.add(B + "lconv1d.pre_layer_norm.weight", (AH,))
        T.add(B + "lconv1d.linear_start.linear.weight", (2 * AH, AH))
        T.add(B + "lconv1d.depthwise_conv1d.weight", (AH, 1, AK))
        T.add(B + "lconv1d.conv_norm.weight", (AH,))
        T.add(B + "lconv1d.linear_end.linear.weight", (AH, AH))
        T.add(B + "norm_out.weight", (AH,))
        if clipped:
            qkv_in = (-12.0 - l, 12.0 + l)
            for idx, (hf_name, _) in enumerate(G.AUDIO_CLAMP_LINEARS):
                if hf_name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    imin, imax = qkv_in
                else:
                    imin, imax = (-8.0 - l - idx, 8.0 + l + idx)
                defaults = {"input_min": imin, "input_max": imax,
                            "output_min": -16.0 - l - idx, "output_max": 16.0 + l + idx}
                for b, val in defaults.items():
                    key = f"{B}{hf_name}.{b}"
                    add_scalar(key, clamp_overrides.get(key, val))
    for k, sh in (extra_tensors or {}).items():
        T.add(k, sh)
    write_safetensors(d / "model-00001-of-00001.safetensors", T.t)
    ac = {"model_type": "gemma4_audio", "hidden_act": "silu", "hidden_size": AH, "num_attention_heads": AHEADS,
          "num_hidden_layers": n_layers, "output_proj_dims": AOUT, "subsampling_conv_channels": [AC0, AC1],
          "conv_kernel_size": AK, "attention_chunk_size": 12, "attention_context_left": 13,
          "attention_context_right": 0, "attention_logit_cap": 50.0, "residual_weight": 0.5,
          "rms_norm_eps": 1e-6, "use_clipped_linears": clipped}
    ac.update(audio_cfg or {})
    (d / "config.json").write_text(json.dumps({"model_type": "gemma4", "audio_config": ac,
                                               "text_config": {"model_type": "gemma4_text", "hidden_size": TEXT_H}}))
    (d / "processor_config.json").write_text(json.dumps({
        "audio_ms_per_token": 40, "audio_seq_length": 750,
        "feature_extractor": {"feature_size": 128, "sampling_rate": 16000, "frame_length": 320,
                              "hop_length": 160, "fft_length": 512, "mel_floor": 0.001,
                              "min_frequency": 0.0, "max_frequency": 8000.0}}))
    return T.v


class E4bAudio(unittest.TestCase):
    def runs(self, ac: dict) -> tuple[bool, bool]:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_audio(d, n_layers=1, audio_cfg=ac)
            ck = C.Checkpoint(d)
            return G.has_audio(ck), G.runs_audio(ck)

    def test_e4b_audio_shape_goes_in_and_unknown_stays_out(self):
        self.assertEqual(self.runs({"hidden_size": 1024, "num_attention_heads": 8,
                                    "num_hidden_layers": 12, "output_proj_dims": 1536}), (True, True))
        self.assertEqual(self.runs({"hidden_size": 512, "num_attention_heads": 4,
                                    "num_hidden_layers": 6, "output_proj_dims": 768}), (True, False))

    def test_audio_mmproj_tensors_transforms_metadata_and_clamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            vals = write_e4b_audio(d, n_layers=2, clipped=True)
            ck = C.Checkpoint(d)
            out = d / "audio_mmproj.gguf"
            G.audio_mmproj(ck, out, "TinyE4B")
            g = GGUFFile(out)
            raw = out.read_bytes()
            t = {x.name: x for x in g.tensors}
            md = g.metadata

            self.assertEqual(md["general.architecture"], "clip")
            self.assertTrue(md["clip.has_audio_encoder"])
            self.assertEqual(md["clip.audio.projector_type"], "gemma4a")
            self.assertEqual(md["clip.audio.num_mel_bins"], 128)
            self.assertEqual(md["clip.audio.embedding_length"], 16)
            self.assertEqual(md["clip.audio.feed_forward_length"], 32)
            self.assertEqual(md["clip.audio.block_count"], 2)
            self.assertEqual(md["clip.audio.attention.head_count"], 2)
            self.assertEqual(md["clip.audio.output_proj_dims"], 24)
            self.assertEqual(md["clip.audio.subsampling_conv_channels"], [8, 4])
            self.assertEqual(md["clip.audio.chunk_size"], 12)
            self.assertEqual(md["clip.audio.conv_kernel_size"], 5)
            self.assertEqual(md["clip.audio.attention.context_left"], 13)
            self.assertEqual(md["clip.audio.attention.context_right"], 0)
            self.assertEqual(md["clip.audio.max_seq_length"], 750)

            # 8 global + 2 * (22 block + 40 clamp) = 132 tensors
            self.assertEqual(len(t), 8 + 2 * (22 + 40))

            def read_vals(name):
                x = t[name]
                at = g.data_start + x.offset
                if x.type_name == "F32":
                    return np.frombuffer(raw[at:at + 4 * x.elements], "<f4")
                return (np.frombuffer(raw[at:at + 2 * x.elements], "<u2").astype(np.uint32) << 16).view(np.float32)

            # Shapes & special transforms
            self.assertEqual((t["a.conv1d.0.weight"].type_name, t["a.conv1d.0.weight"].shape), ("F32", [3, 3, 1, 8]))
            self.assertEqual((t["a.conv1d.1.weight"].type_name, t["a.conv1d.1.weight"].shape), ("F32", [3, 3, 8, 4]))
            self.assertEqual((t["a.blk.0.conv_dw.weight"].type_name, t["a.blk.0.conv_dw.weight"].shape), ("F32", [5, 16]))
            self.assertEqual((t["mm.a.input_projection.weight"].type_name, t["mm.a.input_projection.weight"].shape), ("BF16", [24, 16]))

            # per_dim_scale has softplus pre-applied
            raw_pds = vals[G.AUDIO + "layers.0.self_attn.per_dim_scale"]
            want_pds = G._softplus_f32(raw_pds)
            np.testing.assert_array_equal(read_vals("a.blk.0.per_dim_scale.weight"), want_pds)

            # conv_norm / norm_conv swap matches llama.cpp gemma4a
            np.testing.assert_array_equal(read_vals("a.blk.0.conv_norm.weight"), vals[G.AUDIO + "layers.0.lconv1d.pre_layer_norm.weight"])
            np.testing.assert_array_equal(read_vals("a.blk.0.norm_conv.weight"), vals[G.AUDIO + "layers.0.lconv1d.conv_norm.weight"])

            # All 80 clamp tensors present and exact
            clamps = [n for n in t if n.endswith((".input_min", ".input_max", ".output_min", ".output_max"))]
            self.assertEqual(len(clamps), 80)
            for l in range(2):
                for hf_name, gguf_name in G.AUDIO_CLAMP_LINEARS:
                    for b in G.CLAMP_BOUNDS:
                        gname = f"a.blk.{l}.{gguf_name}.{b}"
                        src_name = f"{G.AUDIO}layers.{l}.{hf_name}.{b}"
                        self.assertEqual((t[gname].type_name, t[gname].shape), ("F32", [1]))
                        np.testing.assert_array_equal(read_vals(gname), np.array([float(vals[src_name])], "<f4"))

    def test_audio_unclipped_and_fail_closed_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_audio(d, n_layers=1, clipped=False)
            out = d / "audio_unclipped.gguf"
            G.audio_mmproj(C.Checkpoint(d), out, "TinyE4B")
            self.assertEqual(len(GGUFFile(out).tensors), 8 + 22)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            missing = G.AUDIO + "layers.0.lconv1d.linear_end.output_min"
            write_e4b_audio(d, n_layers=1, clipped=True, drop_keys={missing})
            with self.assertRaisesRegex(S.ConvertError, "use_clipped_linears.*output_min"):
                G.audio_mmproj(C.Checkpoint(d), d / "a.gguf", "TinyE4B")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_audio(d, n_layers=1, clipped=True, extra_tensors={G.AUDIO + "layers.0.unknown_tensor": (16,)})
            with self.assertRaisesRegex(S.ConvertError, "audio tensors with no pack counterpart"):
                G.audio_mmproj(C.Checkpoint(d), d / "a.gguf", "TinyE4B")

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_e4b_audio(d, n_layers=1, clipped=True, clamp_overrides={
                G.AUDIO + "layers.0.self_attn.v_proj.input_max": 999.0})
            with self.assertRaisesRegex(S.ConvertError, "q/k/v input clamp bounds differ"):
                G.audio_mmproj(C.Checkpoint(d), d / "a.gguf", "TinyE4B")


if __name__ == "__main__":
    unittest.main()
