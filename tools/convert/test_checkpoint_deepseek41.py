"""A tiny synthetic checkpoint in the form of DeepSeek's DeepSeek-V4.1 release (MXFP4 experts, FP8 projections with
32 x 32 block scales, an FP8 Engram table, the DSpark drafter as mtp.*, the vision tower) converted with --checkpoint
alone: every section against the definition of its form, then with the shards streamed (deleted once used); and the
Engram hash constants against the values llama.cpp's converter wrote for DeepSeek-V4.1-Flash-1017."""
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import checkpoint_deepseek41 as D  # noqa: E402
import convert  # noqa: E402
import deepseek41_release as R  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402
from checkpoint_experts import mxfp4_rows  # noqa: E402

L, E, H, FF, KV, DE = 2, 4, 128, 128, 40, 2       # layers, experts, hidden, expert FF, Engram kv rows, drafter experts
VE, VF, PATCH = 64, 96, 2                         # vision width, vision FF, patch side
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
B2U = R._bytes_to_unicode()


def write_safetensors(path: Path, tensors: dict):
    """tensors: name -> (dtype, shape, bytes)."""
    head, data, at = {}, [], 0
    for name, (dt, shape, raw) in tensors.items():
        head[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        data.append(raw)
        at += len(raw)
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(data))


def ref_mxfp4(codes, scales):
    """ggml MXFP4 by its definition: per 32 values the scale, then value j in the low nibble of byte j, j + 16 high."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    v = np.empty((rows, cols), np.uint8)
    v[:, 0::2], v[:, 1::2] = codes & 15, codes >> 4
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            q = v[r, 32 * b:32 * b + 32]
            out.append(int(scales[r, b]))
            out += bytes((q[:16] | (q[16:] << 4)).astype(np.uint8))
    return bytes(out)


def ref_mxfp8(codes, block_scales):
    """MXFP8 (type 46) by its definition: per 128 values the four 32-value scales (here each one's 32 x 32 block
    scale), then the 128 codes."""
    rows, cols = codes.shape
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 128):
            out += bytes(int(block_scales[r // 32, (128 * b + 32 * s) // 32]) for s in range(4))
            out += codes[r, 128 * b:128 * b + 128].tobytes()
    return bytes(out)


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        rng = self.rng = np.random.default_rng(11)
        self.src = {}     # name -> numpy array of the stored codes / bits
        ck = self.ck = self.t / "ck"
        ck.mkdir()
        self.tokens = ["a", "b", "A", "Ġ", "Ġa", "".join(B2U[b] for b in "া".encode())]
        added = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>"]
        self.V = len(self.tokens) + len(added)
        tj = {"model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(self.tokens)}, "merges": ["Ġ a"]},
              "decoder": {"type": "ByteLevel"},
              "added_tokens": [{"id": len(self.tokens) + i, "content": c, "special": i < 2} for i, c in enumerate(added)]}
        (ck / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
        (ck / "tokenizer_config.json").write_text(json.dumps({"bos_token": added[0], "eos_token": added[1],
                                                              "pad_token": added[1], "add_bos_token": False}))
        (ck / "chat_template.jinja").write_text("{{ messages }}")
        self.primes = R.engram_primes(1, 2, 2, 16)
        self.rows = sum(p for per in self.primes[0] for p in per)
        _, cvocab = R.engram_token_map(self.tokens + added, set(range(len(self.tokens), self.V)))
        tc = {"vocab_size": self.V, "hidden_size": H, "moe_intermediate_size": FF, "num_hidden_layers": L,
              "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "qk_rope_head_dim": 16,
              "q_lora_rank": 40, "o_lora_rank": 32, "o_groups": 2, "hidden_act": "silu", "swiglu_limit": 10.0,
              "rms_norm_eps": 1e-20, "max_position_embeddings": 4096, "rope_theta": 10000,
              "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                               "original_max_position_embeddings": 1024},
              "n_routed_experts": E, "n_shared_experts": 1, "num_experts_per_tok": 2, "scoring_func": "sqrtsoftplus",
              "norm_topk_prob": True, "routed_scaling_factor": 1.5, "sliding_window": 128, "compress_ratios": [0, 2, 0],
              "compress_rope_theta": 160000, "kv_source_layer_ids": [1], "index_source_layer_ids": [1],
              "index_n_heads": 2, "index_head_dim": 32, "index_topk": 16, "candidate_source_layer_id": 1,
              "candidate_topk_blocks": 8, "candidate_block_size": 8, "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
              "engram_layer_ids": [1], "engram_num_embeddings": [self.rows], "engram_max_ngram_size": 2,
              "engram_vocab_size": 16, "engram_n_heads": 2, "engram_head_dim": 256, "engram_pad_token_id": 2,
              "engram_compressed_vocab_size": cvocab, "num_nextn_predict_layers": 1, "dspark_block_size": 5,
              "dspark_noise_token_id": 3, "dspark_target_layer_ids": [1], "dspark_markov_rank": 16,
              "dspark_n_routed_experts": DE, "dspark_num_experts_per_tok": 1}
        vc = {"num_hidden_layers": 1, "hidden_size": VE, "num_attention_heads": 2, "intermediate_size": VF,
              "patch_size": PATCH, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 1024,
              "max_wh_ratio": None, "rope_theta": 10000}
        (ck / "config.json").write_text(json.dumps({"model_type": "deepseek_v41", "text_config": tc, "vision_config": vc}))
        shards = [{} for _ in range(7)]

        def put(i, name, dt, arr):
            self.src[name] = arr
            shards[i][name] = (dt, arr.shape, arr.tobytes())

        def bf16(i, name, shape):
            put(i, name, "BF16", (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype("<u2"))

        def f32(i, name, shape):
            put(i, name, "F32", rng.standard_normal(shape).astype("<f4"))

        def fp8(i, name, rows, cols):
            codes = rng.integers(0, 0x7E, (rows, cols), dtype=np.uint8) | (rng.integers(0, 2, (rows, cols), dtype=np.uint8) << 7)
            put(i, name, "F8_E4M3", codes)
            put(i, name[:-7] + ".scale", "F8_E8M0", rng.integers(118, 130, ((rows + 31) // 32, (cols + 31) // 32), dtype=np.uint8))

        def experts(i, prefix, n):
            for e in range(n):
                for r, (rows, cols) in (("w1", (FF, H)), ("w3", (FF, H)), ("w2", (H, FF))):
                    p = f"{prefix}.ffn.experts.{e}.{r}."
                    put(i, p + "weight", "I8", rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8))
                    put(i, p + "scale", "F8_E8M0", rng.integers(110, 135, (rows, cols // 32), dtype=np.uint8))

        def layer(i, p):
            fp8(i, p + ".attn.wq_a.weight", 40, H)
            fp8(i, p + ".attn.wo_b.weight", H, 256)
            bf16(i, p + ".attn_norm.weight", (H,))
            bf16(i, p + ".ffn.gate.weight", (E if p.startswith("layers") else DE, H))
            f32(i, p + ".ffn.gate.bias", (E if p.startswith("layers") else DE,))
            f32(i, p + ".attn.attn_sink", (2,))
            f32(i, p + ".hc_attn_fn", (24, 4 * H))
            fp8(i, p + ".ffn.shared_experts.w1.weight", FF, H)

        # shard 0: aligner and the vision block; 1: embeddings and picture markers; 2, 3: the layers;
        # 4: norm and head; 5: the drafter; 6: the Engram table and its gate and kv
        bf16(0, "aligner.w1.weight", (H, 9 * VE))
        bf16(0, "aligner.w1.bias", (H,))
        bf16(0, "vision.blocks.0.mlp.w1.weight", (2 * VF, VE))
        bf16(0, "vision.blocks.0.attn.wqkv.bias", (3 * VE,))
        bf16(0, "vision.patch_embed.proj.weight", (VE, 3 * PATCH * PATCH))
        bf16(1, "embed.weight", (self.V, H))
        bf16(1, "image_newline", (H,))
        for l in range(L):
            layer(2 + l, f"layers.{l}")
            experts(2 + l, f"layers.{l}", E)
        fp8(2, "layers.0.attn.indexer.wq_b.weight", 64, 40)
        bf16(3, "layers.1.attn.compressor.wkv.weight", (32, H))
        bf16(4, "norm.weight", (H,))
        bf16(4, "head.weight", (self.V, H))
        layer(5, "mtp.0")
        experts(5, "mtp.0", DE)
        f32(5, "mtp.0.ffn.gate.bias_vl", (DE,))
        fp8(5, "mtp.0.main_proj.weight", H, 3 * H)
        bf16(5, "mtp.0.main_norm.weight", (H,))
        bf16(5, "mtp.0.norm.weight", (H,))
        bf16(5, "mtp.0.markov_head.embed.weight", (self.V, 16))
        bf16(5, "mtp.0.confidence_head.proj.weight", (1, H + 16))
        put(6, "layers.1.engram.embed.weight", "F8_E4M3", rng.integers(0, 0x7E, (self.rows, 256), dtype=np.uint8))
        put(6, "layers.1.engram.embed.scale", "F8_E8M0", rng.integers(110, 130, (self.rows, 8), dtype=np.uint8))
        bf16(6, "layers.1.engram.q_weight", (4, H))
        bf16(6, "layers.1.engram.k_weight", (4, H))
        fp8(6, "layers.1.engram.wkv.weight", KV, 256)
        where = {}
        for i, s in enumerate(shards):
            f = f"model-{i + 1:05d}-of-00007.safetensors"
            write_safetensors(ck / f, s)
            where.update({n: f for n in s})
        (ck / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))

    def tearDown(self):
        self.tmp.cleanup()

    def run_ck(self, out, ck=None, stream=False):
        a = dict(checkpoint=str(ck or self.ck), out=str(self.t / out), stream_shards=stream, workers=2, name="Tiny-DS",
                 force=False)
        D.build(type("A", (), a)(), convert.Job, convert.source_record)
        return ModelFile(str(self.t / out))

    def f32(self, name):
        return (self.src[name].astype(np.uint32) << 16).view(np.float32)

    def test_sections(self):
        m = self.run_ck("ds.basalt")
        meta = json.loads(m.read("meta"))
        # experts: each [gate | up | down] by the MXFP4 definition, layer after layer
        want = b"".join(ref_mxfp4(self.src[f"layers.{l}.ffn.experts.{e}.{r}.weight"], self.src[f"layers.{l}.ffn.experts.{e}.{r}.scale"])
                        for l in range(L) for e in range(E) for r in D.ROLES)
        self.assertEqual(m.read("experts"), want)
        lay = m.read("experts.layout").decode().splitlines()
        self.assertTrue(lay[0].startswith("# experts v5"))
        blob = len(want) // (L * E)
        self.assertEqual(lay[1:], [f"{l} 39 39 {l * E * blob} {blob}" for l in range(L)])
        # gguf: FP8 as MXFP8 (bytes by definition, values the checkpoint's), BF16 where the engine reads BF16, F32 widened
        gg, t = m.read("gguf"), meta["tensors"]

        def tensor(n):
            return gg[t[n]["offset"]:t[n]["offset"] + t[n]["bytes"]]
        for l in range(L):
            for src, dst in (("attn.wq_a", "attn_q_a"), ("attn.wo_b", "attn_output_b"), ("ffn.shared_experts.w1", "ffn_gate_shexp")):
                codes, sc = self.src[f"layers.{l}.{src}.weight"], self.src[f"layers.{l}.{src}.scale"]
                n = f"blk.{l}.{dst}.weight"
                self.assertEqual((t[n]["type"], t[n]["type_id"], t[n]["shape"]), ("MXFP8", 46, [codes.shape[1], codes.shape[0]]))
                self.assertEqual(tensor(n), ref_mxfp8(codes, sc))
                self.assertTrue(np.array_equal(D.mxfp8_values(np.frombuffer(tensor(n), np.uint8)),
                                               D.fp8_values(codes, sc).reshape(-1)))
            self.assertEqual(tensor(f"blk.{l}.attn_norm.weight"), self.f32(f"layers.{l}.attn_norm.weight").tobytes())
            self.assertEqual(t[f"blk.{l}.ffn_gate_inp.weight"]["type"], "F32")
            self.assertEqual(tensor(f"blk.{l}.attn_sinks.weight"), self.src[f"layers.{l}.attn.attn_sink"].tobytes())
        wq = self.src["layers.0.attn.indexer.wq_b.weight"], self.src["layers.0.attn.indexer.wq_b.scale"]
        self.assertEqual(t["blk.0.indexer.attn_q_b.weight"]["type"], "BF16")
        self.assertEqual(tensor("blk.0.indexer.attn_q_b.weight"),
                         (D.fp8_values(*wq).view(np.uint32) >> 16).astype("<u2").tobytes())
        self.assertEqual(tensor("blk.1.attn_compressor_kv.weight"), self.src["layers.1.attn.compressor.wkv.weight"].tobytes())
        self.assertEqual(tensor("token_embd.weight"), self.src["embed.weight"].tobytes())
        self.assertEqual((t["output.weight"]["type"], tensor("output.weight")), ("BF16", self.src["head.weight"].tobytes()))
        q, k = self.f32("layers.1.engram.q_weight"), self.f32("layers.1.engram.k_weight")
        self.assertEqual(tensor("blk.1.engram_gate.weight"), (q * k).astype("<f4").tobytes())
        self.assertEqual(t["blk.1.engram_kv.weight"]["type"], "MXFP8")
        self.assertFalse(any(k.startswith(("dspark/", "vision/")) or "mtp" in k for k in t))
        # Engram: per 32 values the scale, then the codes
        codes, sc = self.src["layers.1.engram.embed.weight"], self.src["layers.1.engram.embed.scale"]
        want = np.concatenate([sc.reshape(-1, 8, 1), codes.reshape(-1, 8, 32)], axis=2).tobytes()
        self.assertEqual(m.read("engram"), want)
        e = meta["engram"]
        self.assertEqual((e["type"], e["type_id"], e["row_bytes"], e["rows"], e["bytes"]),
                         ("F8_E4M3_RAW", 43, 264, self.rows, self.rows * 264))
        self.assertEqual(e["ple.head_vocab_sizes"], [p for per in self.primes[0] for p in per])
        v = D.e4m3_scaled_values(np.frombuffer(m.read("engram"), np.uint8)).reshape(self.rows, 256)
        self.assertTrue(np.array_equal(v, (D.E4M3[codes].reshape(-1, 8, 32) *
                                           np.ldexp(1.0, sc.astype(np.int32) - 127)[..., None]).reshape(self.rows, 256)))
        self.assertEqual(meta["geometry"]["block_count"], L)
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "joyai-llm")
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.token_type"], [1] * 6 + [3, 3, 3])
        self.assertTrue(all(r.get("exact") for r in meta["conversions"]["tensors"] if r["method"] in ("fp8_mxfp8", "fp8_bf16")))
        self.assertTrue(m.verify("dspark/gguf") and m.verify("vision/mmproj"))

    def side(self, m, section):
        p = self.t / section.replace("/", "_")
        p.write_bytes(m.read(section))
        g = GGUFFile(p)
        raw = p.read_bytes()
        return g, {x.name: x for x in g.tensors}, lambda x: raw[g.data_start + x.offset:g.data_start + x.offset + x.expected_bytes()]

    def test_drafter(self):
        m = self.run_ck("ds.basalt")
        g, T, data = self.side(m, "dspark/gguf")
        md = g.metadata
        self.assertEqual((md["general.architecture"], md["dflash.block_count"], md["dflash.expert_count"],
                          md["dflash.block_size"], md["tokenizer.ggml.mask_token_id"], md["dflash.target_layers"]),
                         ("dflash", 1, DE, 5, 3, [1]))
        self.assertIs(md["dflash.hyper_connection.single_pass"], True)
        self.assertEqual(g.meta_types["dflash.target_layers"], "array:i32")
        want = {"blk.0.attn_q_a.weight": ("MXFP8", [H, 40]), "blk.0.attn_output_b.weight": ("MXFP8", [256, H]),
                "blk.0.ffn_gate_shexp.weight": ("MXFP8", [H, FF]), "blk.0.attn_norm.weight": ("F32", [H]),
                "blk.0.ffn_gate_inp.weight": ("F32", [H, DE]), "blk.0.exp_probs_b.bias": ("F32", [DE]),
                "blk.0.attn_sinks.weight": ("F32", [2]), "blk.0.hc_attn_fn.weight": ("F32", [4 * H, 24]),
                "blk.0.ffn_gate_exps.weight": ("MXFP4", [H, FF, DE]), "blk.0.ffn_up_exps.weight": ("MXFP4", [H, FF, DE]),
                "blk.0.ffn_down_exps.weight": ("MXFP4", [FF, H, DE]), "fc.weight": ("MXFP8", [3 * H, H]),
                "enc.output_norm.weight": ("F32", [H]), "output_norm.weight": ("F32", [H]),
                "markov_w1.weight": ("BF16", [16, self.V]), "conf_proj.weight": ("F32", [H + 16, 1])}
        self.assertEqual({n: (x.type_name, x.shape) for n, x in T.items()}, want)
        self.assertEqual(data(T["blk.0.ffn_down_exps.weight"]),
                         b"".join(ref_mxfp4(self.src[f"mtp.0.ffn.experts.{e}.w2.weight"], self.src[f"mtp.0.ffn.experts.{e}.w2.scale"])
                                  for e in range(DE)))
        self.assertEqual(data(T["fc.weight"]), ref_mxfp8(self.src["mtp.0.main_proj.weight"], self.src["mtp.0.main_proj.scale"]))
        self.assertEqual(data(T["conf_proj.weight"]), self.f32("mtp.0.confidence_head.proj.weight").tobytes())
        self.assertEqual(data(T["markov_w1.weight"]), self.src["mtp.0.markov_head.embed.weight"].tobytes())
        self.assertEqual(json.loads(m.read("meta"))["dspark"]["bytes"], m.sections["dspark/gguf"][1])

    def test_gguf_drafter_uses_only_mtp_shards(self):
        native = self.run_ck("full.basalt")
        kv = json.loads(native.read("meta"))["gguf_kv"]
        for shard in self.ck.glob("*.safetensors"):
            if not shard.name.startswith("model-00006-"):
                shard.unlink()
        g = GGUFWriter()
        for k, v in kv.items():
            if k.startswith(("tokenizer.", "deepseek41.dspark.")) or k in (
                    "general.architecture", "deepseek41.embedding_length", "deepseek41.block_count"):
                g.add(k, v)
        g.add("general.version", "1214")
        g.add_raw("per_layer_token_embd.weight", [256, 2], "IQ4_NL", bytes(288))
        g.add_f32("output_norm.weight", np.ones(H))
        g.add_raw("token_embd.weight", [H, self.V], "Q8_0", bytes(H // 32 * 34 * self.V))
        out = self.t / "draft.basalt"
        args = dict(gguf=[str(g.write(self.t / "target.gguf"))], out=str(out), dspark=str(self.ck), name="Tiny-DS",
                    workers=2, force=False, mmproj=None, no_vision=False, sections_from=None, mtp_source=None,
                    mtp_dense=None, draft_vocab=None, compat_bf16=False)
        convert.convert(type("A", (), args)())
        pack = ModelFile(str(out))
        self.assertEqual(pack.read("dspark/gguf"), native.read("dspark/gguf"))
        meta = json.loads(pack.read("meta"))
        self.assertEqual(meta["dspark"], json.loads(native.read("meta"))["dspark"])
        self.assertEqual([r["path"] for r in meta["sources"] if r["path"].endswith(".safetensors")],
                         ["model-00006-of-00007.safetensors"])
        for key in ("tokenizer.ggml.tokens", "deepseek41.dspark.target_layers"):
            with self.assertRaisesRegex(S.ConvertError, key):
                D.write_dspark(None, self.ck, {**kv, key: []}, "Tiny-DS", 2, convert.source_record)

    def test_projector(self):
        m = self.run_ck("ds.basalt")
        g, T, data = self.side(m, "vision/mmproj")
        md = g.metadata
        self.assertEqual((md["general.architecture"], md["clip.projector_type"], md["clip.vision.patch_size"],
                          md["clip.vision.embedding_length"], md["clip.vision.projection_dim"]), ("clip", "deepseek41v", PATCH, VE, H))
        w1 = self.src["vision.blocks.0.mlp.w1.weight"]
        self.assertEqual((T["v.blk.0.ffn_gate.weight"].type_name, T["v.blk.0.ffn_gate.weight"].shape), ("BF16", [VE, VF]))
        self.assertEqual(data(T["v.blk.0.ffn_gate.weight"]), w1[:VF].tobytes())
        self.assertEqual(data(T["v.blk.0.ffn_up.weight"]), w1[VF:].tobytes())
        self.assertEqual((T["v.patch_embd.weight"].type_name, T["v.patch_embd.weight"].shape), ("F32", [PATCH, PATCH, 3, VE]))
        self.assertEqual(data(T["v.patch_embd.weight"]), self.f32("vision.patch_embed.proj.weight").tobytes())
        self.assertEqual(data(T["mm.1.weight"]), self.src["aligner.w1.weight"].tobytes())
        self.assertEqual((T["mm.1.bias"].type_name, data(T["mm.1.bias"])), ("F32", self.f32("aligner.w1.bias").tobytes()))
        self.assertEqual(data(T["v.image_newline"]), self.f32("image_newline").tobytes())
        self.assertEqual(T["v.blk.0.attn_qkv.bias"].type_name, "F32")

    def test_streamed_shards_are_deleted(self):
        ck = self.t / "ck2"
        shutil.copytree(self.ck, ck)
        ref = self.run_ck("ref.basalt")
        got = self.run_ck("stream.basalt", ck=ck, stream=True)
        self.assertEqual(sorted(p.name for p in ck.iterdir() if p.suffix == ".safetensors"), [])
        for s in ref.names():
            if s != "meta":
                self.assertEqual(got.read(s), ref.read(s), s)

    def test_unknown_drafter_tensor_is_refused(self):
        idx = json.loads((self.ck / "model.safetensors.index.json").read_text())
        idx["weight_map"]["mtp.0.mystery.weight"] = "model-00006-of-00007.safetensors"
        (self.ck / "model.safetensors.index.json").write_text(json.dumps(idx))
        with self.assertRaises(SystemExit) as cm:
            self.run_ck("bad.basalt")
        self.assertIn("mtp.0.mystery.weight", str(cm.exception))
        self.assertFalse((self.t / "bad.basalt").exists())


class ScaleTest(unittest.TestCase):
    def test_block_scales_on_rows_are_exact_at_any_row_offset(self):
        rng = np.random.default_rng(3)
        rows, cols = 100, 256
        codes = rng.integers(0, 0x7E, (rows, cols), dtype=np.uint8) | (rng.integers(0, 2, (rows, cols), dtype=np.uint8) << 7)
        sc = rng.integers(100, 150, ((rows + 31) // 32, cols // 32), dtype=np.uint8)
        whole = D.fp8_mxfp8(codes, sc)
        self.assertEqual(whole, ref_mxfp8(codes, sc))
        for r0, n in ((0, 7), (5, 40), (31, 2), (33, 67), (64, 36)):
            b0 = r0 // 32
            part = D.fp8_mxfp8(codes[r0:r0 + n], sc[b0:], r0 - b0 * 32)
            self.assertEqual(part, whole[r0 * 264:(r0 + n) * 264])
        self.assertTrue(np.array_equal(D.mxfp8_values(np.frombuffer(whole, np.uint8)), D.fp8_values(codes, sc).reshape(-1)))

    def test_nan_codes_and_scales_are_refused(self):
        codes = np.zeros((32, 128), np.uint8)
        sc = np.full((1, 4), 127, np.uint8)
        for c, s in ((0x7F, 127), (0xFF, 127), (0, 255)):
            codes[3, 5], sc[0, 1] = c, s
            with self.assertRaises(S.ConvertError):
                D.fp8_mxfp8(codes, sc)

    def test_mxfp4_rows_are_the_definition(self):
        rng = np.random.default_rng(4)
        for rows, cols in ((3, 32), (5, 2304), (7, 5120)):
            codes = rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8)
            sc = rng.integers(0, 255, (rows, cols // 32), dtype=np.uint8)
            self.assertEqual(mxfp4_rows(codes, sc).tobytes(), ref_mxfp4(codes, sc))


class EngramConstantsTest(unittest.TestCase):
    # DeepSeek-V4.1-Flash-1017's values as llama.cpp's converter wrote them into Unsloth's GGUFs
    SIZES_HEAD = [16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183, 16000189, 16000207]
    MULTIPLIERS = [76632096046245, 4839876093313, 35959672319349, 73987337458391, 67716810739261, 51510806800915,
                   30921347202721, 82619226485591]

    def test_primes_and_multipliers(self):
        p = R.engram_primes(2, 4, 8, 16000000)
        sizes = [x for lp in p for per in lp for x in per]
        self.assertEqual(sizes[:10], self.SIZES_HEAD)
        self.assertEqual([sum(x for per in lp for x in per) for lp in p], [384006168, 384016682])
        self.assertEqual(R.engram_multipliers([1, 14], 4, 99092), self.MULTIPLIERS)

    def test_key_text(self):
        self.assertEqual(R.engram_key_text("  The\tCat "), "the cat")
        self.assertEqual(R.engram_key_text(" "), " ")
        self.assertEqual(R.engram_key_text("\n\n"), " ")
        self.assertEqual(R.engram_key_text("Café"), "cafe")
        self.assertEqual(R.engram_key_text("ার"), "র")            # a spacing mark (Mc) goes as well
        self.assertEqual(R.engram_key_text("ﬁ"), "fi")             # NFKC
        self.assertEqual(R.engram_key_text("\x1ca\x1c"), "\x1ca\x1c")   # not Unicode White_Space

    def test_token_map(self):
        toks = ["a", "A", "Ġa", "Ġ", "ĠĠ", "à¦", "<x>"]
        m, n = R.engram_token_map(toks, {6})
        # a, A and " a" share one id; " " and "  " another; a partial UTF-8 byte its own; an added token its text
        self.assertEqual((m, n), ([0, 0, 0, 1, 1, 2, 3], 4))


if __name__ == "__main__":
    unittest.main()
