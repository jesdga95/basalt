"""checkpoint.py on a Qwen4-MoE checkpoint at the geometry of the tiny reference models (transformers' Qwen4MoeConfig, see
testdata/qwen4moe_tiny.json): every tensor of the config, built from qwen4moe_spec, goes through the same readers as
Flash-Next's. The checkpoint stores BF16 dense tensors and NVFP4 experts, the layout of NVIDIA's exports.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_qwen4moe*.py'"""
import json
import multiprocessing
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402
from qwen4moe_fixture import PREFIX, build, tokenizer_files  # noqa: E402


class Qwen4MoeCheckpointTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.spec, self.v = build(self.d)
        self.ck = C.Checkpoint(self.d)

    def dense(self, **kw):
        return C.CheckpointDense(self.ck, **kw)

    def test_every_dense_tensor_is_read_and_the_set_is_complete(self):
        dn = self.dense()
        s = self.spec
        self.assertEqual(dn.tensors["blk.3.attn_q.weight"].ne, [s.hidden, s.q_rows])
        self.assertEqual(dn.tensors["blk.0.attn_qkv.weight"].ne, [s.hidden, s.gdn_conv_channels])
        self.assertEqual(dn.tensors["blk.3.indexer.k_proj.weight"].ne, [s.hidden, s.idx_dim])
        self.assertEqual(dn.tensors["blk.3.indexer.q_proj.weight"].ne, [s.hidden, s.idx_heads * s.idx_dim])
        self.assertNotIn("blk.0.attn_q.weight", dn.tensors)
        self.assertNotIn("blk.3.attn_qkv.weight", dn.tensors)
        self.assertIn("blk.0.ple_key.weight", dn.tensors)
        self.assertNotIn("blk.1.ple_key.weight", dn.tensors)

    def test_missing_qsa_tensor_is_refused(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, drop=(PREFIX + "layers.3.self_attn.indexer.index_qk_proj.weight",))
        with self.assertRaisesRegex(S.ConvertError, "indexer.k_proj"):
            C.CheckpointDense(C.Checkpoint(d))

    def test_gdn_heads_follow_the_tiny_geometry(self):
        s = self.spec
        dn = self.dense(q6k=False)
        L = PREFIX + "layers.0.linear_attn."
        heads = S.gdn_block_source(s.gdn_v_heads, s.gdn_k_heads)
        np.testing.assert_array_equal(heads, [0, 2, 1, 3])      # value head h meets key head h % 2, the checkpoint has k * 2 + r
        self.assertEqual(dn.bytes("blk.0.ssm_alpha.weight").tobytes(), bf16(self.v[L + "in_proj_a.weight"][heads]).tobytes())
        a = self.v[L + "A_log"]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_a").view("<f4"),
                                      (-np.exp(a.astype(np.float64))).astype(np.float32)[heads])
        first = 2 * s.gdn_key_width
        conv = self.v[L + "conv1d.weight"][:, 0, :]
        np.testing.assert_array_equal(dn.bytes("blk.0.ssm_conv1d.weight").view("<f4").reshape(-1, s.gdn_conv),
                                      conv[S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)])
        with multiprocessing.Pool(2) as pool:
            z = b"".join(dn.chunks("blk.0.attn_gate.weight", pool))
            o = b"".join(dn.chunks("blk.0.ssm_out.weight", pool))
            qkv = b"".join(dn.chunks("blk.0.attn_qkv.weight", pool))
        idx = S.gdn_index(s.gdn_value_width, 0, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(z, S.q8_0(self.v[L + "in_proj_z.weight"][idx].reshape(-1)))
        self.assertEqual(o, S.q8_0(np.ascontiguousarray(self.v[L + "out_proj.weight"][:, idx]).reshape(-1)))
        rows = S.gdn_index(s.gdn_conv_channels, first, s.gdn_v_heads, s.gdn_k_heads, s.gdn_k_dim)
        self.assertEqual(qkv, S.q8_0(self.v[L + "in_proj_qkv.weight"][rows].reshape(-1)))

    def test_experts_are_repacked(self):
        ex = C.CheckpointExperts(self.ck)
        s = self.spec
        self.assertEqual((ex.n_layers, ex.n_expert), (s.layers, s.experts))
        with multiprocessing.Pool(2) as pool:
            blob = b"".join(ex.chunks(pool, group=s.experts))
        self.assertEqual(len(blob), ex.total)

    def test_metadata(self):
        tokenizer_files(self.d, s_vocab := self.spec.vocab)
        (self.d / "generation_config.json").write_text(json.dumps({"top_k": 20}))
        kv = C.model_kv(self.ck, 18, "tiny")
        m = self.spec.meta()
        for k, v in m.items():
            if k in ("qwen4exp.context_length",):
                continue
            self.assertEqual(kv[k], v if not isinstance(v, float) else float(np.float32(v)), k)
        self.assertEqual(kv["qwen4exp.expert_weights_norm"], True)
        self.assertEqual(kv["qwen4exp.ssm.output_gate_activation"], "silu")
        self.assertEqual(kv["qwen4exp.rope.mrope_interleaved"], True)
        self.assertEqual(kv["qwen4exp.full_attention_interval"], 4)
        self.assertEqual(kv["qwen4exp.ple.layer_multipliers"], self.spec.ple_multipliers(0)[:self.spec.ple_ngram])
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), s_vocab)

    def test_sigmoid_variant_metadata(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, "sigmoid")
        tokenizer_files(d, 512)
        kv = C.model_kv(C.Checkpoint(d), 18, None)
        self.assertEqual((kv["qwen4exp.expert_weights_norm"], kv["qwen4exp.ssm.output_gate_activation"]), (False, "sigmoid"))

    def test_several_ple_layers_each_have_a_table(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        spec, vals = build(d, "deep")
        tokenizer_files(d, 512)
        ck = C.Checkpoint(d)
        kv = C.model_kv(ck, 18, None)
        self.assertEqual(kv["qwen4exp.ple.layers"], list(spec.ple_layers))
        for t in range(len(spec.ple_layers)):
            q = "qwen4exp.ple." + (f"{t}." if t else "")
            self.assertEqual(kv[q + "layer_multipliers"], spec.ple_multipliers(t), q)
            self.assertEqual(kv[q + "head_vocab_sizes"], spec.ple_head_vocab(t)[0], q)
            ple = C.ple_table(ck, spec.ple_head_dim, layer=spec.ple_layers[t])
            self.assertEqual(ple.rows, spec.ple_rows(t))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ple.chunks(pool))
            L = PREFIX + f"layers.{spec.ple_layers[t]}.ple.ple_embedding.ngram_embedding."
            want = b"".join(S.q8_0(vals[L + f"shard_{i}.weight"].reshape(-1)) for i in range(spec.ple_parts))
            self.assertEqual(got, want)

    def test_ple_table_from_bf16_shards(self):
        s = self.spec
        ple = C.ple_table(self.ck, s.ple_head_dim)
        self.assertIsInstance(ple, C.PleFloat)
        self.assertEqual((ple.rows, ple.nbytes), (s.ple_rows(0), s.ple_rows(0) * s.ple_head_dim // 32 * 34))
        with multiprocessing.Pool(2) as pool:
            got = b"".join(ple.chunks(pool))
        L = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        want = b"".join(S.q8_0(self.v[L + f"shard_{i}.weight"].reshape(-1)) for i in range(s.ple_parts))
        self.assertEqual(got, want)

    def test_ple_table_from_bf16_shards_as_iq4_nl(self):
        s = self.spec
        ple = C.ple_table(self.ck, s.ple_head_dim, quant="iq4_nl")
        self.assertEqual((ple.type_name, ple.nbytes), ("IQ4_NL", s.ple_rows(0) * s.ple_head_dim // 32 * 18))
        with multiprocessing.Pool(2) as pool:
            got = b"".join(ple.chunks(pool))
        L = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        want = b"".join(S.iq4_nl(self.v[L + f"shard_{i}.weight"].reshape(-1)) for i in range(s.ple_parts))
        self.assertEqual(got, want)


class Qwen4TokenizerTest(unittest.TestCase):
    """Qwen4's tokenizer.json sets ignore_merges (tiktoken-encoded) and may sit in tokenizer-compat/: the pack names `qwen4`."""

    def kv(self, compat: bool, ignore_merges: bool):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d)
            tokenizer_files(d, spec.vocab)
            tj = json.loads((d / "tokenizer.json").read_text())
            tj["model"]["ignore_merges"] = ignore_merges
            if compat:
                (d / "tokenizer-compat").mkdir()
                (d / "tokenizer-compat" / "tokenizer.json").write_text(json.dumps(tj))
                (d / "tokenizer.json").unlink()
            else:
                (d / "tokenizer.json").write_text(json.dumps(tj))
            return C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab)

    def test_ignore_merges_names_qwen4(self):
        self.assertEqual(self.kv(False, True)["tokenizer.ggml.pre"], "qwen4")

    def test_compat_directory_is_read(self):
        self.assertEqual(self.kv(True, True)["tokenizer.ggml.pre"], "qwen4")

    def test_without_ignore_merges_it_stays_qwen35(self):
        self.assertEqual(self.kv(False, False)["tokenizer.ggml.pre"], "qwen35")

    def test_each_encoder_names_its_protocol(self):
        """Qwen4 ships encoding_qwen4.py, Agnes-3.1-Flash encoding_agnes_moe.py: the pack names the protocol serve renders."""
        for encoder, want in (("encoding_qwen4.py", "qwen4"), ("encoding_agnes_moe.py", "agnes"), (None, None)):
            with self.subTest(encoder=encoder):
                with tempfile.TemporaryDirectory() as tmp:
                    d = Path(tmp)
                    spec, _ = build(d)
                    tokenizer_files(d, spec.vocab)
                    if encoder:
                        (d / encoder).write_text("")
                    self.assertEqual(C.tokenizer_kv(C.Checkpoint(d), n_vocab=spec.vocab).get("tokenizer.chat_protocol"), want)


class AgnesCheckpointTest(unittest.TestCase):
    """Agnes-3.1-Flash's checkpoint: the Qwen4-MoE tensors under its own model_type and layer type names."""

    NAMES = {"linear_attention": "agnes_delta_attention", "indexed_attention": "agnes_global_attention"}

    def agnes_dir(self, variant: str = "base"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        spec, v = build(d, variant)
        cfg = json.loads((d / "config.json").read_text())
        cfg["model_type"] = "agnes_moe"
        cfg["text_config"] = dict(cfg["text_config"], model_type="agnes_moe_text",
                                  layer_types=[self.NAMES[k] for k in cfg["text_config"]["layer_types"]])
        (d / "config.json").write_text(json.dumps(cfg))
        return d, spec, v

    def test_dense_tensors_are_read_and_complete(self):
        d, spec, _ = self.agnes_dir()
        dn = C.CheckpointDense(C.Checkpoint(d))
        self.assertEqual(dn.tensors["blk.3.attn_q.weight"].ne, [spec.hidden, spec.q_rows])
        self.assertEqual(dn.tensors["blk.0.attn_qkv.weight"].ne, [spec.hidden, spec.gdn_conv_channels])
        self.assertNotIn("blk.0.attn_q.weight", dn.tensors)

    def test_a_missing_tensor_is_still_refused_with_agnes_layer_types(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        build(d, drop=(PREFIX + "layers.3.self_attn.indexer.index_qk_proj.weight",))
        cfg = json.loads((d / "config.json").read_text())
        cfg["model_type"] = "agnes_moe"
        cfg["text_config"] = dict(cfg["text_config"], model_type="agnes_moe_text",
                                  layer_types=[self.NAMES[k] for k in cfg["text_config"]["layer_types"]])
        (d / "config.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(S.ConvertError, "indexer.k_proj"):
            C.CheckpointDense(C.Checkpoint(d))

    def test_metadata_is_the_qwen4_one(self):
        d, spec, _ = self.agnes_dir("sigmoid")
        tokenizer_files(d, spec.vocab)
        kv = C.model_kv(C.Checkpoint(d), 18, "tiny")
        self.assertEqual(kv["general.architecture"], "qwen4exp")
        self.assertEqual(kv["qwen4exp.block_count"], spec.layers)
        self.assertEqual(kv["qwen4exp.ssm.output_gate_activation"], "sigmoid")
        self.assertEqual(kv["qwen4exp.expert_weights_norm"], False)
        self.assertEqual(kv["qwen4exp.attention.recurrent_layers"], [k == "linear_attention" for k in spec.kinds])


@needs_regex
class NoPleTest(unittest.TestCase):
    """A Qwen4-MoE config without per-layer embeddings (ple_layer_ids empty, transformers' default): a pack without the n-gram
    table and without any ple key."""

    def test_pack_without_ple(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "nople")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
            self.assertEqual([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.") and k != "qwen4exp.ple.eos_token_id"
                              and k != "qwen4exp.ple.image_token_id"], [])
            self.assertEqual(meta["conversions"]["tensors"], [])


@needs_regex
class SeveralPleLayersPackTest(unittest.TestCase):
    def test_pack_has_a_table_per_layer(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "deep")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            t = json.loads(ModelFile(str(out)).read("meta"))["tensors"]
            for k in range(len(spec.ple_layers)):
                name = "per_layer_token_embd.weight" if k == 0 else f"per_layer_token_embd.{k}.weight"
                self.assertEqual(t[name]["shape"], [spec.ple_head_dim, spec.ple_rows(k)], name)


class Fp8PleTableRecordTest(unittest.TestCase):
    """The conversion record names what the pack actually holds: the rows' format, the scale's dtype, and how each
    row format is reached. A pack built with `--ple-q iq4_nl` used to record Q8_0 rows read from a BF16 scale, and
    `meta.conversions` is what a pack reader trusts to tell one table from another."""

    def table(self, scale_dtype: str, quant: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        dim, rows = 128, 4
        stem = PREFIX + "layers.0.ple.ple_embedding.ngram_embedding."
        scale = np.array([0.5], np.float32)
        tens = {stem + "shard_0.weight": ("F8_E4M3", (rows, dim), np.full((rows, dim), 0x38, np.uint8).tobytes()),
                stem + "weight_scale": (scale_dtype, (1,),
                                        bf16(scale).tobytes() if scale_dtype == "BF16" else scale.tobytes())}
        write_safetensors(d / "model-00001-of-00001.safetensors", tens)
        return S.PleFp8([d / "model-00001-of-00001.safetensors"], quant=quant, dim=dim)

    def test_iq4_nl_rows_and_their_method_are_recorded(self):
        ple = self.table("F32", "iq4_nl")
        self.assertEqual((ple.type_name, ple.conversion["dst_type"]), ("IQ4_NL", "IQ4_NL"))
        self.assertIn("IQ4_NL", ple.conversion["method"])
        self.assertIn("signed scale", ple.conversion["method"])   # not the q8_0 rounding

    def test_q8_0_rows_keep_the_reference_rounding(self):
        self.assertIn("ggml reference rounding", self.table("BF16", "q8_0").conversion["method"])

    def test_the_record_names_the_scale_dtype_it_read(self):
        for scale_dtype in ("F32", "BF16"):
            ple = self.table(scale_dtype, "q8_0").conversion
            self.assertEqual(ple["scale_dtype"], scale_dtype)
            self.assertIn(f"{scale_dtype} scale", ple["method"])   # the method interpolates the dtype, not a literal

    def test_a_scale_of_another_form_is_refused(self):
        with self.assertRaisesRegex(S.ConvertError, "BF16 or F32"):
            self.table("F16", "q8_0")   # refuse the scale by dtype, before reading its bytes


if __name__ == "__main__":
    unittest.main()
