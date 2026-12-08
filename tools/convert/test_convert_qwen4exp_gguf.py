"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section; and what
--sections-from takes from a pack built from the checkpoint.

    python3 -m unittest discover -s tools/convert -p 'test_convert_qwen4exp_gguf.py'
    BASALT_QWEN4_GGUF_DIR=<dir with moe/moe.gguf, nople/nople.gguf, dense/dense.gguf> ...   # also converts the real tiny GGUFs
    (those come from ~/poc/qwen4/mk_gguf.py: tiny transformers checkpoints through llama.cpp's convert_hf_to_gguf.py at 74e7f4465)"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arch as A  # noqa: E402
import convert  # noqa: E402
import convert_splice  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}


class FakeModel:
    def __init__(self, tensors):
        self.where = {t.name: (None, t, Path("a.gguf")) for t in tensors}
        self.files = []


class SplitMergedTest(unittest.TestCase):
    def split(self, tensors):
        model = FakeModel(tensors)
        A.for_architecture("qwen4exp").split_source(model, KV)
        return {n: (t.shape, t.offset, t.type_name) for n, (_, t, _) in model.where.items()}

    def test_each_merged_weight_is_two_views_of_its_rows(self):
        conv, value = 2 * 2 * 8 + 4 * 8, 4 * 8
        got = self.split([
            TensorInfo("blk.0.attn_qkv_gate.weight", [64, conv + value], 8, "Q8_0", 1000),
            TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000),
            TensorInfo("blk.3.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 7000),
            TensorInfo("blk.3.hc_ffn_down_inject.weight", [96, 10], 30, "BF16", 9000),
            TensorInfo("blk.3.attn_q.weight", [64, 16], 8, "Q8_0", 11000)])
        row_q8 = 64 // 32 * 34
        self.assertEqual(got["blk.0.attn_qkv.weight"], ([64, conv], 1000, "Q8_0"))
        self.assertEqual(got["blk.0.attn_gate.weight"], ([64, value], 1000 + conv * row_q8, "Q8_0"))
        self.assertEqual(got["blk.0.ssm_beta.weight"], ([64, 4], 5000, "BF16"))
        self.assertEqual(got["blk.0.ssm_alpha.weight"], ([64, 4], 5000 + 4 * 64 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_down.weight"], ([96, 6], 7000, "BF16"))
        self.assertEqual(got["blk.3.hc_attn_inject.weight"], ([96, 4], 7000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.hc_ffn_inject.weight"], ([96, 4], 9000 + 6 * 96 * 2, "BF16"))
        self.assertEqual(got["blk.3.attn_q.weight"], ([64, 16], 11000, "Q8_0"))
        self.assertFalse([n for n in got if "gate.weight" in n and "attn_qkv_gate" in n or "inject" in n and "down_inject" in n])

    def test_a_merged_weight_of_the_wrong_height_is_refused(self):
        with self.assertRaises(S.ConvertError):
            self.split([TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 9], 30, "BF16", 0)])

    def test_flash_nexts_unmerged_tensors_are_untouched(self):
        t = [TensorInfo("blk.0.attn_qkv.weight", [64, 48], 8, "Q8_0", 0), TensorInfo("blk.0.attn_gate.weight", [64, 32], 8, "Q8_0", 99)]
        self.assertEqual(set(self.split(t)), {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight"})


class FakeFile:
    def __init__(self, metadata):
        self.metadata = dict(metadata)


class NextnTest(unittest.TestCase):
    """Unsloth's and bartowski's Qwen4 GGUFs carry the next-n draft layer as the last block (block_count 41); the pack leaves it
    out and reads as llama.cpp's own 40-block split of the same model."""
    MD = {**KV, "general.architecture": "qwen4exp", "qwen4exp.block_count": 3, "qwen4exp.nextn_predict_layers": 1,
          "qwen4exp.attention.recurrent_layers": [True, False, True], "qwen4exp.attention.compress_ratios": [0, 4, 0],
          "qwen4exp.ple.layers": [1], "qwen4exp.ple.head_offsets": [0, 7, 14]}

    def tensors(self, last_has_nextn=True):
        t = [TensorInfo(f"blk.{l}.ffn_gate_exps.weight", [64, 16, 4], 8, "Q8_0", 100 * l) for l in range(3)]
        t += [TensorInfo("blk.2.hc_attn_down_inject.weight", [96, 10], 30, "BF16", 500), TensorInfo("output.weight", [64, 8], 8, "Q8_0", 900)]
        if last_has_nextn:
            t.append(TensorInfo("blk.2.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 700))
        return t

    def model(self, tensors, files=2):
        m = FakeModel(tensors)
        # the first shard holds the model's keys, the others their split keys only
        m.files = [FakeFile(self.MD)] + [FakeFile({"split.no": i}) for i in range(1, files)]
        return m

    def test_the_last_block_leaves_and_the_metadata_reads_without_it(self):
        m = self.model(self.tensors())
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertEqual(set(m.where), {"blk.0.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "output.weight"})
        md = m.files[0].metadata
        self.assertEqual(md["qwen4exp.block_count"], 2)
        self.assertNotIn("qwen4exp.nextn_predict_layers", md)
        self.assertEqual(md["qwen4exp.attention.recurrent_layers"], [True, False])
        self.assertEqual(md["qwen4exp.attention.compress_ratios"], [0, 4])
        # lists that are not per layer keep their length, even one as long as the layer count
        self.assertEqual(md["qwen4exp.ple.layers"], [1])
        self.assertEqual(md["qwen4exp.ple.head_offsets"], [0, 7, 14])
        self.assertEqual(m.files[1].metadata, {"split.no": 1})

    def test_the_kept_layers_still_split_their_merged_weights(self):
        t = self.tensors() + [TensorInfo("blk.0.ssm_beta_alpha.weight", [64, 8], 30, "BF16", 5000)]
        m = self.model(t)
        A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertLessEqual({"blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight"}, set(m.where))

    def test_a_gguf_without_nextn_is_untouched(self):
        md = {k: v for k, v in self.MD.items() if k != "qwen4exp.nextn_predict_layers"}
        m = self.model(self.tensors(last_has_nextn=False))
        m.files[0].metadata = dict(md)
        A.for_architecture("qwen4exp").split_source(m, dict(md))
        self.assertIn("blk.2.ffn_gate_exps.weight", m.where)
        self.assertEqual(m.files[0].metadata, md)

    def test_nextn_marker_in_a_main_block_is_refused_before_mutation(self):
        m = self.model(self.tensors() + [TensorInfo("blk.1.nextn.eh_proj.weight", [128, 64], 8, "Q8_0", 800)])
        with self.assertRaisesRegex(S.ConvertError, "blk.1"):
            A.for_architecture("qwen4exp").split_source(m, dict(self.MD))
        self.assertIn("blk.2.nextn.eh_proj.weight", m.where)

    def test_a_last_block_without_nextn_tensors_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors(last_has_nextn=False)), dict(self.MD))

    def test_no_main_layer_left_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors()), {**self.MD, "qwen4exp.nextn_predict_layers": 3})


@unittest.skipUnless(os.environ.get("BASALT_QWEN4_GGUF_DIR"), "set BASALT_QWEN4_GGUF_DIR to convert llama.cpp's tiny Qwen4 GGUFs")
class TinyGgufTest(unittest.TestCase):
    def convert(self, kind):
        d = Path(os.environ["BASALT_QWEN4_GGUF_DIR"]) / kind / f"{kind}.gguf"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p.basalt"
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--gguf", str(d), "--out",
                                  str(out), "--no-vision"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            index = {line.split()[0] for line in mf.read("dense.index").decode().splitlines() if line and not line.startswith("#")}
            return set(mf.names()), meta, index | set(meta["tensors"])

    def test_moe_with_ple(self):
        names, meta, tensors = self.convert("moe")
        self.assertIn("experts", names)
        self.assertLessEqual({"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_beta.weight", "blk.0.ssm_alpha.weight",
                              "blk.3.hc_attn_down.weight", "blk.3.hc_ffn_inject.weight", "per_layer_token_embd.weight"}, tensors)
        self.assertFalse([n for n in tensors if n.endswith(("attn_qkv_gate.weight", "ssm_beta_alpha.weight", "down_inject.weight"))])
        self.assertEqual(meta["gguf_kv"]["tokenizer.ggml.pre"], "qwen4")

    def test_without_ple(self):
        names, meta, tensors = self.convert("nople")
        self.assertNotIn("per_layer_token_embd.weight", tensors)
        self.assertFalse([k for k in meta["gguf_kv"] if k.startswith("qwen4exp.ple.")])

    def test_dense_has_no_experts_section(self):
        names, meta, tensors = self.convert("dense")
        self.assertFalse([n for n in names if n.startswith("experts")])
        self.assertLessEqual({"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.3.ffn_down.weight"}, tensors)
        self.assertEqual(meta["gguf_kv"]["general.architecture"], "qwen4exp")
        self.assertEqual(meta["gguf_kv"]["qwen4exp.feed_forward_length"], 384)


class SameTokensTest(unittest.TestCase):
    """--sections-from: the base pack's token list against the GGUF's."""

    def test_unused_ids_may_be_named_either_way(self):
        pack = ["a", "b", "<|reserved_token_2|>", "<|reserved_token_3|>"]
        gguf = ["a", "b", "[PAD2]", "[PAD3]"]
        self.assertTrue(convert.same_tokens(pack, gguf))
        self.assertTrue(convert.same_tokens(gguf, pack))
        self.assertTrue(convert.same_tokens(pack, list(pack)))
        self.assertFalse(convert.same_tokens(pack, ["a", "b", "[PAD3]", "[PAD2]"]))   # the id must match the name
        self.assertFalse(convert.same_tokens(pack, ["a", "c", "[PAD2]", "[PAD3]"]))
        self.assertFalse(convert.same_tokens(pack, gguf[:3]))
        self.assertFalse(convert.same_tokens(["a", "[PAD1]"], ["a", "x"]))
        self.assertFalse(convert.same_tokens(None, gguf))
        self.assertTrue(convert.same_tokens(None, None))


class MtpLostTest(unittest.TestCase):
    """--sections-from a --one-copy pack: its MTP layer's hyper-connection matrices are only in hc_fp8, which is not copied."""

    def pack(self, path, index_rows, hc_tensors):
        w = ModelWriter(str(path))
        w.add_bytes("mtp/dense", b"\0" * 64)
        w.add_bytes("mtp/dense.index", "".join(f"{n} bf16 1 8 0 16\n" for n in index_rows).encode())
        meta = {"format": 2, "name": "base"}
        if hc_tensors is not None:
            meta["hc_fp8"] = {"tensors": {n: {} for n in hc_tensors}}
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        m = ModelFile(str(path))
        return m, json.loads(m.read("meta"))

    def test_matrices_only_hc_fp8_holds_are_lost(self):
        mix = ["mtp.attn_hyper_connection.input_mix_weight_down.weight", "mtp.attn_hyper_connection.input_mix_weight_up.weight"]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # --one-copy: the index has the norms only, hc_fp8 the matrices
            m, meta = self.pack(d / "one_copy.basalt", ["attn_hyper_connection.hc_norm.weight"], mix + ["blk.0.hc_attn_down.weight"])
            self.assertEqual(convert.mtp_lost_matrices(m, meta), mix)
            # --hc-fp8 without --one-copy: the layer keeps its own copies, so the MTP drafter still runs
            m, meta = self.pack(d / "hc_fp8.basalt", ["attn_hyper_connection.hc_norm.weight"] + [n[4:] for n in mix], mix)
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])
            m, meta = self.pack(d / "plain.basalt", ["attn_hyper_connection.hc_norm.weight"], None)   # no hc_fp8 at all
            self.assertEqual(convert.mtp_lost_matrices(m, meta), [])


class MtpSourcesTest(unittest.TestCase):
    """--splice --mtp records where the new draft layer comes from."""
    SHARDS = [{"path": "model-00031-of-00033.safetensors", "size": 5, "fingerprint_sha256_first_last_64mib_and_size": "f"}]

    def test_a_gguf_pack_names_the_checkpoint_in_meta_mtp(self):
        # the DFlash 2 drafter attached with --drafter --into adds its model.safetensors to meta.sources
        meta = {"sources": [{"path": "Q8_0-00001-of-00002.gguf"}, {"path": "Q8_0-00002-of-00002.gguf"}, {"path": "model.safetensors"}],
                "mtp": {"from": "checkpoint mtp.*"},
                "sections_from": {"path": "NVFP4.basalt", "copied": ["mtp/dense", "mtp/dense.index", "mtp/experts", "vision/mmproj"]}}
        convert_splice.mtp_sources(meta, self.SHARDS, Path("p.basalt"))
        self.assertEqual(meta["mtp"]["checkpoint"], self.SHARDS)
        self.assertEqual(meta["sections_from"]["copied"], ["vision/mmproj"])
        self.assertEqual([r["path"] for r in meta["sources"]], ["Q8_0-00001-of-00002.gguf", "Q8_0-00002-of-00002.gguf", "model.safetensors"])

    def test_a_checkpoint_pack_updates_its_sources(self):
        meta = {"sources": [{"path": "model-00031-of-00033.safetensors", "size": 4}], "mtp": {"from": "checkpoint mtp.*"}}
        convert_splice.mtp_sources(meta, self.SHARDS, Path("p.basalt"))
        self.assertEqual(meta["sources"], self.SHARDS)
        self.assertNotIn("checkpoint", meta["mtp"])

    def test_a_checkpoint_pack_of_other_shards_is_refused(self):
        meta = {"sources": [{"path": "model-00001-of-00002.safetensors"}], "mtp": {"from": "checkpoint mtp.*"}}
        with self.assertRaises(SystemExit):
            convert_splice.mtp_sources(meta, self.SHARDS, Path("p.basalt"))


if __name__ == "__main__":
    unittest.main()
