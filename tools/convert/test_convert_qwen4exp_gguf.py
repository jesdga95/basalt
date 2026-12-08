"""The GGUF -> pack path for the GGUFs llama.cpp's converter writes for Qwen4 (Qwen4-MoE and dense Qwen4 are both arch `qwen4exp`;
a dense one has n_expert 0): the weights it merges are split back, a dense model has no experts section.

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
import convert  # noqa: E402
import arch as A  # noqa: E402
import ggufq  # noqa: E402
import hc8  # noqa: E402
import model_sections as S  # noqa: E402
import verify_pack  # noqa: E402
from gguf_reader import TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile  # noqa: E402

KV = {"qwen4exp.ssm.state_size": 8, "qwen4exp.ssm.group_count": 2, "qwen4exp.ssm.time_step_rank": 4,
      "qwen4exp.hyper_connection.low_rank": 6, "qwen4exp.hyper_connection.count": 4}
# the trunk's native dense matrices: the engine's fast path reads only quantized blocks, so float ones are requantized
NATIVE_DENSE = ("attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")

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

    def test_a_last_block_without_nextn_tensors_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors(last_has_nextn=False)), dict(self.MD))

    def test_no_main_layer_left_is_refused(self):
        with self.assertRaises(S.ConvertError):
            A.for_architecture("qwen4exp").split_source(self.model(self.tensors()), {**self.MD, "qwen4exp.nextn_predict_layers": 3})
    def test_keeping_the_nextn_block_for_the_mtp_writer(self):
        m = self.model(self.tensors())
        kv = dict(self.MD)
        A.for_architecture("qwen4exp").split_source(m, kv, drop_nextn=False)
        self.assertIn("blk.2.nextn.eh_proj.weight", m.where)
        self.assertIn("blk.2.ffn_gate_exps.weight", m.where)
        self.assertEqual(kv["qwen4exp.block_count"], 3)
        self.assertEqual(kv["qwen4exp.nextn_predict_layers"], 1)
        self.assertEqual(m.files[0].metadata, self.MD)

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

T_EMBED, T_FF, T_EXPERT = 64, 64, 2
# the n-gram table a `--ple-gguf` file supplies: its own dim and row count, small enough for a test shard
PLE = "per_layer_token_embd.weight"
T_PLE_DIM, T_PLE_ROWS = 32, 96
T_HC, T_LOW_RANK, T_KV, T_HEAD, T_NH, T_NKV = 4, 64, 64, 16, 8, 4
T_Q, T_O = 2 * T_NH * T_HEAD, T_NH * T_HEAD   # q_proj's rows, o_proj's columns (the engine's dims)
T_D = T_EMBED * T_HC
T_TOKENS = ["a", "b", "c"]
mtp_rows = {
    "fc_embedding.weight": ("q8_0", 64, 64),
    "fc_hidden.weight": ("q8_0", 64, 64),
    "self_attn.q_proj.weight": ("q8_0", 256, 64),
    "self_attn.k_proj.weight": ("q8_0", 64, 64),
    "self_attn.v_proj.weight": ("q8_0", 64, 64),
    "self_attn.o_proj.weight": ("q8_0", 64, 128),
    "mlp.shared_expert.gate_proj.weight": ("q8_0", 64, 64),
    "mlp.shared_expert.up_proj.weight": ("q8_0", 64, 64),
    "mlp.shared_expert.down_proj.weight": ("q8_0", 64, 64),
    "pre_fc_norm_embedding.weight": ("f32", 1, 64),
    "pre_fc_norm_hidden.weight": ("f32", 1, 256),
    "self_attn.q_norm.weight": ("f32", 1, 16),
    "self_attn.k_norm.weight": ("f32", 1, 16),
    "hyper_connection_mixer.hc_norm.weight": ("f32", 1, 256),
    "attn_hyper_connection.hc_norm.weight": ("f32", 1, 256),
    "mlp_hyper_connection.hc_norm.weight": ("f32", 1, 256),
    "mlp.gate.weight": ("bf16", 2, 64),
    "mlp.shared_expert_gate.weight": ("bf16", 1, 64),
    "attn_hyper_connection.block_inject_weight.weight": ("bf16", 4, 256),
    "mlp_hyper_connection.block_inject_weight.weight": ("bf16", 4, 256),
    "attn_hyper_connection.input_mix_weight_down.weight": ("bf16", 64, 256),
    "attn_hyper_connection.input_mix_weight_up.weight": ("bf16", 256, 64),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("bf16", 64, 256),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("bf16", 256, 64),
    "hyper_connection_mixer.input_mix_weight_down.weight": ("bf16", 64, 256),
    "hyper_connection_mixer.input_mix_weight_up.weight": ("bf16", 256, 64),
}


class GgufMtpTest(unittest.TestCase):
    """A two-block qwen4exp GGUF (one trunk block, one next-n block) becomes a pack with the engine's mtp sections."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self.gguf_file = self.gguf(self.t / "tiny.gguf")
        self._orig = convert.export_tokenizer

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(T_TOKENS)}))
            (d / "merges.txt").write_text("a b")
            (d / "token_type.json").write_text(json.dumps([1] * len(T_TOKENS)))
            (d / "tokenizer.json").write_text("{}")
            (d / "chat_template.jinja").write_text("<|im_start|>")
            return sorted(d.iterdir())

        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def gguf(self, path, drop=(), projection="BF16", ple=False, ple_meta=False):
        rng = np.random.default_rng(11)
        g = GGUFWriter()
        self.raw, self.f32vals = {}, {}

        def raw(name, shape, ty="Q8_0"):
            values = rng.standard_normal(shape).astype(np.float32)
            if ty == "Q8_0":
                data = S.q8_0(values.reshape(-1))
            else:
                data = ggufq.quantize(values.reshape(-1), ggufq.GGMLQuantizationType[ty]).tobytes()
            self.raw[name] = data
            g.add_raw(name, list(shape), ty, data)

        def f32(name, shape, values=None):
            a = rng.standard_normal(shape).astype(np.float32) if values is None else values
            self.f32vals[name] = a
            g.add_f32(name, a)

        g.add("general.architecture", "qwen4exp")
        g.add("general.name", "Qwen4 Tiny")
        g.add("general.license", "apache-2.0")
        g.add("qwen4exp.block_count", 2, "u32")
        g.add("qwen4exp.embedding_length", T_EMBED, "u32")
        g.add("qwen4exp.expert_count", T_EXPERT, "u32")
        g.add("qwen4exp.expert_used_count", T_EXPERT, "u32")
        g.add("qwen4exp.expert_feed_forward_length", T_FF, "u32")
        g.add("qwen4exp.expert_shared_feed_forward_length", T_FF, "u32")
        g.add("qwen4exp.attention.head_count", 8, "u32")
        g.add("qwen4exp.attention.head_count_kv", 4, "u32")
        g.add("qwen4exp.attention.key_length", T_HEAD, "u32")
        g.add("qwen4exp.attention.value_length", T_HEAD, "u32")
        g.add("qwen4exp.attention.layer_norm_rms_epsilon", 1e-5, "f32")
        g.add("qwen4exp.nextn_predict_layers", 1, "u32")
        g.add("qwen4exp.context_length", 1024, "u32")
        g.add("qwen4exp.hyper_connection.count", T_HC, "u32")
        g.add("qwen4exp.hyper_connection.low_rank", T_LOW_RANK, "u32")
        g.add("qwen4exp.ssm.state_size", 8, "u32")
        g.add("qwen4exp.ssm.group_count", 2, "u32")
        g.add("qwen4exp.ssm.time_step_rank", 4, "u32")
        g.add("qwen4exp.attention.recurrent_layers", [False, False])
        g.add("qwen4exp.attention.compress_ratios", [0, 0])
        g.add("tokenizer.ggml.tokens", T_TOKENS)
        g.add("tokenizer.chat_template", "<|im_start|>")

        # the trunk: a router whose F32 values are BF16's, so only the next-n block's rounding needs --compat-bf16
        a = rng.standard_normal([T_EMBED, T_EXPERT]).astype(np.float32)
        bits = ggufq.quantize(a.reshape(-1), ggufq.GGMLQuantizationType.BF16)
        f32("blk.0.ffn_gate_inp.weight", [T_EMBED, T_EXPERT],
            S._bf16_to_f32(np.frombuffer(bits, dtype="<u2")).reshape(a.shape))

        for short in NATIVE_DENSE:
            raw(f"blk.0.{short}.weight", [T_EMBED, T_EMBED], projection)

        def keep(name):
            return name not in drop

        if keep("blk.1.nextn.eh_proj.weight"):
            # the two in-halves are distinct: +1 in fc_embedding's half, -1 in fc_hidden's
            eh = np.zeros([T_EMBED, 2 * T_EMBED], np.float32)   # out rows x in values (GGUF ne0 is the in dim)
            eh[:, :T_EMBED] = np.float32(1.0)
            eh[:, T_EMBED:] = np.float32(-1.0)
            data = S.q8_0(eh.reshape(-1))
            self.raw["blk.1.nextn.eh_proj.weight"] = data
            g.add_raw("blk.1.nextn.eh_proj.weight", [2 * T_EMBED, T_EMBED], "Q8_0", data)
        raw("blk.1.attn_q.weight", [T_EMBED, T_Q])
        raw("blk.1.attn_k.weight", [T_EMBED, T_KV])
        raw("blk.1.attn_v.weight", [T_EMBED, T_KV])
        raw("blk.1.attn_output.weight", [T_O, T_EMBED])
        f32("blk.1.attn_q_norm.weight", [T_HEAD])
        f32("blk.1.attn_k_norm.weight", [T_HEAD])
        f32("blk.1.nextn.enorm.weight", [T_EMBED])
        f32("blk.1.nextn.hnorm.weight", [T_D])
        gate = rng.standard_normal([T_EMBED, T_EXPERT]).astype(np.float32)
        gate.flat[0] = np.float32(1.0) + np.float32(2 ** -20)      # not a BF16 value: rounding is needed
        f32("blk.1.ffn_gate_inp.weight", [T_EMBED, T_EXPERT], gate)
        f32("blk.1.ffn_gate_inp_shexp.weight", [T_EMBED, 1])
        raw("blk.1.ffn_gate_shexp.weight", [T_EMBED, T_FF])
        raw("blk.1.ffn_up_shexp.weight", [T_EMBED, T_FF])
        raw("blk.1.ffn_down_shexp.weight", [T_FF, T_EMBED])
        raw("blk.1.hc_attn_down_inject.weight", [T_D, T_LOW_RANK + T_HC])
        raw("blk.1.hc_attn_up.weight", [T_LOW_RANK, T_D])
        f32("blk.1.hc_attn_norm.weight", [T_D])
        raw("blk.1.hc_ffn_down_inject.weight", [T_D, T_LOW_RANK + T_HC])
        raw("blk.1.hc_ffn_up.weight", [T_LOW_RANK, T_D])
        f32("blk.1.hc_ffn_norm.weight", [T_D])
        raw("blk.1.nextn.hc_head_down.weight", [T_D, T_LOW_RANK])
        raw("blk.1.nextn.hc_head_up.weight", [T_LOW_RANK, T_D])
        f32("blk.1.nextn.hc_head_norm.weight", [T_D])
        raw("blk.1.indexer.q_proj.weight", [T_EMBED, T_FF])        # not in the engine's mtp rows: dropped
        if keep("blk.1.ffn_gate_exps.weight"):
            raw("blk.1.ffn_gate_exps.weight", [T_EMBED, T_FF, T_EXPERT])
        if keep("blk.1.ffn_up_exps.weight"):
            raw("blk.1.ffn_up_exps.weight", [T_EMBED, T_FF, T_EXPERT])
        if keep("blk.1.ffn_down_exps.weight"):
            raw("blk.1.ffn_down_exps.weight", [T_FF, T_EMBED, T_EXPERT])
        if ple:
            # Q8_0: a type and bytes the engram's BF16 table never matches
            raw(PLE, [T_PLE_DIM, T_PLE_ROWS], "Q8_0")
        if ple_meta:
            g.add("qwen4exp.ple.layers", [1])          # a table-less release still declares its PLE layers
        return g.write(path)

    def engram(self, name="engram.gguf_file", shape=(T_PLE_DIM, T_PLE_ROWS), tensor=PLE, truncate=0, type_name="BF16"):
        """A standalone PLE GGUF like Unsloth's engram file: one BF16 `per_layer_token_embd.weight` and split keys.
        Returns (path, its bytes); `truncate` leaves the last bytes off, so its directory still names the whole table."""
        rng = np.random.default_rng(23)
        values = rng.standard_normal(int(np.prod(shape))).astype(np.float32)
        data = (ggufq.quantize(values, ggufq.GGMLQuantizationType.BF16).tobytes() if type_name == "BF16"
                else values.astype(np.float16).tobytes())
        g = GGUFWriter()
        g.add("split.no", 0, "u32")
        g.add("split.count", 1, "u32")
        g.add("split.tensors.count", 1, "u32")
        g.add_raw(tensor, list(shape), type_name, data)
        path = self.t / name
        g.write(path)
        if truncate:
            path.write_bytes(path.read_bytes()[:-truncate])
        return path, data

    def args(self, **kw):
        d = dict(gguf=[str(self.gguf_file)], mmproj=None, out=str(self.t / "out.basalt"), mtp_source=None,
                 mtp_dense=None, draft_vocab=None, profile=None, profile_from=None, hc8=None, name="Tiny",
                 compat_bf16=True, no_vision=True, force=False, sections_from=None, dspark=None, dfly=None,
                 workers=1, dry_run=False, ple_gguf=None)
        d.update(kw)
        return type("A", (), d)()

    def convert(self, **kw):
        args = self.args(**kw)
        convert.convert(args)
        return ModelFile(args.out)

    def rows(self, model):
        lines = model.read("mtp/dense.index").decode().splitlines()
        return [line.split() for line in lines if line and not line.startswith("#")]

    def test_trunk_metadata_and_sections(self):
        m = self.convert()
        meta = json.loads(m.read("meta"))
        self.assertTrue({"mtp/dense", "mtp/dense.index", "mtp/experts"} <= set(m.names()))
        self.assertNotIn("mtp/experts.layout", m.names())
        self.assertEqual(meta["gguf_kv"]["qwen4exp.block_count"], 1)
        self.assertEqual(meta["gguf_kv"]["qwen4exp.nextn_predict_layers"], 1)
        self.assertEqual(meta["gguf_kv"]["qwen4exp.attention.recurrent_layers"], [False])
        self.assertEqual(meta["gguf_kv"]["qwen4exp.attention.compress_ratios"], [0])
        self.assertEqual(meta["mtp"]["from"], "gguf blk.1")
        self.assertEqual(meta["mtp"]["layers"], [1])
        self.assertEqual(meta["mtp"]["from_gguf"]["block"], 1)
        self.assertEqual(meta["mtp"]["source_sha256"], meta["mtp"]["from_gguf"]["sha256"])
        self.assertIn("blk.1.hc_attn_inject.weight", meta["mtp"]["from_gguf"]["tensors"])
        self.assertFalse([n for n in meta["tensors"] if n.startswith("blk.1.")])
        trunk = {c[0] for c in (l.split() for l in m.read("dense.index").decode().splitlines() if l and not l.startswith("#"))}
        self.assertFalse([n for n in trunk if n.startswith("blk.1.")])

    def test_dense_index_is_the_engines_rows(self):
        m = self.convert()
        rows = self.rows(m)
        self.assertEqual([r[0] for r in rows], list(mtp_rows))
        for name, kind, nrows, cols, off, nbytes in rows:
            self.assertEqual((kind, int(nrows), int(cols)), mtp_rows[name])
            self.assertLessEqual(int(off) + int(nbytes), m.section("mtp/dense")[1], name)
            self.assertEqual(int(off) % 256, 0)
            want = {"q8_0": int(nrows) * int(cols) // 32 * 34, "f32": int(nrows) * int(cols) * 4,
                    "bf16": int(nrows) * int(cols) * 2}[kind]
            self.assertEqual(int(nbytes), want, name)
        last = rows[-1]
        self.assertEqual(int(last[4]) + int(last[5]), m.section("mtp/dense")[1])

    def test_eh_proj_halves_are_fc_embedding_then_fc_hidden(self):
        m = self.convert()
        src = self.raw["blk.1.nextn.eh_proj.weight"]
        row = (2 * T_EMBED) // 32 * 34
        half = row // 2
        left = b"".join(src[i * row:i * row + half] for i in range(T_EMBED))
        right = b"".join(src[i * row + half:(i + 1) * row] for i in range(T_EMBED))
        dense = m.read("mtp/dense")
        rows = {r[0]: r for r in self.rows(m)}
        for name, want, other in (("fc_embedding.weight", left, right), ("fc_hidden.weight", right, left)):
            _, _, _, _, off, n = rows[name]
            got = dense[int(off):int(off) + int(n)]
            self.assertEqual(got, want, name)
            self.assertNotEqual(got, other, name)

    def test_experts_are_q2_0_blobs(self):
        m = self.convert()
        h, ff, ne = T_EMBED, T_FF, T_EXPERT
        parts = {}
        for role in ("gate", "up", "down"):
            data = self.raw[f"blk.1.ffn_{role}_exps.weight"]
            parts[role] = data
        per = {role: len(data) // ne for role, data in parts.items()}
        want = b""
        for e in range(ne):
            gate = S._dequantize(np.frombuffer(parts["gate"][e * per["gate"]:(e + 1) * per["gate"]], np.uint8),
                                 "Q8_0").reshape(ff, h)
            up = S._dequantize(np.frombuffer(parts["up"][e * per["up"]:(e + 1) * per["up"]], np.uint8),
                               "Q8_0").reshape(ff, h)
            down = S._dequantize(np.frombuffer(parts["down"][e * per["down"]:(e + 1) * per["down"]], np.uint8),
                                 "Q8_0").reshape(h, ff)
            g = S.q2_0(np.concatenate([gate, up], axis=0).reshape(-1)).reshape(2 * ff, h // 64, 18)
            d = S.q2_0(down.reshape(-1)).reshape(h, ff // 64, 18)
            want += S.mtp_blob(g, d)
        self.assertEqual(len(want), ne * 3 * (h * ff * 18 // 64))
        self.assertEqual(m.read("mtp/experts"), want)

    def test_input_mix_rows_have_hc8_copies(self):
        m = self.convert()
        rows = [r[0] for r in self.rows(m) if "hyper_connection" in r[0] and "input_mix_weight_" in r[0]]
        self.assertEqual(len(rows), 6)
        copies = hc8.read_table(m.read("hc8"))
        for name in rows:
            self.assertIn("mtp." + name, copies)
            nrows, cols = mtp_rows[name][1], mtp_rows[name][2]
            self.assertEqual(copies["mtp." + name][:2], (nrows, cols))

    def test_draft_vocab_and_verify(self):
        dv = self.t / "draft.bin"
        dv.write_bytes(np.array([0, 1, 2], dtype="<i4").tobytes())
        m = self.convert(draft_vocab=str(dv))
        self.assertEqual(m.read("mtp/draft_vocab"), dv.read_bytes())
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf_file)))

    def test_float_projections_are_stored_as_q8_0(self):
        m = self.convert()
        meta = json.loads(m.read("meta"))
        trunk = {row[0]: row for row in (line.split() for line in m.read("dense.index").decode().splitlines()
                                         if line and not line.startswith("#"))}
        gguf = m.read("gguf")
        nbytes = T_EMBED * T_EMBED // 32 * 34
        for short in NATIVE_DENSE:
            name = f"blk.0.{short}.weight"
            e = meta["tensors"][name]
            self.assertEqual((e["type"], e["type_id"], e["bytes"]), ("Q8_0", 8, nbytes))
            self.assertEqual(trunk[name][2], "0")   # served from gguf, no dense copy
            want = S.q8_0(S._dequantize(np.frombuffer(self.raw[name], np.uint8), "BF16"))
            got = gguf[e["offset"]:e["offset"] + e["bytes"]]
            self.assertEqual(got, want)
            np.testing.assert_array_equal(
                ggufq.dequantize(np.frombuffer(got, np.uint8), ggufq.GGMLQuantizationType.Q8_0),
                ggufq.dequantize(np.frombuffer(want, np.uint8), ggufq.GGMLQuantizationType.Q8_0))
        conv = {r["name"]: r for r in meta["conversions"]["gguf"]}
        self.assertEqual(set(conv), {f"blk.0.{s}.weight" for s in NATIVE_DENSE})
        self.assertTrue(all(r["src_type"] == "BF16" and r["dst_type"] == "Q8_0" for r in conv.values()))
        self.assertTrue(verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf_file)))

    def test_a_quantized_projection_is_left_as_it_is(self):
        gguf = self.gguf(self.t / "q8.gguf", projection="Q8_0")
        m = self.convert(gguf=[str(gguf)], out=str(self.t / "q8.basalt"))
        meta = json.loads(m.read("meta"))
        self.assertEqual(meta["conversions"]["gguf"], [])
        for short in NATIVE_DENSE:
            e = meta["tensors"][f"blk.0.{short}.weight"]
            self.assertEqual((e["type"], e["bytes"]), ("Q8_0", T_EMBED * T_EMBED // 32 * 34))
        self.assertTrue(verify_pack.verify(str(self.t / "q8.basalt"), str(gguf)))

    def test_compat_bf16_is_required(self):
        with self.assertRaises(SystemExit) as cm:
            self.convert(compat_bf16=False)
        self.assertIn("--compat-bf16", str(cm.exception))

    def test_a_missing_expert_is_refused(self):
        bad = self.gguf(self.t / "missing.gguf", drop=("blk.1.ffn_gate_exps.weight",))
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(bad)]))
        self.assertIn("blk.1.ffn_gate_exps.weight", str(cm.exception))

    def test_mtp_source_with_a_gguf_drafter_is_refused(self):
        with self.assertRaises(SystemExit) as cm:
            self.convert(mtp_source=str(self.t / "mtp-dir"))
        self.assertIn("drop --mtp-source", str(cm.exception))

    def test_source_model_takes_the_table_from_the_ple_gguf(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, data = self.engram()
        src = S.SourceModel([shard], ple_gguf=engram)
        _, t, p = src.where[PLE]
        self.assertEqual(p, engram)
        self.assertEqual((t.type_name, [int(x) for x in t.shape]), ("BF16", [T_PLE_DIM, T_PLE_ROWS]))
        self.assertEqual(src.bytes(PLE).tobytes(), data)
        self.assertEqual(src.paths, [shard])
        self.assertNotIn(PLE, src.short)

    def test_source_model_refuses_a_file_without_the_table(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, _ = self.engram(tensor="some.other.weight")
        with self.assertRaises(S.ConvertError) as cm:
            S.SourceModel([shard], ple_gguf=engram)
        self.assertIn(PLE, str(cm.exception))

    def test_missing_ple_gguf_is_refused(self):
        missing = self.t / "nope.gguf"
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(ple_gguf=str(missing)))
        self.assertIn("missing input", str(cm.exception))
        with self.assertRaises(S.ConvertError) as cm2:
            verify_pack.verify(str(self.t / "out.basalt"), str(self.gguf_file), ple_gguf=str(missing))
        self.assertIn("missing input", str(cm2.exception))

    def test_source_model_refuses_a_wrong_shape(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, _ = self.engram(shape=(T_PLE_DIM, T_PLE_ROWS + 1))
        with self.assertRaises(S.ConvertError):
            S.SourceModel([shard], ple_gguf=engram)

    def test_source_model_refuses_a_truncated_table(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, _ = self.engram(truncate=16)
        with self.assertRaises(S.ConvertError) as cm:
            S.SourceModel([shard], ple_gguf=engram)
        self.assertIn("truncat", str(cm.exception))

    def test_source_model_refuses_a_type_the_engine_cannot_read(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, _ = self.engram(type_name="F16")
        with self.assertRaises(S.ConvertError) as cm:
            S.SourceModel([shard], ple_gguf=engram)
        self.assertIn("F16", str(cm.exception))

    def test_source_model_refuses_rows_the_engine_cannot_read(self):
        shard = self.gguf(self.t / "shard.gguf", ple=True)
        engram, _ = self.engram(shape=(T_PLE_DIM - 8, T_PLE_ROWS))     # 24 values: not whole 32-value blocks
        with self.assertRaises(S.ConvertError) as cm:
            S.SourceModel([shard], ple_gguf=engram)
        self.assertIn("32-value blocks", str(cm.exception))

    def test_a_short_shard_table_is_replaced_by_the_engram(self):
        shard = self.gguf(self.t / "short.gguf", ple=True)
        row = T_PLE_DIM // 32 * 34                       # the Q8_0 table is the shard's last tensor
        shard.write_bytes(shard.read_bytes()[:-row * T_PLE_ROWS // 2])
        engram, data = self.engram()
        src = S.SourceModel([shard], ple_gguf=engram)
        self.assertEqual(src.ple_path, engram)
        self.assertNotIn(PLE, src.short)
        self.assertEqual(src.bytes(PLE).tobytes(), data)
        self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "short.basalt"))
        self.assertTrue(verify_pack.verify(str(self.t / "short.basalt"), str(shard), ple_gguf=str(engram)))

    def test_a_shard_without_the_table_takes_the_engram(self):
        shard = self.gguf(self.t / "notable.gguf")          # no per_layer_token_embd.weight at all
        engram, data = self.engram()
        m = self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "notable.basalt"))
        e = json.loads(m.read("meta"))["tensors"][PLE]
        self.assertEqual((e["type"], e["bytes"]), ("BF16", T_PLE_DIM * T_PLE_ROWS * 2))
        self.assertEqual(m.read("gguf")[e["offset"]:e["offset"] + e["bytes"]], data)
        self.assertTrue(verify_pack.verify(str(self.t / "notable.basalt"), str(shard), ple_gguf=str(engram)))

    def test_convert_checks_the_table_against_the_model(self):
        shard = self.gguf(self.t / "plefit.gguf", ple=True, ple_meta=True)
        engram, _ = self.engram()
        with self.assertRaises(SystemExit) as cm:
            self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "plefit.basalt"))
        self.assertIn("qwen4exp.embedding_length 64 needs 4", str(cm.exception))

    def test_convert_writes_the_engram_table(self):
        shard = self.gguf(self.t / "ple.gguf", ple=True)
        engram, data = self.engram()
        m = self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "ple.basalt"))
        meta = json.loads(m.read("meta"))
        e = meta["tensors"][PLE]
        self.assertEqual((e["type"], e["type_id"], e["bytes"]), ("BF16", 30, T_PLE_DIM * T_PLE_ROWS * 2))
        self.assertEqual([int(x) for x in e["shape"]], [T_PLE_DIM, T_PLE_ROWS])
        gguf = m.read("gguf")
        self.assertEqual(gguf[e["offset"]:e["offset"] + e["bytes"]], data)
        self.assertNotIn("split.no", meta["gguf_kv"])
        self.assertNotIn("split.tensors.count", meta["gguf_kv"])
        self.assertIn(engram.name, [s["path"] for s in meta["sources"]])
        self.assertNotIn(self.raw[PLE], gguf)              # the shards' Q8_0 copy is not duplicated
        self.assertEqual((meta["ple"]["source"], meta["ple"]["type"]), (engram.name, "BF16"))

    def test_verify_compares_the_table_with_the_engram(self):
        shard = self.gguf(self.t / "ple.gguf", ple=True)
        engram, _ = self.engram()
        self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "ple.basalt"))
        self.assertTrue(verify_pack.verify(str(self.t / "ple.basalt"), str(shard), ple_gguf=str(engram)))
        self.assertFalse(verify_pack.verify(str(self.t / "ple.basalt"), str(shard)))

    def test_convert_refuses_an_arch_with_an_engram_section(self):
        p = self.t / "hy.gguf"
        g = GGUFWriter()
        g.add("general.architecture", "hy_v4_flash")
        g.write(p)
        engram, _ = self.engram()
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(p)], ple_gguf=str(engram)))
        self.assertIn("engram", str(cm.exception))

    def test_ple_gguf_takes_gguf(self):
        run = subprocess.run([sys.executable, str(Path(convert.__file__)), "--ple-gguf", str(self.t / "x.gguf")],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("--ple-gguf takes --gguf", run.stderr)

    def test_verify_takes_ple_gguf(self):
        shard = self.gguf(self.t / "ple.gguf", ple=True)
        engram, _ = self.engram()
        self.convert(gguf=[str(shard)], ple_gguf=str(engram), out=str(self.t / "ple.basalt"))
        base = [sys.executable, str(Path(convert.__file__)), "--verify", str(self.t / "ple.basalt"),
                "--gguf", str(shard), "--workers", "1"]
        good = subprocess.run(base + ["--ple-gguf", str(engram)], capture_output=True, text=True)
        self.assertEqual(good.returncode, 0, good.stderr + good.stdout)
        bad = subprocess.run(base, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 1, bad.stderr + bad.stdout)

    def test_nvfp4_refuses_ple_gguf(self):
        shard = self.gguf(self.t / "ple.gguf", ple=True)
        engram, _ = self.engram()
        run = subprocess.run([sys.executable, str(Path(convert.__file__)), "--nvfp4", "--gguf", str(shard),
                              "--ple-gguf", str(engram), "--out", str(self.t / "x.basalt")],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("no --ple-gguf", run.stderr)

    def test_inkling2_refuses_ple_gguf(self):
        p = self.t / "inkling.gguf"
        g = GGUFWriter()
        g.add("general.architecture", "inkling2")
        g.write(p)
        engram, _ = self.engram()
        run = subprocess.run([sys.executable, str(Path(convert.__file__)), "--gguf", str(p),
                              "--ple-gguf", str(engram), "--out", str(self.t / "x.basalt")],
                             capture_output=True, text=True)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("served from gguf (qwen4exp)", run.stderr)

    def test_an_arch_without_the_table_refuses_ple_gguf(self):
        p = self.t / "glm.gguf"
        g = GGUFWriter()
        g.add("general.architecture", "glm5-next")
        g.write(p)
        engram, _ = self.engram()
        with self.assertRaises(SystemExit) as cm:
            convert.convert(self.args(gguf=[str(p)], ple_gguf=str(engram)))
        self.assertIn("does not apply", str(cm.exception))

    def test_ple_table_must_fit_the_model(self):
        arch = A.for_architecture("qwen4exp")
        kv = {"qwen4exp.embedding_length": 2048,
              "qwen4exp.ple.head_offsets": [0, 100], "qwen4exp.ple.head_vocab_sizes": [100, 100]}
        arch.check_ple_table(kv, [128, 300])             # 128 * 16 == 2048 and 300 rows >= 200: fits
        with self.assertRaises(S.ConvertError):
            arch.check_ple_table(kv, [64, 300])          # the row width is n_embd / 16
        with self.assertRaises(S.ConvertError):
            arch.check_ple_table(kv, [128, 199])         # too few rows for the heads
        with self.assertRaises(S.ConvertError):
            arch.check_ple_table({**kv, "qwen4exp.ple.head_vocab_sizes": [100]}, [128, 300])
        with self.assertRaises(S.ConvertError):
            arch.check_ple_table({"qwen4exp.embedding_length": 2048, "qwen4exp.ple.layers": [1]}, [64, 300])

    def test_requant_hook_guards_and_pack_kv(self):
        arch = A.for_architecture("qwen4exp")
        def info(ne0):
            return TensorInfo("blk.0.attn_q.weight", [ne0, 64], 30, "BF16", 0)
        self.assertEqual(arch.requant_gguf("blk.0.attn_q.weight", info(64)), "Q8_0")
        self.assertIsNone(arch.requant_gguf("blk.0.attn_q.weight", info(16)))
        with self.assertRaises(Exception):
            arch.requant_gguf("blk.0.attn_q.weight", info(48))
        kv = {"qwen4exp.block_count": 4, "qwen4exp.nextn_predict_layers": 0}
        self.assertIs(arch.pack_kv(kv), kv)
        self.assertIsNone(arch.default_draft_vocab(8))

if __name__ == "__main__":
    unittest.main()
