"""A tiny plain-llama NVFP4 checkpoint, converted through `convert.py --checkpoint` and checked against the
checkpoint it consumed: the NVFP4 codes and scales byte for byte, the tensor scales (1 / weight_global_scale),
the F8Q head rows against their row scales, the BF16 embedding and the norms (stored as they are) byte for byte, the
Metaspace tokenizer (the `llama` pre mode, type-6 byte fallbacks, the padding entries) and every guard that
refuses a checkpoint that is not a plain-llama one.

Nothing here needs the real Nanbeige4.3-33B checkpoint or a GPU: the geometry is tiny (2 layers, 256 wide, 4 query
heads over 1 key head, 128-wide heads -- every NVFP4 matrix in 128-row and 64-value multiples, the F8Q head's rows
in a 256 multiple) and the tokenizer a 25-entry Metaspace vocabulary with padding."""

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import checkpoint_llama as L  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from model_sections import ConvertError  # noqa: E402

SEED = 11
HIDDEN, FFN, HEADS, KV, HDIM, LAYERS, VOCAB = 256, 256, 4, 1, 128, 2, 272
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
E4M3 = S.fp8_e4m3_table()
GGUF_NAME = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}
SHAPES = {
    "self_attn.q_proj": (HEADS * HDIM, HIDDEN),
    "self_attn.k_proj": (KV * HDIM, HIDDEN),
    "self_attn.v_proj": (KV * HDIM, HIDDEN),
    "self_attn.o_proj": (HIDDEN, HEADS * HDIM),
    "mlp.gate_proj": (FFN, HIDDEN),
    "mlp.up_proj": (FFN, HIDDEN),
    "mlp.down_proj": (HIDDEN, FFN),
}


def bf16(rng, shape):
    """BF16-exact float32 values (the low 16 mantissa bits zero)."""
    return (
        rng.normal(size=shape).astype("<f4").view("<u4") & np.uint32(0xFFFF0000)
    ).view("<f4")


def write_checkpoint(
    ck: Path, float_dtype: str = "BF16", quantize_projections: bool = True
) -> None:
    """A one-shard safetensors checkpoint of the tiny geometry plus its config, tokenizer and template files.
    `float_dtype` is the format the unquantized tensors (the embedding, the norms, the head) are stored in: BF16 as
    Nanbeige's export holds it, or F16 as a Llama-3.1 export (ChiKoi7's Heretic checkpoints) holds it.
    `quantize_projections` keeps the attention and MLP matrices as NVFP4 pairs; off, they are plain float matrices,
    which is what turns an unquantized checkpoint into a pack of Q8_0 projections."""
    rng = np.random.default_rng(SEED)
    ck.mkdir(parents=True)
    tensors, blobs, off = {}, [], 0

    def floats(shape):
        """Random weights in `float_dtype`'s own format."""
        return (
            rng.normal(size=shape).astype("<f4").astype("<f2")
            if float_dtype == "F16"
            else bf16(rng, shape)
        )

    def add(name: str, arr: np.ndarray, dtype: str) -> None:
        nonlocal off
        raw = (
            (arr.view("<u4") >> np.uint32(16)).astype("<u2").tobytes()
            if dtype == "BF16"
            else arr.tobytes()
        )
        blobs.append(raw)
        tensors[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        off += len(raw)

    def add_nvfp4(prefix: str, rows: int, cols: int) -> None:
        add(
            prefix + ".weight_packed",
            rng.integers(0, 256, (rows, cols // 2), dtype=np.uint8),
            "U8",
        )
        add(
            prefix + ".weight_scale",
            rng.integers(8, 120, (rows, cols // 16), dtype=np.uint8),
            "F8_E4M3",
        )
        add(
            prefix + ".weight_global_scale",
            np.array([float(rng.uniform(0.5, 4.0))], dtype="<f4"),
            "F32",
        )

    for layer in range(LAYERS):
        for role, (rows, cols) in SHAPES.items():
            if quantize_projections:
                add_nvfp4(f"model.layers.{layer}.{role}", rows, cols)
            else:
                add(
                    f"model.layers.{layer}.{role}.weight",
                    floats((rows, cols)),
                    float_dtype,
                )
        add(
            f"model.layers.{layer}.input_layernorm.weight",
            floats((HIDDEN,)),
            float_dtype,
        )
        add(
            f"model.layers.{layer}.post_attention_layernorm.weight",
            floats((HIDDEN,)),
            float_dtype,
        )
    add("model.embed_tokens.weight", floats((VOCAB, HIDDEN)), float_dtype)
    add("model.norm.weight", floats((HIDDEN,)), float_dtype)
    add("lm_head.weight", floats((VOCAB, HIDDEN)), float_dtype)

    shard = ck / "model.safetensors"
    header = json.dumps(tensors).encode()
    pad = (-len(header)) % 8
    with shard.open("wb") as f:
        f.write(struct.pack("<Q", len(header) + pad))
        f.write(header + b" " * pad)
        for raw in blobs:
            f.write(raw)

    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "dtype": "bfloat16",
        "hidden_size": HIDDEN,
        "intermediate_size": FFN,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV,
        "head_dim": HDIM,
        "num_hidden_layers": LAYERS,
        "vocab_size": VOCAB,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-05,
        "tie_word_embeddings": False,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "quantization_config": {
            "format": "nvfp4-pack-quantized",
            "quant_method": "compressed-tensors",
            "quantization_status": "compressed",
            "version": "0.16.0",
            "config_groups": {
                "group_0": {
                    "format": "nvfp4-pack-quantized",
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 4,
                        "type": "float",
                        "group_size": 16,
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "scale_dtype": "torch.float8_e4m3fn",
                    },
                    "input_activations": {
                        "dynamic": "local",
                        "num_bits": 4,
                        "type": "float",
                        "group_size": 16,
                        "strategy": "tensor_group",
                        "symmetric": True,
                        "scale_dtype": "torch.float8_e4m3fn",
                    },
                }
            },
        },
    }
    (ck / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    vocab = {
        f"<0x{b:02X}>": b for b in range(256)
    }  # a SentencePiece vocabulary: every byte has a fallback
    for k, t in enumerate(["\u2581", "a", "b", "ab", "\u2581a"]):
        vocab[t] = 256 + k
    vocab.update({"<|bos|>": 261, "<|eos|>": 262, "<|pad|>": 263, "<tool>": 264})
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": ["\u2581 a", "a b"]},
        "pre_tokenizer": {
            "type": "Metaspace",
            "replacement": "\u2581",
            "prepend_scheme": "first",
            "split": False,
        },
        "added_tokens": [
            {"id": 261, "content": "<|bos|>", "special": True},
            {"id": 262, "content": "<|eos|>", "special": True},
            {"id": 263, "content": "<|pad|>", "special": True},
            {"id": 264, "content": "<tool>", "special": False},
        ],
    }
    (ck / "tokenizer.json").write_text(
        json.dumps(tj, ensure_ascii=False), encoding="utf-8"
    )
    (ck / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "add_bos_token": False,
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "pad_token": "<|pad|>",
            }
        ),
        encoding="utf-8",
    )
    (ck / "generation_config.json").write_text(
        json.dumps({"bos_token_id": 261, "eos_token_id": 262}), encoding="utf-8"
    )
    (ck / "chat_template.jinja").write_text(
        "{%- for m in messages %}{{ m.content }}{%- endfor %}", encoding="utf-8"
    )


class LlamaCheckpointTest(unittest.TestCase):
    """The builder's output, measured against the checkpoint it was given."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="basalt-llama-")
        cls.ck = Path(cls.tmp.name) / "checkpoint"
        cls.out = Path(cls.tmp.name) / "llama.basalt"
        write_checkpoint(cls.ck)
        cls.ckd = C.Checkpoint(str(cls.ck), single=True)
        # The command line docs/models/nanbeige43-33b.md gives, unchanged.
        cls.ran = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "convert" / "convert.py"),
                "--checkpoint",
                str(cls.ck),
                "--out",
                str(cls.out),
                "--workers",
                "2",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        cls.pack = ModelFile(str(cls.out)) if cls.out.exists() else None
        cls.meta = json.loads(cls.pack.read("meta")) if cls.pack else {}
        cls.gguf_off, _ = cls.pack.section("gguf") if cls.pack else (0, 0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name: str) -> bytes:
        """A pack tensor's bytes (a meta entry's offset is inside the gguf section)."""
        t = self.meta["tensors"][name]
        with open(self.out, "rb") as f:
            f.seek(self.gguf_off + t["offset"])
            return f.read(t["bytes"])

    def gname(self, layer: int, role: str) -> str:
        return f"blk.{layer}." + GGUF_NAME[role]

    def plan_of(self, mutate=None) -> L.Plan:
        ckd = C.Checkpoint(str(self.ck), single=True)
        if mutate is not None:
            mutate(ckd)
        return L.Plan(ckd)

    def test_the_documented_command_line_writes_the_pack(self):
        self.assertEqual(self.ran.returncode, 0, self.ran.stderr[-800:])
        self.assertIsNotNone(self.pack, "no output pack")
        self.assertEqual(self.meta["arch"], "llama")
        # the tiny fixture checkpoint has no README, so the pack is named after its folder ("checkpoint")
        self.assertEqual(self.meta["name"], "checkpoint NVFP4")

    def test_the_metadata(self):
        kv = self.meta["gguf_kv"]
        for k, want in (
            ("general.architecture", "llama"),
            ("llama.block_count", LAYERS),
            ("llama.embedding_length", HIDDEN),
            ("llama.feed_forward_length", FFN),
            ("llama.attention.head_count", HEADS),
            ("llama.attention.head_count_kv", KV),
            ("llama.attention.key_length", HDIM),
            ("llama.rope.dimension_count", HDIM),
            ("llama.rope.freq_base", 1000000.0),
            ("llama.nextn_predict_layers", 0),
            ("llama.context_length", 4096),
            ("general.file_type", 40),
            ("tokenizer.ggml.pre", "llama"),
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.bos_token_id", 261),
            ("tokenizer.ggml.eos_token_id", 262),
            ("tokenizer.ggml.padding_token_id", 263),
        ):
            self.assertEqual(kv.get(k), want, k)

    def test_every_projection_is_nvfp4_at_the_planned_size(self):
        for layer in range(LAYERS):
            for role, (rows, cols) in SHAPES.items():
                t = self.meta["tensors"][self.gname(layer, role)]
                self.assertEqual(
                    t["type"], "NVFP4_PLANES", f"{self.gname(layer, role)}: type"
                )
                self.assertEqual(t["type_id"], 45)
                self.assertEqual(t["shape"], [cols, rows])
                self.assertEqual(t["bytes"], rows * cols // 2 + rows * (cols // 16))

    def test_the_codes_and_scales_travel_byte_for_byte(self):
        for layer in range(LAYERS):
            for role, (rows, cols) in SHAPES.items():
                name = self.gname(layer, role)
                base = f"model.layers.{layer}.{role}.weight"
                packed = self.ckd.raw(base + "_packed").reshape(rows, cols // 2)
                scales = self.ckd.raw(base + "_scale").reshape(rows, cols // 16)
                got = self.tensor(name)
                n_codes = rows * cols // 2
                self.assertEqual(got[:n_codes], packed.tobytes(), f"{name}: codes")
                self.assertEqual(
                    got[n_codes:],
                    L.nvfp4_scale_tiles(scales).tobytes(),
                    f"{name}: scales",
                )
                wgs = float(self.ckd.values(base + "_global_scale")[0])
                self.assertEqual(
                    self.tensor(name[: -len(".weight")] + ".scale"),
                    np.float32(1.0 / wgs).tobytes(),
                    f"{name}: tensor scale",
                )

    def test_a_dequantized_projection_reproduces_the_checkpoint_values(self):
        name = self.gname(0, "self_attn.q_proj")
        rows, cols = SHAPES["self_attn.q_proj"]
        packed = self.ckd.raw("model.layers.0.self_attn.q_proj.weight_packed").reshape(
            rows, cols // 2
        )
        scales = self.ckd.raw("model.layers.0.self_attn.q_proj.weight_scale").reshape(
            rows, cols // 16
        )
        wgs = float(
            self.ckd.values("model.layers.0.self_attn.q_proj.weight_global_scale")[0]
        )
        got = self.tensor(name)
        n_codes = rows * cols // 2
        codes = np.frombuffer(got[:n_codes], dtype=np.uint8).reshape(rows, cols // 2)
        # undo nvfp4_scale_tiles: (rows//128, groups//4, 32, 4, 4) transposed (0, 3, 2, 1, 4) on the way out
        groups = cols // 16
        tiles = np.frombuffer(got[n_codes:], dtype=np.uint8).reshape(
            rows // 128, groups // 4, 32, 4, 4
        )
        sc = tiles.transpose(0, 3, 2, 1, 4).reshape(rows, groups)
        np.testing.assert_array_equal(sc, scales)
        # the dequantization below is only as good as the codes it reads: they are the checkpoint's own
        self.assertEqual(codes.tobytes(), packed.tobytes(), f"{name}: codes")
        v = np.empty((rows, cols), np.float64)
        v[:, 0::2], v[:, 1::2] = E2M1[codes & 15], E2M1[codes >> 4]
        tscale = float(
            np.frombuffer(self.tensor(name[: -len(".weight")] + ".scale"), dtype="<f4")[
                0
            ]
        )
        deq = v * np.repeat(E4M3[sc], 16, axis=1) * tscale
        want = v * np.repeat(E4M3[scales], 16, axis=1) / wgs
        np.testing.assert_allclose(deq, want, rtol=1e-5)

    def test_the_head_is_f8_rows_against_their_row_scales(self):
        t = self.meta["tensors"]["output.weight"]
        self.assertEqual(t["type"], "F8_E4M3")
        self.assertEqual(t["type_id"], 44)
        self.assertEqual(t["shape"], [HIDDEN, VOCAB])
        scales = np.frombuffer(self.tensor("output.scale"), dtype="<f4")
        self.assertEqual(scales.shape, (VOCAB,))
        lm = self.ckd.values("lm_head.weight")
        amax = np.abs(lm).max(axis=1)
        want = np.where(amax > 0, amax / np.float32(448), np.float32(1)).astype("<f4")
        np.testing.assert_array_equal(scales, want)
        codes = np.frombuffer(self.tensor("output.weight"), dtype=np.uint8).reshape(
            VOCAB, HIDDEN
        )
        deq = E4M3[codes].astype(np.float64) * scales[:, None]
        err = np.abs(deq - lm.astype(np.float64))
        self.assertTrue((err <= 0.07 * np.abs(lm) + 0.002).all(), "E4M3 rounding bound")

    def test_the_embedding_is_exact_and_the_norms_are_stored_as_they_are(self):
        self.assertEqual(self.meta["tensors"]["token_embd.weight"]["type"], "BF16")
        self.assertEqual(
            self.tensor("token_embd.weight"),
            self.ckd.raw("model.embed_tokens.weight").tobytes(),
        )
        for pack_name, ck_name in (
            ("output_norm.weight", "model.norm.weight"),
            ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
            (
                "blk.1.post_attention_norm.weight",
                "model.layers.1.post_attention_layernorm.weight",
            ),
        ):
            self.assertEqual(self.meta["tensors"][pack_name]["type"], "F32")
            want = self.ckd.values(ck_name).astype("<f4")
            self.assertEqual(self.tensor(pack_name), want.tobytes(), pack_name)

    def test_the_tokenizer_is_a_metaspace_llama_one(self):
        vocab = json.loads(self.pack.read("tokenizer/vocab.json"))
        rev = {i: t for t, i in vocab.items()}
        self.assertEqual(len(vocab), VOCAB)
        self.assertEqual(rev[256], "\u2581")
        self.assertEqual(rev[264], "<tool>")
        for i in range(265, VOCAB):
            self.assertEqual(rev[i], f"[PAD{i}]")
        types = json.loads(self.pack.read("tokenizer/token_type.json"))
        self.assertEqual(len(types), VOCAB)
        for b in range(256):
            self.assertEqual(types[b], 6, f"<0x{b:02X}>: byte fallback")
        for i in range(256, 261):
            self.assertEqual(types[i], 1)
        for i in (261, 262, 263):
            self.assertEqual(types[i], 3)
        self.assertEqual(types[264], 4)
        for i in range(265, VOCAB):
            self.assertEqual(types[i], 5)
        self.assertEqual(
            self.pack.read("tokenizer/merges.txt").decode("utf-8").split("\n")[:2],
            ["\u2581 a", "a b"],
        )
        self.assertEqual(
            json.loads(self.pack.read("tokenizer/tokenizer.json"))["pre"], "llama"
        )
        self.assertEqual(
            self.pack.read("tokenizer/chat_template.jinja").decode("utf-8"),
            "{%- for m in messages %}{{ m.content }}{%- endfor %}",
        )

    def test_guards_refuse_a_checkpoint_that_is_not_plain_llama(self):
        def wrong_arch(ck):
            ck.text["model_type"] = "qwen3"

        def gated(ck):
            ck.text["attn_output_gate"] = True

        def codes_not_u8(ck):
            p, off, _, shape, n = ck.t["lm_head.weight"]
            ck.t["lm_head.weight"] = (p, off, "F32", shape, n)

        def rows_not_in_128(ck):
            key = "model.layers.0.self_attn.q_proj.weight_packed"
            p, off, dt, shape, n = ck.t[key]
            ck.t[key] = (p, off, dt, (448, shape[1]), n)

        def missing(ck):
            key = "model.layers.1.post_attention_layernorm.weight"
            del ck.t[key]
            ck.order.remove(key)

        for label, mutate, want in (
            ("wrong arch", wrong_arch, "text model_type qwen3"),
            ("gated", gated, "gated attention"),
            ("codes not U8", codes_not_u8, "NVFP4 codes are U8"),
            ("rows not in 128s", rows_not_in_128, "rows in 128s"),
            ("missing", missing, "the checkpoint lacks"),
        ):
            with self.subTest(label):
                with self.assertRaises(ConvertError) as got:
                    self.plan_of(mutate)
                self.assertIn(want, str(got.exception))


class LlamaF16CheckpointTest(unittest.TestCase):
    """The same tiny checkpoint with its unquantized tensors stored as F16 (a Llama-3.1 export such as ChiKoi7's
    Heretic holds fp16): an F16 matrix read as BF16 is a matrix of another magnitude, quantizes its Q8_0 block scales
    to zero underflow and its E4M3 head codes to zero, and the engine then reads a model of nothing. These tests say
    the conversion carries the checkpoint's values instead."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="basalt-llama-f16-")
        cls.ck = Path(cls.tmp.name) / "checkpoint"
        cls.out = Path(cls.tmp.name) / "llama.basalt"
        write_checkpoint(cls.ck, float_dtype="F16", quantize_projections=False)
        cls.ckd = C.Checkpoint(str(cls.ck), single=True)
        cls.ran = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools" / "convert" / "convert.py"),
                "--checkpoint",
                str(cls.ck),
                "--out",
                str(cls.out),
                "--workers",
                "2",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        cls.pack = ModelFile(str(cls.out)) if cls.out.exists() else None
        cls.meta = json.loads(cls.pack.read("meta")) if cls.pack else {}
        cls.gguf_off, _ = cls.pack.section("gguf") if cls.pack else (0, 0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name: str) -> bytes:
        """A pack tensor's bytes (a meta entry's offset is inside the gguf section)."""
        t = self.meta["tensors"][name]
        with open(self.out, "rb") as f:
            f.seek(self.gguf_off + t["offset"])
            return f.read(t["bytes"])

    def test_the_conversion_ran(self):
        self.assertEqual(self.ran.returncode, 0, self.ran.stderr[-800:])
        self.assertIsNotNone(self.pack, "no output pack")

    def test_the_f16_head_is_f8_rows_of_its_own_values(self):
        lm = self.ckd.values("lm_head.weight")
        self.assertEqual(self.meta["tensors"]["output.weight"]["type"], "F8_E4M3")
        scales = np.frombuffer(self.tensor("output.scale"), dtype="<f4")
        amax = np.abs(lm).max(axis=1)
        want = np.where(amax > 0, amax / np.float32(448), np.float32(1)).astype("<f4")
        np.testing.assert_array_equal(scales, want)
        codes = np.frombuffer(self.tensor("output.weight"), dtype=np.uint8).reshape(
            VOCAB, HIDDEN
        )
        self.assertTrue((codes != 0).any(), "an F16 head quantized to nothing")
        deq = E4M3[codes].astype(np.float64) * scales[:, None]
        err = np.abs(deq - lm.astype(np.float64))
        self.assertTrue((err <= 0.07 * np.abs(lm) + 0.002).all(), "E4M3 rounding bound")

    def test_the_f16_projections_are_q8_rows_of_their_own_values(self):
        for pack_name, ck_name in (
            ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
            ("blk.1.ffn_down.weight", "model.layers.1.mlp.down_proj.weight"),
        ):
            with self.subTest(pack_name):
                src = self.ckd.values(ck_name)
                deq = S.q8_0_values(
                    np.frombuffer(self.tensor(pack_name), dtype=np.uint8)
                ).reshape(src.shape)
                self.assertTrue(
                    np.abs(deq).max() > 0, "an F16 projection quantized to nothing"
                )
                block_max = np.abs(src).reshape(-1, 32).max(axis=1)
                err = np.abs(deq - src).reshape(-1, 32)
                self.assertTrue(
                    (err <= 0.01 * block_max[:, None] + 1e-6).all(),
                    "Q8_0 rounding bound",
                )

    def test_the_f16_embedding_lands_as_the_bf16_rows_the_engine_reads(self):
        self.assertEqual(self.meta["tensors"]["token_embd.weight"]["type"], "BF16")
        want = self.ckd.values("model.embed_tokens.weight")
        got = S._bf16_to_f32(
            np.frombuffer(self.tensor("token_embd.weight"), dtype="<u2")
        ).reshape(want.shape)
        # BF16 keeps eight mantissa bits, so the F16 source survives to its own precision (relative 2^-8)
        self.assertTrue(np.allclose(got, want, rtol=2**-7, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
