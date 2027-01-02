"""DSpark GGUF header, projection, target compatibility and source checks."""
import hashlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import convert_job  # noqa: E402
import convert_splice  # noqa: E402
import gguf_writer  # noqa: E402
from arch import deepseek41  # noqa: E402
from arch.deepseek41 import check_dspark, check_dspark_tensors  # noqa: E402
from gguf_reader import GGUFFile, TensorInfo  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_sections import ConvertError  # noqa: E402

TOKENS = ["a", "b", "c", "d"]


def write_fixture_header(path, types=("IQ2_XXS",) * 3, changes=None, metadata=None, duplicate=None, *, payload=False):
    g = GGUFWriter()
    kv = {
        "general.architecture": ("dflash", "string"),
        "dflash.block_count": (3, "u32"),
        "dflash.embedding_length": (5120, "u32"),
        "dflash.expert_count": (128, "u32"),
        "dflash.expert_used_count": (3, "u32"),
        "dflash.block_size": (5, "u32"),
        "dflash.expert_feed_forward_length": (2304, "u32"),
        "dflash.hyper_connection.single_pass": (True, "bool"),
        "dflash.target_layers": ([0, 3], "array:i32"),
        "tokenizer.ggml.mask_token_id": (2, "u32"),
    }
    kv.update(metadata or {})
    for key, entry in kv.items():
        if entry is not None:
            g.add(key, *entry)
    tensors = {
        "fc.weight": ([10240, 5120], "Q6_K"),
        "enc.output_norm.weight": ([5120], "F32"),
        "output_norm.weight": ([5120], "F32"),
        "conf_proj.weight": ([5376, 1], "F32"),
        "markov_w1.weight": ([256, 4], "BF16"),
        "markov_w2.weight": ([256, 4], "BF16"),
    }
    for stage, fmt in enumerate(types):
        local = {
            "attn_q_a.weight": ([5120, 1280], "Q8_0"),
            "attn_q_b.weight": ([1280, 32768], "MXFP8"),
            "attn_kv.weight": ([5120, 512], "Q8_0"),
            "attn_output_a.weight": ([4096, 8192], "Q6_K"),
            "attn_output_b.weight": ([8192, 5120], "Q6_K"),
            "ffn_gate_shexp.weight": ([5120, 2304], "Q6_K"),
            "ffn_up_shexp.weight": ([5120, 2304], "Q6_K"),
            "ffn_down_shexp.weight": ([2304, 5120], "BF16"),
            "ffn_gate_exps.weight": ([5120, 2304, 128], fmt),
            "ffn_up_exps.weight": ([5120, 2304, 128], fmt),
            "ffn_down_exps.weight": ([2304, 5120, 128], fmt),
            "attn_q_a_norm.weight": ([1280], "F32"),
            "attn_kv_a_norm.weight": ([512], "F32"),
            "attn_sinks.weight": ([64], "F32"),
            "attn_norm.weight": ([5120], "F32"),
            "ffn_norm.weight": ([5120], "F32"),
            "hc_attn_fn.weight": ([20480, 24], "F32"),
            "hc_attn_scale.weight": ([3], "F32"),
            "hc_attn_base.weight": ([24], "F32"),
            "hc_ffn_fn.weight": ([20480, 24], "F32"),
            "hc_ffn_scale.weight": ([3], "F32"),
            "hc_ffn_base.weight": ([24], "F32"),
            "ffn_gate_inp.weight": ([5120, 128], "F32"),
            "exp_probs_b.bias": ([128], "F32"),
        }
        tensors.update({f"blk.{stage}.{name}": pair for name, pair in local.items()})
    tensors.update(changes or {})
    for name, entry in tensors.items():
        if entry is not None:
            g.add_raw(name, *entry, b"")
    if duplicate:
        g.add_raw(duplicate, *tensors[duplicate], b"")

    def tensor_bytes(t):
        ty = gguf_writer.TYPE_IDS[t.type_name]
        info = TensorInfo(t.name, t.shape, ty, t.type_name, 0)
        block, size = deepseek41._dspark_geometry(info) or (1, 1)
        return max(1, info.elements // block) * size

    with patch.object(gguf_writer._Tensor, "nbytes", tensor_bytes):
        head = next(g.chunks())
        path.write_bytes(head)
        if payload:
            with path.open("r+b") as f:
                f.truncate(len(head) + sum((tensor_bytes(t) + 31) // 32 * 32 for t in g.tensors))
    return GGUFFile(path)


class DSparkValidationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.draft = Path(directory.name) / "draft.gguf"

    def write_header(self, types=("IQ2_XXS",) * 3, changes=None, metadata=None, duplicate=None):
        return write_fixture_header(self.draft, types, changes, metadata, duplicate)

    def test_preflight_reads_the_header_fingerprint_and_digest_from_one_open(self):
        header = self.write_header()
        payload = bytes(range(256))
        original = self.draft.read_bytes() + payload
        self.draft.write_bytes(original)
        edge = 64
        target = {"tokenizer.ggml.tokens": TOKENS}
        with (patch.object(Path, "open", autospec=True, side_effect=Path.open) as open_file,
              patch.object(deepseek41, "check_dspark_tensors") as validate,
              patch.object(convert_job, "FINGERPRINT_BYTES", edge)):
            record, digest = convert_splice.dspark_source(self.draft, target)
        # The second handle checks identity only. All content comes from the first.
        self.assertEqual(open_file.call_args_list, [call(self.draft, "rb")] * 2)
        validate.assert_called_once()
        parsed, target_kv = validate.call_args.args
        self.assertEqual(parsed.metadata, header.metadata)
        self.assertEqual(parsed.tensors, header.tensors)
        self.assertEqual(target_kv, target)
        self.assertEqual(validate.call_args.kwargs, {"available": len(payload)})
        self.assertEqual(record, {
            "path": self.draft.name,
            "size": len(original),
            "fingerprint_sha256_first_last_64mib_and_size": hashlib.sha256(
                original[:edge] + original[-edge:] + struct.pack("<Q", len(original))).hexdigest(),
        })
        self.assertEqual(digest, hashlib.sha256(original).digest())

    def test_preflight_compares_handle_metadata_even_when_path_stat_differs(self):
        self.write_header()
        info = self.draft.stat()
        # On Windows the path and open handle can report different file identifiers.
        with (patch.object(Path, "stat", return_value=type(info)((info.st_mode, info.st_ino ^ 1, *info[2:]))),
              patch.object(deepseek41, "check_dspark_tensors")):
            record, digest = convert_splice.dspark_source(self.draft, {}, dry=True)
        self.assertEqual(record["size"], info.st_size)
        self.assertIsNone(digest)

    def test_preflight_rejects_replaced_drafter_of_same_size(self):
        self.write_header()
        other = self.draft.with_name("other.gguf")
        other.write_bytes(self.draft.read_bytes())
        with (self.draft.open("rb") as original, other.open("rb") as replacement,
              patch.object(Path, "open", side_effect=[original, replacement]),
              patch.object(deepseek41, "check_dspark_tensors")):
            with self.assertRaisesRegex(ConvertError, "DSpark input changed during preflight"):
                convert_splice.dspark_source(self.draft, {}, dry=True)

    def test_preflight_rejects_changed_drafter(self):
        self.write_header()

        def change_drafter(*args, **kwargs):
            with self.draft.open("ab") as f:
                f.write(b"changed")

        with patch.object(deepseek41, "check_dspark_tensors", side_effect=change_drafter):
            with self.assertRaisesRegex(ConvertError, "DSpark input changed during preflight"):
                convert_splice.dspark_source(self.draft, {}, dry=True)

    def test_accepts_mxfp4_iq2_and_per_stage_mixed_formats(self):
        for types in (("MXFP4",) * 3, ("IQ2_XXS",) * 3, ("MXFP4", "IQ2_XXS", "MXFP4")):
            with self.subTest(types=types):
                g = self.write_header(types)
                check_dspark_tensors(g, {
                    "deepseek41.embedding_length": 5120, "deepseek41.block_count": 4,
                    "deepseek41.dspark.block_size": 5, "deepseek41.dspark.noise_token_id": 2,
                    "deepseek41.dspark.target_layers": [0, 3], "deepseek41.dspark.markov_rank": 256,
                    "deepseek41.dspark.expert_count": 128, "deepseek41.dspark.expert_used_count": 3,
                    "tokenizer.ggml.tokens": TOKENS,
                })

    def test_rejects_bad_runtime_metadata(self):
        cases = (
            ("dflash.block_count", None),
            ("dflash.expert_count", None),
            ("dflash.expert_used_count", (3.0, "f32")),
            ("dflash.block_size", (4, "u32")),
            ("dflash.attention.sliding_window", (256, "u32")),
            ("dflash.attention.sliding_window", (128.0, "f32")),
            ("dflash.expert_gating_func", (1, "u32")),
            ("dflash.expert_gating_func", (4.0, "f32")),
            ("dflash.expert_weights_norm", (False, "bool")),
            ("dflash.expert_weights_norm", (1, "u32")),
            ("dflash.expert_weights_scale", (2.0, "f32")),
            ("dflash.expert_weights_scale", (True, "bool")),
            ("dflash.swiglu_clamp_exp", ([10.0, 9.0, 10.0], "array:f32")),
            ("dflash.swiglu_clamp_exp", ([10.0, 10.0], "array:f32")),
            ("dflash.swiglu_clamp_shexp", (10.0, "f32")),
            ("dflash.swiglu_clamp_shexp", ([10, 10, 10], "array:u32")),
            ("dflash.hyper_connection.single_pass", (False, "bool")),
            ("general.alignment", (0, "i32")),
            ("general.alignment", (-32, "i32")),
            ("dflash.target_layers", ([0.0, 3.0], "array:f32")),
            ("dflash.target_layers", ([False, True], "array:bool")),
            ("dflash.target_layers", ([], "array:i32")),
            ("dflash.target_layers", ([3, 3], "array:i32")),
            ("dflash.target_layers", ([-1, 3], "array:i32")),
            ("tokenizer.ggml.mask_token_id", None),
            ("tokenizer.ggml.mask_token_id", (2.0, "f32")),
            ("tokenizer.ggml.mask_token_id", (4, "u32")),
        )
        for field, value in cases:
            with self.subTest(field=field, value=value):
                g = self.write_header(metadata={field: value})
                with self.assertRaisesRegex(ConvertError, field):
                    check_dspark_tensors(g)

    def test_accepts_matching_optional_runtime_metadata(self):
        check_dspark_tensors(self.write_header())
        for integer, floating in (("u32", "f32"), ("i32", "f64")):
            with self.subTest(integer=integer, floating=floating):
                check_dspark_tensors(self.write_header(metadata={
                    "dflash.attention.sliding_window": (128, integer),
                    "dflash.expert_gating_func": (4, integer),
                    "dflash.expert_weights_norm": (True, "bool"),
                    "dflash.expert_weights_scale": (1.5, floating),
                    "dflash.swiglu_clamp_exp": ([10.0] * 3, f"array:{floating}"),
                    "dflash.swiglu_clamp_shexp": ([10.0] * 3, f"array:{floating}"),
                }))

    def test_rejects_target_mismatch(self):
        g = self.write_header()
        for field, value, diagnostic in (
            ("deepseek41.embedding_length", 2048, "embedding_length"),
            ("deepseek41.block_count", 3, "outside the target block count"),
            ("deepseek41.dspark.target_layers", [3, 0], "deepseek41.dspark.target_layers"),
            ("deepseek41.dspark.noise_token_id", 1, "deepseek41.dspark.noise_token_id"),
            ("deepseek41.dspark.markov_rank", 512, "deepseek41.dspark.markov_rank"),
            ("deepseek41.dspark.expert_count", 256, "deepseek41.dspark.expert_count"),
            ("tokenizer.ggml.tokens", TOKENS[:-1], "target vocabulary"),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ConvertError, diagnostic):
                check_dspark_tensors(g, {field: value})

    def test_alignment_controls(self):
        for value in ((0, "u32"), (32, "i32")):
            with self.subTest(value=value):
                g = self.write_header(metadata={"general.alignment": value})
                self.assertEqual(g.alignment, 32)
                check_dspark_tensors(g)

    def test_matches_ordered_string_vocabularies(self):
        key = "tokenizer.ggml.tokens"
        pad = [*TOKENS[:2], "[PAD2]", "[PAD3]"]
        reserved = [*TOKENS[:2], "<|reserved_token_2|>", "<|reserved_token_3|>"]
        for draft, target in ((TOKENS, TOKENS), (pad, reserved), (reserved, pad)):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                check_dspark_tensors(g, {key: target})

        for draft, target in (
            ([TOKENS[1], TOKENS[0], *TOKENS[2:]], TOKENS),
            ([*pad[:2], pad[3], pad[2]], reserved),
        ):
            with self.subTest(draft=draft, target=target):
                g = self.write_header(metadata={key: (draft, "array:string")})
                with self.assertRaisesRegex(ConvertError, "drafter vocabulary.*target vocabulary"):
                    check_dspark_tensors(g, {key: target})

        g = self.write_header(metadata={key: ([0, 1, 2, 3], "array:u32")})
        with self.assertRaisesRegex(ConvertError, "drafter vocabulary.*string"):
            check_dspark_tensors(g, {key: TOKENS})

    def target_pack(self):
        geometry = {"block_count": 4, "embedding_length": 5120}
        return {"geometry": geometry, "gguf_kv": {"tokenizer.ggml.tokens": TOKENS,
                **{"deepseek41." + k: v for k, v in geometry.items()}},
                "tensors": {name: {"type_id": 8, "shape": [5120, 4], "bytes": 160 * 34 * 4}
                            for name in ("token_embd.weight", "output.weight")}}

    def test_pack_preflight_requires_a_target_vocabulary(self):
        key = "tokenizer.ggml.tokens"
        self.write_header()
        for kv in ({}, {key: []}, {key: [0, "b", "c", "d"]}, {key: "abcd"}):
            with self.subTest(kv=kv), self.assertRaisesRegex(ConvertError, "target vocabulary"):
                check_dspark(self.draft, deepseek41.dspark_target({**self.target_pack(), "gguf_kv": kv}))
        with self.assertRaisesRegex(ConvertError, "truncated payload"):
            check_dspark(self.draft, deepseek41.dspark_target(self.target_pack()))

    def test_target_pack_needs_runtime_geometry_and_complete_shared_matrices(self):
        for key in ("block_count", "embedding_length"):
            pack = self.target_pack()
            del pack["geometry"][key]
            with self.subTest(key=key), self.assertRaisesRegex(ConvertError, key):
                deepseek41.dspark_target(pack)
        for name in ("token_embd.weight", "output.weight"):
            for key, value in (("shape", [5376, 4]), ("shape", [5120, 3]), ("type_id", 1), ("bytes", 64)):
                pack = self.target_pack()
                pack["tensors"][name][key] = value
                with self.subTest(name=name, key=key, value=value), self.assertRaisesRegex(ConvertError, name):
                    deepseek41.dspark_target(pack)

    def test_pack_geometry_takes_precedence_over_the_gguf_header(self):
        for key, value, reason in (("block_count", 3, "block count"), ("embedding_length", 2048, "embedding_length")):
            pack = self.target_pack()
            pack["geometry"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ConvertError, reason):
                check_dspark_tensors(self.write_header(), deepseek41.dspark_target(pack))

    def test_section_rejects_short_reads_and_invalid_rank_before_reading_shape(self):
        self.draft.write_bytes(struct.pack("<IIQQQI", 0x46554747, 3, 1, 0, 0, 5))
        with self.assertRaisesRegex(ValueError, "n_dims"):
            GGUFFile(self.draft, section=(0, self.draft.stat().st_size))
        self.draft.write_bytes(b"GGUF")
        with self.assertRaisesRegex(ValueError, "truncated"):
            GGUFFile(self.draft, section=(0, 64))

    def test_rejects_missing_or_malformed_runtime_tensors(self):
        gate, up, down = (f"blk.1.ffn_{role}_exps.weight" for role in ("gate", "up", "down"))
        cases = (
            (up, ([5120, 2304, 128], "MXFP4"), "mixed"),
            (down, None, "missing"),
            (gate, ([2304, 5120, 128], "IQ2_XXS"), "shape"),
            (down, ([5120, 2304, 128], "IQ2_XXS"), "shape"),
            (gate, ([5120, 2304, 64], "IQ2_XXS"), "shape"),
            (up, ([5120, 2304, 128], "Q8_0"), "Q8_0"),
            ("blk.0.attn_kv.weight", None, "missing tensor blk.0.attn_kv.weight"),
            ("blk.0.attn_q_a.weight", ([32, 2], "Q8_0"), "projection .* shape"),
            ("blk.0.ffn_norm.weight", ([5120], "BF16"), "must be F32"),
            ("blk.0.ffn_gate_inp.weight", ([5120, 127], "F32"), "must be F32"),
            ("blk.0.ffn_gate_inp.weight", ([128, 5120], "F32"), "ffn_gate_inp.weight must be F32.*shape"),
            ("blk.0.hc_attn_fn.weight", ([24, 20480], "F32"), "hc_attn_fn.weight must be F32.*shape"),
            ("blk.0.hc_ffn_fn.weight", ([20480, 12, 2], "F32"), "hc_ffn_fn.weight must be F32.*shape"),
            ("blk.0.exp_probs_b.bias", ([128], "BF16"), "must be F32"),
            ("fc.weight", ([10240, 5120], "F32"), "fc.weight has unsupported type F32"),
            ("fc.weight", ([5120, 5120], "Q6_K"), "fc.weight has shape"),
            ("conf_proj.weight", ([5120], "F32"), "conf_proj.weight must be F32"),
            ("output_norm.weight", None, "missing tensor output_norm.weight"),
            ("markov_w2.weight", ([256, 3], "BF16"), "Markov tables"),
            ("markov_w1.weight", ([256, 4], "F32"), "Markov tables"),
            ("unexpected.weight", ([128, 2], "IQ2_XXS"), "row width"),
            ("unexpected.weight", ([0], "F32"), "invalid shape"),
            ("unexpected.weight", ([8], "F8_E4M3_RAW"), "unsupported storage type"),
        )
        for name, value, diagnostic in cases:
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ConvertError, diagnostic):
                check_dspark_tensors(self.write_header(changes={name: value}))

    def test_rejects_duplicate_tensors_and_truncated_payload(self):
        g = self.write_header(duplicate="enc.output_norm.weight")
        with self.assertRaisesRegex(ConvertError, "duplicate tensor enc.output_norm.weight"):
            check_dspark_tensors(g)
        self.write_header()
        with self.assertRaisesRegex(ConvertError, "truncated payload"):
            check_dspark(self.draft)

    def test_tensors_may_be_out_of_order_but_must_not_overlap(self):
        g = self.write_header()
        available = max(t.offset + t.expected_bytes() for t in g.tensors) + 32
        g.tensors.reverse()
        check_dspark_tensors(g, available=available)
        gate = g.find("blk.0.ffn_gate_exps.weight")[0]
        up = g.find("blk.0.ffn_up_exps.weight")[0]
        for delta in (0, 32):
            with self.subTest(delta=delta):
                up.offset = gate.offset + delta
                with self.assertRaisesRegex(ConvertError, r"ffn_gate_exps\.weight overlaps tensor blk\.0\.ffn_up_exps\.weight"):
                    check_dspark_tensors(g, available=available)

    def test_embedded_header_and_payload_stay_within_the_section(self):
        prefix = b"x" * 123
        pack = self.draft.with_suffix(".basalt")
        with patch.object(deepseek41, "_dspark_geometry", side_effect=lambda t: (t.shape[0], 1)):
            g = write_fixture_header(self.draft, payload=True)
            data = self.draft.read_bytes()
            pack.write_bytes(prefix + data)
            check_dspark(pack, section=(len(prefix), len(data)))
            with self.assertRaisesRegex(ConvertError, "truncated GGUF header in section"):
                check_dspark(pack, section=(len(prefix), 25))
            with self.assertRaisesRegex(ConvertError, "truncated payload"):
                check_dspark(pack, section=(len(prefix), g.data_start))

    def test_rejects_duplicate_gguf_metadata_keys(self):
        duplicate = "dflash.block_extra"
        self.write_header(metadata={duplicate: (4, "u32")})
        head = self.draft.read_bytes().replace(duplicate.encode(), b"dflash.block_count", 1)
        self.draft.write_bytes(head)
        with self.assertRaisesRegex(ConvertError, "duplicate GGUF metadata key dflash.block_count"):
            check_dspark(self.draft)

    def test_dspark_metadata_array_length_boundary(self):
        key = b"test.array"
        prefix = struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key)) + key + struct.pack("<II", 9, 0)
        limit = 1 << 24

        self.draft.write_bytes(prefix + struct.pack("<Q", limit))
        with self.assertRaisesRegex(ConvertError, "truncated GGUF header in section"):
            check_dspark(self.draft)
        self.draft.write_bytes(prefix + struct.pack("<Q", limit + 1))
        with self.assertRaisesRegex(ConvertError, "implausible array length"):
            check_dspark(self.draft)


if __name__ == "__main__":
    unittest.main()
