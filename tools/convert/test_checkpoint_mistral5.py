"""End-to-end tests for tools/convert/checkpoint_mistral5.py and verify_mistral5.py: a synthetic mini Mistral 5 release (a
six-sublayer pattern with one DeltaProduct, one sparse attention, two MoE layers and a dense MLP, an MTP block, a two-layer
vision tower, a small Tekken file) is converted with convert.py --checkpoint; the pack's sections, tensor table, bit-exact MXFP4
experts, MXFP8 roundings and tokenizer are checked, and `convert.py --verify PACK --checkpoint DIR` accepts the pack and
refuses one with a flipped byte."""
from __future__ import annotations

import base64
import json
import multiprocessing
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_mistral5 as M  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

N_BYTE_TOKENS, N_MERGED = 256, 6


def params() -> dict:
    return {
        "dim": 128, "n_layers": 6, "head_dim": 128, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "rope_theta": 10000.0,
        "norm_eps": 1e-05, "vocab_size": 1000 + N_BYTE_TOKENS + N_MERGED, "tied_embeddings": False, "max_position_embeddings": 4096,
        "nope": "nope", "layer_naming_convention": "megatron", "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "hybrid_layer_pattern": "M*EME-",
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 128, "norm_eps": 1e-06, "sharing": "off,off,off,off,off,off"},
        "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1,
                "expert_latent_dim": 64, "expert_latent_rms_norm": True, "shortcut_moe_pos1": True,
                "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
                "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}},
        "mtp": {"n_layers": 1, "depth": 3},
        "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "intermediate_size": 256,
                           "num_hidden_layers": 2, "num_attention_heads": 2, "spatial_merge_size": 2, "hidden_size": 128,
                           "num_channels": 3, "image_size": 56, "max_image_size": 56, "patch_size": 14, "rope_theta": 10000.0},
    }


def tekken() -> dict:
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": chr(i)} for i in range(N_BYTE_TOKENS)]
    for i, pair in enumerate([b"ab", b"bc", b"abc", b"cd", b"th", b"the"][:N_MERGED]):
        vocab.append({"rank": N_BYTE_TOKENS + i, "token_bytes": base64.b64encode(pair).decode(), "token_str": pair.decode()})
    names = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "<pad>"}
    specials = [{"rank": i, "token_str": names.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(1000)]
    return {"config": {"pattern": "\\p{L}+|\\p{N}+|\\s+|[^\\s\\p{L}\\p{N}]+", "num_vocab_tokens": 1000 + len(vocab),
                       "default_vocab_size": 1000 + len(vocab), "default_num_special_tokens": 1000, "version": "v15"},
            "vocab": vocab, "special_tokens": specials, "image": {"image_patch_size": 14, "max_image_size": 56, "spatial_merge_size": 2}}


class Recorder(M.Checkpoint):
    """A Checkpoint that only notes which tensors the conversion asks for (name, dtypes, shape)."""

    def __init__(self, prm):
        self.params, self.asked = prm, {}
        self.t = {}

    def need(self, name, dtype, shape=None):
        self.asked[name] = ((dtype,) if isinstance(dtype, str) else tuple(dtype), shape)
        return None


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header, body = {}, bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def bf16(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def make_release(root: pathlib.Path, rng: np.random.Generator, prm: dict | None = None) -> None:
    prm = prm or params()
    g = M.Geometry(prm)
    rec = Recorder(prm)
    M.Plan(rec, g, True)
    tensors = {}
    for name, (dtypes, shape) in rec.asked.items():
        dt = dtypes[0]
        if "qscale_weight" in name:
            tensors[name] = ("F32", np.ldexp(1.0, rng.integers(-6, -3, size=shape)).astype("<f4"))
        elif dt == "BF16":
            tensors[name] = ("BF16", bf16(rng.normal(0, 0.02, size=shape)))
        else:
            tensors[name] = ("F32", (1.0 + 0.1 * rng.normal(size=shape)).astype("<f4"))
    for p in [f"layers.{i}." for i in g.moe] + ["mtp_layers.0."]:
        for e in range(g.n_expert):
            for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                tensors[f"{p}experts.{e}.{role}.weight"] = ("U8", rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8))
                tensors[f"{p}experts.{e}.{role}.weight_scale"] = ("U8", rng.integers(100, 130, size=(rows, cols // 32), dtype=np.uint8))
    names = sorted(tensors)
    root.mkdir(parents=True, exist_ok=True)
    half = len(names) // 2
    write_safetensors(root / "consolidated-00001-of-00002.safetensors", {n: tensors[n] for n in names[:half]})
    write_safetensors(root / "consolidated-00002-of-00002.safetensors", {n: tensors[n] for n in names[half:]})
    (root / "params.json").write_text(json.dumps(prm))
    (root / "tekken.json").write_text(json.dumps(tekken()))


def convert(root: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out), "--workers", "2",
                           *extra], capture_output=True, text=True, check=False, timeout=60)


def verify(pack: pathlib.Path, root: pathlib.Path):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--verify", str(pack), "--checkpoint", str(root), "--workers", "2"],
                          capture_output=True, text=True, check=False, timeout=60)


class TestCheckpointChecks(unittest.TestCase):
    def test_a_record_shorter_than_its_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "params.json").write_text(json.dumps(params()))
            (root / "tekken.json").write_text("{}")
            file = root / "consolidated-00001-of-00001.safetensors"
            write_safetensors(file, {"a": ("BF16", np.zeros((2, 4), "<u2")), "b": ("BF16", np.zeros((2, 4), "<u2"))})
            M.Checkpoint(root)
            raw = file.read_bytes()
            n = struct.unpack("<Q", raw[:8])[0]
            head = json.loads(raw[8:8 + n])
            head["a"]["shape"] = [2, 5]   # its last value would come from b
            hb = json.dumps(head).encode()
            file.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
            with self.assertRaisesRegex(S.ConvertError, "a: 16 bytes for BF16"):
                M.Checkpoint(root)

    def test_at_most_one_mtp_layer_is_converted(self):
        with self.assertRaisesRegex(S.ConvertError, "mtp.n_layers"):
            M.Geometry(params() | {"mtp": {"n_layers": 2, "depth": 3}})
        for mtp in (None, {"n_layers": 0, "depth": 3}):
            self.assertFalse(M.Geometry(params() | {"mtp": mtp}).mtp)


# a pack made before the tower was quantized: the converter's Plan pinned to the legacy BF16 matrices
LEGACY_SCRIPT = """
import pathlib, sys, types
here = pathlib.Path(%r)
sys.path[:0] = [str(here), str(here.parent), str(here.parent.parent)]
import checkpoint_mistral5 as M
import convert_job as J

class LegacyPlan(M.Plan):
    def __init__(self, ck, g, vision, vision_type="BF16"):
        super().__init__(ck, g, vision, "BF16")

M.Plan = LegacyPlan
a = types.SimpleNamespace(checkpoint=sys.argv[1], out=sys.argv[2], force=True, no_vision=False, name=None, workers=2)
M.build(a, J.Job, J.fingerprint, J.die)
"""


@needs_regex
class TestMistral5Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.root, cls.out = base / "ckpt", base / "mini.basalt"
        make_release(cls.root, np.random.default_rng(5))
        cls.proc = convert(cls.root, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_converts(self):
        self.assertEqual(self.proc.returncode, 0, f"stdout:\n{self.proc.stdout}\nstderr:\n{self.proc.stderr}")

    def test_sections_meta_and_layout(self):
        mf = ModelFile(str(self.out))
        for s in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            self.assertIn(s, mf.names())
        meta = json.loads(mf.read("meta"))
        kv = meta["gguf_kv"]
        self.assertEqual((meta["arch"], kv["mistral5.block_count"], kv["mistral5.layer_pattern"]), ("mistral5", 6, "M*EME-"))
        self.assertEqual(kv["mistral5.expert_layer_count"], 2)
        self.assertEqual(kv["mistral5.vision.block_count"], 2)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 2)
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        blob = 128 * (64 // 32 * 17) + 64 * (128 // 32 * 17)
        self.assertEqual(lines, [f"{i} 39 39 {i * 4 * blob} {blob}" for i in range(3)])   # two MoE layers and the MTP block's
        self.assertEqual(mf.section("experts")[1], 3 * 4 * blob)
        for n in mf.names():
            self.assertTrue(mf.verify(n), n)

    def test_experts_are_the_releases_bits(self):
        mf = ModelFile(str(self.out))
        ck = M.Checkpoint(self.root)
        raw = mf.read("experts")
        blob = 128 * (64 // 32 * 17) + 64 * (128 // 32 * 17)
        for layer, prefix in enumerate(["layers.1.", "layers.3.", "mtp_layers.0."]):
            for e in (0, 3):
                up_c = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w1.weight"), np.uint8).reshape(128, 32)
                up_s = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w1.weight_scale"), np.uint8).reshape(128, 2)
                dn_c = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w2.weight"), np.uint8).reshape(64, 64)
                dn_s = np.frombuffer(ck.raw(f"{prefix}experts.{e}.w2.weight_scale"), np.uint8).reshape(64, 4)
                from checkpoint_experts import mxfp4_rows
                want = mxfp4_rows(up_c, up_s).tobytes() + mxfp4_rows(dn_c, dn_s).tobytes()
                at = (layer * 4 + e) * blob
                self.assertEqual(raw[at:at + blob], want, f"{prefix} expert {e}")

    def test_tensor_table_forms(self):
        meta = json.loads(ModelFile(str(self.out)).read("meta"))
        t = meta["tensors"]
        self.assertEqual((t["blk.0.gdp_in"]["type"], t["blk.0.gdp_in"]["how"]), ("MXFP8", "mxfp8_own"))
        self.assertEqual((t["blk.1.attn_qkv"]["type"], t["blk.1.attn_qkv"]["how"]), ("MXFP8", "mxfp8_release"))
        self.assertEqual(t["blk.1.attn_qkv"]["bytes"], (256 + 128 + 128) * 132)   # q rows, k, v: a 128-column row is 132 bytes
        self.assertEqual(t["output"]["type"], "MXFP8")
        self.assertEqual(t["token_embd"]["type"], "BF16")
        self.assertEqual(t["blk.0.attn_norm"]["type"], "F32")
        self.assertEqual(t["v.blk.0.attn_qkv"]["type"], "Q8_0")
        self.assertEqual(t["v.merger"]["type"], "Q8_0")
        self.assertEqual(t["v.adapter_out"]["type"], "Q8_0")
        self.assertEqual(t["v.patch_embd"]["type"], "BF16")
        self.assertEqual(t["v.ln_pre"]["type"], "F32")
        for name, e in t.items():
            self.assertEqual(e["offset"] % M.TENSOR_ALIGN, 0, name)

    def test_mxfp8_with_the_releases_scales(self):
        ck = M.Checkpoint(self.root)
        mf = ModelFile(str(self.out))
        meta = json.loads(mf.read("meta"))
        off = meta["tensors"]["blk.1.attn_out"]["offset"]
        w = ck.values("layers.1.attention.wo.weight")
        s = ck.values("layers.1.attention.wo.qscale_weight")
        want = M.mxfp8_scaled(w, s)
        got = mf.read("gguf")[off:off + len(want)]
        self.assertEqual(got, want)

    def test_no_vision_leaves_the_tower_out(self):
        out = pathlib.Path(self.td.name) / "novision.basalt"
        self.assertEqual(convert(self.root, out, "--no-vision").returncode, 0)
        meta = json.loads(ModelFile(str(out)).read("meta"))
        self.assertFalse(any(n.startswith("v.") for n in meta["tensors"]))
        self.assertNotIn("mistral5.vision.block_count", meta["gguf_kv"])

    def test_verify_accepts_the_pack(self):
        r = verify(self.out, self.root)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("OK", r.stdout)

    def test_plan_takes_the_vision_matrix_type_of_the_pack(self):
        ck = M.Checkpoint(self.root)
        g = M.Geometry(ck.params)
        for vtype in ("Q8_0", "BF16"):
            with self.subTest(vision_type=vtype):
                t = {name: (ty, shape) for name, ty, shape, *_ in M.Plan(ck, g, True, vtype).items}
                self.assertEqual(t["v.merger"][0], vtype)
                self.assertEqual(t["v.blk.0.attn_qkv"][0], vtype)
                self.assertEqual(t["v.merger"][1], [128, 512])
                self.assertEqual(M.Plan.type_bytes(vtype, [128, 512]),
                                 128 * 16 * 34 if vtype == "Q8_0" else 128 * 512 * 2)
                self.assertEqual(t["v.patch_embd"][0], "BF16")
                self.assertEqual(t["v.ln_pre"][0], "F32")
        with self.assertRaises(S.ConvertError):
            M.Plan(ck, g, True, "MXFP8")

    def test_verify_accepts_a_legacy_bf16_tower(self):
        out = pathlib.Path(self.td.name) / "legacy-bf16.basalt"
        r = subprocess.run([sys.executable, "-c", LEGACY_SCRIPT % (str(HERE),), str(self.root), str(out)],
                           capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        t = json.loads(ModelFile(str(out)).read("meta"))["tensors"]
        self.assertEqual(t["v.merger"]["type"], "BF16")
        self.assertEqual(t["v.blk.0.attn_qkv"]["type"], "BF16")
        self.assertEqual(t["v.merger"]["bytes"], 128 * 512 * 2)
        v = verify(out, self.root)
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)
        self.assertIn("OK", v.stdout)
        # the Q8_0 pack keeps verifying against the Q8_0 plan
        q = verify(self.out, self.root)
        self.assertEqual(q.returncode, 0, q.stdout + q.stderr)
        self.assertIn("OK", q.stdout)

    def test_verify_refuses_a_flipped_byte_in_each_section_kind(self):
        mf = ModelFile(str(self.out))
        for section, at in (("experts", 100), ("gguf", mf.section("gguf")[1] - 5), ("tokenizer/vocab.json", 10)):
            with self.subTest(section=section):
                bad = pathlib.Path(self.td.name) / "bad.basalt"
                shutil.copyfile(self.out, bad)
                off = mf.section(section)[0] + at
                with open(bad, "r+b") as f:
                    f.seek(off)
                    b = f.read(1)
                    f.seek(off)
                    f.write(bytes([b[0] ^ 1]))
                r = verify(bad, self.root)
                self.assertNotEqual(r.returncode, 0, r.stdout)
                self.assertIn("FAIL", r.stdout)

    def test_verify_refuses_another_release(self):
        other = pathlib.Path(self.td.name) / "other"
        make_release(other, np.random.default_rng(6))
        r = verify(self.out, other)
        self.assertNotEqual(r.returncode, 0)


class Mxfp8ScaledValidation(unittest.TestCase):
    def test_validation_error_drains_pending_results(self):
        # Avoid forking a multithreaded test runner.
        ctx = multiprocessing.get_context("spawn")
        with self.assertRaisesRegex(S.ConvertError, "bad tensor"):
            with M.drain_on_convert_error(ctx.Pool(1)) as pool:
                pending = pool.apply_async(bytes, (65536,))
                raise S.ConvertError("bad tensor")
        self.assertEqual(pending.get(timeout=0), bytes(65536))

    def test_rejects_zero_inf_negative_and_nan_scales(self):
        x = np.ones((1, 128), dtype=np.float32)
        for bad in (0.0, np.inf, -1.0, np.nan):
            with self.subTest(scale=bad):
                scales = np.full((1, 4), bad, dtype=np.float32)
                with self.assertRaises(S.ConvertError):
                    M.mxfp8_scaled(x, scales)

    def test_rejects_non_finite_weights_with_explicit_scales(self):
        scales = np.ones((1, 4), dtype=np.float32)
        for bad in (np.nan, np.inf, -np.inf):
            with self.subTest(weight=bad):
                x = np.ones((1, 128), dtype=np.float32)
                x[0, 7] = bad
                with self.assertRaises(S.ConvertError):
                    M.mxfp8_scaled(x, scales)

    def test_build_reports_failing_early_mxfp8_tensor_name(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            root, out = base / "ckpt", base / "bad.basalt"
            make_release(root, np.random.default_rng(7))
            # Inject a NaN into an early release-scaled MXFP8 tensor (blk.1.attn_qkv, well before the end of plan.items).
            target = "layers.1.attention.wq.weight"
            patched = False
            for sf in sorted(root.glob("consolidated-*.safetensors")):
                raw = sf.read_bytes()
                hlen = struct.unpack_from("<Q", raw, 0)[0]
                hdr = json.loads(raw[8:8 + hlen])
                if target not in hdr:
                    continue
                entry = hdr[target]
                start, end = entry["data_offsets"]
                body = bytearray(raw[8 + hlen:])
                arr = np.frombuffer(bytes(body[start:end]), dtype=np.uint16).copy()
                arr[0] = 0x7FC0  # BF16 quiet NaN
                body[start:end] = arr.tobytes()
                sf.write_bytes(raw[:8 + hlen] + bytes(body))
                patched = True
                break
            self.assertTrue(patched, target)
            r = convert(root, out)
            self.assertNotEqual(r.returncode, 0)
            msg = r.stderr + r.stdout
            self.assertIn("blk.1.attn_qkv", msg)
            self.assertIn("non-finite weight", msg)
            self.assertFalse(out.exists())
            self.assertEqual(list(base.glob("*.partial")), [])


if __name__ == "__main__":
    unittest.main()
