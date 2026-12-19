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


def make_release(root: pathlib.Path, rng: np.random.Generator) -> None:
    prm = params()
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


class TestReleaseChecks(unittest.TestCase):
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
            head["a"]["shape"] = [2, 5]   # its last values would come from b
            hb = json.dumps(head).encode()
            file.write_bytes(struct.pack("<Q", len(hb)) + hb + raw[8 + n:])
            with self.assertRaisesRegex(S.ConvertError, "a: 16 bytes for BF16"):
                M.Checkpoint(root)

    def test_a_wrong_shape_in_a_middle_expert_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            make_release(root, np.random.default_rng(8))
            ck = M.Checkpoint(root)
            g = M.Geometry(ck.params)
            M.Experts(ck, g)
            name = "layers.1.experts.1.w1.weight"
            path, off, dtype, (rows, cols), size = ck.t[name]
            ck.t[name] = (path, off, dtype, [rows // 2, cols], size // 2)
            with self.assertRaisesRegex(S.ConvertError, name):
                M.Experts(ck, g)

    def test_at_most_one_mtp_layer_is_converted(self):
        with self.assertRaisesRegex(S.ConvertError, "mtp.n_layers"):
            M.Geometry(params() | {"mtp": {"n_layers": 2, "depth": 3}})
        for mtp in (None, {"n_layers": 0, "depth": 3}):
            self.assertFalse(M.Geometry(params() | {"mtp": mtp}).mtp)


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
        self.assertEqual(t["v.blk.0.attn_qkv"]["type"], "BF16")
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


class FlashVariantTest(unittest.TestCase):
    """Flash-style checkpoint: logit-space router bias, GDP decay lower bound, post-attention MTP without shortcut norm,
    and native F8_E4M3 + U8 E8M0 dense projections."""

    def test_flash_variant_converts_and_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            root, out = base / "ckpt_flash", base / "flash.basalt"
            rng = np.random.default_rng(19)
            prm = params()
            prm["moe"]["router_bias_space"] = "logit"
            prm["gdp"]["decay"]["lower_bound"] = -20.0
            g = M.Geometry(prm)
            rec = Recorder(prm)
            M.Plan(rec, g, True)
            tensors = {}
            for name, (dtypes, shape) in rec.asked.items():
                if name == "mtp_layers.0.shortcut_moe_pre_norm.weight":
                    continue  # Flash MTP uses post-attention MoE without shortcut_moe_pre_norm
                if name == "mtp_linear.weight":
                    tensors[name] = ("F8_E4M3", rng.integers(0, 120, size=shape, dtype=np.uint8))
                    tensors["mtp_linear.qscale_weight"] = ("U8", rng.integers(110, 125, size=[shape[0], shape[1] // 32], dtype=np.uint8))
                    continue
                if name == "mtp_linear.qscale_weight":
                    continue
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
            root.mkdir(parents=True, exist_ok=True)
            write_safetensors(root / "consolidated-00001-of-00001.safetensors", tensors)
            (root / "params.json").write_text(json.dumps(prm))
            (root / "tekken.json").write_text(json.dumps(tekken()))

            r = convert(root, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["mistral5.router_bias_space"], "logit")
            self.assertAlmostEqual(kv["mistral5.gdp.decay_lower_bound"], -20.0, places=5)
            self.assertNotIn("mtp.moe_norm", meta["tensors"])
            self.assertIn("mtp.eh_proj", meta["tensors"])
            rv = verify(out, root)
            self.assertEqual(rv.returncode, 0, rv.stderr + rv.stdout)

    def test_flash_plain_bf16_without_qscales_converts_and_verifies(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td)
            root, out = base / "ckpt_flash_bf16", base / "flash_bf16.basalt"
            rng = np.random.default_rng(23)
            prm = params()
            prm["moe"]["router_bias_space"] = "logit"
            prm["gdp"]["decay"]["lower_bound"] = -20.0
            g = M.Geometry(prm)
            rec = Recorder(prm)
            M.Plan(rec, g, True)
            tensors = {}
            for name, (dtypes, shape) in rec.asked.items():
                if name == "mtp_layers.0.shortcut_moe_pre_norm.weight" or "qscale_weight" in name:
                    continue  # official Flash 422B ships BF16 projections without qscale_weight
                dt = dtypes[0]
                if dt == "BF16":
                    tensors[name] = ("BF16", bf16(rng.normal(0, 0.02, size=shape)))
                else:
                    tensors[name] = ("F32", (1.0 + 0.1 * rng.normal(size=shape)).astype("<f4"))
            for p in [f"layers.{i}." for i in g.moe] + ["mtp_layers.0."]:
                for e in range(g.n_expert):
                    for role, rows, cols in (("w1", g.ff_exp, g.latent), ("w2", g.latent, g.ff_exp)):
                        tensors[f"{p}experts.{e}.{role}.weight"] = ("U8", rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8))
                        tensors[f"{p}experts.{e}.{role}.weight_scale"] = ("U8", rng.integers(100, 130, size=(rows, cols // 32), dtype=np.uint8))
            root.mkdir(parents=True, exist_ok=True)
            write_safetensors(root / "consolidated-00001-of-00001.safetensors", tensors)
            (root / "params.json").write_text(json.dumps(prm))
            (root / "tekken.json").write_text(json.dumps(tekken()))

            r = convert(root, out)
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            meta = json.loads(ModelFile(str(out)).read("meta"))
            self.assertEqual(meta["tensors"]["blk.1.attn_qkv"]["how"], "mxfp8_own")
            self.assertEqual(meta["tensors"]["mtp.eh_proj"]["how"], "mxfp8_own")
            rv = verify(out, root)
            self.assertEqual(rv.returncode, 0, rv.stderr + rv.stdout)


if __name__ == "__main__":
    unittest.main()
