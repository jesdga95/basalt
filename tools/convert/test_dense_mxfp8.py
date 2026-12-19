"""--dense-mxfp8-as-stored: the projections a Qwen4 checkpoint stores as MXFP8 (E4M3 codes, one UE8M0 scale per 32
values) are written as Basalt's MXFP8 blocks (type 46) from those codes and scales, byte for byte, with the GDN
value-head transforms (vrows, zrows: row gathers; vcols: whole 128-value blocks moved). Every MXFP8 matrix of the pack
decodes to the checkpoint's values bit for bit; the BF16 projections (the shared experts) stay Q6_K/Q8_0, the indexer
BF16; --dense-i8 is refused.

    python3 -m unittest discover -s tools/convert -p 'test_dense_mxfp8.py'"""
import copy
import json
import multiprocessing
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import checkpoint_tensors as CT  # noqa: E402
import model_sections as S  # noqa: E402
import test_checkpoint_qwen4moe as T  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex, write_safetensors  # noqa: E402

HERE = Path(__file__).resolve().parent
MX = ("linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight", "linear_attn.out_proj.weight",
      "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight")
# the 'mx' variant: the tiny base model with 128-wide GDN heads (Qwen4-35B-A3B's), so out_proj's value heads are whole
# MXFP8 blocks
T.FIXTURE.setdefault("mx", {"config": {**copy.deepcopy(T.FIXTURE["base"]["config"]),
                                       "linear_key_head_dim": 128, "linear_value_head_dim": 128}})


def read_shard(path: Path) -> dict:
    head, base = S.read_safetensors_header(path)
    raw = path.read_bytes()
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (v["dtype"], tuple(v["shape"]), raw[base + a:base + b])
    return out


def build_mx(d: Path, variant: str = "mx", seed: int = 1, scale_lo: int = 0, scale_hi: int = 200):
    """The variant's checkpoint with the MX projections as MXFP8; returns
    {name: (codes [rows, cols], scales [rows, cols / 32])}."""
    spec, _ = T.build(d, variant)
    T.tokenizer_files(d, spec.vocab)
    shard = d / "model-00001-of-00001.safetensors"
    tens = read_shard(shard)
    rng = np.random.default_rng(seed)
    mx = {}
    for name in list(tens):
        if not name.endswith(MX) or tens[name][0] != "BF16":
            continue
        rows, cols = tens[name][1]
        codes = rng.integers(0, 256, (rows, cols), np.uint8)
        codes[(codes & 0x7F) == 0x7F] ^= 1          # no NaN codes
        scales = rng.integers(scale_lo, scale_hi + 1, (rows, cols // 32), np.uint8)
        scales.reshape(-1)[:2] = (0, scale_hi)      # the extremes
        tens[name] = ("F8_E4M3", (rows, cols), codes.tobytes())
        tens[name[:-len("weight")] + "weight_scale"] = ("U8", (rows, cols // 32), scales.tobytes())
        mx[name] = (codes, scales)
    write_safetensors(shard, tens)
    return spec, mx


def decode_type46(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Type-46 rows as float64, E4M3 x 2^(e - 127) (as the engine reads them, 0 as 2^-127)."""
    b = np.frombuffer(blob, np.uint8).reshape(rows, cols // 128, 132)
    sc = np.ldexp(1.0, b[:, :, :4].astype(np.int64) - 127)
    v = C.E4M3[b[:, :, 4:]].astype(np.float64).reshape(rows, cols // 128, 4, 32)
    return (v * sc[:, :, :, None]).reshape(rows, cols)


def decode_checkpoint(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return C.E4M3[codes].astype(np.float64) * np.repeat(np.ldexp(1.0, scales.astype(np.int64) - 127), 32, axis=1)


def gguf_order(dn, name: str, x: np.ndarray) -> np.ndarray:
    """The checkpoint's values [rows, cols] in the GGUF order of `name` (its transform's element index)."""
    t = dn.tensors[name]
    k, v, head = dn.gdn
    if t.how == "vrows":
        return x[S.gdn_index(x.shape[0], dn.gdn_first, v, k, head)]
    if t.how == "zrows":
        return x[S.gdn_index(x.shape[0], 0, v, k, head)]
    if t.how == "vcols":
        return x[:, S.gdn_index(x.shape[1], 0, v, k, head)]
    assert t.how == "id", t.how
    return x


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(np.ascontiguousarray(a).view(np.uint64),
                                                 np.ascontiguousarray(b).view(np.uint64))


class DenseMxfp8Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name) / "ck"
        cls.d.mkdir()
        cls.spec, cls.mx = build_mx(cls.d)
        cls.ck = C.Checkpoint(cls.d)
        cls.pool = multiprocessing.Pool(2)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()
        cls.pool.join()
        cls.tmp.cleanup()

    def dense(self, **kw):
        return C.CheckpointDense(self.ck, q6k=False, mxfp8_as_stored=True, **kw)

    def test_types(self):
        dn = self.dense()
        mx = {n for n, t in dn.tensors.items() if t.type_name == "MXFP8"}
        self.assertEqual({dn.tensors[n].src for n in mx}, set(self.mx))
        hows = {dn.tensors[n].how for n in mx}
        self.assertEqual(hows, {"id", "vrows", "zrows", "vcols"})
        for n in mx:
            t = dn.tensors[n]
            self.assertEqual(t.type_id, 46)
            self.assertEqual(t.expected_bytes(), t.ne[0] * t.ne[1] // 128 * 132)
        for n, t in dn.tensors.items():
            if re.fullmatch(r"blk\.\d+\.ffn_(gate|up|down)_shexp\.weight", n):
                self.assertEqual(t.type_name, "Q8_0", n)
            if "indexer." in n and n.endswith("proj.weight"):
                self.assertEqual(t.type_name, "BF16", n)
        # without the option the same tensors are rounded to Q8_0
        plain = C.CheckpointDense(self.ck, q6k=False)
        self.assertEqual({plain.tensors[n].type_name for n in mx}, {"Q8_0"})

    def test_every_matrix_bytes_and_values_bitwise(self):
        dn = self.dense()
        seen = set()
        for n, t in dn.tensors.items():
            if t.type_name != "MXFP8":
                continue
            blob = b"".join(dn.chunks(n, self.pool))
            self.assertEqual(len(blob), t.expected_bytes(), n)
            codes, scales = self.mx[t.src]
            ref = gguf_order(dn, n, decode_checkpoint(codes, scales))
            got = decode_type46(blob, t.ne[1], t.ne[0])
            self.assertTrue(same_bits(got, ref), n)
            # and the stored bytes are the checkpoint's: each block's 4 scales and 128 codes as they are
            b = np.frombuffer(blob, np.uint8).reshape(t.ne[1], t.ne[0] // 128, 132)
            self.assertTrue(np.array_equal(np.sort(b[:, :, 4:].reshape(-1)), np.sort(codes.reshape(-1))), n)
            self.assertTrue(np.array_equal(np.sort(b[:, :, :4].reshape(-1)), np.sort(scales.reshape(-1))), n)
            # the float32 reader decodes the same values (values() orders rows; it has no column transform)
            if t.how != "vcols":
                self.assertTrue(np.array_equal(dn.values(n).astype(np.float64), ref), n)
            seen.add(t.how)
        self.assertEqual(seen, {"id", "vrows", "zrows", "vcols"})

    def test_block_order_moves_whole_heads(self):
        k, v, head = self.ck.text["linear_num_key_heads"], self.ck.text["linear_num_value_heads"], 128
        order = CT.mxfp8_block_order(v * head, v, k, head)
        self.assertTrue(np.array_equal(order, S.gdn_block_source(v, k)))
        with self.assertRaises(S.ConvertError):
            CT.mxfp8_block_order(v * 64, v, k, 64)


class RefusalTest(unittest.TestCase):
    def poke(self, d: Path, name: str, part: str, value: int):
        shard = d / "model-00001-of-00001.safetensors"
        tens = read_shard(shard)
        dt, shape, raw = tens[name + part]
        b = bytearray(raw)
        b[5] = value
        tens[name + part] = (dt, shape, bytes(b))
        write_safetensors(shard, tens)

    def chunks_of(self, d: Path, src: str):
        dn = C.CheckpointDense(C.Checkpoint(d), q6k=False, mxfp8_as_stored=True)
        name = next(n for n, t in dn.tensors.items() if t.src == src)
        with multiprocessing.Pool(1) as pool:
            return b"".join(dn.chunks(name, pool))

    def test_nan_scale_and_nan_code_are_refused(self):
        for part, value, msg in ((".weight_scale", 0xFF, "NaN \\(0xFF\\)"), (".weight", 0x7F, "E4M3 code is NaN"),
                                 (".weight", 0xFF, "E4M3 code is NaN")):
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                _, mx = build_mx(d)
                src = next(n for n in mx if n.endswith("linear_attn.out_proj.weight"))
                self.poke(d, src[:-len(".weight")], part, value)
                with self.assertRaisesRegex(S.ConvertError, msg):
                    self.chunks_of(d, src)

    def test_gdn_head_not_whole_blocks_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build_mx(d, variant="base")       # 32-wide GDN heads
            with self.assertRaisesRegex(S.ConvertError, "whole 128-value blocks"):
                C.CheckpointDense(C.Checkpoint(d), q6k=False, mxfp8_as_stored=True)


@needs_regex
class PackTest(unittest.TestCase):
    """convert.py --checkpoint DIR --dense-q8-0 --dense-mxfp8-as-stored, then --hc-fp8 and --one-copy as the release
    chain runs them: the MXFP8 matrices' bytes in gguf are the converter's and decode to the checkpoint's values bit for
    bit in every pack of the chain."""

    def convert(self, *args, ok=True):
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), *map(str, args), "--workers", "2"],
                           capture_output=True, text=True)
        if ok:
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        return r.stderr + r.stdout

    def check_pack(self, path: Path, dn, mx, shexp_type="Q8_0"):
        mf = ModelFile(str(path))
        for n in mf.names():
            self.assertTrue(mf.verify(n), n)
        meta = json.loads(mf.read("meta"))
        g_off, _ = mf.section("gguf")
        with open(path, "rb") as f:
            for n, t in dn.tensors.items():
                if t.type_name != "MXFP8":
                    continue
                rec = meta["tensors"][n]
                self.assertEqual((rec["type"], rec["type_id"], rec["bytes"]), ("MXFP8", 46, t.expected_bytes()), n)
                f.seek(g_off + rec["offset"])
                blob = f.read(rec["bytes"])
                ref = gguf_order(dn, n, decode_checkpoint(*mx[t.src]))
                self.assertTrue(same_bits(decode_type46(blob, t.ne[1], t.ne[0]), ref), n)
        shexp = [n for n, r in meta["tensors"].items() if n.endswith("up_shexp.weight")]
        self.assertTrue(shexp and all(meta["tensors"][n]["type"] == shexp_type for n in shexp))
        return meta

    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            _, mx = build_mx(d)
            dn = C.CheckpointDense(C.Checkpoint(d), q6k=False, mxfp8_as_stored=True)
            base, hc, one = (Path(tmp) / f"{x}.basalt" for x in ("base", "hc", "one"))
            self.convert("--checkpoint", d, "--dense-q8-0", "--dense-mxfp8-as-stored", "--out", base)
            meta = self.check_pack(base, dn, mx)
            self.assertIn("MXFP8", meta["checkpoint"]["dense"]["projections"])
            self.convert("--checkpoint", d, "--splice", base, "--hc-fp8", "--out", hc)
            self.check_pack(hc, dn, mx)
            self.convert("--one-copy", "--splice", hc, "--out", one)
            self.check_pack(one, dn, mx)

    def test_bf16_projections_follow_the_q6k_rule(self):
        """Without --dense-q8-0 the MXFP8 projections stay as stored; the BF16 shared experts with rows of whole
        256-value blocks are Q6_K, as without the option."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            _, mx = build_mx(d)
            dn = C.CheckpointDense(C.Checkpoint(d), q6k=True, mxfp8_as_stored=True)
            up = [t for n, t in dn.tensors.items() if n.endswith("up_shexp.weight")]
            self.assertTrue(up and all(t.ne[0] % S.Q6K_BLOCK == 0 for t in up))
            out = Path(tmp) / "q6k.basalt"
            self.convert("--checkpoint", d, "--dense-mxfp8-as-stored", "--out", out)
            self.check_pack(out, dn, mx, shexp_type="Q6_K")

    def test_dense_i8_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            build_mx(d)
            for i8 in ("both", "only"):
                err = self.convert("--checkpoint", d, "--dense-mxfp8-as-stored", "--dense-i8", i8,
                                   "--out", Path(tmp) / "x.basalt", ok=False)
                self.assertIn("--dense-mxfp8-as-stored does not go with --dense-i8", err)


if __name__ == "__main__":
    unittest.main()
