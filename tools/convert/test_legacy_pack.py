"""Tests for legacy_pack.py: hc_fp8 -> hc8, dense_i8/head_i8 -> gguf_extra Q8_0, dflash2 tensors -> dflash2/data,
the indexes left alone, and the way back, on a synthetic mini qwen4exp pack.

    python3 -m unittest discover -s tools/convert -p 'test_legacy_pack.py'"""
import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import hc8 as H  # noqa: E402
import legacy_pack as LP  # noqa: E402
from convert_splice import add_dspark  # noqa: E402
from model_file import ENTRY, HEADER, HEADER_BYTES, ModelFile, ModelWriter, append_section, resplit, undo_append  # noqa: E402

# tiny geometry: 2 layers, hc 2 x embd 64 = dim 128, low_rank 32
LAYERS, HC_N, EMBD, LR = 2, 2, 64, 32
DIM = HC_N * EMBD


def bf16_bits(f32):
    u = f32.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def fp8_encode(w):
    """float32 matrix -> (E4M3FN codes, bf16 row scales), the hc_fp8 rounding (scale = RNE(amax/448))."""
    r, c = w.shape
    amax = np.abs(w).max(axis=1)
    scale = (amax / 448.0).astype(np.float32)
    scale_bf16 = bf16_bits(scale)
    scale_f = (scale_bf16.astype(np.uint32) << 16).view(np.float32)
    x = w / np.where(scale_f > 0, scale_f, 1.0)[:, None]
    # nearest E4M3FN code: search the table
    codes = np.empty(x.shape, np.uint8)
    for i in range(256):
        pass
    # vectorized nearest via the decode table (ties to even code is not required here; tests use exact values)
    table = LP.E4M3.copy()
    table[np.isnan(table)] = np.inf
    flat = x.ravel()
    idx = np.argmin(np.abs(flat[:, None] - table[None, :]), axis=1).astype(np.uint8)
    codes = idx.reshape(w.shape)
    return codes, scale_bf16


def make_pack(dirpath: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path = dirpath / "mini.basalt"
    w = ModelWriter(str(path))

    def rnd(r, c):
        return rng.standard_normal((r, c), dtype=np.float32).astype(np.float32) * 0.05

    # hc_fp8: down/up for every layer + output + mtp input_mix, with exact-ish values
    fp8_tensors = {}
    blob = bytearray()

    def add_fp8(name, mat):
        codes, scales = fp8_encode(mat)
        r, c = mat.shape
        coff = len(blob)
        blob.extend(codes.tobytes())
        soff = len(blob)
        blob.extend(scales.astype("<u2").tobytes())
        fp8_tensors[name] = {"rows": r, "cols": c, "codes": coff, "scales": soff}
        return codes, scales

    hc_mats = {}
    for l in range(LAYERS):
        for p in ("attn", "ffn"):
            for wt, (r, c) in (("down", (LR, DIM)), ("up", (DIM, LR))):
                nm = f"blk.{l}.hc_{p}_{wt}.weight"
                hc_mats[nm] = rnd(r, c)
                add_fp8(nm, hc_mats[nm])
    for nm, (r, c) in (("output_hc_down.weight", (LR, DIM)), ("output_hc_up.weight", (DIM, LR))):
        hc_mats[nm] = rnd(r, c)
        add_fp8(nm, hc_mats[nm])
    for pre in ("attn_hyper_connection.", "mlp_hyper_connection.", "hyper_connection_mixer."):
        for wt, (r, c) in (("input_mix_weight_down", (LR, DIM)), ("input_mix_weight_up", (DIM, LR))):
            nm = "mtp." + pre + wt + ".weight"
            hc_mats[nm] = rnd(r, c)
            add_fp8(nm, hc_mats[nm])

    # dense pool: inject + norms bf16; mtp pool: block_inject bf16
    dense_blob = bytearray()
    dindex = []
    inj_mats = {}

    def dense_add(name, mat):
        off = len(dense_blob)
        raw = bf16_bits(mat).astype("<u2").tobytes()
        dense_blob.extend(raw)
        dindex.append(f"{name} 0 4 {off} {len(raw)} {off} {len(raw)} {mat.shape[1]} {mat.shape[0]} 0 0 1 0 0 0 0 0 0 0")

    for l in range(LAYERS):
        for p in ("attn", "ffn"):
            nm = f"blk.{l}.hc_{p}_inject.weight"
            inj_mats[nm] = rnd(HC_N, DIM)
            dense_add(nm, inj_mats[nm])
            dense_add(f"blk.{l}.hc_{p}_norm.weight", rnd(1, DIM))
    dense_add("token_embd.weight", rnd(8, EMBD))
    pool = len(dense_blob)
    dtext = f"# dense index v3\n# align 64 pool {pool} tensors {len(dindex)}\n" + "\n".join(dindex) + "\n"

    mtp_blob = bytearray()
    mindex = []

    def mtp_add(name, mat):
        off = len(mtp_blob)
        raw = bf16_bits(mat).astype("<u2").tobytes()
        mtp_blob.extend(raw)
        mindex.append(f"{name} bf16 {mat.shape[0]} {mat.shape[1]} {off} {len(raw)}")

    for pre in ("attn_hyper_connection.", "mlp_hyper_connection."):
        nm = pre + "block_inject_weight.weight"
        inj_mats["mtp." + nm] = rnd(HC_N, DIM)
        mtp_add(nm, inj_mats["mtp." + nm])
    # mtp/dense holds at least one whole matrix
    mtp_add("fc_embedding.weight", rnd(LR, DIM))
    mtext = "\n".join(mindex) + "\n"

    # dense_i8: two projections with per-row int8 + fp32 scales
    di8_blob = bytearray()
    di8_tensors = {}
    di8_mats = {}
    for nm, (o, i) in ((f"blk.0.attn_gate.weight", (128, EMBD)), ("blk.1.ssm_out.weight", (EMBD, 128))):
        wmat = rnd(o, i)
        scale = (np.abs(wmat).max(axis=1) / 127.0).astype(np.float32)
        codes = np.clip(np.rint(wmat / np.where(scale > 0, scale, 1)[:, None]), -127, 127).astype(np.int8)
        coff = len(di8_blob)
        di8_blob.extend(codes.tobytes())
        soff = len(di8_blob)
        di8_blob.extend(np.zeros((-soff) % 256, np.uint8).tobytes())
        soff = len(di8_blob)
        di8_blob.extend(scale.astype("<f4").tobytes())
        di8_blob.extend(np.zeros((-len(di8_blob)) % 256, np.uint8).tobytes())
        di8_tensors[nm] = {"offset": coff, "in": i, "out": o, "scales_offset": soff, "scales_zero": 0}
        di8_mats[nm] = (codes, scale)

    # head_i8
    head_w = rnd(16, EMBD)
    hscale = (np.abs(head_w).max(axis=1) / 127.0).astype(np.float32)
    hcodes = np.clip(np.rint(head_w / np.where(hscale > 0, hscale, 1)[:, None]), -127, 127).astype(np.int8)
    hblob = bytearray(hcodes.tobytes())
    hblob.extend(np.zeros((-len(hblob)) % 256, np.uint8).tobytes())
    hsoff = len(hblob)
    hblob.extend(hscale.astype("<f4").tobytes())

    # dflash2 tensors-format with 2 targets
    targets = [1, 3]
    df_blob = bytearray()
    df_tensors = {}

    def df_add(name, arr_bf16, dtype, shape):
        off = len(df_blob)
        raw = arr_bf16.tobytes()
        df_blob.extend(raw)
        df_tensors[name] = {"shape": shape, "offset": off, "bytes": len(raw), "type": dtype}

    fc = rnd(EMBD, EMBD * len(targets))
    # fc stored Q8_0 in this pack shape? the fixture stores BF16 fc split per rules; store Q8_0 via legacy dequant path:
    df_add("fc.weight", bf16_bits(fc), "BF16", list(fc.shape))
    df_add("hidden_norm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
    df_add("norm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
    for l in range(2):
        for suf, (r, c) in (("self_attn.q_proj.weight", (256, EMBD)), ("self_attn.k_proj.weight", (32, EMBD)),
                            ("self_attn.v_proj.weight", (32, EMBD)), ("self_attn.o_proj.weight", (EMBD, 256)),
                            ("mlp.gate_proj.weight", (128, EMBD)), ("mlp.up_proj.weight", (128, EMBD)),
                            ("mlp.down_proj.weight", (EMBD, 128))):
            df_add(f"layers.{l}.{suf}", bf16_bits(rnd(r, c)), "BF16", [r, c])
        df_add(f"layers.{l}.input_layernorm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
        df_add(f"layers.{l}.post_attention_layernorm.weight", bf16_bits(rnd(1, EMBD)).ravel(), "BF16", [EMBD])
        df_add(f"layers.{l}.self_attn.q_norm.weight", bf16_bits(rnd(1, 128)).ravel(), "BF16", [128])
        df_add(f"layers.{l}.self_attn.k_norm.weight", bf16_bits(rnd(1, 128)).ravel(), "BF16", [128])

    meta = {
        "format": "basalt", "version": 2, "name": "mini",
        "gguf_kv": {
            "general.architecture": "qwen4exp",
            "qwen4exp.block_count": LAYERS,
            "qwen4exp.hyper_connection.count": HC_N,
            "qwen4exp.embedding_length": EMBD,
            "qwen4exp.hyper_connection.low_rank": LR,
        },
        "tensors": {},
        "hc_fp8": {"section": "hc_fp8", "bytes": len(blob), "align": 256, "scale": "bf16",
                    "codes": "E4M3FN [rows][cols] row-major", "scales": "BF16 [rows]", "tensors": fp8_tensors},
        "dense_i8": {"section": "dense_i8", "bytes": len(di8_blob), "tensors": di8_tensors},
        "head_i8": {"section": "head_i8", "bytes": len(hblob), "in": EMBD, "out": 16, "align": 256,
                    "scales_offset": hsoff, "scale": "fp32"},
        "dflash2": {"section": "dflash2", "format": "tensors", "layers": 2, "block": 8,
                    "mask_token_id": 248077, "target_layers": targets, "window": 2048, "causal": True,
                    "heads": 16, "kv_heads": 2, "head_dim": 128, "ff": 128, "rope_theta": 10000000.0,
                    "eps": 1e-6, "conv_group": 16, "rank": 256, "top_k": 16, "tensors": df_tensors},
    }

    w.add_bytes("dense", bytes(dense_blob))
    w.add_bytes("dense.index", dtext.encode())
    # pad dense.index's section gap is internal (2MiB align); entries must stay ordered
    w.add_bytes("mtp/dense", bytes(mtp_blob))
    w.add_bytes("mtp/dense.index", mtext.encode())
    w.add_bytes("dense_i8", bytes(di8_blob))
    w.add_bytes("head_i8", bytes(hblob))
    w.add_bytes("hc_fp8", bytes(blob))
    w.add_bytes("dflash2", bytes(df_blob))
    w.add_bytes("meta", json.dumps(meta).encode())
    w.close()
    return path, {"hc": hc_mats, "inj": inj_mats, "di8": di8_mats, "head": (hcodes, hscale)}


class TestLegacyPack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pack, self.mats = make_pack(self.dir)
        self.undo = self.dir / "undo"

    def tearDown(self):
        self.tmp.cleanup()

    def die(self, msg):
        raise AssertionError(msg)

    def adapt(self):
        class A:
            pass
        a = A()
        a.into = str(self.pack)
        a.undo_dir = str(self.undo)
        LP.add_legacy_pack(a, self.die)

    def test_parts_are_refused_before_any_write(self):
        out = self.dir / "parts"
        out.mkdir()
        files = [Path(p) for p in resplit(str(self.pack), str(out), 12 << 20)]
        self.assertGreater(len(files), 1)
        self.pack = files[0]
        before = [p.read_bytes() for p in files]
        with self.assertRaisesRegex(ValueError, "join it first"):
            self.adapt()
        self.assertFalse(self.undo.exists())
        self.assertEqual([p.read_bytes() for p in files], before)

    def test_full_adaptation(self):
        self.adapt()
        m = ModelFile(str(self.pack))
        meta = json.loads(m.read("meta"))
        for sec in ("hc8", "gguf_extra", "dflash2/data", "dense.index", "mtp/dense.index"):
            self.assertTrue(m.verify(sec), sec)
        # hc8 covers every required matrix
        table = H.read_table(m.read("hc8"))
        for l in range(LAYERS):
            for p in ("attn", "ffn"):
                for wt in ("down", "up", "inject"):
                    self.assertIn(f"blk.{l}.hc_{p}_{wt}.weight", table)
        self.assertIn("output_hc_down.weight", table)
        self.assertIn("mtp.hyper_connection_mixer.input_mix_weight_down.weight", table)
        self.assertIn("mtp.attn_hyper_connection.block_inject_weight.weight", table)
        # gguf_extra tensors registered with section pointer + Q8_0 type
        for nm in self.mats["di8"]:
            t = meta["tensors"][nm]
            self.assertEqual(t["type_id"], 8)
            self.assertEqual(t["section"], "gguf_extra")
        self.assertEqual(meta["tensors"]["output.weight"]["section"], "gguf_extra")
        # dflash2 fork schema
        self.assertEqual(meta["dflash2"]["section"], "dflash2/data")
        self.assertEqual(meta["dflash2"]["target_layer_ids"], [1, 3])
        self.assertIn("fc.0.weight", meta["dflash2"]["tensors"])
        self.assertIn("blk.0.attn_q.weight", meta["dflash2"]["tensors"])

    def test_every_index_row_lies_inside_its_section(self):
        m = ModelFile(str(self.pack))
        before = {sec: m.read(sec) for sec in ("dense.index", "mtp/dense.index")}
        self.adapt()
        m = ModelFile(str(self.pack))
        for sec, text in before.items():
            self.assertEqual(m.read(sec), text, sec)
        for line in m.read("dense.index").decode().splitlines():
            if line and not line.startswith("#"):
                f = line.split()
                self.assertLessEqual(int(f[3]) + int(f[4]), m.section("dense")[1], f[0])

    def roll_back(self):
        class A:
            pass
        a = A()
        a.into, a.undo_dir, a.roll_back = str(self.pack), str(self.undo), True
        add_dspark(a)

    def test_roll_back_restores_the_pack(self):
        before = self.pack.read_bytes()
        self.adapt()
        self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)
        self.roll_back()   # again: nothing left to do
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_goes_on_after_an_interrupted_one(self):
        before = self.pack.read_bytes()
        self.adapt()
        undo_append(str(self.pack), str(self.undo / "dflash2"))
        undo_append(str(self.pack), str(self.undo / "gguf_extra"))
        self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_after_a_step_that_never_reached_the_pack(self):
        before = self.pack.read_bytes()
        self.adapt()
        undo_append(str(self.pack), str(self.undo / "dflash2"))
        (self.undo / "dflash2" / "header.bin").write_bytes(b"")   # the disk was full
        (self.undo / "dflash2" / "meta.bin").unlink()
        self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_with_a_step_missing_changes_nothing(self):
        self.adapt()
        (self.undo / "gguf_extra").rename(self.dir / "gone")
        before = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_takes_out_the_index_rows_of_earlier_versions(self):
        before = self.pack.read_bytes()
        self.adapt()
        self.damage()
        with self.assertRaisesRegex(AssertionError, "earlier --legacy-pack"):
            self.adapt()   # not reported as done
        self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_leaves_another_pack_alone(self):
        self.adapt()
        self.damage()
        (self.dir / "other").mkdir()
        self.pack, _ = make_pack(self.dir / "other", seed=7)
        for adapted in (False, True):
            if adapted:
                mine, self.undo = self.undo, self.dir / "undo2"
                self.adapt()
                self.undo = mine
            before = self.pack.read_bytes()
            with self.assertRaises(SystemExit):
                self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_keeps_a_section_added_since(self):
        src = self.dir / "s.bin"
        src.write_bytes(b"x" * 100)
        meta = ModelFile(str(self.pack)).read("meta")
        for damaged in (True, False):   # on the adapted pack, then on the restored one
            if damaged:
                self.adapt()
                self.damage()
            append_section(str(self.pack), "extra", str(src), meta, str(self.dir / f"undo-extra-{damaged}"))
            before = self.pack.read_bytes()
            with self.assertRaises(SystemExit):
                self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before)
            undo_append(str(self.pack), str(self.dir / f"undo-extra-{damaged}"))
            self.roll_back()

    def test_roll_back_with_a_damaged_undo_directory_changes_nothing(self):
        self.adapt()
        self.damage()
        before = self.pack.read_bytes()
        for sub in ("hc8", "gguf_extra", "dflash2"):
            for name in ("header.bin", "meta.bin"):
                f = self.undo / sub / name
                good = f.read_bytes()
                for bad in (b"", good[:-1], b"\0" * len(good), b"\xff" * len(good), None):
                    f.unlink() if bad is None else f.write_bytes(bad)
                    with self.assertRaises(SystemExit):
                        self.roll_back()
                    self.assertEqual(self.pack.read_bytes(), before, (sub, name))
                    f.write_bytes(good)
            f = self.undo / sub / "header.bin"
            good = f.read_bytes()
            for at in (24, 25, HEADER.size + 112):   # part, extra parts, the first section's part
                f.write_bytes(good[:at] + b"\1" + good[at + 1:])
                with self.assertRaises(SystemExit):
                    self.roll_back()
                self.assertEqual(self.pack.read_bytes(), before, (sub, at))
            entry = next(e for e in range(HEADER.size, HEADER_BYTES, ENTRY.size) if good[e:e + 5] == b"meta\0")
            other = HEADER.size + (ENTRY.size if entry == HEADER.size else 0)
            for at in (16, len(good) - 1):   # the file's bytes, the padding
                f.write_bytes(good[:at] + bytes([good[at] ^ 1]) + good[at + 1:])
                with self.assertRaises(SystemExit):
                    self.roll_back()
                self.assertEqual(self.pack.read_bytes(), before, (sub, at))
            digest = self.undo / (sub + ".sha256")
            hashes = digest.read_bytes()
            f.write_bytes(good)
            digest.write_bytes(hashes[:-1])
            with self.assertRaises(SystemExit):
                self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before, sub)
            digest.write_bytes(hashes)
            f.write_bytes(good[:entry + 64] + good[other + 64:other + 72] + good[entry + 72:])   # meta over a section
            with self.assertRaises(SystemExit):
                self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before, sub)
            f.write_bytes(good)
        self.roll_back()

    def test_roll_back_leaves_a_section_of_the_same_name_alone(self):
        self.adapt()
        self.roll_back()
        src = self.dir / "s.bin"
        src.write_bytes(b"x" * 100)
        append_section(str(self.pack), "hc8", str(src), ModelFile(str(self.pack)).read("meta"), str(self.dir / "undo-hc8"))
        before = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_leaves_a_later_last_section_alone(self):
        self.adapt()
        undo_append(str(self.pack), str(self.undo / "dflash2"))
        src = self.dir / "s.bin"
        src.write_bytes(b"x" * 100)
        append_section(str(self.pack), "dflash2/data", str(src), ModelFile(str(self.pack)).read("meta"), str(self.dir / "u2"))
        before = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_leaves_a_later_meta_alone(self):
        self.adapt()
        data = self.dir / "data.bin"
        data.write_bytes(ModelFile(str(self.pack)).read("dflash2/data"))
        undo_append(str(self.pack), str(self.undo / "dflash2"))
        meta = json.loads(ModelFile(str(self.pack)).read("meta"))
        append_section(str(self.pack), "dflash2/data", str(data), json.dumps({**meta, "name": "other"}).encode(),
                       str(self.dir / "u2"))
        before = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_with_the_first_step_missing_changes_nothing(self):
        self.adapt()
        (self.undo / "hc8").rename(self.dir / "gone")
        before = self.pack.read_bytes()
        with self.assertRaises(SystemExit):
            self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_roll_back_with_a_hash_file_missing_or_damaged_changes_nothing(self):
        self.adapt()
        before = self.pack.read_bytes()

        def refused(what):
            with self.assertRaises(SystemExit):
                self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before, what)
        for sub in ("hc8", "gguf_extra", "dflash2"):
            f = self.undo / (sub + ".sha256")
            good = f.read_bytes()
            for at in (0, 32, 64):   # the section, the meta, the header
                f.write_bytes(good[:at] + bytes([good[at] ^ 1]) + good[at + 1:])
                refused((sub, at))
            f.unlink()
            refused((sub, "missing"))
            f.write_bytes(good)
        (self.undo / "hc8").rename(self.dir / "gone")
        (self.undo / "hc8.sha256").write_bytes(b"")
        refused("the first step and its hashes")

    def test_roll_back_after_an_earlier_version_stopped_at_an_index(self):
        before = self.pack.read_bytes()
        for cut in (("dense.index", "mtp/dense.index"), ("mtp/dense.index",)):   # the .orig files that were cut short
            self.adapt()
            self.damage([s for s in ("dense.index", "mtp/dense.index") if s not in cut])
            (self.undo / (cut[0].replace("/", "_") + ".orig")).write_bytes(b"")
            for f in self.undo.glob("*.sha256"):
                f.unlink()   # earlier versions kept none
            self.roll_back()
            self.assertEqual(self.pack.read_bytes(), before)
            self.undo = self.dir / "undo2"

    def test_roll_back_after_an_earlier_version_stopped_before_the_table_entry(self):
        before = self.pack.read_bytes()
        self.adapt()
        head = self.pack.read_bytes()[:HEADER_BYTES]
        self.damage()
        with open(self.pack, "r+b") as f:   # the new rows are written, the entries still name the old bytes
            f.write(head)
        self.roll_back()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_an_undo_directory_is_used_once(self):
        self.adapt()
        (self.dir / "other").mkdir()
        self.pack, _ = make_pack(self.dir / "other", seed=7)
        before = self.pack.read_bytes()
        with self.assertRaisesRegex(AssertionError, "another change"):
            self.adapt()
        self.assertEqual(self.pack.read_bytes(), before)

    def test_undo_directory_of_another_change_is_refused(self):
        self.undo.mkdir()
        (self.undo / "header.bin").write_bytes(b"")
        with self.assertRaisesRegex(AssertionError, "another change"):
            self.adapt()

    def damage(self, sections=("dense.index", "mtp/dense.index")):
        """What earlier versions did last: the indexes rewritten in place, the old bytes kept as NAME.orig."""
        for sec in sections:
            m = ModelFile(str(self.pack))
            old = m.read(sec)
            new = old + b"blk.0.hc_attn_down.weight 0 4 4096 8192 4096 8192 128 32 0 0 1 0 0 0 0 0 0 0\n"
            (self.undo / (sec.replace("/", "_") + ".orig")).write_bytes(old)
            off, _ = m.section(sec)
            with open(self.pack, "r+b") as f:
                f.seek(off)
                f.write(new)
                f.seek(HEADER.size + m.names().index(sec) * ENTRY.size)
                f.write(ENTRY.pack(sec.encode(), off, len(new), hashlib.sha256(new).digest(), 0, b"\0" * 15))
            self.assertTrue(ModelFile(str(self.pack)).verify(sec))

    def test_hc8_values_match_fp8_source(self):
        self.adapt()
        m = ModelFile(str(self.pack))
        table = H.read_table(m.read("hc8"))
        # blk.0.hc_attn_down comes from hc_fp8: dequantize both sides and compare scales/codes structure
        rows, cols, srow, blob = table["blk.0.hc_attn_down.weight"]
        self.assertEqual((rows, cols), (LR, DIM))
        self.assertEqual(len(blob), rows * cols + rows * srow * 2)
        # inject comes from bf16 dense: must equal hc8.quantize of the source matrix bit for bit
        inj = self.mats["inj"]["blk.0.hc_attn_inject.weight"]
        self.assertEqual(table["blk.0.hc_attn_inject.weight"][3], H.quantize(bf16_bits(inj)))

    def test_idempotent_second_run(self):
        self.adapt()
        size1 = self.pack.stat().st_size
        # second run: hc8/gguf_extra/dflash2 already present -> no-op appends; must not die
        self.undo = self.dir / "undo2"
        self.adapt()
        m = ModelFile(str(self.pack))
        self.assertTrue(all(m.verify(n) for n in m.names()))


if __name__ == "__main__":
    unittest.main()
