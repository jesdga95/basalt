"""Tests for tools/convert/verify_pack.py: direct byte comparison, mismatch detection,
converted tensor checks, multi-chunk slices, expert-strided layouts, and worker scaling.

    python3 -m unittest discover -s tools/convert -p 'test_verify_pack.py'"""
import contextlib
import ctypes
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import convert  # noqa: E402
import verify_pack  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

N_EXPERT = 4
TOKENS = ["a", "b", "c", "d"]
CHAT_TEMPLATE = "{{ messages }}"


def small_ints(rng, shape):
    """Float32 values that narrow to BF16 without rounding."""
    return rng.integers(-8, 9, size=shape).astype(np.float32)


def rewrite_pack(src_pack: Path, dst_pack: Path, mutator) -> None:
    """Copy a .basalt pack with valid recomputed section hashes after applying `mutator(name, data)`."""
    m = ModelFile(str(src_pack))
    w = ModelWriter(str(dst_pack))
    try:
        for name in m.names():
            data = m.read(name)
            data = mutator(name, data)
            w.add_bytes(name, data)
    finally:
        w.close()


def run_verify(pack: Path, gguf, workers: int = 1) -> tuple[bool, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ok = verify_pack.verify(str(pack), gguf, workers=workers)
    return ok, buf.getvalue()


class BytesEqualHelperTest(unittest.TestCase):
    def test_bytes_equal_sizes_alignments_and_multi_chunk(self):
        rng = np.random.default_rng(10)
        # Small/odd sizes and unaligned slice offsets
        base = rng.integers(0, 256, size=256, dtype=np.uint8)
        other = base.copy()
        for off in (0, 1, 3, 7):
            for length in (0, 1, 7, 8, 9, 15, 16, 23, 64):
                a = base[off:off + length]
                b = other[off:off + length]
                self.assertTrue(verify_pack._bytes_equal(a, b), (off, length))
                if length > 0:
                    for pos in {0, length // 2, length - 1}:
                        b2 = b.copy()
                        b2[pos] ^= 1
                        self.assertFalse(verify_pack._bytes_equal(a, b2), (off, length, pos))
        # Length mismatch and non-contiguous fallback
        self.assertFalse(verify_pack._bytes_equal(base[:16], other[:15]))
        self.assertTrue(verify_pack._bytes_equal(base[::2], other[::2]))
        bad_stride = other.copy()
        bad_stride[20] ^= 1
        self.assertFalse(verify_pack._bytes_equal(base[::2], bad_stride[::2]))

        # Multi-chunk (> 2 * CMP_CHUNK, with non-multiple-of-8 tail)
        n = verify_pack.CMP_CHUNK * 2 + 13
        big_a = np.full(n, 0x5A, dtype=np.uint8)
        big_b = big_a.copy()
        self.assertTrue(verify_pack._bytes_equal(big_a, big_b))
        for pos in (0, verify_pack.CMP_CHUNK - 1, verify_pack.CMP_CHUNK, verify_pack.CMP_CHUNK + 5, n - 1):
            big_b[pos] ^= 1
            self.assertFalse(verify_pack._bytes_equal(big_a, big_b), pos)
            big_b[pos] ^= 1

    def test_bytes_equal_2d_strided_unaligned_and_large_rows(self):
        rng = np.random.default_rng(11)
        # Non-multiple-of-8 blob, role offset, and per-expert width (like Q8_0 / MXFP4)
        n_exp, blob, ro, per = 6, 117, 3, 37
        sec = rng.integers(0, 256, size=n_exp * blob + 5, dtype=np.uint8)
        pack_2d = sec[1:1 + n_exp * blob].reshape(n_exp, blob)[:, ro:ro + per]
        raw_2d = np.ascontiguousarray(pack_2d)
        self.assertTrue(verify_pack._bytes_equal_2d(raw_2d, pack_2d))
        self.assertTrue(verify_pack._bytes_equal_2d(raw_2d[:0], pack_2d[:0]))
        self.assertTrue(verify_pack._bytes_equal_2d(raw_2d[:, :0], pack_2d[:, :0]))
        self.assertFalse(verify_pack._bytes_equal_2d(raw_2d[:-1], pack_2d))

        # Mismatch in first, middle, and last expert across body and tail bytes
        for e in (0, n_exp // 2, n_exp - 1):
            for col in (0, 15, per - 1):
                mut = raw_2d.copy()
                mut[e, col] ^= 1
                self.assertFalse(verify_pack._bytes_equal_2d(mut, pack_2d), (e, col))

        # Exercise multi-batch path and cols > CMP_CHUNK path with a small CMP_CHUNK
        with mock.patch.object(verify_pack, "CMP_CHUNK", 16):
            self.assertTrue(verify_pack._bytes_equal_2d(raw_2d, pack_2d))
            mut = raw_2d.copy()
            mut[3, 25] ^= 1
            self.assertFalse(verify_pack._bytes_equal_2d(mut, pack_2d))
        with mock.patch.object(verify_pack, "CMP_CHUNK", 64):
            self.assertTrue(verify_pack._bytes_equal_2d(raw_2d, pack_2d))
            mut = raw_2d.copy()
            mut[4, per - 1] ^= 1
            self.assertFalse(verify_pack._bytes_equal_2d(mut, pack_2d))


class VerifyPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.t = Path(self.tmp.name)
        self._orig = (convert.load_vision_helper, convert.export_tokenizer)
        convert.load_vision_helper = lambda: None

        def tokenizer_files(first, out_dir):
            d = Path(out_dir) / "tokenizer"
            d.mkdir(parents=True, exist_ok=True)
            (d / "vocab.json").write_text(json.dumps({tok: i for i, tok in enumerate(TOKENS)}))
            (d / "merges.txt").write_text("a b\n")
            (d / "token_type.json").write_text("[1,1,1,1]")
            (d / "tokenizer.json").write_text("{}")
            (d / "chat_template.jinja").write_text(CHAT_TEMPLATE)
            return sorted(d.iterdir())

        convert.export_tokenizer = tokenizer_files

    def tearDown(self):
        convert.load_vision_helper, convert.export_tokenizer = self._orig
        self.tmp.cleanup()

    def _args(self, gguf, out, **kw):
        d = dict(gguf=gguf, mmproj=None, out=str(out), mtp_source=None, mtp_dense=None,
                 draft_vocab=None, name="Tiny", compat_bf16=False, no_vision=True, force=True,
                 sections_from=None)
        d.update(kw)
        return type("A", (), d)()

    def _build_pack(self, stem: str = "m", big_ple: bool = False, quantized_gate: bool = False) -> tuple[Path, Path]:
        rng = np.random.default_rng(7)
        g = GGUFWriter()
        g.add("general.architecture", "qwen")
        g.add("qwen.block_count", 1, "u32")
        g.add("tokenizer.ggml.tokens", TOKENS)
        g.add("tokenizer.chat_template", CHAT_TEMPLATE)
        g.add_f32("token_embd.weight", rng.standard_normal((8, 4)).astype(np.float32))
        if big_ple:
            # > CMP_CHUNK contiguous tensor served directly from `gguf` (not in `dense`)
            ple_n = (verify_pack.CMP_CHUNK + (1 << 20)) // 4 + 3
            g.add_f32("per_layer_token_embd.weight", rng.integers(-4, 5, size=(1, ple_n)).astype(np.float32))
        else:
            g.add_f32("per_layer_token_embd.weight", rng.standard_normal((4, 6)).astype(np.float32))
        # Converted tensor (F32 holding exact BF16 values -> BF16 in dense, original F32 in gguf)
        if quantized_gate:
            blocks = b"".join(np.float16(0.125).tobytes() + rng.bytes(32) for _ in range(N_EXPERT))
            g.add_raw("blk.0.ffn_gate_inp.weight", [32, N_EXPERT], "Q8_0", blocks)
        else:
            g.add_f32("blk.0.ffn_gate_inp.weight", small_ints(rng, (8, N_EXPERT)))
        # Plain float tensor (unconverted in both dense and gguf)
        g.add_f32("blk.0.attn_q.weight", rng.standard_normal((4, 8)).astype(np.float32))
        # Quantized non-expert tensor with non-multiple-of-8 byte size (3 * 34 = 102 bytes)
        g.add_raw("blk.0.attn_gate.weight", [32, 3], "Q8_0", rng.bytes(3 * 34))
        # Expert tensors: Q5_K gate/up (divisible by 8: 2*176=352) + Q8_0 down (non-multiple of 8: 3*34=102)
        g.add_raw("blk.0.ffn_gate_exps.weight", [256, 2, N_EXPERT], "Q5_K", rng.bytes(2 * 176 * N_EXPERT))
        g.add_raw("blk.0.ffn_up_exps.weight", [256, 2, N_EXPERT], "Q5_K", rng.bytes(2 * 176 * N_EXPERT))
        g.add_raw("blk.0.ffn_down_exps.weight", [32, 3, N_EXPERT], "Q8_0", rng.bytes(3 * 34 * N_EXPERT))
        gguf = g.write(self.t / f"{stem}-00001-of-00001.gguf")
        pack = self.t / f"{stem}.basalt"
        convert.convert(self._args([str(gguf)], pack, compat_bf16=quantized_gate))
        return gguf, pack

    def test_tensor_comparison_reads_windows_without_retaining_file_maps(self):
        gguf, pack = self._build_pack("bounded")
        m = ModelFile(str(pack))
        layers, _, _ = verify_pack.parse_layout(m.read("experts.layout"))
        _, _, _, off, blob = layers[0]
        bad_pack = self.t / "bad_window.basalt"

        def mutate(name, data):
            if name != "experts":
                return data
            damaged = bytearray(data)
            # The last expert falls outside the first group or the first 64-byte slice.
            damaged[off + (N_EXPERT - 1) * blob + 97] ^= 1
            return bytes(damaged)

        rewrite_pack(pack, bad_pack, mutate)
        for chunk in (64, 2 * blob):
            with self.subTest(chunk=chunk), mock.patch.object(verify_pack, "CMP_CHUNK", chunk), \
                    mock.patch.object(np, "memmap", side_effect=AssertionError("verifier mapped an entire file")):
                ok, out = run_verify(pack, str(gguf), workers=2)
                self.assertTrue(ok, out)
                ok, out = run_verify(bad_pack, str(gguf), workers=2)
                self.assertFalse(ok, out)
                self.assertNotIn("sha256 MISMATCH", out)
                self.assertIn("blk.0.ffn_gate_exps.weight: bytes differ", out)

    def test_contiguous_pass_and_multi_chunk_single_byte_mismatches(self):
        gguf, pack = self._build_pack("big", big_ple=True)
        ok, out = run_verify(pack, str(gguf), workers=2)
        self.assertTrue(ok, out)

        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        ple_info = meta["tensors"]["per_layer_token_embd.weight"]
        ple_off, ple_len = ple_info["offset"], ple_info["bytes"]
        self.assertGreater(ple_len, verify_pack.CMP_CHUNK)

        # Flip 1 byte at start, past the CMP_CHUNK boundary, and at the very end;
        # section hashes are recomputed so only tensor-level byte comparison detects it.
        for label, rel in (("start", 0), ("middle", verify_pack.CMP_CHUNK + 17), ("end", ple_len - 1)):
            with self.subTest(position=label):
                bad_pack = self.t / f"bad_ple_{label}.basalt"

                def mutate(name, data, pos=ple_off + rel):
                    if name != "gguf":
                        return data
                    b = bytearray(data)
                    b[pos] ^= 1
                    return bytes(b)

                rewrite_pack(pack, bad_pack, mutate)
                ok, out = run_verify(bad_pack, str(gguf), workers=2)
                self.assertFalse(ok, label)
                self.assertNotIn("sha256 MISMATCH", out)
                self.assertIn("per_layer_token_embd.weight: bytes differ from the source", out)

        # Unconverted float tensor stored in both `dense` and `gguf`: corrupting `dense` alone is caught.
        rows = verify_pack.parse_index(m.read("dense.index"))
        q_off = int(rows["blk.0.attn_q.weight"][3])
        bad_dense = self.t / "bad_unconv_dense.basalt"

        def mutate_dense(name, data):
            if name != "dense":
                return data
            b = bytearray(data)
            b[q_off + 7] ^= 1
            return bytes(b)

        rewrite_pack(pack, bad_dense, mutate_dense)
        ok, out = run_verify(bad_dense, str(gguf), workers=2)
        self.assertFalse(ok)
        self.assertNotIn("sha256 MISMATCH", out)
        self.assertIn("blk.0.attn_q.weight: bytes differ from the source", out)

    def test_expert_strided_pass_and_middle_expert_mismatch(self):
        gguf, pack = self._build_pack("exp")
        ok, out = run_verify(pack, str(gguf), workers=2)
        self.assertTrue(ok, out)

        m = ModelFile(str(pack))
        layers, n_exp, _ = verify_pack.parse_layout(m.read("experts.layout"))
        _, _, _, layer_off, blob = layers[0]
        self.assertEqual(n_exp, N_EXPERT)
        per_gate = 2 * 176
        per_up = 2 * 176
        per_down = 3 * 34
        self.assertEqual(blob, per_gate + per_up + per_down)

        # Flip 1 byte inside middle expert (e = 2) of up_exps and tail byte of down_exps
        cases = [
            ("blk.0.ffn_up_exps.weight", layer_off + 2 * blob + per_gate + 19),
            ("blk.0.ffn_down_exps.weight", layer_off + 2 * blob + per_gate + per_up + per_down - 1),
        ]
        for tensor_name, pos in cases:
            with self.subTest(tensor=tensor_name):
                bad_pack = self.t / f"bad_{tensor_name.replace('.', '_')}.basalt"

                def mutate(name, data, at=pos):
                    if name != "experts":
                        return data
                    b = bytearray(data)
                    b[at] ^= 1
                    return bytes(b)

                rewrite_pack(pack, bad_pack, mutate)
                ok, out = run_verify(bad_pack, str(gguf), workers=2)
                self.assertFalse(ok)
                self.assertNotIn("sha256 MISMATCH", out)
                self.assertIn(f"{tensor_name}: bytes differ from the source", out)
                self.assertNotIn("blk.0.ffn_gate_exps.weight: bytes differ", out)

        # Corrupted experts.layout with smaller blob size must fail cleanly without crashing.
        bad_layout = self.t / "bad_exp_layout.basalt"

        def shrink_blob(name, data):
            if name != "experts.layout":
                return data
            return data.replace(f" {blob}\n".encode(), f" {per_gate}\n".encode())

        rewrite_pack(pack, bad_layout, shrink_blob)
        ok, out = run_verify(bad_layout, str(gguf), workers=2)
        self.assertFalse(ok)
        self.assertIn("does not match the source tensors", out)

    def test_converted_tensor_with_and_without_source_sha256_and_corruptions(self):
        gguf, pack = self._build_pack("conv")
        m = ModelFile(str(pack))
        meta = json.loads(m.read("meta"))
        conv_names = {r["name"] for r in meta["conversions"]["tensors"]}
        self.assertEqual(conv_names, {"blk.0.ffn_gate_inp.weight"})

        # 1) Valid converted tensor WITH source_sha256: sha() is called ONLY for converted tensors
        real_sha = verify_pack.sha
        sha_calls = 0

        def count_sha(view):
            nonlocal sha_calls
            sha_calls += 1
            return real_sha(view)

        with mock.patch.object(verify_pack, "sha", count_sha):
            ok, out = run_verify(pack, str(gguf), workers=1)
        self.assertTrue(ok, out)
        self.assertEqual(sha_calls, len(conv_names))

        # 2) Valid converted tensor WITHOUT source_sha256: passes without ever calling sha()
        no_sha_pack = self.t / "conv_no_src_sha.basalt"

        def strip_source_sha(name, data):
            if name != "meta":
                return data
            d = json.loads(data)
            for rec in d["conversions"]["tensors"]:
                rec.pop("source_sha256", None)
            return json.dumps(d).encode("utf-8")

        rewrite_pack(pack, no_sha_pack, strip_source_sha)
        sha_calls = 0
        with mock.patch.object(verify_pack, "sha", count_sha):
            ok, out = run_verify(no_sha_pack, str(gguf), workers=1)
        self.assertTrue(ok, out)
        self.assertEqual(sha_calls, 0)

        # 3) Corrupt source_sha256 in meta (pack bytes still valid) -> detected
        bad_sha_pack = self.t / "conv_bad_src_sha.basalt"

        def corrupt_source_sha(name, data):
            if name != "meta":
                return data
            d = json.loads(data)
            d["conversions"]["tensors"][0]["source_sha256"] = "0" * 64
            return json.dumps(d).encode("utf-8")

        rewrite_pack(pack, bad_sha_pack, corrupt_source_sha)
        ok, out = run_verify(bad_sha_pack, str(gguf), workers=1)
        self.assertFalse(ok)
        self.assertNotIn("sha256 MISMATCH", out)
        self.assertIn("blk.0.ffn_gate_inp.weight: bytes differ from the source", out)

        # 4) Corrupt converted pack bytes in `dense` (source_sha256 and `gguf` remain valid) -> detected
        rows = verify_pack.parse_index(m.read("dense.index"))
        dense_off = int(rows["blk.0.ffn_gate_inp.weight"][3])
        bad_dense_pack = self.t / "conv_bad_dense.basalt"

        def corrupt_dense(name, data):
            if name != "dense":
                return data
            b = bytearray(data)
            b[dense_off + 3] ^= 1
            return bytes(b)

        rewrite_pack(pack, bad_dense_pack, corrupt_dense)
        ok, out = run_verify(bad_dense_pack, str(gguf), workers=1)
        self.assertFalse(ok)
        self.assertNotIn("sha256 MISMATCH", out)
        self.assertIn("blk.0.ffn_gate_inp.weight: bytes differ from the source", out)

        # 5) Corrupt unconverted `gguf` copy of the converted tensor (dense + source_sha256 valid) -> detected
        gguf_off = meta["tensors"]["blk.0.ffn_gate_inp.weight"]["offset"]
        bad_gguf_pack = self.t / "conv_bad_gguf.basalt"

        def corrupt_gguf(name, data):
            if name != "gguf":
                return data
            b = bytearray(data)
            b[gguf_off] ^= 1
            return bytes(b)

        rewrite_pack(pack, bad_gguf_pack, corrupt_gguf)
        ok, out = run_verify(bad_gguf_pack, str(gguf), workers=1)
        self.assertFalse(ok)
        self.assertNotIn("sha256 MISMATCH", out)
        self.assertIn("blk.0.ffn_gate_inp.weight: bytes differ from the source", out)

    def test_workers_parameter_and_sharded_reads(self):
        rng = np.random.default_rng(13)
        g1, g2 = GGUFWriter(), GGUFWriter()
        g1.add("general.architecture", "qwen")
        g1.add("qwen.block_count", 2, "u32")
        g1.add("tokenizer.ggml.tokens", TOKENS)
        g1.add("tokenizer.chat_template", CHAT_TEMPLATE)
        for i, g in enumerate((g1, g2)):
            g.add("split.no", i, "u32")
            g.add("split.count", 2, "u32")
        g1.add_f32("token_embd.weight", rng.standard_normal((8, 4)).astype(np.float32))
        g1.add_f32("per_layer_token_embd.weight", rng.standard_normal((4, 6)).astype(np.float32))
        for l, dst in ((0, g1), (1, g2)):
            dst.add_f32(f"blk.{l}.ffn_gate_inp.weight", small_ints(rng, (8, N_EXPERT)))
            dst.add_f32(f"blk.{l}.attn_q.weight", rng.standard_normal((4, 8)).astype(np.float32))
            for role, cols, nb in (("gate", 256, 176), ("up", 256, 176), ("down", 32, 34)):
                dst.add_raw(f"blk.{l}.ffn_{role}_exps.weight", [cols, 2, N_EXPERT],
                            "Q5_K" if role != "down" else "Q8_0", rng.bytes(nb * 2 * N_EXPERT))
        total_t = len(g1.tensors) + len(g2.tensors)
        g1.add("split.tensors.count", total_t, "u32")
        g2.add("split.tensors.count", total_t, "u32")
        s1 = g1.write(self.t / "multi-00001-of-00002.gguf")
        s2 = g2.write(self.t / "multi-00002-of-00002.gguf")
        pack = self.t / "multi.basalt"
        convert.convert(self._args([str(s1), str(s2)], pack))
        n_sections = len(ModelFile(str(pack)).names())

        real_pool = verify_pack.ThreadPoolExecutor
        for req_workers, expected_w in ((0, 1), (1, 1), (4, 4)):
            pool_sizes = []

            def tracked_pool(max_workers=None, *a, **kw):
                pool_sizes.append(max_workers)
                return real_pool(max_workers, *a, **kw)

            with mock.patch.object(verify_pack, "ThreadPoolExecutor", side_effect=tracked_pool), \
                    mock.patch.object(np, "memmap", wraps=np.memmap) as memmap:
                ok, out = run_verify(pack, [str(s1), str(s2)], workers=req_workers)
            self.assertTrue(ok, (req_workers, out))
            self.assertEqual(pool_sizes, [min(n_sections, expected_w), expected_w], req_workers)
            memmap.assert_not_called()


def same_report(out: str) -> str:
    """The report without the timing on its last line."""
    return re.sub(r" in \d+ s$", "", out.rstrip("\n"))


class BoundedPathTest(unittest.TestCase):
    """--max-ram reads the tensors in slices instead of mapping the files; every check and line printed stays the same."""
    setUp, tearDown = VerifyPackTest.setUp, VerifyPackTest.tearDown
    _args, _build_pack = VerifyPackTest._args, VerifyPackTest._build_pack

    def both(self, pack, gguf, workers=2):
        ok_a, out_a = run_verify(pack, gguf, workers=workers)
        real_memmap = np.memmap
        maps = []

        def no_memmap(*a, **kw):
            maps.append(a)
            return real_memmap(*a, **kw)

        buf, err = io.StringIO(), io.StringIO()
        with mock.patch.object(np, "memmap", side_effect=no_memmap), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            ok_b = verify_pack.verify(str(pack), gguf, workers=workers, max_ram=256 << 20)
        self.assertEqual(maps, [], "the bounded path maps no file")
        self.assertEqual((ok_a, same_report(out_a)), (ok_b, same_report(buf.getvalue())))
        if sys.platform == "win32" and "could not cap the Windows working set" in err.getvalue():
            self.assertIn("WARNING:", err.getvalue(), "a refused cap is reported on stderr, not raised")
        return ok_a, out_a

    def test_same_result_and_output_clean_and_corrupted(self):
        for stem, big in (("bexp", False), ("bbig", True)):
            gguf, pack = self._build_pack(stem, big_ple=big)
            ok, out = self.both(pack, str(gguf))
            self.assertTrue(ok, out)
            m = ModelFile(str(pack))
            meta = json.loads(m.read("meta"))
            rows = verify_pack.parse_index(m.read("dense.index"))
            conv = "blk.0.ffn_gate_inp.weight"
            layers, _, _ = verify_pack.parse_layout(m.read("experts.layout"))
            ple = meta["tensors"]["per_layer_token_embd.weight"]
            flips = {
                "gguf-start": ("gguf", ple["offset"]),
                "gguf-end": ("gguf", ple["offset"] + ple["bytes"] - 1),
                "dense-plain": ("dense", int(rows["blk.0.attn_q.weight"][3]) + 7),
                "dense-converted": ("dense", int(rows[conv][3]) + 1),
                "experts-middle": ("experts", layers[0][3] + 2 * layers[0][4] + 5),
            }
            if big:
                flips["gguf-past-chunk"] = ("gguf", ple["offset"] + verify_pack.CMP_CHUNK + 17)
            for label, (section, pos) in flips.items():
                with self.subTest(pack=stem, flip=label):
                    bad = self.t / f"{stem}-{label}.basalt"

                    def mutate(name, data, section=section, pos=pos):
                        if name != section:
                            return data
                        b = bytearray(data)
                        b[pos] ^= 1
                        return bytes(b)

                    rewrite_pack(pack, bad, mutate)
                    ok, out = self.both(bad, str(gguf))
                    self.assertFalse(ok, out)
                    self.assertIn("bytes differ from the source", out)

    def test_workers_lowered_to_fit_and_size_parsing(self):
        gguf, pack = self._build_pack("bw")
        sizes = []
        real_pool = verify_pack.ThreadPoolExecutor

        def tracked_pool(max_workers=None, *a, **kw):
            sizes.append(max_workers)
            return real_pool(max_workers, *a, **kw)

        err = io.StringIO()
        with mock.patch.object(verify_pack, "ThreadPoolExecutor", side_effect=tracked_pool), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertTrue(verify_pack.verify(str(pack), str(gguf), workers=16, max_ram=3 * verify_pack.RAM_PER_WORKER))
        self.assertEqual(sizes[-1], 3)
        if sys.platform == "win32" and "could not cap the Windows working set" in err.getvalue():
            self.assertIn("WARNING:", err.getvalue(), "a refused cap is reported on stderr, not raised")
        self.assertEqual(verify_pack.parse_size("4G"), 4 << 30)
        self.assertEqual(verify_pack.parse_size("512MiB"), 512 << 20)
        self.assertEqual(verify_pack.parse_size("1000"), 1000)
        with self.assertRaises(ValueError):
            verify_pack.parse_size("0")
        for invalid in ("nan", "inf", "0.1", "10000000T"):
            with self.assertRaises(ValueError):
                verify_pack.parse_size(invalid)
        with self.assertRaisesRegex(verify_pack.S.ConvertError, "at least 64 MiB"):
            verify_pack.verify(str(pack), str(gguf), max_ram=verify_pack.RAM_PER_WORKER - 1)

    def test_dense_conversion_blocks_and_last_chunk_corruption(self):
        for quantized in (False, True):
            gguf, pack = self._build_pack(f"chunks-{quantized}", quantized_gate=quantized)
            name = "blk.0.ffn_gate_inp.weight"
            calls = []
            real_convert = verify_pack.S.convert_tensor

            def tracked(n, ty, raw, *args, name=name, calls=calls, real_convert=real_convert):
                if n == name:
                    calls.append(raw.size)
                return real_convert(n, ty, raw, *args)

            # Force several conversion chunks for both float and quantized source tensors. Patch with the plain
            # function, not a Mock: a Mock keeps every call's arguments, and in the stock path `raw` is a view of the
            # shard's memmap, which then stays open and Windows cannot delete the temp folder in tearDown.
            with mock.patch.object(verify_pack, "CONVERT_VALUES", 8), \
                    mock.patch.object(verify_pack.S, "convert_tensor", tracked):
                ok, out = self.both(pack, str(gguf))
            self.assertTrue(ok, out)
            self.assertGreater(len(calls), 2)
            self.assertTrue(all(n <= 34 for n in calls[1:]), calls)
            m = ModelFile(str(pack))
            row = verify_pack.parse_index(m.read("dense.index"))[name]
            off, size = int(row[3]), int(row[4])
            bad = self.t / f"chunks-{quantized}-bad.basalt"

            def flip(section, data, off=off, size=size):
                if section != "dense":
                    return data
                b = bytearray(data)
                b[off + size - 1] ^= 1
                return bytes(b)

            rewrite_pack(pack, bad, flip)
            with mock.patch.object(verify_pack, "CONVERT_VALUES", 8):
                ok, out = self.both(bad, str(gguf))
            self.assertFalse(ok, out)
            self.assertIn(f"{name}: bytes differ from the source", out)

    def test_quantized_pack_cap_refused_without_bypassing_default_dispatch(self):
        gguf, pack = self._build_pack("quantized-dispatch")
        def add_quantized_from(section, data):
            if section == "meta":
                meta = json.loads(data)
                meta["quantized_from"] = {}
                return json.dumps(meta).encode()
            return data
        quantized = self.t / "quantized-dispatch-tagged.basalt"
        rewrite_pack(pack, quantized, add_quantized_from)
        with mock.patch("hy4flash_bf16.verify", return_value=True) as verify_bf16:
            self.assertTrue(verify_pack.verify(str(quantized), str(gguf), workers=3))
            verify_bf16.assert_called_once_with(str(quantized), str(gguf), 3, None)
            with self.assertRaisesRegex(verify_pack.S.ConvertError, "omit it to verify this pack"):
                verify_pack.verify(str(quantized), str(gguf), max_ram=256 << 20)
            self.assertEqual(verify_bf16.call_count, 1)

    def test_windows_working_set_restored_on_error(self):
        for state in (0, 1 | 4, 1 | 8, 2 | 4):
            k32 = mock.Mock()
            def get_limits(_h, lo, hi, flags, state=state):
                lo._obj.value, hi._obj.value, flags._obj.value = 123, 456, state
                return 1
            k32.GetProcessWorkingSetSizeEx.side_effect = get_limits
            k32.GetCurrentProcess.return_value = 7
            with mock.patch.object(sys, "platform", "win32"), \
                    mock.patch.object(ctypes, "WinDLL", return_value=k32, create=True), \
                    self.assertRaisesRegex(RuntimeError, "test failure"), verify_pack._working_set_cap(256 << 20):
                raise RuntimeError("test failure")
            restore = (1 if state & 1 else 2) | (4 if state & 4 else 8)
            self.assertEqual(k32.SetProcessWorkingSetSizeEx.call_args_list,
                             [mock.call(7, 16 << 20, 256 << 20, 2 | 4), mock.call(7, 123, 456, restore)])

    def test_windows_working_set_refusal_enables_privilege_and_retries(self):
        """A default token holds SeIncreaseWorkingSetPrivilege disabled: the 1314 refusal makes the tool ask for
        the privilege and retry once; the cap then applies and is restored like any other."""
        k32 = mock.Mock()
        def get_limits(_h, lo, hi, flags):
            lo._obj.value, hi._obj.value, flags._obj.value = 123, 456, 0
            return 1
        k32.GetProcessWorkingSetSizeEx.side_effect = get_limits
        k32.GetCurrentProcess.return_value = 7
        k32.SetProcessWorkingSetSizeEx.side_effect = [0, 1, 1]   # cap refused, retry after the privilege, restore
        adv = mock.Mock()
        err = io.StringIO()
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(ctypes, "WinDLL", side_effect=lambda name, *a, **kw: k32 if name == "kernel32" else adv,
                                  create=True), \
                mock.patch.object(ctypes, "get_last_error", return_value=1314, create=True), \
                contextlib.redirect_stderr(err), verify_pack._working_set_cap(256 << 20):
            pass
        self.assertEqual(err.getvalue(), "", "the cap applied; nothing to warn about")
        self.assertEqual(k32.SetProcessWorkingSetSizeEx.call_args_list,
                         [mock.call(7, 16 << 20, 256 << 20, 2 | 4), mock.call(7, 16 << 20, 256 << 20, 2 | 4),
                          mock.call(7, 123, 456, 2 | 8)])
        adv.LookupPrivilegeValueW.assert_called_once_with(None, "SeIncreaseWorkingSetPrivilege", mock.ANY)
        adv.AdjustTokenPrivileges.assert_called_once()

    def test_windows_working_set_refusal_warns_and_continues(self):
        """A token without the privilege assignment keeps refusing after the ask: the run warns on stderr and
        continues; the limits were never changed, so there is nothing to restore."""
        k32 = mock.Mock()
        def get_limits(_h, lo, hi, flags):
            lo._obj.value, hi._obj.value, flags._obj.value = 123, 456, 0
            return 1
        k32.GetProcessWorkingSetSizeEx.side_effect = get_limits
        k32.GetCurrentProcess.return_value = 7
        k32.SetProcessWorkingSetSizeEx.side_effect = [0, 0]   # cap refused, retry refused; no restore follows
        adv = mock.Mock()
        ran = []
        err = io.StringIO()
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(ctypes, "WinDLL", side_effect=lambda name, *a, **kw: k32 if name == "kernel32" else adv,
                                  create=True), \
                mock.patch.object(ctypes, "get_last_error", return_value=1314, create=True), \
                contextlib.redirect_stderr(err), verify_pack._working_set_cap(256 << 20):
            ran.append(True)
        self.assertEqual(ran, [True], "the body runs without the cap")
        self.assertIn("WARNING", err.getvalue())
        self.assertIn("could not cap the Windows working set (error 1314)", err.getvalue())
        self.assertEqual(k32.SetProcessWorkingSetSizeEx.call_args_list,
                         [mock.call(7, 16 << 20, 256 << 20, 2 | 4), mock.call(7, 16 << 20, 256 << 20, 2 | 4)])
        adv.AdjustTokenPrivileges.assert_called_once()

    def test_windows_working_set_other_error_warns_without_retrying(self):
        """An error other than ERROR_PRIVILEGE_NOT_HELD is not a privilege problem: the run warns and continues
        without asking the token for anything."""
        k32 = mock.Mock()
        def get_limits(_h, lo, hi, flags):
            lo._obj.value, hi._obj.value, flags._obj.value = 123, 456, 0
            return 1
        k32.GetProcessWorkingSetSizeEx.side_effect = get_limits
        k32.GetCurrentProcess.return_value = 7
        k32.SetProcessWorkingSetSizeEx.side_effect = [0]   # refused once; a retry would exhaust the side_effect
        adv = mock.Mock()
        err = io.StringIO()
        with mock.patch.object(sys, "platform", "win32"), \
                mock.patch.object(ctypes, "WinDLL", side_effect=lambda name, *a, **kw: k32 if name == "kernel32" else adv,
                                  create=True), \
                mock.patch.object(ctypes, "get_last_error", return_value=87, create=True), \
                contextlib.redirect_stderr(err), verify_pack._working_set_cap(256 << 20):
            pass
        self.assertIn("could not cap the Windows working set (error 87)", err.getvalue())
        self.assertEqual(k32.SetProcessWorkingSetSizeEx.call_count, 1)
        adv.OpenProcessToken.assert_not_called()


if __name__ == "__main__":
    unittest.main()
