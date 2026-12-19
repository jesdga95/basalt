"""Tests for the dense int8 pack, the spliced draft layer and the dense pack on the Qwen4-MoE fixture (split from test_checkpoint_qwen4moe.py)."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import hc8 as H8  # noqa: E402
import model_sections as S  # noqa: E402
import qwen4moe_spec as Q  # noqa: E402
from model_file import ModelFile, append_section  # noqa: E402
from test_checkpoint import bf16, needs_regex, write_safetensors  # noqa: E402
from test_checkpoint_qwen4moe import FIXTURE, PREFIX, bf16_round, build, tokenizer_files  # noqa: E402


class DenseInt8Test(unittest.TestCase):
    """--dense-i8: the dense projections as int8 with an FP16 scale per row per 128 inputs, in the GGUF row order of
    the tensors they stand for; beside them (both, also added to a pack with --into) or in their place (only)."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["shared_expert_intermediate_size"] = 128   # whole int8 blocks
        FIXTURE["i8"] = cfg
        self.addCleanup(FIXTURE.pop, "i8")

    def check(self, pack: Path, ck: Path):
        import ggufq
        mf = ModelFile(str(pack))
        meta = json.loads(mf.read("meta"))
        rec = meta["dense_i8"]
        self.assertEqual((rec["section"], rec["only_copy"]), ("dense_i8", False))
        self.assertEqual(rec["block"], "row")
        sdt = {"fp32": "<f4", "fp16": "<f2"}[rec["scale"]]
        self.assertEqual(mf.section("dense_i8")[1], rec["bytes"])
        sec = np.frombuffer(mf.read("dense_i8"), np.uint8)
        names = set(rec["tensors"])
        for n in ("blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.3.attn_q.weight", "blk.3.indexer.k_proj.weight",
                  "blk.1.ffn_down_shexp.weight", "blk.2.hc_attn_down.weight", "blk.2.hc_ffn_up.weight"):
            self.assertIn(n, names)            # rows / columns in the GGUF value-head order for the first two
        self.assertFalse([n for n in names if not n.startswith("blk.")])
        g_off, _ = mf.section("gguf")
        for name, r in rec["tensors"].items():
            k, n = r["in"], r["out"]
            self.assertEqual(r["offset"] % 256, 0)
            codes = sec[r["offset"]:r["offset"] + k * n].view(np.int8).reshape(n, k)
            sc = sec[r["scales_offset"]:r["scales_offset"] + np.dtype(sdt).itemsize * n].view(sdt)
            got = codes.astype(np.float32) * sc.astype(np.float32)[:, None]
            t = meta["tensors"][name]
            raw = np.fromfile(str(pack), np.uint8, count=t["bytes"], offset=g_off + t["offset"])
            if t["type"] == "BF16":
                want = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(n, k)
                q, sq = C.i8_quantize(want, rec["scale"])
                self.assertTrue(np.array_equal(codes, q), name)
                self.assertTrue(np.array_equal(sc, sq), name)
            else:
                want = ggufq.dequantize(raw, getattr(ggufq.GGMLQuantizationType, t["type"])).reshape(n, k)
            err = np.linalg.norm(got - want) / np.linalg.norm(want)
            self.assertLess(err, 0.05, name)     # Q6_K's rounding; a misplaced row or column would be about 1.4
            self.assertEqual(r["scales_zero"] + r.get("scales_subnormal", 0), 0, name)
        x = C.CheckpointDense(C.Checkpoint(ck)).values("blk.3.attn_q.weight")
        q, _ = C.i8_quantize(x, rec["scale"])
        r = rec["tensors"]["blk.3.attn_q.weight"]
        self.assertTrue(np.array_equal(sec[r["offset"]:r["offset"] + q.size].view(np.int8).reshape(q.shape), q))

    def convert(self, tmp, *args):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)

    @needs_regex
    def test_beside_built_with_the_pack_and_added_to_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            one, two = Path(tmp) / "one.basalt", Path(tmp) / "two.basalt"
            self.convert(tmp, "--checkpoint", d, "--out", one, "--dense-i8", "both")
            self.check(one, d)
            self.assertEqual(json.loads(ModelFile(str(one)).read("meta"))["dense_i8"]["block"], "row")
            self.convert(tmp, "--checkpoint", d, "--out", two)
            before = two.read_bytes()
            undo = Path(tmp) / "undo"
            self.convert(tmp, "--dense-i8", "both", "--into", two, "--checkpoint", d, "--undo-dir", undo)
            self.check(two, d)
            self.assertEqual(ModelFile(str(two)).read("dense_i8"), ModelFile(str(one)).read("dense_i8"))
            self.convert(tmp, "--roll-back", "--into", two, "--undo-dir", undo)
            self.assertEqual(two.read_bytes(), before)

    @needs_regex
    def test_fp16_scales(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            one = Path(tmp) / "one.basalt"
            self.convert(tmp, "--checkpoint", d, "--out", one, "--dense-i8", "both", "--dense-i8-scale", "fp16")
            self.assertEqual(json.loads(ModelFile(str(one)).read("meta"))["dense_i8"]["scale"], "fp16")
            self.check(one, d)

    @needs_regex
    def test_only_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            out = {m: Path(tmp) / f"{m}.basalt" for m in ("both", "only")}
            for m, path in out.items():
                self.convert(tmp, "--checkpoint", d, "--out", path, "--dense-i8", m)
            both, only = (ModelFile(str(out[m])) for m in ("both", "only"))
            self.assertEqual(both.read("dense_i8"), only.read("dense_i8"))
            mb, mo = (json.loads(m.read("meta")) for m in (both, only))
            gone = set(mb["dense_i8"]["tensors"])
            self.assertIn("blk.3.attn_q.weight", gone)
            self.assertIn("blk.3.indexer.q_proj.weight", gone)
            self.assertIn("blk.2.hc_attn_down.weight", gone)
            # the BF16 mixing matrices (hc8) and the indexer's BF16 q and k stay; the draft layer's (mtp.) never were gguf
            gone = {n for n in gone if ".hc_" not in n and ".indexer." not in n and not n.startswith("mtp.")}
            self.assertEqual(set(mo["tensors"]), set(mb["tensors"]) - gone)
            self.assertTrue(mo["dense_i8"]["only_copy"])
            self.assertLess(only.section("gguf")[1], both.section("gguf")[1])
            self.assertEqual(only.read("hc8"), both.read("hc8"))

    @needs_regex
    def test_splice_into_a_built_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            plain, only, spliced = (Path(tmp) / f"{m}.basalt" for m in ("plain", "only", "spliced"))
            self.convert(tmp, "--checkpoint", d, "--out", plain)
            self.convert(tmp, "--checkpoint", d, "--out", only, "--dense-i8", "only")
            self.convert(tmp, "--dense-i8", "only", "--splice", plain, "--checkpoint", d, "--out", spliced)
            p, o, s = (ModelFile(str(x)) for x in (plain, only, spliced))
            mp, mo, ms = (json.loads(m.read("meta")) for m in (p, o, s))
            self.assertEqual(s.read("dense_i8"), o.read("dense_i8"))
            self.assertEqual(ms["dense_i8"], mo["dense_i8"])
            self.assertEqual(set(ms["tensors"]), set(mo["tensors"]))
            for name in p.names():         # every section but gguf and meta as BASE has it
                if name not in ("gguf", "meta"):
                    self.assertEqual(s.sections[name][2], p.sections[name][2], name)
            pg, sg = p.section("gguf")[0], s.section("gguf")[0]
            for name, t in ms["tensors"].items():
                self.assertEqual(t["offset"] % 4096, 0)
                b = mp["tensors"][name]
                self.assertEqual({**t, "offset": 0}, {**b, "offset": 0}, name)
                self.assertEqual(np.fromfile(str(spliced), np.uint8, count=t["bytes"], offset=sg + t["offset"]).tobytes(),
                                 np.fromfile(str(plain), np.uint8, count=b["bytes"], offset=pg + b["offset"]).tobytes(), name)
            self.assertEqual({k: v for k, v in ms.items() if k not in ("tensors", "dense_i8")},
                             {k: v for k, v in mp.items() if k != "tensors"})
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--dense-i8", "only",
                                  "--splice", spliced, "--checkpoint", d, "--out", Path(tmp) / "again.basalt"],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("int8 dense copy already", run.stderr)

    @needs_regex
    def test_splice_a_new_ple_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "i8")
            tokenizer_files(d, spec.vocab)
            fresh, stale, spliced = (Path(tmp) / f"{m}.basalt" for m in ("fresh", "stale", "spliced"))
            self.convert(tmp, "--checkpoint", d, "--out", fresh, "--ple-q", "iq4_nl")
            # BASE: the same pack with other bytes in its table
            shutil.copyfile(fresh, stale)
            f = ModelFile(str(stale))
            t = json.loads(f.read("meta"))["tensors"]["per_layer_token_embd.weight"]
            with open(stale, "r+b") as out:
                out.seek(f.section("gguf")[0] + t["offset"])
                out.write(b"\0" * t["bytes"])
            self.convert(tmp, "--splice", stale, "--ple-q", "iq4_nl", "--checkpoint", d, "--out", spliced)
            a, s = ModelFile(str(fresh)), ModelFile(str(spliced))
            self.assertEqual(s.names(), a.names())
            for name in a.names():
                self.assertEqual(s.section(name), a.section(name), name)
                self.assertEqual(s.read(name), a.read(name), name)
            self.assertTrue(s.verify("gguf") and s.verify("meta"))
            # another row format: the table's record changes, every other tensor keeps its bytes
            for q in ("q8_0",):
                built, other = Path(tmp) / f"{q}.basalt", Path(tmp) / f"{q}-spliced.basalt"
                self.convert(tmp, "--checkpoint", d, "--out", built, "--ple-q", q)
                self.convert(tmp, "--splice", fresh, "--ple-q", q, "--checkpoint", d, "--out", other)
                b_, o_ = ModelFile(str(built)), ModelFile(str(other))
                for name in b_.names():
                    self.assertEqual(o_.read(name), b_.read(name), (q, name))

    def test_rounding_against_the_stored_scale(self):
        x = np.zeros((2, 256), np.float32)
        x[0, :4] = [127.0, -63.5, 0.5, -0.5]
        x[1, 0], x[1, 200] = 254.0, 1.0
        q, s = C.i8_quantize(x)
        self.assertEqual((s.dtype, s.tolist()), (np.float32, [1.0, 2.0]))     # one scale per row
        self.assertEqual(q[0, :4].tolist(), [127, -64, 0, 0])      # ties to even
        self.assertEqual((q[1, 0], q[1, 200]), (127, 0))
        y = np.zeros((1, 128), np.float32)
        y[0, :2] = [1.0, 0.3]
        q16, s16 = C.i8_quantize(y, "fp16")
        t = np.float32(np.float16(np.float32(1.0) / np.float32(127)))
        self.assertEqual((s16.dtype, q16[0, :2].tolist()), (np.float16, [min(127, int(np.rint(1.0 / t))),
                                                                       int(np.rint(np.float32(0.3) / t))]))
        z, sz = C.i8_quantize(np.full((1, 128), 1e-12, np.float32), "fp16")      # underflows FP16: codes 0
        self.assertEqual((sz.tolist(), int(np.abs(z).max())), ([0.0], 0))


@needs_regex
class SpliceDraftLayerTest(unittest.TestCase):
    """--splice PACK --mtp --checkpoint DIR: a --one-copy pack takes the draft layer of a checkpoint whose mtp.* tensors
    changed and is then, byte for byte, the pack the whole recipe builds from that checkpoint."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["shared_expert_intermediate_size"] = 128   # whole int8 blocks
        FIXTURE["i8"] = cfg
        self.addCleanup(FIXTURE.pop, "i8")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def checkpoint(self, where: str, seed: int, wide: bool = False) -> Path:
        """The tiny checkpoint as `where`/ck with a draft layer in a shard of its own; `seed` picks the layer's values."""
        d = self.tmp / where / "ck"
        d.mkdir(parents=True)
        spec, _ = build(d, "i8")
        (d / "model-00001-of-00001.safetensors").rename(d / "model-00001-of-00002.safetensors")
        tokenizer_files(d, spec.vocab)
        h, ff, ne, r, hd = spec.hidden, spec.moe_ff, spec.experts, spec.hc_lowrank, spec.hc_dim
        shapes = {"mtp.fc_embedding.weight": (2 * h if wide else h, h),                 # Q8_0
                  "mtp.hyper_connection_mixer.hc_norm.weight": (hd,),                   # F32, +1
                  "mtp.layers.0.mlp.gate.weight": (ne, h),                              # BF16 as it is
                  "mtp.layers.0.self_attn.q_proj.weight": (h, h),
                  "mtp.layers.0.mlp.experts.gate_up_proj": (ne, 2 * ff, h),
                  "mtp.layers.0.mlp.experts.down_proj": (ne, h, ff)}
        for n in ("hyper_connection_mixer", "layers.0.attn_hyper_connection", "layers.0.mlp_hyper_connection"):
            shapes[f"mtp.{n}.input_mix_weight_down.weight"] = (r, hd)                   # hc_fp8 alone after --one-copy
            shapes[f"mtp.{n}.input_mix_weight_up.weight"] = (hd, r)
        rng = np.random.default_rng(seed)
        write_safetensors(d / "model-00002-of-00002.safetensors",
                          {n: ("BF16", shp, bf16((rng.integers(-64, 64, size=shp) / 64).astype(np.float32)).tobytes())
                           for n, shp in shapes.items()})
        return d

    def convert(self, *args, ok: bool = True) -> str:
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stderr + run.stdout)
        return run.stderr

    def recipe(self, d: Path) -> dict:
        """The published recipe's packs from `d`, by step."""
        out = {k: d.parent / f"{k}.basalt" for k in ("base", "i8", "head", "one")}
        self.convert("--checkpoint", d, "--out", out["base"])
        self.convert("--checkpoint", d, "--dense-i8", "only", "--splice", out["base"], "--out", out["i8"])
        self.convert("--checkpoint", d, "--splice", out["i8"], "--head-i8", "--hc-fp8", "--out", out["head"])
        self.convert("--one-copy", "--splice", out["head"], "--out", out["one"])
        return out

    def test_the_spliced_pack_is_the_rebuilt_one(self):
        old, new = self.recipe(self.checkpoint("a", 1)), self.recipe(self.checkpoint("b", 2))
        a, b = ModelFile(str(old["one"])), ModelFile(str(new["one"]))
        changed = {n for n in a.names() if a.sections[n] != b.sections[n]}
        self.assertEqual(changed, {"mtp/dense", "mtp/experts", "hc_fp8", "meta"})
        self.assertNotIn("input_mix_weight", a.read("mtp/dense.index").decode())       # the matrices are hc_fp8's alone
        spliced = self.tmp / "spliced.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.tmp / "b" / "ck", "--out", spliced)
        self.assertEqual(spliced.read_bytes(), new["one"].read_bytes())
        # the other tensors of hc_fp8 are the old pack's bytes
        draft_at = min(e["codes"] for n, e in json.loads(a.read("meta"))["hc_fp8"]["tensors"].items() if n.startswith("mtp."))
        self.assertGreater(draft_at, 0)
        self.assertEqual(ModelFile(str(spliced)).read("hc_fp8")[:draft_at], a.read("hc_fp8")[:draft_at])
        # the pack's own checkpoint gives the pack back
        same = self.tmp / "same.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", same)
        self.assertEqual(same.read_bytes(), old["one"].read_bytes())
        # the shard with the draft layer is all --mtp reads beside config.json
        part = self.tmp / "part" / "ck"
        part.mkdir(parents=True)
        for f in ("config.json", "model-00002-of-00002.safetensors"):
            shutil.copyfile(self.tmp / "b" / "ck" / f, part / f)
        alone = self.tmp / "alone.basalt"
        self.convert("--splice", old["one"], "--mtp", "--checkpoint", part, "--out", alone)
        self.assertEqual(alone.read_bytes(), new["one"].read_bytes())

    def test_an_hc8_pack_takes_the_new_draft_layer(self):
        """A pack whose draft layer is only in mtp/* and hc8 (a --checkpoint build; a --gguf build with --sections-from
        is the same kind): mtp/dense, mtp/experts and hc8's draft copies change, hc8's main-layer copies keep their bytes."""
        old, new = self.recipe(self.checkpoint("a", 1)), self.recipe(self.checkpoint("b", 2))
        a, b = ModelFile(str(old["base"])), ModelFile(str(new["base"]))
        self.assertIn("hc8", a.names())
        self.assertNotIn("hc_fp8", a.names())
        self.assertIn("input_mix_weight", a.read("mtp/dense.index").decode())          # the matrices are in mtp/dense
        changed = {n for n in a.names() if a.sections[n] != b.sections[n]}
        self.assertEqual(changed, {"mtp/dense", "mtp/experts", "hc8", "meta"})
        spliced = self.tmp / "spliced.basalt"
        self.convert("--splice", old["base"], "--mtp", "--checkpoint", self.tmp / "b" / "ck", "--out", spliced)
        self.assertEqual(spliced.read_bytes(), new["base"].read_bytes())
        same = self.tmp / "same.basalt"
        self.convert("--splice", old["base"], "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", same)
        self.assertEqual(same.read_bytes(), old["base"].read_bytes())
        # a section added with --into (as --drafter adds dflash2) sits past the old meta's zeroed gap; the splice keeps it
        grown = self.tmp / "grown.basalt"
        shutil.copyfile(old["base"], grown)
        (self.tmp / "extra.bin").write_bytes(bytes(range(256)) * 4096)
        append_section(str(grown), "extra", str(self.tmp / "extra.bin"), a.read("meta"), str(self.tmp / "undo"))
        g = ModelFile(str(grown))
        self.assertGreater(g.section("extra")[0], g.section("hc8")[0] + g.section("hc8")[1] + (2 << 20))   # there is a gap
        back = self.tmp / "back.basalt"
        self.convert("--splice", grown, "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", back)
        self.assertEqual(back.read_bytes(), grown.read_bytes())
        moved = self.tmp / "moved.basalt"
        self.convert("--splice", grown, "--mtp", "--checkpoint", self.tmp / "b" / "ck", "--out", moved)
        mv = ModelFile(str(moved))
        self.assertEqual({n: mv.sections[n] for n in ("extra", "dense", "experts")}, {n: g.sections[n] for n in ("extra", "dense", "experts")})
        self.assertEqual(mv.read("mtp/experts"), b.read("mtp/experts"))
        # hc8 made from other main-layer matrices than the pack's dense section holds is refused
        bad = self.tmp / "bad.basalt"
        shutil.copyfile(old["base"], bad)
        b8 = a.read("hc8")
        n = H8.HEADER.unpack_from(b8, 0)[2]
        main = next(e for e in (H8.ENTRY.unpack_from(b8, H8.HEADER.size + i * H8.ENTRY.size) for i in range(n))
                    if not e[0].startswith(b"mtp."))
        with open(bad, "r+b") as f:                     # one code of a main-layer copy
            f.seek(a.section("hc8")[0] + main[5])
            byte = f.read(1)
            f.seek(-1, 1)
            f.write(bytes([byte[0] ^ 1]))
        err = self.convert("--splice", bad, "--mtp", "--checkpoint", self.tmp / "b" / "ck", "--out", self.tmp / "x.basalt",
                           ok=False)
        self.assertIn("hc8's copy of blk.", err)

    def test_refusals(self):
        old = self.recipe(self.checkpoint("a", 1))
        out = self.tmp / "out.basalt"
        for step in ("i8", "head"):          # the draft layer's matrices or rows are still in other sections
            err = self.convert("--splice", old[step], "--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", out, ok=False)
            self.assertIn("--one-copy pack", err, step)
        err = self.convert("--splice", old["one"], "--mtp", "--checkpoint", self.checkpoint("w", 1, wide=True), "--out", out,
                           ok=False)
        self.assertIn("mtp/dense.index would change", err)
        err = self.convert("--splice", old["one"], "--mtp", "--out", out, ok=False)
        self.assertIn("--mtp takes --splice, --checkpoint and --out", err)
        err = self.convert("--mtp", "--checkpoint", self.tmp / "a" / "ck", "--out", out, ok=False)
        self.assertIn("--mtp takes --splice, --checkpoint and --out", err)
        self.assertFalse(out.exists())


class DensePackTest(unittest.TestCase):
    """transformers' dense `qwen4` (tiny config pinned to its checkpoint): a qwen4exp pack (as llama.cpp converts it) with a gated MLP in each layer
    and no experts, drafter, vision or n-gram sections."""

    @needs_regex
    def test_pack_from_the_checkpoint_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, out = Path(tmp) / "ck", Path(tmp) / "pack.basalt"
            d.mkdir()
            spec, _ = build(d, "dense")
            tokenizer_files(d, spec.vocab)
            run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), "--checkpoint", str(d),
                                  "--out", str(out), "--workers", "2"], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            mf = ModelFile(str(out))
            names = set(mf.names())
            self.assertTrue({"dense", "dense.index", "gguf", "hc8", "meta"} <= names)
            self.assertFalse([n for n in names if n.startswith(("experts", "mtp/", "vision/"))])
            meta = json.loads(mf.read("meta"))
            kv = meta["gguf_kv"]
            self.assertEqual(kv["general.architecture"], "qwen4exp")
            self.assertEqual(kv["qwen4exp.feed_forward_length"], spec.dense_ff)
            self.assertEqual(kv["qwen4exp.block_count"], spec.layers)
            self.assertFalse([k for k in kv if ".expert" in k or ".ple." in k])
            t = meta["tensors"]
            self.assertNotIn("per_layer_token_embd.weight", t)
            self.assertEqual(t["blk.0.ffn_gate.weight"]["shape"], [spec.hidden, spec.dense_ff])
            self.assertEqual(t["blk.3.ffn_down.weight"]["shape"], [spec.dense_ff, spec.hidden])
            self.assertFalse([n for n in t if "ffn_gate_inp" in n or "shexp" in n])
            self.assertIsNone(meta["checkpoint"]["experts"])

    def test_missing_mlp_tensor_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, "dense", drop=(PREFIX + "layers.2.mlp.up_proj.weight",))
            with self.assertRaisesRegex(S.ConvertError, "ffn_up"):
                C.CheckpointDense(C.Checkpoint(d))
