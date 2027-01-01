"""Qwen4-MoE expert conversion on CPU and CUDA."""
import json
import multiprocessing
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402
from qwen4moe_fixture import FIXTURE, PREFIX, build, tokenizer_files  # noqa: E402


class Bf16ExpertsTest(unittest.TestCase):
    """A BF16 checkpoint's experts are quantized to NVFP4 by the converter: the same blobs from per-expert matrices and
    from transformers' fused tensors, and each matrix is nvfp4_quantize's own result."""

    def blobs(self, experts):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts=experts)
            ex = C.CheckpointExperts(C.Checkpoint(d))
            self.assertTrue(ex.quantized)
            with multiprocessing.Pool(2) as pool:
                return spec, vals, ex, b"".join(ex.chunks(pool, group=spec.experts))

    def test_per_expert_and_fused_agree_and_follow_the_quantizer(self):
        spec, vals, ex, per = self.blobs("bf16")
        _, _, _, fused = self.blobs("fused")
        self.assertEqual(len(per), ex.total)
        self.assertEqual(ex.source_form, "bf16")
        self.assertEqual(per, fused)
        p = PREFIX + "layers.0.mlp.experts.1."
        w = vals[p + "up_proj.weight"]
        codes, sc, s2 = C.nvfp4_quantize(w)
        want = C.nvfp4_rows(codes, sc).tobytes()
        off = ex.blob * 1 + spec.moe_ff * S.nvfp4_row_bytes(spec.hidden)      # expert 1 of layer 0, after its gate rows
        self.assertEqual(per[off:off + len(want)], want)
        tail = np.frombuffer(per[ex.blob * 2 - S.NVFP4_TAIL:ex.blob * 2], "<f4")
        self.assertEqual(tail[1], s2)

    def test_expert_stats_weigh_each_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts="bf16")
            rng = np.random.default_rng(5)
            L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
            z = {}
            for l in range(L):
                n = rng.integers(0, 50, E).astype(np.float64)
                z[f"x2_{l}"] = rng.uniform(0, 4, (E, h)) * n[:, None]
                z[f"h2_{l}"] = rng.uniform(0, 4, (E, ff)) * n[:, None]
                z[f"n_{l}"] = n
            np.savez(d / "stats.npz", **z)
            ex = C.CheckpointExperts(C.Checkpoint(d), str(d / "stats.npz"))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ex.chunks(pool, group=E))
        l, e = L - 1, 1
        x2, h2, n = z[f"x2_{l}"], z[f"h2_{l}"], z[f"n_{l}"]
        cw = [(s[e] + C.STATS_PRIOR * s.sum(0) / n.sum()) / (n[e] + C.STATS_PRIOR) for s in (x2, h2)]
        cw = [(c / c.mean()).astype(np.float32) for c in cw]
        base = (l * E + e) * ex.blob
        p = PREFIX + f"layers.{l}.mlp.experts.{e}."
        up = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "up_proj.weight"], cw[0])[:2]).tobytes()
        off = base + ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(up)], up)
        down = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"], cw[1])[:2]).tobytes()
        off = base + 2 * ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(down)], down)
        plain = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"])[:2]).tobytes()
        self.assertNotEqual(down, plain)

    def test_expert_stats_with_second_moments_feed_errors_forward(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, vals = build(d, experts="bf16")
            rng = np.random.default_rng(6)
            L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
            z = {}
            for l in range(L):
                n = rng.integers(1, 50, E).astype(np.float64)
                z[f"x2_{l}"] = rng.uniform(0.5, 4, (E, h)) * n[:, None]
                z[f"h2_{l}"] = rng.uniform(0.5, 4, (E, ff)) * n[:, None]
                z[f"n_{l}"] = n
                a, b = rng.normal(size=(h, 2 * h)), rng.normal(size=(ff, 2 * ff))
                z[f"cx_{l}"], z[f"ch_{l}"] = a @ a.T, b @ b.T
                hb = rng.normal(size=(E, ff, 2 * ff))
                z[f"hh_{l}"] = np.einsum("eij,ekj->eik", hb, hb)
            np.savez(d / "stats.npz", **z)
            ex = C.CheckpointExperts(C.Checkpoint(d), str(d / "stats.npz"))
            with multiprocessing.Pool(2) as pool:
                got = b"".join(ex.chunks(pool, group=E))
        l, e = 0, 1
        n = z[f"n_{l}"]
        c = (z[f"x2_{l}"][e] + C.STATS_PRIOR * z[f"x2_{l}"].sum(0) / n.sum()) / (n[e] + C.STATS_PRIOR)
        sq = np.sqrt((c / c.mean()).astype(np.float32).astype(np.float64))
        cx = z[f"cx_{l}"]
        dg = np.sqrt(np.diag(cx))
        hx = sq[:, None] * (cx / dg[:, None] / dg[None, :]) * sq[None, :]
        p = PREFIX + f"layers.{l}.mlp.experts.{e}."
        base = (l * E + e) * ex.blob
        up = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "up_proj.weight"], hessian=hx)[:2]).tobytes()
        off = base + ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(up)], up)
        hh = z[f"hh_{l}"].astype(np.float32)
        hd = (hh[e] + np.float32(C.STATS_PRIOR) * (hh.sum(0) / np.float32(n.sum()))) / np.float32(n[e] + C.STATS_PRIOR)
        down = C.nvfp4_rows(*C.nvfp4_quantize(vals[p + "down_proj.weight"], hessian=hd)[:2]).tobytes()
        off = base + 2 * ff * S.nvfp4_row_bytes(h)
        self.assertEqual(got[off:off + len(down)], down)

    def test_error_feedback_lowers_the_weighted_error(self):
        rng = np.random.default_rng(7)
        K = 256
        a = rng.normal(size=(K, 16))
        x = rng.normal(size=(4000, 16)) @ a.T + 0.3 * rng.normal(size=(4000, K))
        hs = x.T @ x / len(x)
        w = (rng.normal(size=(64, K)) * 0.02).astype(np.float32)

        def err(codes, sc, s2):
            v = np.empty(w.shape, np.float32)
            v[:, 0::2], v[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]
            dlt = (v * np.repeat(C.E4M3[sc], 16, axis=1) * s2 - w).astype(np.float64)
            return np.einsum("ij,jk,ik->", dlt, hs, dlt)
        self.assertLess(err(*C.nvfp4_quantize(w, hessian=hs)), 0.8 * err(*C.nvfp4_quantize(w, np.diag(hs))))

    def test_quantizer_round_trip(self):
        rng = np.random.default_rng(1)
        w = (rng.normal(size=(16, 128)) * 0.02).astype(np.float32)
        codes, sc, s2 = C.nvfp4_quantize(w)
        v = np.empty(w.shape, np.float32)
        v[:, 0::2], v[:, 1::2] = C.E2M1[codes & 15], C.E2M1[codes >> 4]
        got = v * np.repeat(C.E4M3[sc], 16, axis=1) * s2
        self.assertLess(np.sqrt(((got - w) ** 2).mean() / (w ** 2).mean()), 0.12)
        self.assertEqual(float(s2), np.float32(np.abs(w).max()) / np.float32(6 * 448))

    def test_block_fp8_experts_are_dequantized_then_quantized(self):
        for kind in ("fp8", "fp8bf16"):
            spec, vals, ex, got = self.blobs(kind)
            self.assertEqual(len(got), ex.total)
            self.assertEqual(ex.source_form, "fp8")
            for l, e, role in ((0, 0, "gate_proj"), (spec.layers - 1, spec.experts - 1, "down_proj")):
                w = vals[PREFIX + f"layers.{l}.mlp.experts.{e}.{role}.weight"]
                codes, sc, s2 = C.nvfp4_quantize(w)
                want = C.nvfp4_rows(codes, sc).tobytes()
                r = ex.ROLES.index(role)
                base = (l * spec.experts + e) * ex.blob
                off = base + sum(len(want) for _ in range(r)) if r < 2 else base + 2 * spec.moe_ff * S.nvfp4_row_bytes(spec.hidden)
                self.assertEqual(got[off:off + len(want)], want, (kind, l, e, role))
                tail = np.frombuffer(got[base + ex.blob - S.NVFP4_TAIL:base + ex.blob], "<f4")
                self.assertEqual(tail[r], s2)

    def test_block_fp8_dequant_follows_the_definition(self):
        rng = np.random.default_rng(3)
        rows, cols = 200, 300      # blocks are not aligned to the matrix
        codes = rng.integers(0, 0x7F, (rows, cols), np.uint8)
        sc = rng.uniform(0.5, 2, (2, 3)).astype(np.float32)
        want = np.empty((rows, cols), np.float32)
        for i in range(rows):
            for j in range(cols):
                want[i, j] = C.E4M3[codes[i, j]] * sc[i // 128, j // 128]
        rr = np.array([0, 127, 128, 199])
        self.assertTrue(np.array_equal(C.fp8_block_dequant(codes[rr], sc, rr, cols), want[rr]))

    def test_mixed_experts_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            build(d, experts="bf16")
            ck = C.Checkpoint(d)
            ck.t.pop(PREFIX + "layers.1.mlp.experts.0.gate_proj.weight")
            with self.assertRaises(S.ConvertError):
                C.CheckpointExperts(ck)


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@unittest.skipUnless(_cuda(), "needs torch with a CUDA GPU")
class CudaExpertsTest(unittest.TestCase):
    """--expert-device cuda rounds the experts as the CPU path does, all but the few codes and scales a float sum's last
    bits can move (a near tie between two scales' errors, or the error feedback)."""

    def both(self, stats):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            spec, _ = build(d, experts="bf16")
            path = None
            if stats:
                rng = np.random.default_rng(8)
                L, E, h, ff = spec.layers, spec.experts, spec.hidden, spec.moe_ff
                z = {}
                for l in range(L):
                    n = rng.integers(1, 50, E).astype(np.float64)
                    z[f"x2_{l}"] = rng.uniform(0.5, 4, (E, h)) * n[:, None]
                    z[f"h2_{l}"] = rng.uniform(0.5, 4, (E, ff)) * n[:, None]
                    z[f"n_{l}"] = n
                    if stats == "gptq":
                        a, b = rng.normal(size=(h, 2 * h)), rng.normal(size=(ff, 2 * ff))
                        z[f"cx_{l}"], z[f"ch_{l}"] = a @ a.T, b @ b.T
                        hb = rng.normal(size=(E, ff, 2 * ff))
                        z[f"hh_{l}"] = np.einsum("eij,ekj->eik", hb, hb)
                path = str(d / "stats.npz")
                np.savez(path, **z)
            out = []
            for dev in ("cpu", "cuda"):
                ex = C.CheckpointExperts(C.Checkpoint(d), path, dev, batch=3)
                with multiprocessing.Pool(2) as pool:
                    out.append(b"".join(ex.chunks(pool, group=spec.experts)))
            self.assertEqual(len(out[1]), ex.total)
            return out

    def same(self, stats):
        cpu, gpu = self.both(stats)
        return np.mean(np.frombuffer(cpu, np.uint8) == np.frombuffer(gpu, np.uint8))

    def test_plain_and_weighted_scales_match_the_cpu_but_for_float_ties(self):
        for stats in (None, "weighted"):
            self.assertGreater(self.same(stats), 0.999, stats)

    def test_error_feedback_matches_the_cpu_but_for_float_ties(self):
        self.assertGreater(self.same("gptq"), 0.99)


def mxfp8_values(blob: bytes, rows: int, cols: int) -> np.ndarray:
    """Type-46 rows (per 128 values 4 UE8M0 scales, then 128 E4M3 codes) as float64."""
    b = np.frombuffer(blob, np.uint8).reshape(rows, cols // 128, 132)
    sc = np.ldexp(1.0, b[:, :, :4].astype(np.int64) - 127)
    return (C.E4M3[b[:, :, 4:]].astype(np.float64).reshape(rows, cols // 128, 4, 32) * sc[:, :, :, None]).reshape(rows, cols)


class ExpertsMxfp8Test(unittest.TestCase):
    """--splice PACK --experts-mxfp8 LAYERS --checkpoint DIR: the layers' routed experts rounded once from DIR's BF16
    weights to MXFP8, every other layer's experts and every other section PACK's bytes."""

    def setUp(self):
        import copy
        cfg = copy.deepcopy(FIXTURE["base"])
        cfg["config"].get("text_config", cfg["config"])["moe_intermediate_size"] = 128   # whole 128-value blocks
        FIXTURE["mx8"] = cfg
        self.addCleanup(FIXTURE.pop, "mx8")

    def convert(self, *args, ok=True):
        run = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "convert.py"), *map(str, args),
                              "--workers", "2"], capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stderr + run.stdout)
        return run.stderr

    def test_rounding_rule(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_t(4, size=(4, 256)) * 0.01).astype(np.float32)
        x[1, :32] = 0.0                                    # an all-zero block
        x[2, 32:64] *= 1e-6                                # a block far below the others
        x[3, 64] = 448.0 * 4                               # a block whose largest magnitude is a power of two times 448
        got = mxfp8_values(C.mxfp8_matrix(x), 4, 256)
        b = np.frombuffer(C.mxfp8_matrix(x), np.uint8).reshape(4, 2, 132)
        e = b[:, :, :4].astype(np.int64).reshape(4, 8) - 127
        amax = np.abs(x.astype(np.float64)).reshape(4, 8, 32).max(axis=2)
        live = amax > 0
        self.assertTrue((np.ldexp(448.0, e)[live] >= amax[live]).all())          # within 448 after the scale
        self.assertTrue((np.ldexp(448.0, e - 1)[live] < amax[live]).all())       # and the smallest such power of two
        self.assertEqual(e[1, 0], -127)
        self.assertEqual(e[3, 2], 2)
        self.assertTrue((got[1, :32] == 0).all())
        # each code is the nearest E4M3 value of x / 2^e (the table's finite values; ties to the even code)
        fin = np.isfinite(C.E4M3)
        vals = C.E4M3[fin].astype(np.float64)
        for r in range(4):
            for c in range(256):
                s = np.ldexp(1.0, int(e[r, c // 32]))
                d = np.abs(vals - x[r, c] / s)
                self.assertLessEqual(abs(got[r, c] / s - x[r, c] / s), d.min() + 1e-12, (r, c))
        rel = np.linalg.norm(got - x) / np.linalg.norm(x)
        self.assertLess(rel, 0.04)

    @needs_regex
    def test_splice(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, vals = build(d, "mx8", experts="bf16")
            tokenizer_files(d, spec.vocab)
            base, out = Path(tmp) / "base.basalt", Path(tmp) / "mx8.basalt"
            self.convert("--checkpoint", d, "--out", base)
            self.convert("--splice", base, "--experts-mxfp8", "0,2-3", "--checkpoint", d, "--out", out)
            b, m = ModelFile(str(base)), ModelFile(str(out))
            self.assertEqual(m.names(), b.names())
            for name in b.names():
                if name not in ("experts", "experts.layout", "meta"):
                    self.assertEqual(m.read(name), b.read(name), name)
                self.assertTrue(m.verify(name), name)
            h, ff, ne = spec.hidden, spec.moe_ff, spec.experts
            blob = C.mxfp8_expert_bytes(h, ff)
            self.assertEqual(blob, 2 * ff * (h // 128) * 132 + h * (ff // 128) * 132)
            lines = [list(map(int, x.split())) for x in m.read("experts.layout").decode().splitlines()[1:] if x.strip()]
            old = [list(map(int, x.split())) for x in b.read("experts.layout").decode().splitlines()[1:] if x.strip()]
            self.assertTrue(m.read("experts.layout").decode().startswith("# experts v6:"))
            off = 0
            for (l, gt, dt, o, bb), (_, ogt, odt, oo, obb) in zip(lines, old):
                self.assertEqual(o, off)
                if l in (0, 2, 3):
                    self.assertEqual((gt, dt, bb), (46, 46, blob))
                else:
                    self.assertEqual((gt, dt, bb), (ogt, odt, obb))
                    self.assertEqual(m.read("experts")[o:o + bb * ne], b.read("experts")[oo:oo + obb * ne])
                off += bb * ne
            self.assertEqual(m.section("experts")[1], off)
            ex = m.read("experts")
            l, e = 2, 5
            at = lines[l][3] + e * blob
            p = PREFIX + f"layers.{l}.mlp.experts.{e}."
            rows = [(vals[p + "gate_proj.weight"], ff, h), (vals[p + "up_proj.weight"], ff, h), (vals[p + "down_proj.weight"], h, ff)]
            for w, r, c in rows:
                n = r * (c // 128) * 132
                self.assertEqual(ex[at:at + n], C.mxfp8_matrix(w))
                self.assertTrue(np.array_equal(mxfp8_values(ex[at:at + n], r, c), mxfp8_values(C.mxfp8_matrix(w), r, c)))
                at += n
            rec = json.loads(m.read("meta"))["checkpoint"]["experts"]
            self.assertEqual(rec["format"], "nvfp4 + mxfp8")
            self.assertIn("layers 0, 2, 3", rec["repack"])
            self.assertIn("other_layers", rec)
            err = self.convert("--splice", base, "--experts-mxfp8", "4", "--checkpoint", d, "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("do not exist", err)
            err = self.convert("--splice", base, "--experts-mxfp8", "0", "--ple-q", "q8_0", "--checkpoint", d,
                               "--out", Path(tmp) / "y.basalt", ok=False)
            self.assertIn("--splice with --experts-mxfp8 takes --checkpoint and --out", err)

    @needs_regex
    def test_pack_from_the_checkpoint(self):
        """--checkpoint DIR --experts-mxfp8 0-3 --dense-q8-0 --head-i8: the experts and head_i8 sections are the ones the
        splices write, the projections are Q8_0 blocks, and the layers must all be named."""
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "mx8", experts="bf16")
            tokenizer_files(d, spec.vocab)
            base, spl, whole = (Path(tmp) / f"{n}.basalt" for n in ("base", "spl", "whole"))
            self.convert("--checkpoint", d, "--dense-q8-0", "--out", base)
            self.convert("--splice", base, "--experts-mxfp8", "0-3", "--checkpoint", d, "--out", spl)
            self.convert("--checkpoint", d, "--experts-mxfp8", "0-3", "--dense-q8-0", "--head-i8", "--out", whole)
            s, w = ModelFile(str(spl)), ModelFile(str(whole))
            self.assertEqual(set(w.names()) - set(s.names()), {"head_i8"})
            for name in ("dense", "dense.index", "experts", "experts.layout", "gguf", "hc8"):
                self.assertEqual(w.read(name), s.read(name), name)
            self.assertTrue(w.verify("head_i8"))
            meta = json.loads(w.read("meta"))
            self.assertEqual(meta["checkpoint"]["experts"]["format"], "mxfp8")
            self.assertEqual(meta["head_i8"]["section"], "head_i8")
            self.assertEqual({t["type"] for n, t in meta["tensors"].items() if n.startswith("blk.0.ffn_") and "shexp" in n and "inp" not in n},
                             {"Q8_0"})
            err = self.convert("--checkpoint", d, "--experts-mxfp8", "0-2", "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("names every layer", err)

    @needs_regex
    def test_nvfp4_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "ck"
            d.mkdir()
            spec, _ = build(d, "mx8")
            tokenizer_files(d, spec.vocab)
            base = Path(tmp) / "base.basalt"
            self.convert("--checkpoint", d, "--out", base)
            err = self.convert("--splice", base, "--experts-mxfp8", "0", "--checkpoint", d, "--out", Path(tmp) / "x.basalt", ok=False)
            self.assertIn("not BF16", err)


if __name__ == "__main__":
    unittest.main()
