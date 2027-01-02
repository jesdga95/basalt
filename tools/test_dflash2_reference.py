"""tools/dflash2_reference.py checked on its own: the stored formats, each formula against a plain loop, and what the
block's mask, the ring and the walk promise, on small random weights.  numpy only.

    python tools/test_dflash2_reference.py
"""
from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "models" / "mistral5"))
import dflash2_reference as R  # noqa: E402
import dflash_parity_test as P  # noqa: E402


def planes_bytes(codes: np.ndarray, sc: np.ndarray) -> bytes:
    """NVFP4 planes by nvfp4_planes.hpp's formula: scale (row r, group q) at tile (r / 128) (K / 64) + q / 4, byte
    (r % 32) 16 + ((r % 128) / 32) 4 + q % 4."""
    rows, groups = sc.shape
    tiles = np.zeros(rows * groups, dtype=np.uint8)
    r, q = np.meshgrid(np.arange(rows), np.arange(groups), indexing="ij")
    tiles[((r // 128) * (groups // 4) + q // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + q % 4] = sc
    return codes.tobytes() + tiles.tobytes()


def write_checkpoint(folder: Path, tensors: dict, c: dict, H: int, vocab: int):
    """A drafter's folder: BF16 model.safetensors and the config.json of the settings `c`."""
    header, at = {}, 0
    for name, x in tensors.items():
        header[name] = {"dtype": "BF16", "shape": list(x.shape), "data_offsets": [at, at + x.size * 2]}
        at += x.size * 2
    head = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode("utf-8")
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for x in tensors.values():
            f.write(R.f32_to_bf16(x).tobytes())
    cfg = {"architectures": ["DFlash2DraftModel"], "hidden_size": H, "vocab_size": vocab, "num_hidden_layers": c["layers"],
           "num_attention_heads": c["heads"], "num_key_value_heads": c["kv_heads"], "head_dim": c["head_dim"],
           "intermediate_size": c["ff"], "sliding_window": c["window"], "is_causal": c["causal"], "rms_norm_eps": c["eps"],
           "layer_types": ["sliding_attention"] * c["layers"], "rope_parameters": {"rope_theta": c["rope_theta"], "rope_type": "default"},
           "dflash_config": {"block_size": c["block"], "mask_token_id": c["mask_token_id"], "target_layer_ids": c["target_layers"],
                             "tap_mode": "readout", "conv_kernel_size": 2, "conv_group_size": c["conv_group"],
                             "selector_rank": c["rank"], "selector_top_k": c["top_k"]}}
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


class Formats(unittest.TestCase):
    def test_bf16_rounds_to_nearest_even(self):
        x = np.array([1.0, 1 + 2.0 ** -8, 1 + 3 * 2.0 ** -8, -2.5, 1 + 2.0 ** -8 + 2.0 ** -20], dtype=np.float32)
        self.assertEqual(R.f32_to_bf16(x).tolist(), [0x3F80, 0x3F80, 0x3F82, 0xC020, 0x3F81])
        np.testing.assert_array_equal(R.bf16_to_f32(R.f32_to_bf16(x[[0, 3]])), x[[0, 3]])

    def test_e4m3_codes(self):
        self.assertEqual([float(R.E4M3[c]) for c in (0x00, 0x01, 0x38, 0x7E, 0xB8, 0x7F, 0xFF)], [0, 2.0 ** -9, 1, 448, -1, 0, 0])

    def test_mxfp8_holds_its_own_values_and_rounds_within_a_step(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((3, 256), dtype=np.float32) * np.exp2(rng.integers(-9, 9, (3, 8))).repeat(32, axis=1).astype(np.float32)
        raw = R.mxfp8_bytes(x)
        self.assertEqual(len(raw), 3 * 2 * 132)
        y = R.mxfp8_values(raw, 3, 256)
        amax = np.abs(x).reshape(3, 8, 32).max(-1).repeat(32, axis=1)
        self.assertLess(float((np.abs(y - x) / amax).max()), 2.0 ** -4)   # a step of the top binade is 1 / 8 of it
        np.testing.assert_array_equal(R.mxfp8_values(R.mxfp8_bytes(y), 3, 256), y)

    def test_q8_blocks(self):
        d = np.array([0.5, 0.25], dtype=np.float16)
        q = np.arange(-32, 32, dtype=np.int8).reshape(2, 32)
        raw = b"".join(d[i:i + 1].tobytes() + q[i].tobytes() for i in range(2))
        np.testing.assert_array_equal(R.q8_values(raw, (1, 64)), (q * d[:, None].astype(np.float32)).reshape(1, 64))

    def test_planes(self):
        rng = np.random.default_rng(1)
        rows, K = 256, 128
        codes = rng.integers(0, 256, (rows, K // 2), dtype=np.uint8)
        sc = rng.integers(1, 0x7F, (rows, K // 16), dtype=np.uint8)
        want = np.empty((rows, K), dtype=np.float32)
        want[:, 0::2], want[:, 1::2] = R.E2M1[codes & 15], R.E2M1[codes >> 4]
        want *= np.repeat(R.E4M3[sc], 16, axis=1) * np.float32(0.125)
        np.testing.assert_array_equal(R.planes_values(planes_bytes(codes, sc), (rows, K), 0.125), want)

    def test_stored_values_refuses_an_unknown_type(self):
        with self.assertRaises(SystemExit):
            R.stored_values("F16", b"", (0,), None)


class Formulas(unittest.TestCase):
    def test_rms_norm(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        np.testing.assert_allclose(R.rms_norm(x, np.array([2.0, 1.0], dtype=np.float32), 0.0), [[6 / np.sqrt(12.5), 4 / np.sqrt(12.5)]], rtol=1e-6)

    def test_rope_turns_each_pair_by_its_frequency(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((3, 2, 8), dtype=np.float32)
        pos = np.array([0, 5, 2100])
        y = R.rope(x, pos, 10000.0)
        z = (x[..., :4] + 1j * x[..., 4:]) * np.exp(1j * pos[:, None, None] * 10000.0 ** (-np.arange(4) / 4))
        np.testing.assert_allclose(y, np.concatenate([z.real, z.imag], axis=-1), rtol=2e-4, atol=2e-4)
        np.testing.assert_array_equal(y[0], x[0])

    def test_conv2_against_a_loop(self):
        rng = np.random.default_rng(3)
        T, H, group = 5, 8, 4
        x, base = rng.standard_normal((T, H), dtype=np.float32), rng.standard_normal((2, H), dtype=np.float32)
        dyn = rng.standard_normal((T, 2, H // group), dtype=np.float32)
        want = np.zeros((T, H), dtype=np.float32)
        for t in range(T):
            for ch in range(H):
                want[t, ch] = (base[0, ch] + dyn[t, 0, ch // group]) * x[t, ch]
                if t:
                    want[t, ch] += (base[1, ch] + dyn[t, 1, ch // group]) * x[t - 1, ch]
        np.testing.assert_allclose(R.conv2(x, dyn, base, group), want, rtol=1e-6)

    def test_silu(self):
        x = np.array([-30.0, -1.0, 0.0, 2.0], dtype=np.float32)
        np.testing.assert_allclose(R.silu(x), x / (1 + np.exp(-x.astype(np.float64))), rtol=1e-5, atol=1e-7)


class RingTest(unittest.TestCase):
    def rows(self, a, b):
        return np.arange(a, b, dtype=np.float32)[:, None]

    def test_pieces_a_step_back_and_a_gap(self):
        ring = R.Ring(1)
        ring.commit(self.rows(0, 4), 0)
        ring.commit(self.rows(4, 9), 4)
        self.assertEqual((ring.start, ring.end, ring.rows[:, 0].tolist()), (0, 9, list(range(9))))
        ring.commit(self.rows(100, 102), 6)                      # a step back: 6.. replaced
        self.assertEqual((ring.end, ring.rows[:, 0].tolist()), (8, [0, 1, 2, 3, 4, 5, 100, 101]))
        rows, pos = ring.before(8, 3)                             # a window of 3 positions is the row itself and 2 before
        self.assertEqual((rows[:, 0].tolist(), pos.tolist()), ([100, 101], [6, 7]))
        ring.commit(self.rows(0, 2), 20)                          # a gap: what preceded is gone
        self.assertEqual((ring.start, ring.end, len(ring.rows)), (20, 22, 2))
        self.assertEqual(ring.before(22, 96)[1].tolist(), [20, 21])


class DrafterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.tensors = R.synthetic_tensors(5)
        R.write_pack(cls.dir / "mini.basalt", cls.tensors, R.SYNTHETIC)
        cls.w, cls.c = R.load_pack(cls.dir / "mini.basalt")
        rng = np.random.default_rng(6)
        cls.emb, cls.head = R.random_target(cls.w, R.SYNTHETIC_VOCAB, rng)
        cls.taps = rng.standard_normal((140, 5, R.SYNTHETIC_H), dtype=np.float32)

    @classmethod
    def tearDownClass(cls):
        del cls.w
        cls.tmp.cleanup()

    def draft(self, taps, n=15, c=None, anchor=3):
        d, ring = R.Drafter(self.w, c or self.c), R.Ring(R.SYNTHETIC_H)
        d.commit(ring, taps, 0)
        return d.draft(ring, anchor, n, self.emb, self.head)

    def test_the_pack_holds_the_settings_and_every_tensor_is_read(self):
        self.assertEqual(self.c, R.SYNTHETIC)
        full = self.draft(self.taps)
        self.assertEqual(self.w.used, set(self.w.table))
        self.assertEqual((full["hidden"].shape, full["logits"].shape, len(full["ids"])), ((16, 256), (15, 1024), 15))
        self.assertTrue(np.isfinite(full["hidden"]).all())

    def test_seen(self):
        d = R.Drafter(self.w, dict(self.c, window=4))
        seen = d.seen(np.array([10, 11, 12]), np.array([6, 7, 8, 9]))
        self.assertEqual(seen.astype(int).tolist(), [[0, 1, 1, 1, 1, 0, 0], [0, 0, 1, 1, 1, 1, 0], [0, 0, 0, 1, 1, 1, 1]])
        both = R.Drafter(self.w, dict(self.c, window=4, causal=False)).seen(np.array([10, 11]), np.array([9]))
        self.assertEqual(both.astype(int).tolist(), [[1, 1, 1], [1, 1, 1]])

    def test_fewer_rows_are_the_full_block_s_first_rows(self):
        full, short = self.draft(self.taps), self.draft(self.taps, n=5)
        np.testing.assert_allclose(short["hidden"], full["hidden"][:6], rtol=1e-4, atol=1e-5)
        self.assertEqual(short["ids"].tolist(), full["ids"][:5].tolist())
        both = self.draft(self.taps, c=dict(self.c, causal=False))
        self.assertGreater(float(np.abs(both["hidden"][0] - full["hidden"][0]).max()), 1e-3)

    def test_the_window(self):
        full = self.draft(self.taps)["hidden"]                    # the block at 140 .. 155, window 32
        far = self.taps.copy()
        far[:109] += 1                                            # position 108 is 32 before the first row: seen by none
        np.testing.assert_array_equal(self.draft(far)["hidden"], full)
        edge = self.taps.copy()
        edge[109] += 1                                            # seen by the first row alone
        self.assertGreater(float(np.abs(self.draft(edge)["hidden"][0] - full[0]).max()), 1e-4)

    def test_commits_in_pieces_and_a_step_back(self):
        d = R.Drafter(self.w, self.c)
        one, parts, back = R.Ring(256), R.Ring(256), R.Ring(256)
        d.commit(one, self.taps[:60], 0)
        for a, b in ((0, 1), (1, 38), (38, 60)):
            d.commit(parts, self.taps[a:b], a)
        np.testing.assert_allclose(parts.rows, one.rows, rtol=1e-5, atol=1e-6)
        d.commit(back, self.taps[60:120], 0)
        d.commit(back, self.taps[20:60], 20)
        np.testing.assert_allclose(back.rows[20:], one.rows[20:], rtol=1e-5, atol=1e-6)
        self.assertEqual(back.end, 60)

    def test_the_walk_s_rows_tell_every_pick_a_rounding_turns(self):
        full = self.draft(self.taps)
        rng, tol, turns = np.random.default_rng(7), 0.5, 0
        prev = 3
        succ, pred = self.tensors[R.SELECTOR + "successor_codebook"], self.tensors[R.SELECTOR + "predecessor_codebook"]
        bf16 = lambda x: R.bf16_to_f32(R.f32_to_bf16(x)).reshape(x.shape)
        for j in range(15):
            logit, score, want = full["logits"][j], full["scores"][j], int(full["ids"][j])
            listed = np.argsort(-logit, kind="stable")[:8]
            self.assertEqual(want, int(listed[np.argmax(score[listed])]))
            np.testing.assert_allclose(score, logit + bf16(succ) @ (bf16(pred[prev]) * full["hp"][j]), rtol=1e-4, atol=1e-4)
            for _ in range(40):                                   # every logit, and its score with it, moved inside tol
                move = rng.uniform(-tol, tol, 1024).astype(np.float32)
                order = np.argsort(-(logit + move), kind="stable")[:8]
                got = int(order[np.argmax((score + move)[order])])
                turns += got != want
                self.assertTrue(got == want or P.turned(logit, score, 8, want, got, tol))
            self.assertFalse(P.turned(logit, score, 8, want, int(np.argmin(logit)), tol))
            prev = want
        self.assertGreater(turns, 20)
        self.assertTrue(((full["chance"] > 1 / 8) & (full["chance"] <= 1)).all())

    def test_one_candidate_is_the_best_logit(self):
        one = self.draft(self.taps, c=dict(self.c, top_k=1))
        self.assertEqual(one["ids"].tolist(), one["logits"].argmax(1).tolist())
        self.assertEqual(one["chance"].tolist(), [1.0] * 15)

    def test_the_rounding_is_small(self):
        d, ring = R.Drafter(self.w, self.c, rounded=True), R.Ring(256)
        d.commit(ring, self.taps, 0)
        rnd, full = d.draft(ring, 3, 15, self.emb, self.head), self.draft(self.taps)
        moved = float(np.abs(rnd["logits"] - full["logits"]).max())
        self.assertTrue(0 < moved < 0.1, moved)
        self.assertIn("at most", R.rounding_reach(d, [full], [rnd]))

    def test_a_checkpoint_reads_as_its_pack(self):
        write_checkpoint(self.dir, self.tensors, R.SYNTHETIC, 256, 1024)
        w, c = R.load_checkpoint(self.dir)
        self.assertEqual(c, self.c)
        d, ring = R.Drafter(w, c), R.Ring(256)
        d.commit(ring, self.taps, 0)
        np.testing.assert_array_equal(d.draft(ring, 3, 15, self.emb, self.head)["hidden"], self.draft(self.taps)["hidden"])
        stored, c2 = R.checkpoint_tensors(self.dir)
        self.assertEqual((c2, stored["norm.weight"].dtype, stored["fc.weight"].shape), (c, np.uint16, (256, 1280)))
        del w, stored

    def test_settings_and_tensors_the_formulas_do_not_cover_are_refused(self):
        with self.assertRaises(SystemExit):
            R.checkpoint_settings({"num_hidden_layers": 1})
        table = dict(self.w.table)
        table.pop("norm.weight")
        with self.assertRaises(SystemExit):
            R.check_tensors(table, self.c)
        with self.assertRaises(SystemExit):
            R.check_tensors(self.w.table, dict(self.c, ff=1024))

    def test_a_case_wraps_the_ring_and_reads_back(self):
        path = self.dir / "case.bin"
        R.make_case(path, self.w, self.c, 1024, seed=2)
        case = R.read_case(path)
        kinds = [s[0] for s in case["steps"]]
        self.assertEqual((kinds.count(R.DRAFT), case["emb"].shape, case["head"].shape), (6, (1024, 256), (1024, 256)))
        self.assertGreater(max(s[3] + s[1] for s in case["steps"] if s[0] == R.COMMIT), self.c["window"] + 64 + 100)   # past a ring's cells
        self.assertTrue(any(s[0] == R.COMMIT and s[3] < 43 and s[3] + s[1] == 42 for s in case["steps"][5:]))   # the step back
        drafts = R.run_case(R.Drafter(self.w, self.c), case)
        self.assertEqual([len(r["ids"]) for r in drafts], [15, 5, 15, 15, 15, 15])
        R.save_drafts(self.dir / "ref.npz", drafts, 15, 8)
        with np.load(self.dir / "ref.npz") as z:
            self.assertEqual((z["n"].tolist(), int(z["top_k"]), z["ids"].shape, z["scores"].shape), ([15, 5, 15, 15, 15, 15], 8, (6, 15), (6, 15, 1024)))
            np.testing.assert_array_equal(z["scores"][1, 4], drafts[1]["scores"][4])
            self.assertEqual(sorted(z.files), ["chance", "ids", "logits", "n", "scores", "top_k"])
        del case
        with self.assertRaises(SystemExit):
            R.make_case(path, self.w, self.c, 512, seed=2)        # no row for the mask token


class HoldTest(unittest.TestCase):
    """dflash_parity_test.py's rule for the engine's drafts, on made-up ones."""
    # five tokens, two candidates a row (tokens 0 and 1); token 1 the pick of rows 0 and 1, token 0 of row 2
    ref = {"top_k": 2, "ids": np.array([1, 1, 0]), "chance": np.array([0.5, 0.4, 0.9], dtype=np.float32),
           "logits": np.array([[9, 8, 6, 5, 4], [9, 8, 6, 5, 4], [9, 8, 7.9, 5, 4]]),
           "scores": np.array([[7, 9, 9, 5, 4], [8.9, 9, 6, 5, 4], [9, 8, 9.5, 5, 4]])}

    def held(self, ids, conf, tol=0.1):
        held, failure = P.hold(self.ref, np.array(ids), np.array(conf, dtype=np.float32), tol)
        return held, failure is None

    def test_turned(self):
        row = lambda j, got, tol: P.turned(self.ref["logits"][j], self.ref["scores"][j], 2, int(self.ref["ids"][j]), got, tol)
        self.assertEqual([row(0, got, 0.1) for got in (0, 2, 4)], [False, False, False])   # 2 behind; level but not a candidate
        self.assertEqual([row(0, 0, 1.0), row(0, 2, 1.0), row(0, 4, 2.5)], [True, True, True])
        self.assertEqual([row(1, 0, 0.1), row(1, 0, 0.04)], [True, False])                 # 0.1 behind
        self.assertEqual([row(2, 2, 0.1), row(2, 2, 0.04)], [True, False])                 # ahead once a candidate
        self.assertEqual([row(2, 1, 0.1), row(2, 1, 0.6)], [False, True])                  # 1 behind, till the pick can leave

    def test_hold(self):
        self.assertEqual(self.held([1, 1, 0], [0.5, 0.44, 0.9]), (3, True))
        self.assertEqual(self.held([1, 1], [0.5, 0.4]), (0, False))              # a draft short
        self.assertEqual(self.held([0, 1, 0], [0.5, 0.4, 0.9]), (0, False))      # a clear pick differs
        self.assertEqual(self.held([7, 1, 0], [0.5, 0.4, 0.9], tol=9), (0, False))   # not a token
        self.assertEqual(self.held([1, 0, 1], [0.5, 0.4, 0.9]), (1, True))       # a pick inside the tolerance turned
        self.assertEqual(self.held([1, 0, 4], [0.5, 0.4, 0.9]), (1, False))      # and after it a token that is no candidate
        self.assertEqual(self.held([1, 0, 1], [0.5, 0.4, 0.9], tol=0.04), (1, False))
        self.assertEqual(self.held([1, 1, 0], [0.5, 0.5, 0.9]), (1, False))      # a chance off by 0.1
        self.assertEqual(self.held([1, 1, 0], [0.5, 0.4, 0.7]), (3, True))       # the same at a row whose candidates may change
        self.assertEqual(self.held([1, 1, 0], [0.5, 0.4, np.nan]), (2, False))
    def test_an_engine_that_rounds_passes_and_a_wrong_one_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            R.write_pack(d / "mini.basalt", R.synthetic_tensors(1), R.SYNTHETIC)
            w, c = R.load_pack(d / "mini.basalt")
            R.make_case(d / "case.bin", w, c, 1024, seed=1)
            case = R.read_case(d / "case.bin")
            R.save_drafts(d / "ref.npz", R.run_case(R.Drafter(w, c), case), 15, c["top_k"])
            wrong = [("rounded", R.Drafter(w, c, rounded=True), True),
                     ("sees its whole block", R.Drafter(w, dict(c, causal=False)), False),
                     ("a window short of one row", R.Drafter(w, dict(c, window=c["window"] - 1)), False),
                     ("a window long of one row", R.Drafter(w, dict(c, window=c["window"] + 1)), False),
                     ("another theta", R.Drafter(w, dict(c, rope_theta=1e6)), False)]
            for what, engine, want in wrong:
                blocks = [(r["ids"], r["chance"]) for r in R.run_case(engine, case)]
                raw = b"".join(struct.pack("<i", len(i)) + i.tobytes() + p.tobytes() for i, p in blocks)
                (d / "out.bin").write_bytes(struct.pack("<i", P.MAGIC) + raw)
                with self.subTest(what), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(P.compare(d / "ref.npz", P.read_out(d / "out.bin"), P.TOL), want)
            del w, case

if __name__ == "__main__":
    unittest.main()
