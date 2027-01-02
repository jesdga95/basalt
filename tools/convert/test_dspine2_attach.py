"""dspine2_attach.py: a small synthetic DSpine2 checkpoint as a GGUF and in a synthetic deepseek41 pack."""
import contextlib
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dspine2_attach as D  # noqa: E402
from checkpoint_deepseek41 import E4M3, mxfp8_values  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402
from model_sections import _dequantize  # noqa: E402
from quant_codecs import q6_k, q8_0  # noqa: E402

H, FF, KV, Q, NE, BLOCK, VOCAB = 256, 128, 128, 128, 8, 8, 320
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
IQ4_NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def bf16(x):
    return (np.asarray(x, np.float32).view(np.uint32) >> 16).astype("<u2")


def widened(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def checkpoint(folder: Path, grid: bool = False) -> dict:
    """Every tensor of a release but the spine's, which has one here to be left out: name -> (dtype, array). `grid`: BF16
    experts whose values lie on a Q2_0 grid."""
    rng = np.random.default_rng(3)
    t = {}

    def b(name, *shape):
        t[name] = ("BF16", bf16(rng.standard_normal(shape) * 0.05))

    def f(name, *shape):
        t[name] = ("F32", rng.standard_normal(shape).astype("<f4"))

    def fp8(name, rows, cols):
        t[name + ".weight"] = ("F8_E4M3", rng.choice(np.setdiff1d(np.arange(256), [0x7F, 0xFF]), (rows, cols)).astype(np.uint8))
        t[name + ".scale"] = ("F8_E8M0", rng.integers(110, 125, (rows // 32, cols // 32)).astype(np.uint8))

    for i in range(4):
        b(f"aux_hidden_fusion.aux_norms.{i}.weight", H)
    b("aux_hidden_fusion.l40_norm.weight", H)
    b("aux_hidden_fusion.down.weight", 128, 4 * H)
    b("aux_hidden_fusion.gate.weight", 128, H)
    b("aux_hidden_fusion.gate.bias", 128)
    b("aux_hidden_fusion.up.weight", H, 128)
    for part in ("mtp_fusion", "ctx_slot_init"):
        b(f"mtp.0.{part}.enorm.weight", H)
        b(f"mtp.0.{part}.hnorm.weight", H)
    b("mtp.0.mtp_fusion.eh_proj.weight", H, 2 * H)
    b("mtp.0.mtp_fusion.gate", H)
    b("mtp.0.slot_conv.slot_embed", H, BLOCK - 1)
    b("mtp.0.ctx_slot_init.down.weight", (BLOCK - 1) * 128, 2 * H)
    for j in range(BLOCK - 1):
        b(f"mtp.0.ctx_slot_init.up.{j}.weight", H, 128)
    for s in range(3):
        m = f"mtp.{s}."
        for name, n in (("attn_norm", H), ("attn.q_norm", Q), ("attn.kv_norm", KV), ("attn.swa_in_norm", H),
                        ("attn.swa_kv_norm", KV), ("ffn_norm", H)):
            b(m + name + ".weight", n)
        b(m + "attn.swa_gate", KV)
        b(m + "attn.swa_wkv.weight", KV, H)
        f(m + "attn.attn_sink", 4)
        for name, rows, cols in (("attn.wq_a", Q, H), ("attn.wq_b", 512, Q), ("attn.wkv", KV, H), ("attn.wo_a", 256, 128),
                                 ("attn.wo_b", H, 256), ("ffn.shared_experts.w1", FF, H), ("ffn.shared_experts.w2", H, FF),
                                 ("ffn.shared_experts.w3", FF, H)):
            fp8(m + name, rows, cols)
        for h in ("hc_attn", "hc_ffn"):
            f(m + h + "_fn", 24, 4 * H)
            f(m + h + "_scale", 3)
            f(m + h + "_base", 24)
        b(m + "ffn.gate.weight", NE, H)
        f(m + "ffn.gate.bias", NE)
        for e in range(NE):
            for w, rows, cols in (("w1", FF, H), ("w2", H, FF), ("w3", FF, H)):
                name = f"{m}ffn.experts.{e}.{w}."
                if grid:
                    t[name + "weight"] = ("BF16", bf16(rng.integers(-1, 3, (rows, cols)) * 0.0078125 * (1 if e % 2 else -1)))
                else:
                    t[name + "weight"] = ("I8", rng.integers(0, 256, (rows, cols // 2)).astype(np.uint8))
                    t[name + "scale"] = ("F8_E8M0", rng.integers(110, 125, (rows, cols // 32)).astype(np.uint8))
    b("mtp.2.norm.weight", H)
    tail = "selected_prefix_bridge."
    b(tail + "tail_h_norm.weight", H)
    b(tail + "tail_embed_norm.weight", H)
    b(tail + "tail_gate_proj.weight", H, 2 * H)
    b(tail + "tail_up_proj.weight", H, 2 * H)
    b(tail + "tail_down_proj.weight", H, H)
    t[tail + "fp32_controls.tail_scales"] = ("F32", np.array([0.5, 0.75, 0.25], "<f4"))
    b(tail + "spine_pfx_q.weight", 64, H)

    head, data = {}, b""
    for name, (dtype, a) in t.items():
        raw = a.tobytes()
        head[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    h = json.dumps(head).encode()
    folder.mkdir()
    (folder / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + data)
    text = {"hidden_size": H, "moe_intermediate_size": FF, "num_attention_heads": 4, "head_dim": 128, "vocab_size": VOCAB,
            "dspark_n_routed_experts": NE, "dspark_num_experts_per_tok": 3, "dspark_noise_token_id": 7, "sliding_window": 128,
            "routed_scaling_factor": 1.5, "swiglu_limit": 10.0, "rms_norm_eps": 1e-20}
    own = {"num_stages": 3, "block_size": BLOCK, "target_layer_ids": [21, 37, 38, 39], "window_kv_layers": [37, 38, 39],
           "global_kv_layer": 20, "sparse_topk": 768, "aux_fusion_rank": 128, "ctx_slot_rank": 128, "pass1_topk_cand": 1024,
           "multi_index": "union_l32_l36"}
    (folder / "config.json").write_text(json.dumps({"text_config": text, "dspine2_config": own}))
    return t


def ranking(path: Path) -> list[list[int]]:
    """A profile that ranks each stage's experts, as core::write_expert_profile lays it out."""
    orders = [[int(e) for e in np.random.default_rng(s).permutation(NE)] for s in range(3)]
    pairs = [(s, orders[s][r]) for r in range(NE) for s in range(3)]
    path.write_bytes(struct.pack("<5I", 1, 3, NE, len(pairs), len(pairs)) + np.array(pairs, "<u2").tobytes())
    return orders


class Dspine2AttachTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = checkpoint(self.dir / "drafter")

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            D.main([str(x) for x in args] + ["--workers", "2"])

    def export(self, *args, drafter="drafter"):
        out = self.dir / f"{len(list(self.dir.iterdir()))}.gguf"
        self.run_tool("--drafter", self.dir / drafter, "--out", out, *args)
        g = GGUFFile(out)
        raw = out.read_bytes()
        tensors = {}
        for t in g.tensors:
            at = g.data_start + t.offset
            tensors[t.name] = (t.shape, t.type_name, np.frombuffer(raw[at:at + t.expected_bytes()], np.uint8))
        self.assertEqual([p.name for p in self.dir.glob(".dspine2-*")], [])
        return g.metadata, tensors

    def mxfp4(self, stage, e, w):
        """The released expert as ggml's blocks: a scale, then byte j holds the codes of values j and j + 16."""
        name = f"mtp.{stage}.ffn.experts.{e}.{w}."
        codes, scales = self.src[name + "weight"][1], self.src[name + "scale"][1]
        v = np.stack([codes & 15, codes >> 4], 2).reshape(-1, 32)
        return np.concatenate([scales.reshape(-1, 1), v[:, :16] | (v[:, 16:] << 4)], 1).astype(np.uint8)

    def test_the_released_codes_and_values_are_kept(self):
        meta, t = self.export()
        self.assertEqual(meta["general.architecture"], "dspine2")
        self.assertEqual((meta["dspine2.expert_count"], meta["dspine2.block_size"], meta["tokenizer.ggml.mask_token_id"]), (NE, 8, 7))
        self.assertAlmostEqual(meta["dspine2.tail_scale"], 0.75)
        self.assertEqual(meta["dspine2.index_layers"], [32, 36])
        self.assertEqual(len(t), 116)
        self.assertNotIn(D.SHORTLIST, t)
        shape, ty, raw = t["blk.1.attn_q_b.weight"]
        codes, scales = self.src["mtp.1.attn.wq_b.weight"][1], self.src["mtp.1.attn.wq_b.scale"][1]
        want = E4M3[codes] * np.repeat(np.repeat(np.exp2(scales.astype(np.float32) - 127), 32, 0), 32, 1)
        self.assertEqual((list(shape), ty), ([Q, 512], "MXFP8"))
        np.testing.assert_array_equal(mxfp8_values(raw).reshape(512, Q), want)
        shape, ty, raw = t["blk.2.ffn_down_exps.weight"]
        self.assertEqual((list(shape), ty), ([FF, H, NE], "MXFP4"))
        np.testing.assert_array_equal(raw.reshape(NE, -1), np.stack([self.mxfp4(2, e, "w2").reshape(-1) for e in range(NE)]))
        np.testing.assert_array_equal(t["entry.slot_embed"][2].view("<f4").reshape(BLOCK - 1, H),
                                      widened(self.src["mtp.0.slot_conv.slot_embed"][1]).T)
        both = widened(self.src["selected_prefix_bridge.tail_up_proj.weight"][1])
        for half, name in ((both[:, :H], "tail.up_h.weight"), (both[:, H:], "tail.up_e.weight")):
            got = mxfp8_values(t[name][2]).reshape(H, H)
            self.assertLess(np.abs(got - half).max(), np.abs(half).max() / 16)

    def test_the_most_routed_experts_are_kept_in_id_order(self):
        orders = ranking(self.dir / "r.prof")
        meta, t = self.export("--keep-experts", 4, "--ranking", self.dir / "r.prof")
        kept = [sorted(o[:4]) for o in orders]
        self.assertEqual(meta["dspine2.expert_count"], 4)
        self.assertEqual(meta["dspine2.expert_ids"], [e for k in kept for e in k])
        for s in range(3):
            shape, _, raw = t[f"blk.{s}.ffn_gate_exps.weight"]
            self.assertEqual(list(shape), [H, FF, 4])
            np.testing.assert_array_equal(raw.reshape(4, -1), np.stack([self.mxfp4(s, e, "w1").reshape(-1) for e in kept[s]]))
            np.testing.assert_array_equal(t[f"blk.{s}.ffn_gate_inp.weight"][2].view("<f4").reshape(4, H),
                                          widened(self.src[f"mtp.{s}.ffn.gate.weight"][1])[kept[s]])
            np.testing.assert_array_equal(t[f"blk.{s}.exp_probs_b.bias"][2].view("<f4"), self.src[f"mtp.{s}.ffn.gate.bias"][1][kept[s]])
        for bad in ("2", "9"):
            with self.assertRaisesRegex(SystemExit, "--keep-experts"):
                self.export("--keep-experts", bad, "--ranking", self.dir / "r.prof")
        with self.assertRaisesRegex(SystemExit, "the drafter has 3 x 8"):
            self.export("--keep-experts", 4)   # the shipped ranking is of 128 experts

    def test_the_shipped_ranking_orders_every_expert(self):
        for order in D.read_ranking(D.RANKING, 3, 128):
            self.assertEqual(sorted(order), list(range(128)))

    def test_q2_0_keeps_a_grid_and_weighs_the_error(self):
        src = checkpoint(self.dir / "grid", grid=True)
        _, t = self.export("--expert-type", "q2_0", drafter="grid")
        raw = t["blk.0.ffn_up_exps.weight"][2].reshape(-1, 18)
        step = raw[:, :2].copy().view("<f2").astype(np.float32)
        codes = np.stack([raw[:, 2:] >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 64).astype(np.float32) - 1
        want = np.stack([widened(src[f"mtp.0.ffn.experts.{e}.w3.weight"][1]) for e in range(NE)])
        np.testing.assert_array_equal((codes * step).reshape(NE, FF, H), want)
        with self.assertRaisesRegex(SystemExit, "not rounded to MXFP4"):
            self.export(drafter="grid")

        rng = np.random.default_rng(5)
        x, weight = rng.standard_normal((32, 64)).astype(np.float32), np.where(np.arange(64) < 8, 100, 1).astype(np.float32)

        def error(blocks):
            b = np.frombuffer(blocks, np.uint8).reshape(-1, 18)
            c = np.stack([b[:, 2:] >> s & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 64).astype(np.float32) - 1
            return float((((c * b[:, :2].copy().view("<f2").astype(np.float32)) - x) ** 2 * weight).sum())
        self.assertLess(error(D.q2_0_weighted(x, weight)), error(D.q2_0_weighted(x, None)))

    def test_importance_weights_must_name_a_matrix(self):
        np.savez(self.dir / "w.npz", **{"blk.9.ffn_up_exps.weight": np.ones((NE, H), np.float32)})
        with self.assertRaisesRegex(SystemExit, "blk.9.ffn_up_exps.weight"):
            self.export("--expert-type", "mxfp4", "--imatrix", self.dir / "w.npz")
        with self.assertRaisesRegex(SystemExit, "--ggml-lib"):
            self.export("--expert-type", "iq2_xs")

    def pack(self, arch="deepseek41", table="BF16", head="BF16"):
        path = self.dir / "p.basalt"
        rng = np.random.default_rng(9)
        values = rng.standard_normal((VOCAB, H)).astype(np.float32) * 0.02
        self.head = widened(bf16(values)) if head == "BF16" else values

        def matrix(x, ty):   # other types: BF16 bytes under the type's name, for the refusals
            return q8_0(x) if ty == "Q8_0" else q6_k(x.reshape(-1)) if ty == "Q6_K" else bf16(x).tobytes()
        emb, out = matrix(rng.standard_normal((VOCAB, H)).astype(np.float32), table), matrix(values, head)
        w = ModelWriter(str(path))
        w.add_bytes("gguf", emb + out)
        w.add_bytes("dspark/gguf", b"d" * 100)
        w.add_bytes("meta", json.dumps({"arch": arch, "sources": [], "tensors": {
            "token_embd.weight": {"type": table, "bytes": len(emb), "offset": 0},
            "output.weight": {"type": head, "bytes": len(out), "offset": len(emb)}}}).encode())
        w.close()
        return path

    def test_attach_and_roll_back(self):
        self.attach_and_roll_back()

    def test_attach_and_roll_back_on_quantized_matrices(self):
        for table, head in (("Q8_0", "Q6_K"), ("Q6_K", "BF16")):
            with self.subTest(table=table, head=head):
                self.attach_and_roll_back(table=table, head=head)

    def attach_and_roll_back(self, **kinds):
        path = self.pack(**kinds)
        before = path.read_bytes()
        args = ("--drafter", self.dir / "drafter", "--into", path, "--undo-dir", self.dir / "undo", "--tail-type", "iq4_nl")
        self.run_tool(*args)
        m = ModelFile(str(path))
        self.assertTrue(m.verify(D.SECTION))
        self.assertEqual(m.read("dspark/gguf"), b"d" * 100)
        meta = json.loads(m.read("meta"))
        section = m.read(D.SECTION)
        self.assertEqual(meta["dspine2"], {"section": D.SECTION, "bytes": len(section), "architecture": "dspine2", "experts": NE,
                                           "expert_type": "MXFP4", "tail_type": "IQ4_NL"})
        self.assertEqual([x["path"] for x in meta["sources"]], ["config.json", "model.safetensors"])
        (self.dir / "s.gguf").write_bytes(section)
        g = GGUFFile(self.dir / "s.gguf")
        at = {t.name: t for t in g.tensors}
        self.assertEqual((at["tail.down.weight"].type_name, list(at[D.SHORTLIST].shape)), ("IQ4_NL", [H, VOCAB]))
        t = at[D.SHORTLIST]
        b = np.frombuffer(section, np.uint8, t.expected_bytes(), g.data_start + t.offset).reshape(-1, 18)
        codes = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], 1)   # values j and j + 16 share a byte
        got = (IQ4_NL[codes] * b[:, :2].copy().view("<f2").astype(np.float32)).reshape(VOCAB, H)
        head = self.head
        if kinds.get("head") == "Q6_K":   # the shortlist is of the decoded Q6_K rows
            raw = np.frombuffer(m.read("gguf"), np.uint8, offset=json.loads(m.read("meta"))["tensors"]["output.weight"]["offset"])
            head = _dequantize(raw.reshape(VOCAB, -1), "Q6_K").reshape(VOCAB, H)
        self.assertLess(np.sqrt(np.mean((got - head) ** 2)), 0.1 * 0.02)
        with self.assertRaisesRegex(SystemExit, "already"):
            self.run_tool(*args)
        self.run_tool("--roll-back", "--into", path, "--undo-dir", self.dir / "undo")
        self.assertEqual(path.read_bytes(), before)
        shutil.rmtree(self.dir / "undo")
        path.unlink()

    def test_packs_the_drafter_cannot_join_stay_as_they_are(self):
        for pack, why in ((dict(arch="hy4flash"), "no deepseek41 pack"), (dict(table="Q4_0"), "token_embd.weight is not a"),
                          (dict(head="Q8_0"), "output.weight is not a")):
            path = self.pack(**pack)
            before = path.read_bytes()
            with self.assertRaisesRegex(SystemExit, why):
                self.run_tool("--drafter", self.dir / "drafter", "--into", path, "--undo-dir", self.dir / "undo")
            self.assertEqual(path.read_bytes(), before)
            path.unlink()


if __name__ == "__main__":
    unittest.main()
