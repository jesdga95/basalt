"""Tests for tools/convert/museglimmer_stq_drafter.py: a small synthetic STQ pack with a one-layer drafter gets its MLP
replaced, passes the pack verifier, keeps every other tensor's bytes, and wrong blobs are refused without leaving a file."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import museglimmer_stq_drafter as D  # noqa: E402
import verify_museglimmer_stq as V  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

E, F = 256, 384
SHAPES = {"ffn_gate": (E, F), "ffn_up": (E, F), "ffn_down": (F, E)}   # [K, rows]


def blob(K: int, rows: int, n: int, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    trellis = rng.integers(0, 65536, size=rows * K * n // 256, dtype=np.uint16).astype("<u2")
    vec = rng.uniform(0.1, 1.0, size=K + rows).astype("<f2")
    return trellis.tobytes() + vec.tobytes()


def make_pack(path: pathlib.Path) -> None:
    rng = np.random.default_rng(5)
    gguf = {"output_norm.weight": ("BF16", [E], 2 * E), "dflash.norm.weight": ("BF16", [E], 2 * E)}
    for m, (K, rows) in SHAPES.items():
        gguf[f"dflash.blk.0.{m}.weight"] = ("NVFP4_PLANES", [K, rows], K * rows // 64 * 36)
        gguf[f"dflash.blk.0.{m}.scale"] = ("F32", [1], 4)
    gguf["v.norm.weight"] = ("BF16", [E], 2 * E)
    w = ModelWriter(str(path))
    at = w.add_parts("gguf", [rng.bytes(size) for _, _, size in gguf.values()])
    tensors = {n: {"type": t, "shape": s, "bytes": b, "offset": o, "section": "gguf"} for (n, (t, s, b)), o in zip(gguf.items(), at)}
    text = blob(E, E, 24, 1)
    w.add_parts("stq", [text], V.STQ_ALIGN)
    tensors["blk.0.attn_output.weight"] = {"type": "STQ_PAIR1", "type_id": V.pair1_type_id(24), "shape": [E, E], "bytes": len(text),
                                           "offset": 0, "section": "stq", "how": "stq_pair1", "rate_n": 24}
    w.add_bytes("stq.layout", (f"# {V.STQ_FORMAT}\n# codebook={V.STQ_CODEBOOK} tile_order=pair_major hadamard={V.STQ_HAD} "
                               f"digest={V.STQ_DIGEST}\n# name type_id rows K rate_n trellis_bytes vec_bytes blob_bytes offset\n"
                               + D.layout_line("blk.0.attn_output.weight", tensors["blk.0.attn_output.weight"]) + "\n").encode())
    w.add_bytes("tokenizer/tokenizer.json", b"{}")
    w.add_bytes("meta", json.dumps({
        "arch": "museglimmer", "gguf_kv": {"museglimmer.dflash.block_count": 1}, "tensors": tensors, "drafter": {"bits": "as released"},
        "stq": {"format": V.STQ_FORMAT, "codebook": V.STQ_CODEBOOK, "codebook_digest": V.STQ_DIGEST, "tile_order": "pair_major",
                "hadamard": V.STQ_HAD, "tensors": {}}}).encode())
    w.close()


def data(path: pathlib.Path) -> tuple[dict, dict[str, bytes]]:
    mf = ModelFile(str(path))
    meta = json.loads(mf.read("meta"))
    raw = {s: mf.read(s) for s in ("gguf", "stq")}
    return meta, {n: raw[t["section"]][t["offset"]:t["offset"] + t["bytes"]] for n, t in meta["tensors"].items()}


class DrafterSpliceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        self.pack, self.out = self.dir / "p.basalt", self.dir / "o.basalt"
        make_pack(self.pack)
        self.blobs = {}
        for i, (m, (K, rows)) in enumerate(SHAPES.items()):
            self.blobs[m] = blob(K, rows, (40, 40, 48)[i], 10 + i)
            (self.dir / f"0.{m}.stq").write_bytes(self.blobs[m])

    def test_replaces_the_mlp_and_nothing_else(self):
        before = hashlib.sha256(self.pack.read_bytes()).digest()
        D.splice(str(self.pack), str(self.dir), str(self.out))
        self.assertEqual(hashlib.sha256(self.pack.read_bytes()).digest(), before)
        self.assertEqual(V.verify(self.out)["stq_tensors"], 4)
        _, old = data(self.pack)
        meta, new = data(self.out)
        for m, n in (("ffn_gate", 40), ("ffn_up", 40), ("ffn_down", 48)):
            name = f"dflash.blk.0.{m}.weight"
            self.assertEqual(meta["tensors"][name]["rate_n"], n)
            self.assertEqual(new.pop(name), self.blobs[m])
            self.assertIsNotNone(old.pop(name))
            self.assertIsNotNone(old.pop(f"dflash.blk.0.{m}.scale"))
        self.assertEqual(new, old)
        self.assertEqual(ModelFile(str(self.out)).read("tokenizer/tokenizer.json"), b"{}")

    def test_refuses_a_blob_of_another_size(self):
        (self.dir / "0.ffn_up.stq").write_bytes(self.blobs["ffn_up"][:-2])
        with self.assertRaises(V.VerifyError):
            D.splice(str(self.pack), str(self.dir), str(self.out))
        self.assertFalse(self.out.exists())

    def test_refuses_a_second_pass(self):
        D.splice(str(self.pack), str(self.dir), str(self.out))
        with self.assertRaises(V.VerifyError):
            D.splice(str(self.out), str(self.dir), str(self.dir / "again.basalt"))


if __name__ == "__main__":
    unittest.main()
