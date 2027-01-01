#!/usr/bin/env python3
"""Unit tests for tools/convert/stq.py and tools/convert/stq_pack.py (synthetic round-trip, no GPU)."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_CONV = Path(__file__).resolve().parent
_TOOLS = _CONV.parent
for p in (str(_TOOLS), str(_CONV)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model_file import ModelFile, ModelWriter  # noqa: E402
import stq  # noqa: E402
import stq_pack as sp  # noqa: E402


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    hdr: dict = {}
    if metadata:
        hdr["__metadata__"] = metadata
    chunks: list[bytes] = []
    off = 0
    for name, arr in tensors.items():
        arr = np.ascontiguousarray(arr)
        if arr.dtype == np.uint16:
            dt = "U16"
        elif arr.dtype == np.float16:
            dt = "F16"
        elif arr.dtype == np.float32:
            dt = "F32"
        else:
            raise ValueError(arr.dtype)
        raw = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def _make_synthetic_pack_inputs(
    root: Path,
    *,
    include_engram: bool = True,
    engram_bytes: bytes = b"\xab" * 512,
    seed: int = 123,
    window: str = "16",
    groups_cfg: list[list[tuple[int, int, int]]] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    n_layers, n_expert, n_embd, n_ff = 2, 4, 256, 256
    base_path = root / "base.basalt"
    stq_lo = root / "stq_lo"
    stq_lo.mkdir(exist_ok=True)

    gguf_buf = bytearray()
    tensors_meta = {}
    base_routers = []
    base_biases = []
    for l in range(n_layers):
        rw = rng.normal(0, 1, size=(n_expert, n_embd)).astype("<f4")
        rb = rng.normal(0, 0.5, size=(n_expert,)).astype("<f4")
        base_routers.append(rw)
        base_biases.append(rb)
        for key, arr, gshape in (
            (f"blk.{l}.ffn_gate_inp.weight", rw, [n_embd, n_expert]),
            (f"blk.{l}.exp_probs_b.bias", rb, [n_expert]),
            (f"blk.{l}.exp_probs_b_vl.bias", rb * 0.5, [n_expert]),
        ):
            off = len(gguf_buf)
            raw = arr.tobytes()
            gguf_buf.extend(raw)
            tensors_meta[key] = {
                "type": "F32",
                "type_id": 0,
                "shape": gshape,
                "bytes": len(raw),
                "offset": off,
            }

    meta: dict = {
        "arch": "deepseek41",
        "name": "synthetic-base",
        "geometry": {
            "block_count": n_layers,
            "embedding_length": n_embd,
            "expert_count": n_expert,
            "expert_used_count": 2,
            "expert_feed_forward_length": n_ff,
            "expert_shared_count": 1,
        },
        "tensors": tensors_meta,
    }
    if include_engram:
        meta["engram"] = {"section": "engram", "bytes": len(engram_bytes)}

    w = ModelWriter(str(base_path))
    w.add_bytes("tokenizer/vocab.json", b'{"a":0}')
    if include_engram:
        w.add_bytes("engram", engram_bytes)
    w.add_bytes("gguf", bytes(gguf_buf))
    w.add_bytes("experts.layout", b"# experts v5\n")
    w.add_bytes("experts", b"\x00" * 64)
    w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
    w.close()

    # Permutations for STQ packs (non-identity!)
    perms_lo = [np.array([2, 0, 3, 1]), np.array([3, 2, 1, 0])]
    # L0: 2 groups (g0: 2 @ n40, g1: 2 @ n24); L1: 2 groups (g0: 1 @ n32/d26 mixed!, g1: 3 @ n24)
    if groups_cfg is None:
        groups_cfg = [
            [(2, 40, 40), (2, 24, 24)],
            [(1, 32, 26), (3, 24, 24)],
        ]
    expected_blobs: dict[tuple[int, int], bytes] = {}
    sf_meta = {"format": "stq", "codebook": "pair1", "window": window, "tile_order": "pair_major"}
    for l in range(n_layers):
        inv = np.argsort(perms_lo[l])
        write_safetensors(
            stq_lo / f"model-trunk-{l:02d}.safetensors",
            {
                f"layers.{l}.ffn.gate.weight": base_routers[l][inv],
                f"layers.{l}.ffn.gate.bias": base_biases[l][inv],
                f"layers.{l}.ffn.gate.bias_vl": (base_biases[l] * 0.5)[inv],
            },
        )
        ltens: dict[str, np.ndarray] = {}
        prefix = f"model.layers.{l}.mlp.switch_mlp"
        cursor = 0
        for gi, (cnt, ng, nd) in enumerate(groups_cfg[l]):
            g_pm = rng.integers(0, 65536, size=(cnt, n_ff // 32, n_embd // 16, 2, ng), dtype="<u2")
            u_pm = rng.integers(0, 65536, size=(cnt, n_ff // 32, n_embd // 16, 2, ng), dtype="<u2")
            d_pm = rng.integers(0, 65536, size=(cnt, n_embd // 32, n_ff // 16, 2, nd), dtype="<u2")
            sg_i = rng.normal(0, 1, size=(cnt, n_embd)).astype("<f2")
            sg_o = rng.normal(0, 1, size=(cnt, n_ff)).astype("<f2")
            su_i = rng.normal(0, 1, size=(cnt, n_embd)).astype("<f2")
            su_o = rng.normal(0, 1, size=(cnt, n_ff)).astype("<f2")
            sd_i = rng.normal(0, 1, size=(cnt, n_ff)).astype("<f2")
            sd_o = rng.normal(0, 1, size=(cnt, n_embd)).astype("<f2")
            ltens[f"{prefix}.gate_proj.g{gi}.trellis_pm"] = g_pm
            ltens[f"{prefix}.gate_proj.g{gi}.suh"] = sg_i
            ltens[f"{prefix}.gate_proj.g{gi}.svh"] = sg_o
            ltens[f"{prefix}.up_proj.g{gi}.trellis_pm"] = u_pm
            ltens[f"{prefix}.up_proj.g{gi}.suh"] = su_i
            ltens[f"{prefix}.up_proj.g{gi}.svh"] = su_o
            ltens[f"{prefix}.down_proj.g{gi}.trellis_pm"] = d_pm
            ltens[f"{prefix}.down_proj.g{gi}.suh"] = sd_i
            ltens[f"{prefix}.down_proj.g{gi}.svh"] = sd_o
            for loc in range(cnt):
                stq_e = cursor + loc
                base_e = int(np.where(perms_lo[l] == stq_e)[0][0])
                expected_blobs[(l, base_e)] = (
                    g_pm[loc].tobytes()
                    + u_pm[loc].tobytes()
                    + d_pm[loc].tobytes()
                    + sg_i[loc].tobytes()
                    + sg_o[loc].tobytes()
                    + su_i[loc].tobytes()
                    + su_o[loc].tobytes()
                    + sd_i[loc].tobytes()
                    + sd_o[loc].tobytes()
                )
            cursor += cnt
        write_safetensors(stq_lo / f"model-layer-{l:02d}.safetensors", ltens, sf_meta)

    return {
        "base_path": base_path,
        "stq_lo": stq_lo,
        "gguf_bytes": bytes(gguf_buf),
        "expected_blobs": expected_blobs,
        "n_layers": n_layers,
        "n_expert": n_expert,
        "perms_lo": perms_lo,
    }


def _write_engram_pack(
    path: Path,
    *,
    engram_bytes: bytes | None,
    engram_meta: dict | None,
    tensor_entry: tuple[str, dict] | None = None,
) -> None:
    meta: dict = {"arch": "deepseek41", "name": "engram-source", "tensors": {}}
    if engram_meta is not None:
        meta["engram"] = engram_meta
    if tensor_entry is not None:
        meta["tensors"][tensor_entry[0]] = tensor_entry[1]
    w = ModelWriter(str(path))
    if engram_bytes is not None:
        w.add_bytes("engram", engram_bytes)
    w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
    w.close()


class TestStqPack(unittest.TestCase):
    def test_pair1_type_ids_and_windows(self) -> None:
        self.assertEqual(sp.pair1_type_id(24), 192)
        self.assertEqual(sp.pair1_type_id(46), 203)
        self.assertEqual(sp.pair1_type_id(64), 212)
        self.assertEqual(sp.pair1_type_id(44, 18), 217)
        self.assertEqual(sp.pair1_type_id(46, 18), 218)
        self.assertEqual(sp.pair1_type_id(48, 18), 219)
        self.assertEqual(sp.pair1_type_id(64, 18), 227)
        for bad in (24, 42, 66):
            with self.assertRaises(ValueError):
                sp.pair1_type_id(bad, 18)
        with self.assertRaises(ValueError):
            sp.pair1_type_id(48, 17)
        for n in range(24, 65, 2):
            self.assertEqual(sp.pair1_rate_window(n, "16"), 16)
            expected = 18 if n >= 48 else 16
            self.assertEqual(sp.pair1_rate_window(n, "16+18"), expected)
        for n in range(44, 65, 2):
            self.assertEqual(sp.pair1_rate_window(n, "18"), 18)
        with self.assertRaises(ValueError):
            sp.pair1_rate_window(48, "20")

    def _write_parse_layer(self, path: Path, window: str, groups: list[tuple[int, int, int]]) -> None:
        n_embd = n_ff = 256
        tensors: dict[str, np.ndarray] = {}
        prefix = "model.layers.0.mlp.switch_mlp"
        for gi, (cnt, ng, nd) in enumerate(groups):
            tensors[f"{prefix}.gate_proj.g{gi}.trellis_pm"] = np.zeros(
                (cnt, n_ff // 32, n_embd // 16, 2, ng), dtype=np.uint16
            )
            tensors[f"{prefix}.gate_proj.g{gi}.suh"] = np.zeros((cnt, n_embd), dtype=np.float16)
            tensors[f"{prefix}.gate_proj.g{gi}.svh"] = np.zeros((cnt, n_ff), dtype=np.float16)
            tensors[f"{prefix}.up_proj.g{gi}.trellis_pm"] = np.zeros(
                (cnt, n_ff // 32, n_embd // 16, 2, ng), dtype=np.uint16
            )
            tensors[f"{prefix}.up_proj.g{gi}.suh"] = np.zeros((cnt, n_embd), dtype=np.float16)
            tensors[f"{prefix}.up_proj.g{gi}.svh"] = np.zeros((cnt, n_ff), dtype=np.float16)
            tensors[f"{prefix}.down_proj.g{gi}.trellis_pm"] = np.zeros(
                (cnt, n_embd // 32, n_ff // 16, 2, nd), dtype=np.uint16
            )
            tensors[f"{prefix}.down_proj.g{gi}.suh"] = np.zeros((cnt, n_ff), dtype=np.float16)
            tensors[f"{prefix}.down_proj.g{gi}.svh"] = np.zeros((cnt, n_embd), dtype=np.float16)
        meta = {"format": "stq", "codebook": "pair1", "window": window, "tile_order": "pair_major"}
        write_safetensors(path, tensors, meta)

    def test_parse_stq_layer_window_handling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            n_expert, n_embd, n_ff = 6, 256, 256

            p16 = root / "layer16.safetensors"
            self._write_parse_layer(p16, "16", [(2, 48, 50), (4, 40, 44)])
            gs = sp.parse_stq_layer(p16, 0, n_expert, n_embd, n_ff)
            self.assertEqual([(g.gu_window, g.d_window) for g in gs], [(16, 16), (16, 16)])

            p18 = root / "layer18.safetensors"
            self._write_parse_layer(p18, "18", [(2, 44, 48), (4, 64, 46)])
            gs = sp.parse_stq_layer(p18, 0, n_expert, n_embd, n_ff)
            self.assertEqual([(g.gu_window, g.d_window) for g in gs], [(18, 18), (18, 18)])

            pm = root / "layermixed.safetensors"
            # gate/up and down are chosen separately: n<=46 W16, n>=48 W18
            self._write_parse_layer(pm, "16+18", [(2, 46, 48), (1, 48, 46), (3, 40, 44)])
            gs = sp.parse_stq_layer(pm, 0, n_expert, n_embd, n_ff)
            self.assertEqual([(g.gu_window, g.d_window) for g in gs], [(16, 18), (18, 16), (16, 16)])

            pbad = root / "layerbad.safetensors"
            self._write_parse_layer(pbad, "17", [(4, 48, 48)])
            with self.assertRaisesRegex(ValueError, "window"):
                sp.parse_stq_layer(pbad, 0, n_expert, n_embd, n_ff)
            self._write_parse_layer(pbad, "18", [(4, 42, 48)])
            with self.assertRaisesRegex(ValueError, "W18 rate"):
                sp.parse_stq_layer(pbad, 0, n_expert, n_embd, n_ff)

    def test_stq_pack_mixed_window_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # L0: gu 46 (W16) / down 48 (W18), and 24/24 W16
            # L1: gu 48 (W18) / down 46 (W16), and 50 (W18) / down 44 (W16, mixed window uses W16 <= 46)
            groups_cfg = [
                [(2, 46, 48), (2, 24, 24)],
                [(1, 48, 46), (3, 50, 44)],
            ]
            fx = _make_synthetic_pack_inputs(root, window="16+18", groups_cfg=groups_cfg)
            out_path = root / "out.basalt"
            stats = sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, hybrid="none", verify=True)
            self.assertEqual(stats["window"], "16+18")
            omf = ModelFile(str(out_path))
            meta = json.loads(omf.read("meta"))
            self.assertEqual(meta["stq"]["window"], "16+18")
            self.assertEqual(meta["stq"]["codebook"], "pair1-w16+w18-v1")
            lay = omf.read("experts.layout").decode("utf-8").splitlines()
            all_lines = [ln for ln in lay if ln.startswith("e ")]
            self.assertTrue(all_lines)
            # Type ids: W16 = 192 + (n-24)/2 (or 213..216 below 24), W18 = 217 + (n-44)/2; packed order is base router order,
            # which is the inverse of the STQ permutation
            def expected_types(l: int, e: int) -> tuple[int, int]:
                stq_e = int(fx["perms_lo"][l][e])
                base = 0
                for cnt, ng, nd in groups_cfg[l]:
                    if base <= stq_e < base + cnt:
                        gw = 18 if ng >= 48 else 16
                        dw = 18 if nd >= 48 else 16
                        return sp.pair1_type_id(ng, gw), sp.pair1_type_id(nd, dw)
                    base += cnt
                raise AssertionError(stq_e)

            lines_by_le = {}
            for ln in all_lines:
                parts = ln.split()
                lines_by_le[(int(parts[1]), int(parts[2]))] = (int(parts[3]), int(parts[4]))
            self.assertEqual(len(lines_by_le), fx["n_layers"] * fx["n_expert"])
            for l in range(fx["n_layers"]):
                for e in range(fx["n_expert"]):
                    self.assertEqual(lines_by_le[(l, e)], expected_types(l, e))
            # experts byte stream still matches the source trellis blobs
            exp_bytes = omf.read("experts")
            cursor = 0
            for l in range(fx["n_layers"]):
                for e in range(fx["n_expert"]):
                    want = fx["expected_blobs"][(l, e)]
                    self.assertEqual(exp_bytes[cursor : cursor + len(want)], want)
                    cursor += len(want)

    def test_stq_weight_uses_f16_view(self) -> None:
        rng = np.random.default_rng(42)
        it, ot, n = 128 // 16, 128 // 16, 32
        trellis = rng.integers(0, 65536, size=(it, ot, n), dtype=np.uint16)
        suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        w = stq.weight(trellis, suh, svh, n)
        self.assertEqual(w.shape, (128, 128))
        self.assertTrue(np.all(np.isfinite(w)))
        # Without .view('<f2'), raw uint16 bits would blow norm up by ~10^4
        self.assertLess(float(np.max(np.abs(w))), 20.0)

    def test_stq_w18_codewords_and_weight(self) -> None:
        rng = np.random.default_rng(43)
        n = 48
        tile = rng.integers(0, 65536, size=(1, n), dtype=np.uint16)
        cw16 = stq.tile_codewords(tile, n, 16)
        cw18 = stq.tile_codewords(tile, n, 18)
        self.assertEqual(cw16.dtype, np.uint16)
        self.assertEqual(cw18.dtype, np.uint32)
        self.assertLessEqual(int(cw18.max()), 0x3FFFF)
        # W18 adds exactly the two older stream bits above the 16-bit window
        np.testing.assert_array_equal((cw18 & 0xFFFF).astype(np.uint16), cw16)
        w16 = stq.tile_weights(tile, n, 16)
        w18 = stq.tile_weights(tile, n, 18)
        self.assertEqual(w16.shape, (1, 256))
        self.assertEqual(w18.shape, (1, 256))
        self.assertTrue(np.all(np.isfinite(w18.view("<f2"))))
        self.assertFalse(np.array_equal(w16, w18))
        with self.assertRaises(stq.StqError):
            stq.tile_codewords(tile, n, 17)
        with self.assertRaises(stq.StqError):
            stq.tile_codewords(np.zeros((1, 42), dtype=np.uint16), 42, 18)

    def test_stq_pack_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pack_inputs(root)
            out_path = root / "out.basalt"

            stats = sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, hybrid="none", verify=True)
            self.assertGreater(stats["router_min_cos"], 0.999999)
            self.assertEqual(stats["router_max_bias_abs"], 0.0)

            omf = ModelFile(str(out_path))
            self.assertEqual(omf.read("engram"), b"\xab" * 512)
            self.assertEqual(omf.read("tokenizer/vocab.json"), b'{"a":0}')
            self.assertEqual(omf.read("gguf"), fx["gguf_bytes"])

            # Verify experts bytes match canonical base order e = 0..3 byte-for-byte
            exp_bytes = omf.read("experts")
            cursor = 0
            for l in range(fx["n_layers"]):
                for e in range(fx["n_expert"]):
                    want = fx["expected_blobs"][(l, e)]
                    got = exp_bytes[cursor : cursor + len(want)]
                    self.assertEqual(got, want, f"L{l} e{e}: packed blob mismatch")
                    cursor += len(want)
            self.assertEqual(cursor, len(exp_bytes))

            lay = omf.read("experts.layout").decode("utf-8").splitlines()
            self.assertTrue(lay[0].startswith("# experts v8:"))
            self.assertTrue(
                any(ln.startswith("e 1 ") and "196 193 196" in ln for ln in lay),
                "mixed n32/d26 expert line missing",
            )

    def test_engram_from_added_when_base_has_no_engram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pack_inputs(root, include_engram=False)
            engram_src = root / "engram_src.basalt"
            engram_payload = b"\xcd" * 256
            engram_meta = {
                "section": "engram",
                "tensor": "per_layer_token_embd.weight",
                "type": "MXFP4",
                "type_id": 39,
                "bytes": len(engram_payload),
            }
            tensor_rec = {
                "section": "engram",
                "type": "MXFP4",
                "type_id": 39,
                "shape": [256, 1],
                "bytes": len(engram_payload),
                "offset": 0,
            }
            _write_engram_pack(
                engram_src,
                engram_bytes=engram_payload,
                engram_meta=engram_meta,
                tensor_entry=("per_layer_token_embd.weight", tensor_rec),
            )
            out_path = root / "out.basalt"

            sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=engram_src, verify=True)

            omf = ModelFile(str(out_path))
            self.assertIn("engram", omf.names())
            self.assertTrue(omf.verify("engram"))
            self.assertEqual(omf.read("engram"), engram_payload)
            out_meta = json.loads(omf.read("meta"))
            self.assertEqual(out_meta["engram"], engram_meta)
            self.assertEqual(out_meta["tensors"]["per_layer_token_embd.weight"], tensor_rec)

    def test_engram_from_replaces_existing_base_engram(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pack_inputs(root, include_engram=True, engram_bytes=b"\xab" * 512)
            engram_src = root / "engram_src.basalt"
            engram_payload = b"\xef" * 256
            engram_meta = {"section": "engram", "bytes": len(engram_payload)}
            _write_engram_pack(engram_src, engram_bytes=engram_payload, engram_meta=engram_meta)
            out_path = root / "out.basalt"

            sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=engram_src, verify=True)

            omf = ModelFile(str(out_path))
            self.assertEqual(omf.names().count("engram"), 1)
            self.assertEqual(omf.read("engram"), engram_payload)
            self.assertEqual(json.loads(omf.read("meta"))["engram"], engram_meta)

    def test_engram_from_missing_section_or_meta_fails_upfront(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pack_inputs(root, include_engram=False)
            out_path = root / "out.basalt"

            with self.subTest("missing_section"):
                bad_no_sec = root / "no_engram_sec.basalt"
                _write_engram_pack(bad_no_sec, engram_bytes=None, engram_meta={"section": "engram", "bytes": 64})
                with self.assertRaisesRegex(ValueError, "missing 'engram' section"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=bad_no_sec, dry_run=True)
                with self.assertRaisesRegex(ValueError, "missing 'engram' section"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=bad_no_sec)
                self.assertFalse(out_path.exists())
                self.assertEqual(list(root.glob("*.partial")), [])

            with self.subTest("missing_meta_entry"):
                bad_no_meta = root / "no_engram_meta.basalt"
                _write_engram_pack(bad_no_meta, engram_bytes=b"\x11" * 64, engram_meta=None)
                with self.assertRaisesRegex(ValueError, "missing 'engram' metadata"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=bad_no_meta)
                self.assertFalse(out_path.exists())
                self.assertEqual(list(root.glob("*.partial")), [])

            with self.subTest("byte_size_mismatch"):
                bad_size = root / "bad_engram_size.basalt"
                _write_engram_pack(bad_size, engram_bytes=b"\x11" * 64, engram_meta={"section": "engram", "bytes": 128})
                with self.assertRaisesRegex(ValueError, "meta.engram bytes"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, engram_from=bad_size)
                self.assertFalse(out_path.exists())

    def test_match_router_rejects_nan_and_inf(self) -> None:
        rng = np.random.default_rng(7)
        n_exp, n_embd = 4, 32
        base_w = rng.normal(0, 1, size=(n_exp, n_embd)).astype("<f4")
        base_b = rng.normal(0, 0.5, size=(n_exp,)).astype("<f4")
        base_bvl = rng.normal(0, 0.5, size=(n_exp,)).astype("<f4")

        with tempfile.TemporaryDirectory() as td:
            trunk = Path(td) / "model-trunk-00.safetensors"

            def write_trunk(w: np.ndarray, b: np.ndarray, bvl: np.ndarray) -> None:
                write_safetensors(
                    trunk,
                    {
                        "layers.0.ffn.gate.weight": w,
                        "layers.0.ffn.gate.bias": b,
                        "layers.0.ffn.gate.bias_vl": bvl,
                    },
                )

            # Sanity check: finite matching inputs pass with identity permutation
            write_trunk(base_w, base_b, base_bvl)
            perm, min_cos, max_bias = sp.match_router(base_w, base_b, base_bvl, trunk, 0)
            np.testing.assert_array_equal(perm, np.arange(n_exp))
            self.assertGreater(min_cos, 0.999999)
            self.assertEqual(max_bias, 0.0)

            # Corrupting only row 0 with NaN keeps argmax([NaN, ...]) == 0 so perm stays [0, 1, 2, 3]
            # (a bijection!), which previously bypassed `min_cos < tol` / `diff > tol`.
            cases = [
                ("nan_base_w", np.nan, "base_w"),
                ("nan_stq_w", np.nan, "stq_w"),
                ("nan_base_bias", np.nan, "base_b"),
                ("nan_stq_bias", np.nan, "stq_b"),
                ("nan_base_bias_vl", np.nan, "base_bvl"),
                ("nan_stq_bias_vl", np.nan, "stq_bvl"),
                ("inf_base_w", np.inf, "base_w"),
                ("inf_stq_bias", np.inf, "stq_b"),
            ]
            for label, bad_val, target in cases:
                with self.subTest(label):
                    bw = base_w.copy()
                    sw = base_w.copy()
                    bb = base_b.copy()
                    sb = base_b.copy()
                    bbvl = base_bvl.copy()
                    sbvl = base_bvl.copy()
                    if target == "base_w":
                        bw[0, 0] = bad_val
                    elif target == "stq_w":
                        sw[0, 0] = bad_val
                    elif target == "base_b":
                        bb[0] = bad_val
                    elif target == "stq_b":
                        sb[0] = bad_val
                    elif target == "base_bvl":
                        bbvl[0] = bad_val
                    elif target == "stq_bvl":
                        sbvl[0] = bad_val
                    write_trunk(sw, sb, sbvl)
                    with self.assertRaisesRegex(ValueError, "non-finite"):
                        sp.match_router(bw, bb, bbvl, trunk, 0)

    def test_existing_out_requires_force_and_stages_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_synthetic_pack_inputs(root)
            out_path = root / "out.basalt"
            decoy_tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            decoy_tmp.write_bytes(b"unrelated-tmp")

            rc = sp.main(["--base", str(fx["base_path"]), "--stq", str(fx["stq_lo"]), "--out", str(out_path)])
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            self.assertEqual(decoy_tmp.read_bytes(), b"unrelated-tmp")
            self.assertEqual(list(root.glob("*.partial")), [])
            orig_bytes = out_path.read_bytes()

            # Refused without --force (both direct API and CLI)
            with self.assertRaisesRegex(SystemExit, "exists"):
                sp.build_pack(fx["base_path"], fx["stq_lo"], out_path)
            with self.assertRaisesRegex(SystemExit, "exists"):
                sp.main(["--base", str(fx["base_path"]), "--stq", str(fx["stq_lo"]), "--out", str(out_path)])
            self.assertEqual(out_path.read_bytes(), orig_bytes)
            self.assertEqual(list(root.glob("*.partial")), [])

            # Mid-write failure leaves existing output untouched and cleans up partial
            with mock.patch.object(sp, "read_expert_blob", side_effect=IOError("injected failure")):
                with self.assertRaisesRegex(IOError, "injected failure"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], out_path, force=True)
            self.assertEqual(out_path.read_bytes(), orig_bytes)
            self.assertEqual(list(root.glob("*.partial")), [])

            # Concurrent writer winning before publish is not clobbered when force=False
            race_out = root / "race.basalt"
            orig_read_blob = sp.read_expert_blob

            def create_dest_mid_write(*args, **kwargs):
                if not race_out.exists():
                    race_out.write_bytes(b"winner")
                return orig_read_blob(*args, **kwargs)

            with mock.patch.object(sp, "read_expert_blob", side_effect=create_dest_mid_write):
                with self.assertRaisesRegex(SystemExit, "exists"):
                    sp.build_pack(fx["base_path"], fx["stq_lo"], race_out, force=False)
            self.assertEqual(race_out.read_bytes(), b"winner")
            self.assertEqual(list(root.glob("*.partial")), [])

            # Overwritten cleanly with --force
            rc = sp.main([
                "--base", str(fx["base_path"]),
                "--stq", str(fx["stq_lo"]),
                "--out", str(out_path),
                "--name", "overwritten-stq",
                "--verify",
                "--force",
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(list(root.glob("*.partial")), [])
            omf = ModelFile(str(out_path))
            self.assertEqual(json.loads(omf.read("meta"))["name"], "overwritten-stq")
            self.assertTrue(omf.verify("experts"))

    def test_sub24_type_ids_and_decode(self) -> None:
        # Pinned legacy table digest must remain unchanged.
        self.assertEqual(stq.digest_of("pair1", stq.PAIR_N_LO, stq.PAIR_ROWS), "c089b4eb")
        # 192..212 unchanged; 213..216 appended for n = 16, 18, 20, 22.
        self.assertEqual(sp.pair1_type_id(16), 213)
        self.assertEqual(sp.pair1_type_id(18), 214)
        self.assertEqual(sp.pair1_type_id(20), 215)
        self.assertEqual(sp.pair1_type_id(22), 216)
        self.assertEqual(sp.pair1_type_id(24), 192)
        self.assertEqual(sp.pair1_type_id(64), 212)
        # Hand-computed matrix byte literals at 5120 x 2304.
        self.assertEqual(sp.pair1_matrix_bytes(5120, 2304, 16), 1474560)
        self.assertEqual(sp.pair1_matrix_bytes(5120, 2304, 18), 1658880)
        self.assertEqual(sp.pair1_matrix_bytes(5120, 2304, 22), 2027520)
        for bad in (14, 15, 17, 23, 66):
            with self.assertRaises(ValueError):
                sp.pair1_type_id(bad)

        rng = np.random.default_rng(99)
        suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
        for n in (16, 18, 20, 22):
            trellis = rng.integers(0, 65536, size=(8, 8, n), dtype=np.uint16)
            w = stq.weight(trellis, suh, svh, n)
            self.assertEqual(w.shape, (128, 128))
            self.assertTrue(np.all(np.isfinite(w)))
            self.assertLess(float(np.max(np.abs(w))), 20.0)


if __name__ == "__main__":
    unittest.main()
