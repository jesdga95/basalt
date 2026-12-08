#!/usr/bin/env python3
"""Unit tests for tools/convert/stq.py and tools/convert/stq_pack.py (synthetic round-trip, no GPU)."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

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


def test_stq_weight_uses_f16_view() -> None:
    rng = np.random.default_rng(42)
    it, ot, n = 128 // 16, 128 // 16, 32
    trellis = rng.integers(0, 65536, size=(it, ot, n), dtype=np.uint16)
    suh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
    svh = rng.normal(0, 0.1, size=(128,)).astype(np.float16)
    w = stq.weight(trellis, suh, svh, n)
    assert w.shape == (128, 128) and np.all(np.isfinite(w))
    # Without .view('<f2'), raw uint16 bits would blow norm up by ~10^4
    assert float(np.max(np.abs(w))) < 20.0, f"unexpected huge weight {np.max(np.abs(w))}"


def test_stq_pack_roundtrip() -> None:
    rng = np.random.default_rng(123)
    n_layers, n_expert, n_embd, n_ff = 2, 4, 256, 256

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_path = root / "base.basalt"
        stq_lo = root / "stq_lo"
        stq_hi = root / "stq_hi"
        out_path = root / "out.basalt"
        stq_lo.mkdir()
        stq_hi.mkdir()

        # Build synthetic base .basalt with F32 routers & biases in section 'gguf'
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

        meta = {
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
        w = ModelWriter(str(base_path))
        w.add_bytes("tokenizer/vocab.json", b'{"a":0}')
        w.add_bytes("engram", b"\xab" * 512)
        w.add_bytes("gguf", bytes(gguf_buf))
        w.add_bytes("experts.layout", b"# experts v5\n")
        w.add_bytes("experts", b"\x00" * 64)
        w.add_bytes("meta", json.dumps(meta).encode("utf-8"))
        w.close()

        # Permutations for STQ packs (non-identity!)
        perms_lo = [np.array([2, 0, 3, 1]), np.array([3, 2, 1, 0])]
        # L0: 2 groups (g0: 2 @ n40, g1: 2 @ n24); L1: 2 groups (g0: 1 @ n32/d26 mixed!, g1: 3 @ n24)
        groups_cfg = [
            [(2, 40, 40), (2, 24, 24)],
            [(1, 32, 26), (3, 24, 24)],
        ]
        expected_blobs: dict[tuple[int, int], bytes] = {}
        sf_meta = {"format": "stq", "codebook": "pair1", "window": "16", "tile_order": "pair_major"}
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

        stats = sp.build_pack(base_path, stq_lo, out_path, hybrid="none", verify=True)
        assert stats["router_min_cos"] > 0.999999
        assert stats["router_max_bias_abs"] == 0.0

        omf = ModelFile(str(out_path))
        assert omf.read("engram") == b"\xab" * 512
        assert omf.read("tokenizer/vocab.json") == b'{"a":0}'
        assert omf.read("gguf") == bytes(gguf_buf)

        # Verify experts bytes match canonical base order e = 0..3 byte-for-byte
        exp_bytes = omf.read("experts")
        cursor = 0
        for l in range(n_layers):
            for e in range(n_expert):
                want = expected_blobs[(l, e)]
                got = exp_bytes[cursor : cursor + len(want)]
                assert got == want, f"L{l} e{e}: packed blob mismatch"
                cursor += len(want)
        assert cursor == len(exp_bytes)

        lay = omf.read("experts.layout").decode("utf-8").splitlines()
        assert lay[0].startswith("# experts v8:")
        assert any(ln.startswith("e 1 ") and "196 193 196" in ln for ln in lay), "mixed n32/d26 expert line missing"


if __name__ == "__main__":
    test_stq_weight_uses_f16_view()
    test_stq_pack_roundtrip()
    print("test_stq_pack: ALL PASSED")
