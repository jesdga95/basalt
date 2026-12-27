#!/usr/bin/env python3
"""Build a native FITQ 2.0 Muse Glimmer 1.5 .basalt pack from fitq_manifest.json safetensors + NVFP4 DFlash-2 assistant."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time
import numpy as np
import torch
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))

import checkpoint as C  # noqa: E402
import checkpoint_museglimmer as cm  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer  # noqa: E402

CODE_MAP = {
    "fq0p5":  (224, "FITQ2_0P5",    2,  4),
    "fq0p75": (225, "FITQ2_0P75",   3,  6),
    "fq1":    (226, "FITQ2_1",      4,  8),
    "fq1p25": (227, "FITQ2_1P25",   5, 10),
    "fq1p5":  (228, "FITQ2_1P5",    6, 12),
    "fq1p75": (229, "FITQ2_1P75",   7, 14),
    "fq2":    (230, "FITQ2_2",      8, 16),
    "fq2p5":  (231, "FITQ2_2P5",   10, 20),
    "fq3":    (232, "FITQ2_3",     12, 24),
    "fq3p5":  (233, "FITQ2_3P5",   14, 28),
    "fq4":    (234, "FITQ2_4",     16, 32),
    "fq4p5":  (235, "FITQ2_4P5",   18, 36),
    "fq5":    (236, "FITQ2_5",     20, 40),
    "fq5p5":  (237, "FITQ2_5P5",   22, 44),
    "fq6":    (238, "FITQ2_6",     24, 48),
    "plain8": (239, "FITQ2_PLAIN8",32, 64),
}

LAYER_PROJS = [
    ("attn_q",      "self_attn.q_proj"),
    ("attn_gate",   "self_attn.gate_proj"),
    ("attn_k",      "self_attn.k_proj"),
    ("attn_v",      "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("ffn_gate",    "mlp.gate_proj"),
    ("ffn_up",      "mlp.up_proj"),
    ("ffn_down",    "mlp.down_proj"),
]

# Exact E2M1 positive magnitudes [0..7] and midpoints for nearest-level quantization
_E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def unpack_signs_fp16(words_u32: np.ndarray, n: int) -> np.ndarray:
    w = np.ascontiguousarray(words_u32.view(np.uint32), dtype="<u4").reshape(-1)
    idx = np.arange(n, dtype=np.int64)
    bits = (w[idx >> 5] >> np.uint32(idx & 31)) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype("<f2")


def quantize_bf16_to_nvfp4_planes(w_bf16_t: torch.Tensor, pad_rows: int) -> tuple[bytes, float]:
    """Quantize BF16 [V, K] to NVFP4_PLANES [pad_rows, K] (E2M1 codes + tiled UE4M3 group-16 scales + fp32 tensor scale)."""
    V, K = w_bf16_t.shape
    assert pad_rows >= V and pad_rows % 128 == 0 and K % 64 == 0
    # Compute global scale across all rows in chunks to keep RAM modest
    amax = float(w_bf16_t.abs().max().float().item())
    gs = max(amax / (6.0 * 448.0), 1e-30)

    codes = np.zeros((pad_rows, K // 2), dtype=np.uint8)
    scales = np.zeros((pad_rows, K // 16), dtype=np.uint8)

    chunk = 8192
    # Use torch.float8_e4m3fn for exact UE4M3 (positive E4M3fn values 0..448)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        wf = w_bf16_t[r0:r1].to(torch.float32)  # [nr, K]
        nr = r1 - r0
        g = wf.view(nr, K // 16, 16)
        gmax = g.abs().amax(dim=-1)  # [nr, K//16]
        s_raw = (gmax / (6.0 * gs)).clamp(min=0.0, max=448.0)
        s_fp8 = s_raw.to(torch.float8_e4m3fn)
        s_u8 = s_fp8.view(torch.uint8).numpy()
        # Ensure positive/non-NaN UE4M3
        s_u8 = np.where((s_u8 & 0x80) != 0, 0, s_u8)
        s_u8 = np.where(s_u8 == 0x7F, 0x7E, s_u8)
        scales[r0:r1] = s_u8
        s_dec = torch.from_numpy(s_u8).view(torch.float8_e4m3fn).to(torch.float32) * gs  # [nr, K//16]
        inv = torch.where(s_dec > 0.0, 1.0 / s_dec, torch.zeros_like(s_dec))
        q = g * inv.unsqueeze(-1)  # [nr, K//16, 16]
        sign = (q < 0).to(torch.uint8) << 3
        aq = q.abs()
        # Bucketize into E2M1 indices 0..7
        mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
        mag = torch.bucketize(aq, mids).to(torch.uint8)
        nib = (sign | mag).view(nr, K // 2, 2)
        packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).numpy()
        codes[r0:r1] = packed

    tiled_sc = cm.scale_tiles(scales)
    # Sanity cosine check on first 256 rows
    e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    c0 = codes[:256]
    lo = e2m1_lut[c0 & 0xF]
    hi = e2m1_lut[c0 >> 4]
    rec = np.empty((256, K), dtype=np.float32)
    rec[:, 0::2] = lo
    rec[:, 1::2] = hi
    s0 = torch.from_numpy(scales[:256]).view(torch.float8_e4m3fn).to(torch.float32).numpy() * gs
    rec *= np.repeat(s0, 16, axis=1)
    ref = w_bf16_t[:256].to(torch.float32).numpy()
    cos = float(np.sum(rec * ref) / (np.linalg.norm(rec) * np.linalg.norm(ref) + 1e-12))
    print(f"  NVFP4 quantized [{V}->{pad_rows}, {K}]: gs={gs:.6e}, sample cos={cos:.6f}", flush=True)
    return codes.tobytes() + tiled_sc.tobytes(), float(gs)


class FitqRepo:
    def __init__(self, d: pathlib.Path):
        self.dir = d
        self.manifest = json.loads((d / "fitq_manifest.json").read_text())
        self.wmap = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self._np = {}
        self._pt = {}

    def get_np(self, key: str) -> np.ndarray:
        fn = self.wmap[key]
        h = self._np.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="numpy")
            self._np[fn] = h
        return h.get_tensor(key)

    def get_pt(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        h = self._pt.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="pt")
            self._pt[fn] = h
        return h.get_tensor(key)

    def pack_fitq2_mat(self, full_name: str, expected_N: int, expected_K: int):
        rec = self.manifest["tensors"][full_name]
        assert rec["kind"] == "packed", f"{full_name}: kind={rec['kind']}"
        assert rec["tile_order"] == "input_major", f"{full_name}: tile_order={rec['tile_order']}"
        assert rec["shape"] == [expected_N, expected_K], f"{full_name}: shape={rec['shape']} != {[expected_N, expected_K]}"
        code = rec["code"]
        tid, tname, k_x4, words_u32 = CODE_MAP[code]
        streams = self.get_np(rec["parts"]["streams"])
        assert streams.shape == (expected_K // 16, expected_N // 16, words_u32), f"{full_name}: streams {streams.shape}"
        t_bytes = np.ascontiguousarray(streams.view(np.uint32), dtype="<u4").tobytes()
        expected_tb = (expected_N * expected_K * k_x4) // 32
        assert len(t_bytes) == expected_tb
        sign_in_rec = self.manifest["tensors"][rec["sign_in"]]
        suh = unpack_signs_fp16(self.get_np(sign_in_rec["parts"]["bits"]), expected_K)
        svh = unpack_signs_fp16(self.get_np(rec["parts"]["out_signs"]), expected_N)
        srow = np.ascontiguousarray(self.get_np(rec["parts"]["s_row"]).reshape(-1), dtype="<f4")
        assert suh.size == expected_K and svh.size == expected_N and srow.size == expected_N
        blob = t_bytes + suh.tobytes() + svh.tobytes() + srow.tobytes()
        return tid, tname, [expected_K, expected_N], blob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Muse Glimmer 1.5 30B FITQ2 K6")
    args = ap.parse_args()

    t0 = time.perf_counter()
    src = pathlib.Path(args.fitq2_dir)
    out = pathlib.Path(args.out)

    ck = cm.Checkpoint(src)
    class _FitqGeo:
        def __init__(self, ck_):
            tc = ck_.text
            self.n_layers = int(tc["num_hidden_layers"])
            self.h = int(tc["hidden_size"])
            self.ff = int(tc["intermediate_size"])
            self.n_vocab = int(tc["vocab_size"])
            self.vocab_rows = cm.pad128(self.n_vocab)
            self.n_head = int(tc["num_attention_heads"])
            self.n_kv = int(tc["num_key_value_heads"])
            self.hd = int(tc["head_dim"])
            self.window = int(tc["sliding_window"])
            self.kinds = list(tc["layer_types"])
            self.thetas = [float(t) for t in tc["layer_rope_theta"]]
            self.theta = float(tc.get("rope_parameters", {}).get("rope_theta", 10000.0))
            self.eps = float(tc["rms_norm_eps"])
            self.post_eps = float(tc["post_norm_eps"])
            self.q_scale = float(tc["qk_scale_factor"])
            self.out_mult = float(tc["output_multiplier"])
            self.softcap = float(tc["final_logit_softcapping"])
            self.context = int(tc["max_position_embeddings"])
    g = _FitqGeo(ck)
    dck = cm.Checkpoint(args.drafter, single=True)
    repo = FitqRepo(src)

    # 4. Plan NVFP4 DFlash-2 drafter tensors first via D.add(shim, dck) so we get dg for model_kv
    class _ShimPlan:
        def __init__(self, ck_):
            self.ck = ck_
            self.items = []
            self.dg = None
        def add(self, name, type_name, ne, prod, how, sources):
            self.items.append((name, type_name, ne, prod, how, sources))
        def fp4(self, name, bases, K, rows, ck=None):
            sck = ck or self.ck
            R = cm.pad128(sum(rows))
            def chunks(bases=bases, rows=rows, K=K, sck=sck, R=R):
                for b, r in zip(bases, rows):
                    yield sck.raw(b + ".weight")
                if R > sum(rows):
                    yield bytes((R - sum(rows)) * (K // 2))
                sc = np.zeros((R, K // 16), np.uint8)
                at = 0
                for b, r in zip(bases, rows):
                    u = sck.raw_rows(b + ".weight_scale", 0, r, K // 16)
                    sc[at:at + r] = u
                    at += r
                yield cm.scale_tiles(sc).tobytes()
            self.add(name + ".weight", "NVFP4_PLANES", [K, R], chunks, "nvfp4_as_stored",
                     [b + s for b in bases for s in (".weight", ".weight_scale")])
            self.add(name + ".scale", "F32", [1], lambda b=bases[0], sck=sck: sck.raw(b + ".weight_scale_2"),
                     "weight_scale_2", [b + ".weight_scale_2" for b in bases])

    shim = _ShimPlan(ck)
    D.add(shim, dck)
    dg = shim.dg
    print(f"Packing Muse-Glimmer FITQ2: L={g.n_layers} E={g.h} F={g.ff} V={g.n_vocab} (pad={g.vocab_rows}) drafter_L={dg.layers}", flush=True)
    cm.V.present = lambda _: False
    kv = cm.model_kv(ck, g, args.name, dg)

    items = []
    def add_item(name, tname, tid, shape, nbytes, producer):
        items.append((name, tname, tid, [int(x) for x in shape], int(nbytes), producer))

    print("Quantizing embed_tokens.weight -> NVFP4_PLANES...", flush=True)
    emb_bytes, emb_gs = quantize_bf16_to_nvfp4_planes(repo.get_pt(cm.TEXT + "embed_tokens.weight"), g.vocab_rows)
    add_item("token_embd.weight", "NVFP4_PLANES", 45, [g.h, g.vocab_rows], len(emb_bytes), lambda b=emb_bytes: b)
    add_item("token_embd.scale", "F32", 0, [1], 4, lambda s=emb_gs: np.array([s], dtype="<f4").tobytes())

    print("Quantizing lm_head.weight -> NVFP4_PLANES...", flush=True)
    head_bytes, head_gs = quantize_bf16_to_nvfp4_planes(repo.get_pt("lm_head.weight"), g.vocab_rows)
    add_item("output.weight", "NVFP4_PLANES", 45, [g.h, g.vocab_rows], len(head_bytes), lambda b=head_bytes: b)
    add_item("output.scale", "F32", 0, [1], 4, lambda s=head_gs: np.array([s], dtype="<f4").tobytes())

    add_item("output_norm.weight", "BF16", 30, [g.h], g.h * 2, lambda: ck.raw(cm.TEXT + "norm.weight"))

    qd = g.n_head * g.hd
    kd = g.n_kv * g.hd
    proj_shapes = {
        "attn_q":      (qd, g.h),
        "attn_gate":   (qd, g.h),
        "attn_k":      (kd, g.h),
        "attn_v":      (kd, g.h),
        "attn_output": (g.h, qd),
        "ffn_gate":    (g.ff, g.h),
        "ffn_up":      (g.ff, g.h),
        "ffn_down":    (g.h, g.ff),
    }
    norm_map = [
        ("attn_norm",           "input_layernorm"),
        ("post_attention_norm", "post_attention_layernorm"),
        ("ffn_norm",            "pre_feedforward_layernorm"),
        ("post_ffw_norm",       "post_feedforward_layernorm"),
    ]
    for l in range(g.n_layers):
        lb = f"blk.{l}."
        hb = f"{cm.TEXT}layers.{l}."
        for bname, hname in LAYER_PROJS:
            N, K = proj_shapes[bname]
            full_h = f"{hb}{hname}.weight"
            rec = repo.manifest["tensors"][full_h]
            tid, tname, k_x4, words_u32 = CODE_MAP[rec["code"]]
            nb = (N * K * k_x4) // 32 + 2 * (K + N) + 4 * N
            add_item(
                f"{lb}{bname}.weight", tname, tid, [K, N], nb,
                lambda fh=full_h, n=N, k=K: repo.pack_fitq2_mat(fh, n, k)[3],
            )
        for bname, hname in norm_map:
            add_item(f"{lb}{bname}.weight", "BF16", 30, [g.h], g.h * 2, lambda k=f"{hb}{hname}.weight": ck.raw(k))

    for name, tname, ne, prod, _how, _srcs in shim.items:
        tid = cm.TYPE_ID[tname]
        nb = cm.Plan.type_bytes(tname, ne)
        add_item(name, tname, tid, ne, nb, prod)

    print(f"Total tensors planned: {len(items)} (drafter={len(shim.items)}). Writing {out}...", flush=True)
    partial, w = S.stage_pack(out)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                w.add_file(f"tokenizer/{p.name}", p)

            def _stream_part(prod):
                v = prod()
                if isinstance(v, (bytes, bytearray, memoryview)):
                    yield v
                else:
                    for ch in v:
                        yield ch

            t_gg = time.perf_counter()
            offs = w.add_parts("gguf", [MF.Stream(it[4], _stream_part(it[5])) for it in items], MF.TENSOR_ALIGN)
            print(f"Wrote gguf section in {time.perf_counter() - t_gg:.1f}s", flush=True)

            tens = {}
            for (name, tname, tid, shape, nb, _), off in zip(items, offs):
                tens[name] = {"type": tname, "type_id": tid, "shape": shape, "bytes": nb, "offset": off}

            meta = {
                "format": "basalt",
                "version": 2,
                "name": args.name,
                "arch": cm.ARCH,
                "converter": {"tool": "tools/convert/pack_fitq2_museglimmer.py"},
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache-2.0"},
                "checkpoint": {
                    "dir": src.name,
                    "config_sha256": hashlib.sha256((src / "config.json").read_bytes()).hexdigest(),
                    "drafter_dir": dck.dir.name,
                },
            }
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, True)
    print(f"DONE: {out} ({out.stat().st_size / (1<<30):.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

