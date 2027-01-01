"""FITQ 2.0 container validator, decoder, layout repacker, and blob builders (pure numpy + stdlib).

Follows FORMAT.md (FITQ 2.0, container version 2, Apache-2.0) and matches
include/basalt/kernels/cpu/fitq_cpu.hpp byte-for-byte.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct
from dataclasses import dataclass

import numpy as np

FITQ_TYPE_BASE = 240
FITQ_PLAIN8 = 255
FITQ_INT8ROW = 256
FITQ_ROW_BASE = 260
FITQ_MAT_MAGIC = 0x4651324D  # "FQ2M"
FITQ_HAD = 128

KNOWN_REQUIRED_FEATURES_V2 = frozenset({"exact_block_float"})
LEGACY_CODES_V1 = frozenset({"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"})

_FITQ_K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
_FITQ_K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)

ST_ITEMSIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4,
    "U64": 8, "I64": 8, "F16": 2, "BF16": 2, "F32": 4, "F64": 8,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
}


@dataclass(frozen=True)
class FitqCode:
    idx: int
    name: str
    family: str
    V: int
    L: int
    kS_c: int
    f_bits: int
    sc: int
    delta: int
    W: int
    centre: float
    unit_u32: int
    xor_s8: bool

    @property
    def type_id(self) -> int:
        return FITQ_TYPE_BASE + self.idx

    @property
    def row_type_id(self) -> int:
        return FITQ_ROW_BASE + self.idx


CODES_V2: dict[str, FitqCode] = {
    c.name: c for c in (
        FitqCode(0,  "fq0p5",  "V16_LIN",  16, 32,  8, 0, 1, 0,  4,   1.5, 0x3F40BFF2, False),
        FitqCode(1,  "fq0p75", "V16_TERN", 16, 32, 12, 0, 1, 0,  6,   1.0, 0x3FA43882, False),
        FitqCode(2,  "fq1",    "U4_V8",     8, 32,  8, 0, 1, 0,  8,   7.5, 0x3E56958A, False),
        FitqCode(3,  "fq1p25", "Q2",        8, 32, 10, 0, 1, 0, 10,  15.0, 0x3E18AD25, False),
        FitqCode(4,  "fq1p5",  "Q2",        8, 32, 12, 0, 1, 0, 12,  15.0, 0x3E19EED5, False),
        FitqCode(5,  "fq1p75", "Q2",        4, 32,  7, 0, 1, 0, 14,  15.0, 0x3E24ED9B, False),
        FitqCode(6,  "fq2",    "Q3",        4, 32,  8, 0, 1, 0, 16,  22.5, 0x3E004030, False),
        FitqCode(7,  "fq2p5",  "Q3",        4, 32, 10, 0, 1, 0, 20,  22.5, 0x3E05617A, False),
        FitqCode(8,  "fq3",    "Q2",        4, 32,  8, 1, 1, 8, 24,  19.0, 0x3E18A01C, False),
        FitqCode(9,  "fq3p5",  "Q2",        4, 24,  6, 2, 1, 4, 28,  21.0, 0x3E14F4B8, False),
        FitqCode(10, "fq4",    "Q3",        4, 32,  8, 2, 1, 4, 32,  28.5, 0x3DF62ACF, False),
        FitqCode(11, "fq4p5",  "Q3",        4, 32, 10, 2, 1, 4, 36,  28.5, 0x3DFCE181, False),
        FitqCode(12, "fq5",    "Q3",        4, 32,  8, 3, 4, 7, 40, 114.5, 0x3D073D59, True),
        FitqCode(13, "fq5p5",  "Q3",        4, 24,  6, 4, 3, 4, 44,  97.5, 0x3D1DDC2B, True),
        FitqCode(14, "fq6",    "Q4",        4, 32,  8, 4, 3, 4, 48, 120.0, 0x3D116618, True),
    )
}


class FitqError(ValueError):
    """Raised when a FITQ 2.0 checkpoint violates FORMAT.md."""


def align16(n: int) -> int:
    return (n + 15) & ~15


def sign_bytes_aligned(n: int) -> int:
    return align16(((n + 31) // 32) * 4)


def ring_word_counts(ns: int, c: FitqCode) -> tuple[int, int]:
    wc = (ns * c.kS_c + 31) // 32
    if c.f_bits == 0:
        return wc, 0
    if c.f_bits == 1:
        return wc, (ns + 7) // 8
    if c.f_bits == 2:
        return wc, ns // 4
    if c.f_bits == 3:
        return wc, (3 * ns + 7) // 8
    if c.f_bits == 4:
        return wc, ns // 2
    raise FitqError(f"unsupported f_bits={c.f_bits}")


def check_ring_pad_bits(words: np.ndarray, nvals: int, c: FitqCode) -> None:
    if nvals <= 0 or nvals > 256 or (nvals % 32) != 0:
        raise FitqError(f"{c.name}: invalid ring width {nvals}")
    if c.V == 16 and (nvals % 64) != 0:
        raise FitqError(f"{c.name}: V=16 ring width {nvals} must be a multiple of 64")
    ns = nvals // c.V
    if ns * c.kS_c < c.L or (ns % 4) != 0:
        raise FitqError(f"{c.name}: invalid ring step count {ns}")
    wc, wf = ring_word_counts(ns, c)
    if words.shape[-1] != wc + wf:
        raise FitqError(f"{c.name}: expected {wc + wf} words, got {words.shape[-1]}")
    cpad = 32 * wc - ns * c.kS_c
    if cpad > 0 and np.any(words[..., wc - 1] & np.uint32((1 << cpad) - 1)):
        raise FitqError(f"{c.name}: non-zero coarse pad bits")
    if c.f_bits == 1 and (ns % 8) == 4 and np.any(words[..., wc + wf - 1] & np.uint32(0xF0F0F0F0)):
        raise FitqError(f"{c.name}: non-zero f_bits=1 tail pad bits")
    if c.f_bits == 3 and (ns % 8) == 4:
        if np.any((words[..., wc + wf - 2] | words[..., wc + wf - 1]) & np.uint32(0xC0C0C0C0)):
            raise FitqError(f"{c.name}: non-zero f_bits=3 tail pad bits")


def _extract_windows(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(np.uint64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << np.uint64(32)) | wext[:, j + 1]
        mask = np.uint64((1 << L) - 1) if L < 32 else np.uint64(0xFFFFFFFF)
        return ((comb >> np.uint64(64 - off - L)) & mask).astype(np.uint32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = np.uint64(1) << np.arange(L - 1, -1, -1, dtype=np.uint64)
    return (bits[:, pos].astype(np.uint64) * weights).sum(axis=-1, dtype=np.uint64).astype(np.uint32)


def _extract_fine(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 1:
        return (wf[:, t >> 3] >> np.uint32(t & 7)) & np.uint32(0x01010101)
    if f_bits == 2:
        return (wf[:, t >> 2] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> np.uint32(4 * (t & 1))) & np.uint32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=np.uint32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:
                out[:, ti] = wf[:, 3 * g] & np.uint32(0x07070707)
            elif s == 1:
                out[:, ti] = (wf[:, 3 * g] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 2:
                out[:, ti] = wf[:, 3 * g + 1] & np.uint32(0x07070707)
            elif s == 3:
                out[:, ti] = (wf[:, 3 * g + 1] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 4:
                out[:, ti] = wf[:, 3 * g + 2] & np.uint32(0x07070707)
            elif s == 5:
                out[:, ti] = (wf[:, 3 * g + 2] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 6:
                out[:, ti] = ((wf[:, 3 * g] >> np.uint32(6)) & np.uint32(0x03030303)) | (
                    (wf[:, 3 * g + 1] >> np.uint32(4)) & np.uint32(0x04040404))
            else:
                out[:, ti] = ((wf[:, 3 * g + 1] >> np.uint32(7)) & np.uint32(0x01010101)) | (
                    (wf[:, 3 * g + 2] >> np.uint32(5)) & np.uint32(0x06060606))
        return out
    raise FitqError(f"unsupported f_bits={f_bits}")


def decode_rings_256(words: np.ndarray, c: FitqCode) -> np.ndarray:
    """Decode n circular/split 256-value rings [n, W] u32 -> q [n, 256] u8."""
    words = np.ascontiguousarray(words, dtype=np.uint32)
    n, nw = words.shape
    if nw != c.W:
        raise FitqError(f"{c.name}: expected W={c.W}, got {nw}")
    ns = 256 // c.V
    wc, _ = ring_word_counts(ns, c)
    t = np.arange(ns, dtype=np.int64)
    state = _extract_windows(words[:, :wc], ns, c.kS_c, c.L)
    fine = _extract_fine(words[:, wc:], ns, c.f_bits) if c.f_bits > 0 else None
    q = np.empty((n, ns, c.V), dtype=np.uint8)
    with np.errstate(over="ignore"):
        A = state * _FITQ_K0[t & 3]
        B = state * _FITQ_K1[t & 3]
        for qi in range(c.V // 4):
            if c.family == "V16_LIN":
                cw = (A >> np.uint32(2 * qi)) & np.uint32(0x03030303)
            elif c.family == "V16_TERN":
                S = A - ((A >> np.uint32(1)) & np.uint32(0x55555555))
                cw = (S >> np.uint32(2 * qi)) & np.uint32(0x03030303)
            elif c.family == "U4_V8":
                cw = (A & np.uint32(0x0F0F0F0F)) if qi == 0 else ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
            elif c.family == "Q2":
                X = A if qi == 0 else B
                cw = X - np.uint32(15) * ((X >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
            elif c.family == "Q3":
                cw = (A - np.uint32(15) * ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))) + (B & np.uint32(0x0F0F0F0F))
            elif c.family == "Q4":
                cw = (A - np.uint32(15) * ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))) + (
                    B - np.uint32(15) * ((B >> np.uint32(4)) & np.uint32(0x0F0F0F0F)))
            else:
                raise FitqError(f"unsupported family {c.family}")
            for e in range(4):
                v = 4 * qi + e
                cv = (cw >> np.uint32(8 * e)) & np.uint32(255)
                if fine is not None:
                    fv = (fine >> np.uint32(8 * e)) & np.uint32(255)
                    q[:, :, v] = (np.uint32(c.sc) * cv + np.uint32(c.delta) * fv).astype(np.uint8)
                else:
                    q[:, :, v] = cv.astype(np.uint8)
    return q.reshape(n, 256)


def _fwht_f64(x: np.ndarray, b: int) -> np.ndarray:
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def sign_bits_u8(words: np.ndarray, n: int) -> np.ndarray:
    i = np.arange(n)
    return ((words[i // 32] >> np.uint32(i % 32)) & np.uint32(1)).astype(np.uint8)


def unrotate_f64(wt: np.ndarray, sig_in_words: np.ndarray | None, rot_in: int,
                 sig_out_words: np.ndarray | None, rot_out: int) -> np.ndarray:
    """FORMAT.md §1.3: W = diag(s_out) H_{rot_out} W_tilde H_{rot_in} diag(s_in) in FP64 -> FP32."""
    n_out, n_in = wt.shape
    x = wt.astype(np.float64)
    if rot_in > 1:
        assert sig_in_words is not None
        x = _fwht_f64(x, rot_in)
        s_in = np.where(sign_bits_u8(sig_in_words, n_in), -1.0, 1.0)
        x *= s_in[None, :]
    if rot_out > 1:
        assert sig_out_words is not None
        x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), rot_out).T)
        s_out = np.where(sign_bits_u8(sig_out_words, n_out), -1.0, 1.0)
        x *= s_out[:, None]
    return x.astype(np.float32)


def decode_packed_to_bf16(streams_im: np.ndarray, s_row: np.ndarray, c: FitqCode, unit: float,
                          sig_in: np.ndarray | None, rot_in: int,
                          sig_out: np.ndarray | None, rot_out: int) -> np.ndarray:
    """Decode input-major [K/16, N/16, W] packed tensor in FP64 -> round once to BF16 u16 [N, K]."""
    n_out, n_in = int(s_row.shape[0]), int(streams_im.shape[0]) * 16
    tiles_om = np.ascontiguousarray(streams_im.transpose(1, 0, 2)).reshape(-1, c.W)
    check_ring_pad_bits(tiles_om, 256, c)
    q = decode_rings_256(tiles_om, c)
    wt = q.reshape(n_out // 16, n_in // 16, 16, 16).transpose(0, 2, 1, 3).reshape(n_out, n_in)
    w_tilde = ((wt.astype(np.float32) - np.float32(c.centre)) * np.float32(unit)) * s_row[:, None]
    w_f32 = unrotate_f64(w_tilde, sig_in, rot_in, sig_out, rot_out)
    return _f32_to_bf16_rn(w_f32)


def decode_plain8_to_bf16(u8: np.ndarray, s_row: np.ndarray,
                          sig_in: np.ndarray | None, rot_in: int,
                          sig_out: np.ndarray | None, rot_out: int) -> np.ndarray:
    """Decode plain8 [N, K] u8 tensor in FP64 -> round once to BF16 u16 [N, K]."""
    w_tilde = s_row[:, None] * (u8.astype(np.float32) - np.float32(128.0))
    w_f32 = unrotate_f64(w_tilde, sig_in, rot_in, sig_out, rot_out)
    return _f32_to_bf16_rn(w_f32)


def _f32_to_bf16_rn(x: np.ndarray) -> np.ndarray:
    if not np.isfinite(x).all():
        raise FitqError("non-finite value while converting decoded weight to BF16")
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + rounding) >> np.uint32(16)).astype("<u2")


def transpose_streams_output_major(streams_im: np.ndarray, n_out: int, n_in: int, W: int) -> np.ndarray:
    """[K/16, N/16, W] input-major -> [N/16, K/16, W] output-major contiguous U32."""
    expected = (n_in // 16, n_out // 16, W)
    if streams_im.shape != expected:
        raise FitqError(f"streams shape {streams_im.shape} != expected {expected}")
    return np.ascontiguousarray(streams_im.transpose(1, 0, 2), dtype="<u4")


def _pad16(b: bytes) -> bytes:
    rem = len(b) & 15
    return b if rem == 0 else b + b"\x00" * (16 - rem)


def _check_srow_f32(s_row: np.ndarray, n_out: int, label: str) -> None:
    if s_row.dtype != np.float32 or s_row.shape != (n_out,):
        raise FitqError(f"{label}: s_row must be F32 [{n_out}], got {s_row.dtype} {s_row.shape}")
    if not np.isfinite(s_row).all() or np.any(np.abs(s_row) < np.float32(2.0 ** -126)):
        raise FitqError(f"{label}: s_row contains non-finite or subnormal/zero value")


def _check_signs(sig: np.ndarray, n: int, label: str) -> None:
    nw = (n + 31) // 32
    if sig.shape != (nw,):
        raise FitqError(f"{label}: signs shape {sig.shape} != ({nw},)")
    rem = n & 31
    if rem and (int(sig[-1]) >> rem) != 0:
        raise FitqError(f"{label}: non-zero unused high sign bits")


def pack_dense_blob(type_id: int, w_bytes: bytes, s_row: np.ndarray, unit: float,
                    rot_in: int, rot_out: int, sign_in: np.ndarray | None,
                    sign_out: np.ndarray | None, n_out: int, n_in: int,
                    groups: int = 1, label: str = "") -> bytes:
    """Pack a dense FITQ2 matrix blob matching FitqMatHeader in fitq_cpu.hpp."""
    _check_srow_f32(s_row, n_out, label)
    if n_in % 16 != 0 or n_out % 16 != 0:
        raise FitqError(f"{label}: shape [{n_out}, {n_in}] not multiple of 16")
    unit_bits = struct.unpack("<I", struct.pack("<f", float(unit)))[0]
    hdr = struct.pack("<IHHIIIIII", FITQ_MAT_MAGIC, rot_in, rot_out, unit_bits, groups, n_out, n_in, 0, 0)
    parts = [hdr, _pad16(w_bytes), _pad16(np.ascontiguousarray(s_row, "<f4").tobytes())]
    if rot_in > 1:
        if sign_in is None:
            raise FitqError(f"{label}: missing sign_in for rot_in={rot_in}")
        _check_signs(sign_in, n_in, label + ".sign_in")
        parts.append(_pad16(np.ascontiguousarray(sign_in, "<u4").tobytes()))
    if rot_out > 1:
        if sign_out is None:
            raise FitqError(f"{label}: missing sign_out for rot_out={rot_out}")
        _check_signs(sign_out, n_out, label + ".sign_out")
        parts.append(_pad16(np.ascontiguousarray(sign_out, "<u4").tobytes()))
    return b"".join(parts)


def pack_expert_blob(gu_om: np.ndarray, dn_om: np.ndarray, gu_srow: np.ndarray, dn_srow: np.ndarray,
                     gu_sin: np.ndarray, gu_sout: np.ndarray, dn_sin: np.ndarray, dn_sout: np.ndarray,
                     unit_gu: float, unit_d: float, n_embd: int, n_ff: int, label: str = "") -> bytes:
    """Pack a single FITQ2 routed expert blob matching fitq_expert_blob_bytes in fitq_cpu.hpp."""
    _check_srow_f32(gu_srow, 2 * n_ff, label + ".gu")
    _check_srow_f32(dn_srow, n_embd, label + ".dn")
    _check_signs(gu_sin, n_embd, label + ".gu_sin")
    _check_signs(gu_sout, 2 * n_ff, label + ".gu_sout")
    _check_signs(dn_sin, n_ff, label + ".dn_sin")
    _check_signs(dn_sout, n_embd, label + ".dn_sout")
    units = struct.pack("<ffff", float(unit_gu), float(unit_d), 0.0, 0.0)
    return b"".join([
        np.ascontiguousarray(gu_om, "<u4").tobytes(),
        np.ascontiguousarray(dn_om, "<u4").tobytes(),
        _pad16(np.ascontiguousarray(gu_srow, "<f4").tobytes()),
        _pad16(np.ascontiguousarray(dn_srow, "<f4").tobytes()),
        _pad16(np.ascontiguousarray(gu_sin, "<u4").tobytes()),
        _pad16(np.ascontiguousarray(gu_sout, "<u4").tobytes()),
        _pad16(np.ascontiguousarray(dn_sin, "<u4").tobytes()),
        _pad16(np.ascontiguousarray(dn_sout, "<u4").tobytes()),
        units,
    ])


def pack_int8row(u8: np.ndarray, scale_f16: np.ndarray) -> bytes:
    """Pack int8row [R, d] u8 + [R] f16 -> row-interleaved [F16 scale | U8[d]] bytes."""
    r, d = u8.shape
    if scale_f16.shape != (r,):
        raise FitqError(f"int8row scale shape {scale_f16.shape} != ({r},)")
    out = np.empty((r, 2 + d), dtype=np.uint8)
    out[:, :2] = np.ascontiguousarray(scale_f16, "<u2").view(np.uint8).reshape(r, 2)
    out[:, 2:] = np.ascontiguousarray(u8, np.uint8)
    return out.tobytes()


def pack_packedrow(streams: np.ndarray, scale_f16: np.ndarray, c: FitqCode) -> bytes:
    """Pack packedrow [R, W] u32 + [R] f16 -> row-interleaved [F16 scale | u32[W]] bytes."""
    r, w = streams.shape
    if w != c.W or scale_f16.shape != (r,):
        raise FitqError(f"packedrow shape mismatch: streams={streams.shape}, scale={scale_f16.shape}, W={c.W}")
    out = np.empty((r, 2 + 4 * w), dtype=np.uint8)
    out[:, :2] = np.ascontiguousarray(scale_f16, "<u2").view(np.uint8).reshape(r, 2)
    out[:, 2:] = np.ascontiguousarray(streams, "<u4").view(np.uint8).reshape(r, 4 * w)
    return out.tobytes()


# ---------------------------------------------------------------- manifest & integrity validation

def canonical_json_ascii(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def logical_weights_sha256_v2(tensor_sha256: dict, tensors: dict) -> str:
    """FORMAT.md §1.2 normative float-free v2 weights_sha256."""
    logical = {}
    for name, rec in tensors.items():
        ent = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isfinite(fv):
                    raise FitqError(f"{name}: non-finite unit {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical[name] = ent
    return hashlib.sha256(canonical_json_ascii({"tensor_sha256": tensor_sha256, "tensors": logical})).hexdigest()


def verify_manifest_v2(raw: bytes, *, allow_partial: bool = False, allow_trim: bool = False) -> dict:
    """Validate FITQ 2.0 manifest structure, signature, weights_sha256, codes, and required_features."""
    try:
        m = json.loads(raw.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FitqError(f"fitq_manifest.json is not valid ASCII JSON: {e}") from e
    if m.get("format") != "FITQ" or m.get("version") != 2 or m.get("tile_order") != "input_major":
        raise FitqError(f"unsupported FITQ manifest header: format={m.get('format')!r} "
                        f"version={m.get('version')!r} tile_order={m.get('tile_order')!r}")
    meta = m.get("meta")
    tensors = m.get("tensors")
    if not isinstance(meta, dict) or not isinstance(tensors, dict):
        raise FitqError("fitq_manifest.json lacks meta or tensors object")
    if "sizes" in meta or "stats" in meta:
        raise FitqError("forbidden meta key 'sizes' or 'stats' in FITQ 2.0 manifest")
    names = meta.get("names")
    if not isinstance(names, dict) or set(names.keys()) != {"embedding", "experts", "head", "layers"}:
        raise FitqError("meta.names must hold exact keys {embedding, experts, head, layers}")
    if not allow_partial and meta.get("partial") is not None:
        raise FitqError(f"refusing partial FITQ checkpoint: meta.partial={meta.get('partial')!r}")
    if not allow_trim and meta.get("trim") is not None:
        raise FitqError(f"refusing trimmed FITQ checkpoint: meta.trim={meta.get('trim')!r}")
    req = meta.get("required_features") or []
    unknown = sorted(set(req) - KNOWN_REQUIRED_FEATURES_V2)
    if unknown:
        raise FitqError(f"unsupported FITQ required_features: {unknown}")
    a8 = meta.get("a8_block_size", 128)
    if a8 is not None and (not isinstance(a8, int) or isinstance(a8, bool) or a8 < 16 or (a8 & (a8 - 1)) != 0):
        raise FitqError(f"invalid meta.a8_block_size: {a8!r}")
    # signature check
    sig = meta.get("signature")
    if isinstance(sig, str) and len(sig) == 64:
        needle = f'"signature":"{sig}"'.encode("ascii")
        repl = (f'"signature":"{"0" * 64}"').encode("ascii")
        if raw.count(needle) != 1:
            raise FitqError("cannot locate unique meta.signature in manifest bytes")
        want_sig = hashlib.sha256(raw.replace(needle, repl, 1)).hexdigest()
        if want_sig != sig:
            raise FitqError(f"meta.signature mismatch: got {want_sig}, stored {sig}")
    else:
        raise FitqError("missing or malformed meta.signature")
    # weights_sha256 check
    tsha = meta.get("tensor_sha256")
    wsha = meta.get("weights_sha256")
    if not isinstance(tsha, dict) or not isinstance(wsha, str) or len(wsha) != 64:
        raise FitqError("missing meta.tensor_sha256 or meta.weights_sha256")
    got_wsha = logical_weights_sha256_v2(tsha, tensors)
    if got_wsha != wsha:
        raise FitqError(f"meta.weights_sha256 mismatch: got {got_wsha}, stored {wsha}")
    # per-tensor code validation (refuse legacy v1 codes unconditionally)
    for name, rec in tensors.items():
        kind = rec.get("kind")
        if kind not in ("packed", "plain8", "int8row", "packedrow", "exact", "signs"):
            raise FitqError(f"{name}: unsupported kind {kind!r}")
        if kind in ("packed", "packedrow"):
            code = rec.get("code")
            if code in LEGACY_CODES_V1:
                raise FitqError(f"{name}: legacy FITQ 1.0 code {code!r} is illegal in container version 2")
            if code not in CODES_V2:
                raise FitqError(f"{name}: unknown FITQ 2.0 code {code!r}")
            if kind == "packed" and rec.get("tile_order") != "input_major":
                raise FitqError(f"{name}: expected tile_order='input_major'")
    return m


def load_manifest_v2(folder: pathlib.Path, **kwargs) -> dict:
    p = folder / "fitq_manifest.json"
    if not p.is_file():
        raise FitqError(f"{p} not found")
    return verify_manifest_v2(p.read_bytes(), **kwargs)
