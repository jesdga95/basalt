"""The numeric codecs: Q2_0, Q8_0, IQ4_NL and Q6_K quantizers and the FP8 E4M3 table."""
from __future__ import annotations

import sys

import numpy as np


_Q2_0_FACTORS = np.linspace(0.5, 1.0, 17, dtype=np.float32)


def q2_0(x: np.ndarray) -> np.ndarray:
    """Float32 values in blocks of 64 -> Q2_0 blocks (fp16 d, 16 bytes of 2-bit codes, code = q + 1, four per byte).
        The block scale minimizes squared error over {-1, 0, 1, 2} x d (the ggml reference uses d = max|w| and never the +2 level)."""
    x = np.asarray(x, dtype=np.float32).reshape(-1, 64)
    nb = x.shape[0]
    if nb == 0:
        return np.empty(0, dtype=np.uint8)
    out = np.empty((nb, 18), dtype=np.uint8)
    step = min(nb, 2048)
    buf = np.empty((step, 64), dtype=np.float32)
    d_buf = np.empty((step, 1), dtype=np.float32)
    err_buf = np.empty((step, 1), dtype=np.float32)
    zero, one, lo, hi = np.float32(0.0), np.float32(1.0), np.float32(-1.0), np.float32(2.0)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        xc, bc, dc, ec = x[i:j], buf[:n], d_buf[:n], err_buf[:n]
        np.abs(xc, out=bc)
        amax = bc.max(axis=1, keepdims=True)
        best_err = np.full((n, 1), np.inf, dtype=np.float32)
        best_d = np.zeros_like(amax)
        for f in _Q2_0_FACTORS:                                  # scale search range: amax/2 .. amax
            np.multiply(amax, f, out=dc)
            inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
            np.multiply(xc, inv, out=bc)
            np.rint(bc, out=bc)
            np.clip(bc, lo, hi, out=bc)
            np.multiply(bc, dc, out=bc)
            np.subtract(bc, xc, out=bc)
            np.square(bc, out=bc)
            bc.sum(axis=1, keepdims=True, out=ec)
            better = ec < best_err
            np.copyto(best_err, ec, where=better)
            np.copyto(best_d, dc, where=better)
        d16 = best_d.astype(np.float16)
        dc[:] = d16.astype(np.float32)                           # quantize against the stored (fp16) scale
        inv = np.where(dc > zero, one / np.where(dc > zero, dc, one), zero)
        np.multiply(xc, inv, out=bc)
        np.rint(bc, out=bc)
        np.clip(bc, lo, hi, out=bc)
        np.add(bc, one, out=bc)
        c = bc.astype(np.uint8).reshape(n, 16, 4)
        out[i:j, :2] = d16.view(np.uint8).reshape(n, 2)
        out[i:j, 2:] = c[:, :, 0] | (c[:, :, 1] << np.uint8(2)) | (c[:, :, 2] << np.uint8(4)) | (c[:, :, 3] << np.uint8(6))
    return out.reshape(-1)


def q8_0(x: np.ndarray) -> bytes:
    """ggml's reference rounding over rows of a float32 array: blocks of 32, fp16 d = amax / 127."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 34), dtype=np.uint8)
    out_d16 = out[:, :2].view(np.float16)[:, 0]
    out_i8 = out[:, 2:].view(np.int8)
    step = min(nb, 1024)
    v = np.empty((step, 32), dtype=np.float32)
    a = np.empty((step, 32), dtype=np.float32)
    d_b = np.empty(step, dtype=np.float32)
    inv_b = np.empty(step, dtype=np.float32)
    v_u = v.view(np.uint32)
    a_u = a.view(np.uint32)
    d_u = d_b.view(np.uint32)
    zero, one, c127 = np.float32(0.0), np.float32(1.0), np.float32(127.0)
    sign_mask = np.uint32(0x80000000)
    half_bits = np.uint32(0x3F000000)
    for i in range(0, nb, step):
        j = min(i + step, nb)
        n = j - i
        bc = b[i:j]
        vc, ac = v[:n], a[:n]
        vuc, auc = v_u[:n], a_u[:n]
        d, du, inv = d_b[:n], d_u[:n], inv_b[:n]
        # IEEE-754 non-negative float32 bit patterns share uint32 order, including inf and NaN
        np.abs(bc, out=ac)
        auc.max(axis=1, out=du)
        d /= c127
        nz = d > zero
        if nz.all():
            np.divide(one, d, out=inv)
        else:
            inv.fill(0.0)
            np.divide(one, d, out=inv, where=nz)
        np.multiply(bc, inv[:, None], out=vc)
        # round half away from zero via trunc(v + copysign(0.5, v)) directly into int8
        np.bitwise_and(vuc, sign_mask, out=auc)
        np.bitwise_or(auc, half_bits, out=auc)
        vc += ac
        np.copyto(out_d16[i:j], d, casting="unsafe")
        np.copyto(out_i8[i:j], vc, casting="unsafe")
    return out.tobytes()


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    if sys.byteorder == "little" and isinstance(u16, np.ndarray) and u16.size >= 131072 and u16.dtype == np.uint16:
        out = np.zeros(u16.shape, dtype=np.uint32)
        out.view(np.uint16)[..., 1::2] = u16
        return out.view(np.float32)
    out = u16.astype(np.uint32)
    out <<= np.uint32(16)
    return out.view(np.float32)



def _build_fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    b = np.arange(256)
    sign = np.where(b >> 7, -1.0, 1.0)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))
    v = np.where((e == 15) & (m == 7), np.nan, v)
    return (sign * v).astype(np.float32)


_FP8_E4M3_TABLE = _build_fp8_e4m3_table()


def fp8_e4m3_table() -> np.ndarray:
    """All 256 E4M3 (finite-only, bias 7) codes as float32; the two NaN codes are NaN."""
    return _FP8_E4M3_TABLE.copy()


# The IQ4_NL codebook: ggml's 16 fp4 values, one signed fp16 scale per 32 values (see iq4_nl).
IQ4_NL_TABLE = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
_IQ4_NL_MID = (IQ4_NL_TABLE[:-1] + IQ4_NL_TABLE[1:]) * np.float32(0.5)
# Every midpoint is an exact half-integer, so floor(2 * v) partitions the codebook exactly.
# Rotated so negative floor values index directly from the end of the table.
_IQ4_NL_HALF_BOUND = 270
_IQ4_NL_HALF_LUT = np.roll(
    np.searchsorted(
        _IQ4_NL_MID,
        np.arange(-_IQ4_NL_HALF_BOUND, _IQ4_NL_HALF_BOUND + 1, dtype=np.float32) * np.float32(0.5),
        side="right",
    ).astype(np.uint8),
    -_IQ4_NL_HALF_BOUND,
)
_IQ4_NL_HALF_VALS = IQ4_NL_TABLE[_IQ4_NL_HALF_LUT]
# the inverse-scale lanes iq4_nl tries: lane 0 maps the block's largest-magnitude value to +127 (clipped to +113 when
# it is positive), lanes 1..15 map it to -134..-120, past and onto the -127 end of the codebook
_IQ4_NL_LANES = np.concatenate([[127.0], np.arange(-134, -119)]).astype(np.float32)
def iq4_nl(x: np.ndarray, chunk: int = 1024) -> bytes:
    """float32 values (a multiple of 32) -> IQ4_NL blocks of 18 bytes (ggml block_iq4_nl: fp16 d, then 16 bytes of
    nibbles low-first). Per block of 32: each of 16 inverse scales (_IQ4_NL_LANES over the signed largest-magnitude
    value) picks the nearest codebook entries, a least-squares fit weighted by x^2 gives each its scale, the lane of
    least weighted error wins, and the codes are picked again against its scale. The scale is signed, so the -127 end
    of the codebook serves a block whose largest value is positive. Adapted from ggml's quantize_iq4_nl without
    importance weights (quantize_row_iq4_nl_impl, ntry 7; ggml-quants.c, MIT, Copyright (c) 2023-2026 The ggml
    authors). Bounded to `chunk` blocks at a time, streaming each of the 32 block positions in order."""
    b = np.asarray(x, dtype=np.float32).reshape(-1, 32)
    nb = b.shape[0]
    if nb == 0:
        return b""
    out = np.empty((nb, 18), np.uint8)
    step = min(chunk, nb)
    rows = np.arange(step)
    idt_buf = np.empty((16, step), np.float32)
    v_buf = np.empty((16, step), np.float32)
    wq_buf = np.empty((16, step), np.float32)
    tmp_buf = np.empty((16, step), np.float32)
    idx_buf = np.empty((16, step), np.intp)
    sqx_buf = np.empty((16, step), np.float32)
    sq2_buf = np.empty((16, step), np.float32)
    blk_t_buf = np.empty((32, step), np.float32)
    blk2_t_buf = np.empty((32, step), np.float32)
    cv_buf = np.empty((step, 32), np.float32)
    cidx_buf = np.empty((step, 32), np.intp)
    c0, c1, c2 = np.float32(0.0), np.float32(1.0), np.float32(2.0)
    c_eps = np.float32(1e-15)
    c_hi, c_lo = np.float32(_IQ4_NL_HALF_BOUND), np.float32(-_IQ4_NL_HALF_BOUND)
    c101, cm116 = np.float32(101.0), np.float32(-116.0)
    u4 = np.uint8(4)
    q0_val = IQ4_NL_TABLE[0]
    lanes1 = _IQ4_NL_LANES[1:, None]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, nb, step):
            blk = b[i:i + step]
            n = blk.shape[0]
            if n == step:
                idt, v, wq, tmp, idx = idt_buf, v_buf, wq_buf, tmp_buf, idx_buf
                sqx, sq2, blk_t, blk2_t = sqx_buf, sq2_buf, blk_t_buf, blk2_t_buf
            else:
                idt = idt_buf.reshape(-1)[:16 * n].reshape(16, n)
                v = v_buf.reshape(-1)[:16 * n].reshape(16, n)
                wq = wq_buf.reshape(-1)[:16 * n].reshape(16, n)
                tmp = tmp_buf.reshape(-1)[:16 * n].reshape(16, n)
                idx = idx_buf.reshape(-1)[:16 * n].reshape(16, n)
                sqx = sqx_buf.reshape(-1)[:16 * n].reshape(16, n)
                sq2 = sq2_buf.reshape(-1)[:16 * n].reshape(16, n)
                blk_t = blk_t_buf.reshape(-1)[:32 * n].reshape(32, n)
                blk2_t = blk2_t_buf.reshape(-1)[:32 * n].reshape(32, n)
            blk_t[:] = blk.T
            np.abs(blk, out=cv_buf[:n])
            mx = blk[rows[:n], cv_buf[:n].argmax(axis=1)]                 # the first value of the largest magnitude
            all_finite = bool(np.isfinite(mx).all())
            live = np.abs(mx) >= c_eps
            safe = np.where(live, mx, c1)
            idt[0] = c1 / (-safe / q0_val)
            idt[1:] = lanes1 / safe[None, :]
            np.multiply(idt, c2, out=idt)                                 # scaling by 2 is exact for normal floats
            np.multiply(blk_t, blk_t, out=blk2_t)
            # summed in order over the 32 values, as ggml does, so the lane comparisons round the same way
            for j in range(32):
                bj = blk_t[j]
                np.multiply(idt, bj, out=v)
                if not all_finite:
                    # fmin before fmax maps NaN to the upper bound (code 15), matching searchsorted(..., side="right")
                    np.fmin(v, c_hi, out=v)
                    np.fmax(v, c_lo, out=v)
                np.floor(v, out=v)
                np.copyto(idx, v, casting="unsafe")
                q = _IQ4_NL_HALF_VALS[idx]
                np.multiply(blk2_t[j], q, out=wq)
                if j == 0:
                    np.multiply(wq, bj, out=sqx)
                    np.multiply(wq, q, out=sq2)
                else:
                    np.multiply(wq, bj, out=tmp)
                    sqx += tmp
                    np.multiply(wq, q, out=tmp)
                    sq2 += tmp
            sq2_0, sqx_0 = sq2[0], sqx[0]
            d = np.where(sq2_0 > c0, sqx_0 / sq2_0, c0)
            best = d * sqx_0
            for t in range(1, 16):
                sq2_t, sqx_t = sq2[t], sqx[t]
                take = (sq2_t > c0) & (sqx_t * sqx_t > best * sq2_t)
                dt = np.where(take, sqx_t / sq2_t, d)
                best = np.where(take, dt * sqx_t, best)
                d = dt
            d = np.where(live, d, c0)
            inv = np.where(d != c0, c1 / d, c0)
            cv, cidx = cv_buf[:n], cidx_buf[:n]
            np.multiply(inv[:, None], blk, out=cv)
            # clamp before doubling so huge or NaN scales never overflow and NaN maps to code 15
            np.fmin(cv, c101, out=cv)
            np.fmax(cv, cm116, out=cv)
            np.multiply(cv, c2, out=cv)
            np.floor(cv, out=cv)
            np.copyto(cidx, cv, casting="unsafe")
            codes = _IQ4_NL_HALF_LUT[cidx]
            out[i:i + n, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
            out[i:i + n, 2:] = codes[:, :16] | (codes[:, 16:] << u4)
    return out.tobytes()


Q6K_BLOCK, Q6K_BYTES = 256, 210


def q6_k(x: np.ndarray, chunk: int = 512) -> bytes:
    """Q6_K blocks of 256 over a float32 array (length a multiple of 256): per 16-value group the least-squares
    scale from the signed-max starting grid, 8-bit group scales against one fp16 super-scale, values re-rounded
    against the scales as stored. The layout is ggml block_q6_K.

    Each chunk transposes its (n, 16, 16) groups to (16, n, 16) so the 16 explicit elementwise float64 steps run over
    contiguous slices while keeping the exact left-to-right accumulation order."""
    nb = x.size // Q6K_BLOCK
    if nb == 0:
        return b""
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(nb, 16, 16)
    out = np.empty((nb, Q6K_BYTES), np.uint8)
    step = min(chunk, nb)
    rows = np.arange(step)
    x_t_buf = np.empty((16, step, 16), np.float32)
    l_t_buf = np.empty((16, step, 16), np.float32)
    x64_t_buf = np.empty((16, step, 16), np.float64)
    l64_t_buf = np.empty((16, step, 16), np.float64)
    lo_buf = np.empty((step, 16), np.float32)
    hi_buf = np.empty((step, 16), np.float32)
    t64_buf = np.empty((step, 16), np.float64)
    den_buf = np.empty((step, 16), np.float64)
    num_buf = np.empty((step, 16), np.float64)
    q_u8_t_buf = np.empty((16, step, 16), np.uint8)
    q_u64_buf = np.empty((step, 32), np.uint64)
    ql64_buf = np.empty((step, 2, 8), np.uint64)
    qh64_buf = np.empty((step, 2, 4), np.uint64)
    c0_32, c1_32, cm32_32, c31_32 = np.float32(0.0), np.float32(1.0), np.float32(-32.0), np.float32(31.0)
    c0_64, c1_64, cm32_64, c31_64, c32_64 = np.float64(0.0), np.float64(1.0), np.float64(-32.0), np.float64(31.0), np.float64(32.0)
    m0f = np.uint64(0x0F0F0F0F0F0F0F0F)
    m03 = np.uint64(0x0303030303030303)
    s2, s4, s6 = np.uint64(2), np.uint64(4), np.uint64(6)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(0, nb, step):
            xc = x[i:i + step]
            n = xc.shape[0]
            if n == step:
                x_t, l_t = x_t_buf, l_t_buf
                x64_t, l64_t = x64_t_buf, l64_t_buf
                lo, hi = lo_buf, hi_buf
                t64, den, num = t64_buf, den_buf, num_buf
                q_u8_t, q_u64 = q_u8_t_buf, q_u64_buf
                ql64, qh64 = ql64_buf, qh64_buf
            else:
                x_t = x_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                l_t = l_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                x64_t = x64_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                l64_t = l64_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                lo, hi = lo_buf[:n], hi_buf[:n]
                t64, den, num = t64_buf[:n], den_buf[:n], num_buf[:n]
                q_u8_t = q_u8_t_buf.reshape(-1)[:16 * n * 16].reshape(16, n, 16)
                q_u64 = q_u64_buf[:n]
                ql64, qh64 = ql64_buf[:n], qh64_buf[:n]
            x_t[:] = xc.transpose(2, 0, 1)
            # signed largest-magnitude value per group; tie-break by first index only when +hi and -hi both appear
            x_t.min(axis=0, out=lo)
            x_t.max(axis=0, out=hi)
            mx = np.where(hi >= -lo, hi, lo)
            ties = (hi == -lo) & (hi > c0_32)
            if ties.any():
                ti, tj = np.nonzero(ties)
                ct = x_t[:, ti, tj]
                mx[ti, tj] = ct[np.abs(ct).argmax(axis=0), np.arange(ti.size)]
            start = np.where(mx != c0_32, cm32_32 / np.where(mx == c0_32, c1_32, mx), c0_32)
            np.multiply(x_t, start[None, :, :], out=l_t)
            np.rint(l_t, out=l_t)
            np.clip(l_t, cm32_32, c31_32, out=l_t)
            np.copyto(x64_t, x_t)
            np.copyto(l64_t, l_t)
            den.fill(0.0)
            num.fill(0.0)
            for k in range(16):
                c, v = l64_t[k], x64_t[k]
                np.multiply(c, c, out=t64)
                den += t64
                np.multiply(v, c, out=t64)
                num += t64
            scale = np.where(den > c0_64, num / np.where(den == c0_64, c1_64, den), c0_64)
            smax = scale[rows[:n], np.abs(scale).argmax(axis=1)]
            d = smax / 127.0
            d16 = d.astype(np.float16)
            sc = np.clip(np.rint(scale / np.where(d == c0_64, c1_64, d)[..., None]), -128.0, 127.0)
            eff = d16.astype(np.float32)[..., None] * sc
            safe_eff = np.where(eff == c0_64, c1_64, eff)
            if np.isfinite(d16).all():
                np.divide(x64_t, safe_eff[None, :, :], out=x64_t)
                np.rint(x64_t, out=x64_t)
                np.clip(x64_t, cm32_64, c31_64, out=x64_t)
                np.add(x64_t, c32_64, out=x64_t)
                np.copyto(q_u8_t, x64_t, casting="unsafe")
                if not np.all(eff):
                    q_u8_t[:, eff == c0_64] = np.uint8(32)
                q_u8 = q_u64.view(np.uint8).reshape(n, 16, 16)
                q_u8[:] = q_u8_t.transpose(1, 2, 0)
                # pack 6-bit codes eight bytes at a time into block_q6_K's ql (low 4 bits) and qh (high 2 bits) planes
                q64 = q_u64.reshape(n, 2, 4, 4)
                q0, q1, q2, q3 = q64[:, :, 0], q64[:, :, 1], q64[:, :, 2], q64[:, :, 3]
                ql64[..., :4] = (q0 & m0f) | ((q2 & m0f) << s4)
                ql64[..., 4:] = (q1 & m0f) | ((q3 & m0f) << s4)
                qh64[:] = (((q0 >> s4) & m03)
                           | (((q1 >> s4) & m03) << s2)
                           | (((q2 >> s4) & m03) << s4)
                           | (((q3 >> s4) & m03) << s6))
                out[i:i + n, 0:128] = ql64.view(np.uint8).reshape(n, 128)
                out[i:i + n, 128:192] = qh64.view(np.uint8).reshape(n, 64)
            else:
                qf = np.where(eff[..., None] != c0_64, np.rint(xc / safe_eff[..., None]), c0_64)
                qi = np.clip(qf, cm32_64, c31_64).astype(np.int32) + 32
                qi = qi.reshape(n, 2, 4, 32)
                out_ql = out[i:i + n, 0:128].reshape(n, 2, 64)
                out_ql[..., :32] = (qi[:, :, 0] & 15) | ((qi[:, :, 2] & 15) << 4)
                out_ql[..., 32:] = (qi[:, :, 1] & 15) | ((qi[:, :, 3] & 15) << 4)
                out[i:i + n, 128:192] = ((qi[:, :, 0] >> 4) | ((qi[:, :, 1] >> 4) << 2)
                                         | ((qi[:, :, 2] >> 4) << 4) | ((qi[:, :, 3] >> 4) << 6)).astype(np.uint8).reshape(n, 64)
            out[i:i + n, 192:208] = sc.astype(np.int8).view(np.uint8)
            out[i:i + n, 208:210] = d16.view(np.uint8).reshape(n, 2)
    return out.tobytes()


# ------------------------------------------------------------------ JQ4_K (type 47)
JQ4K_TABLE = np.array([-127, -96, -78, -62, -47, -34, -22, -11, -1, 11, 23, 36, 51, 67, 85, 104], np.float32)
JQ4K_PHASE = 15
_JQ4K_EPS = np.float32(1e-15)


def _jq4k_best_index(x2: np.ndarray, val: np.ndarray) -> np.ndarray:
    """best_index_int8(16, val, x) vectorised, with x2 = 2x; val sorted, 16 levels: the search tree of
    quantize_row_jqk_impl's best_index_jqk with index = NULL."""
    idx = np.zeros(x2.shape, np.int32)
    step = len(val) // 2
    while step > 0:
        j = idx + step
        idx = np.where(x2 >= (val[j - 1] + val[j]).astype(np.float32), j, idx)
        step //= 2
    return idx


def _jq4k_fp16_away(d: np.ndarray) -> np.ndarray:
    """GGML_FP32_TO_FP16, then the bit pattern +1 when the fp16 rounded toward zero: the superblock scale is
    often subnormal and quantize_row_jqk_impl rounds it away from zero."""
    h = d.astype(np.float16)
    hd = h.astype(np.float32)
    up = (h.view(np.uint16) + np.uint16(1)).view(np.float16).astype(np.float32)
    return np.where(np.abs(hd) < np.abs(d), up, hd)


def jq4_k(x: np.ndarray, weights: np.ndarray | None = None, chunk: int = 8192) -> bytes:
    """float32 values (a multiple of 256) -> JQ4_K blocks of 144 bytes: fp16 d, u16 phase bits, 6-bit sub-block
    scales in two planes, 4-bit codes.  Per 256-value superblock, quantize_row_jqk_impl of llama.cpp PR #30715
    (EAddario, MIT; ggml-quants.c: 16 levels, scales -32..31, step 1, off 0, ntry 7): each 16-value sub-block's
    scale is the best of 2 phases x 2 endpoints x 15 scale trials under weighted least squares (weights x^2, or
    `weights` [columns] times sqrt(sigma2 + x^2) when given), the superblock scale is the largest sub-block scale
    over -32 rounded to fp16 away from zero, the sub-block scales clip to -32..31, the codes are picked against
    them, and d is refit by one whole-superblock weighted least squares with the codes picked again.  Bounded to
    `chunk` superblocks at a time."""
    x = np.asarray(x, dtype=np.float32)
    if x.size % 256:
        raise ValueError(f"JQ4_K quantises whole 256-value superblocks, not {x.size} values")
    if weights is not None:
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if weights.size != x.shape[-1]:
            raise ValueError(f"JQ4_K weights cover {weights.size} columns, the matrix has {x.shape[-1]}")
    sb = x.reshape(-1, 256)
    n_sb = sb.shape[0]
    if n_sb == 0:
        return b""
    if weights is None:                      # plain path: compiled, byte-identical to the numpy code below
        import jq4k_native
        native = jq4k_native.load()
        if native is not None:
            return native(x)
    w = None if weights is None else np.broadcast_to(weights, x.shape).reshape(n_sb, 256)
    out = np.empty((n_sb, 144), np.uint8)
    kv = JQ4K_TABLE
    cb = (kv, (kv + np.float32(JQ4K_PHASE)).astype(np.float32))
    shift = np.float32(2 * JQ4K_PHASE)   # the search runs on doubled values: x - phase is 2x - 2*phase
    ar = np.arange(16, dtype=np.uint32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i0 in range(0, n_sb, chunk):
            s = sb[i0:i0 + chunk]
            n = s.shape[0]
            X = s.reshape(n * 16, 16)
            X3 = s.reshape(n, 16, 16)
            x2 = np.float32(2.0) * X
            sig2 = (np.float32(2.0) / np.float32(256)) * (X3 * X3).sum(axis=(1, 2))
            if w is None:
                W = X * X
            else:
                W = w[i0:i0 + chunk].reshape(n * 16, 16) * np.sqrt(sig2.repeat(16)[:, None] + X * X)
            amax = np.abs(X).max(-1)
            signed = X[np.arange(n * 16), np.argmax(np.abs(X), axis=1)]
            zero = amax < _JQ4K_EPS
            safe_signed = np.where(signed != 0, signed, np.float32(1.0))
            extra = np.zeros(n * 16, np.int32)
            best = np.zeros(n * 16, np.float32)
            dsub = np.zeros(n * 16, np.float32)
            for p in (0, 1):
                for isd in (0, 1):
                    v0 = cb[p][0] if isd == 0 else cb[p][-1]
                    for itry in range(-7, 8):
                        iden = (np.float32(itry) + v0) / safe_signed
                        q = cb[p][_jq4k_best_index(x2 * iden[:, None], cb[p])]
                        sumqx = (W * q * X).sum(-1)
                        sumq2 = (W * q * q).sum(-1)
                        better = (sumq2 > 0) & (sumqx * sumqx > best * sumq2)
                        safe_q2 = np.where(sumq2 > 0, sumq2, np.float32(1.0))
                        best = np.where(better, sumqx * sumqx / safe_q2, best)
                        dsub = np.where(better, sumqx / safe_q2, dsub)
                        extra = np.where(better, p, extra)
            scales = np.where(zero, np.float32(0.0), dsub)
            S = scales.reshape(n, 16)
            sgn = S[np.arange(n), np.argmax(np.abs(S), axis=1)]
            d_glob = _jq4k_fp16_away(sgn / np.float32(-32.0))
            safe_d = np.where(d_glob != 0, d_glob, np.float32(1.0))
            idg = np.where(d_glob != 0, np.float32(1.0) / safe_d, np.float32(0.0))
            ls = np.clip(np.rint(idg[:, None] * S), -32.0, 31.0).astype(np.int32)
            bits = extra.reshape(n, 16) & 1
            ph = np.where(bits == 1, np.float32(JQ4K_PHASE), np.float32(0.0))

            def codes_for(dsb: np.ndarray) -> np.ndarray:
                dl = dsb[:, None] * ls.astype(np.float32)
                safe_dl = np.where(dl != 0, dl, np.float32(1.0))
                idl = np.where(dl != 0, np.float32(1.0) / safe_dl, np.float32(0.0))
                xs = x2.reshape(n, 16, 16) * idl[:, :, None]
                xs = np.where(ph.reshape(n, 16, 1) != 0, xs - shift, xs)
                return _jq4k_best_index(xs.reshape(n * 16, 16), kv)

            code = codes_for(d_glob)
            q = (kv[code.reshape(n, 16, 16)] + ph[:, :, None]) * ls.astype(np.float32)[:, :, None]
            W3 = W.reshape(n, 16, 16)
            sumqx = (W3 * q * X3).sum((1, 2))
            sumq2 = (W3 * q * q).sum((1, 2))
            ok = sumq2 > 0
            d2 = np.where(ok, sumqx / np.where(ok, sumq2, np.float32(1.0)), d_glob)
            d2 = d2.astype(np.float16).astype(np.float32)
            code = codes_for(d2)

            l = (ls + 32).astype(np.uint8)                     # [n, 16] in 0..63
            d16 = d2.astype(np.float16).reshape(-1).view(np.uint16)
            ex = (bits.astype(np.uint32) << ar).sum(axis=1).astype(np.uint16).reshape(-1)
            sl = ((l[:, 0::2] & np.uint8(0xf)) | ((l[:, 1::2] & np.uint8(0xf)) << np.uint8(4))).reshape(-1)
            hi = l >> np.uint8(4)
            sh = (hi[:, 0::4] | (hi[:, 1::4] << np.uint8(2)) | (hi[:, 2::4] << np.uint8(4))
                  | (hi[:, 3::4] << np.uint8(6))).reshape(-1)
            c2 = code.reshape(n, 8, 2, 16)
            qs = (c2[:, :, 0, :] | (c2[:, :, 1, :] << np.uint8(4))).reshape(n, 128)
            out[i0:i0 + n] = np.concatenate(
                [d16.view(np.uint8).reshape(n, 2), ex.view(np.uint8).reshape(n, 2), sh.reshape(n, 4), sl.reshape(n, 8), qs],
                axis=1)
    return out.tobytes()
