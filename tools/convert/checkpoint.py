"""A .basalt pack's language-model sections read straight from an NVFP4 safetensors checkpoint (NVIDIA Model
Optimizer's layout, as in nvidia/Qwen3.8-Flash-Next-NVFP4, or its FP4-Local layout, as in
nvidia/Qwen3.8-Flash-Next-FP4-Local), for tools/convert/convert.py.

  experts / experts.layout  each routed expert's NVFP4 gate | up | down rows moved into Basalt's blocks (codes and
                            UE4M3 scales unchanged; scales stored as a CSF stream pair are decoded first) with the
                            FP32 tail {s_gate, s_up, s_down, 0} from `weight_scale_2`; a BF16 checkpoint's experts
                            (per-expert matrices or transformers' fused tensors) are quantized to NVFP4 first
  gguf, dense, dense.index  every other language-model tensor in the GGUF names, order and forms the engine reads:
                            BF16 kept, norms as F32 with the "+1" folded in, GDN value heads in the GGUF head order,
                            projections quantized once from their checkpoint values (Q6_K, or Q8_0 where rows are not
                            whole 256-value blocks, or for the 8-bit variant).  A mixed-precision checkpoint (NVIDIA's
                            quantization-aware distillation export) stores its projections in MXFP8 (E4M3 codes, one
                            E8M0 scale per 32), FP8 (E4M3 codes, one FP32 scale) or NVFP4 (E2M1 codes, one E4M3 scale
                            per 16 and one FP32 matrix scale); each is decoded to its values and quantized once.
  gguf_kv, tokenizer        the model metadata and tokenizer from config.json, generation_config.json, README.md and
                            the tokenizer files

The checkpoint's tensors are visited in file order, each file in header order, so the output order follows the
checkpoint. The FP4-Local layout keeps its shards in a `tensors/` folder. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import struct

import numpy as np

import model_sections as S
import qwen4moe_spec as Q
import tiktoken_tokenizer as TT

NVFP4 = S.NVFP4
UNUSED, NORMAL, CONTROL, USER_DEFINED = 5, 1, 3, 4
# The pre-tokenizer split of the qwen35 vocabulary as Hugging Face tokenizers writes it.
QWEN35_HF_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
                   r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
VALUES_PER_JOB = 1 << 22
TYPE_ID = {"F32": 0, "F16": 1, "Q8_0": 8, "Q6_K": 14, "BF16": 30}
E4M3 = S.fp8_e4m3_table()          # a code byte -> its float32 value (the two NaN codes are NaN)
FP8_BLOCK = 128                     # Qwen's FP8 checkpoints: one `weight_scale_inv` per 128 x 128 block


def fp8_block_dequant(codes: np.ndarray, scales: np.ndarray, rows, ne0: int) -> np.ndarray:
    """E4M3 codes of the matrix rows `rows` (their row indices) times their 128 x 128 blocks' scales, as float32."""
    rows = np.asarray(rows)
    sr = scales[rows // FP8_BLOCK]                                     # [n, blocks along the row]
    return E4M3[codes] * np.repeat(sr, FP8_BLOCK, axis=1)[:, :ne0]
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
CSF_FIXED, CSF_EXC = ".nvfp4_csf_fixed", ".nvfp4_csf_exceptions"


class Checkpoint:
    """The safetensors files of a checkpoint directory: name -> (path, absolute offset, dtype, shape, bytes)."""

    def __init__(self, d, side: dict[str, str] | None = None, single: bool = False):
        """`side`: files beside the shards whose tensor names carry no prefix of their own, each mapped to the prefix
        its names get here (Inkling's `mtp.safetensors` -> `mtp.`). `single`: the checkpoint is one model.safetensors."""
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config.get("text_config", self.config)
        self.files = sorted(self.dir.glob("*.safetensors")) + sorted(self.dir.glob("tensors/*.safetensors"))
        shard = r"model\.safetensors" if single else r"model-\d+-of-\d+\.safetensors"
        self.shards = [p for p in self.files if re.fullmatch(shard, p.name)]
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no model-NNNNN-of-NNNNN.safetensors shards")
        side = side or {}
        self.t, self.order = {}, []
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            items = sorted(((side.get(p.name, "") + k, v) for k, v in head.items() if k != "__metadata__"),
                           key=lambda kv: kv[1]["data_offsets"][0])
            for k, v in items:
                if k in self.t:
                    raise S.ConvertError(f"{p.name}: duplicate tensor {k}")
                a, b = v["data_offsets"]
                self.t[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
                if p in self.shards:
                    self.order.append(k)
                elif not SKIP.match(k):
                    raise S.ConvertError(f"{p.name} is not a model-NNNNN-of-NNNNN shard and holds {k}, which would be "
                                         "dropped; only the n-gram table, drafter and vision tensors may live there")

    def raw(self, name) -> np.ndarray:
        p, off, _, _, n = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def values(self, name) -> np.ndarray:
        """A BF16, F32 or I64 tensor as float32 (int64 for I64), shaped."""
        p, off, dt, shape, n = self.t[name]
        raw = self.raw(name)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").reshape(shape)
        if dt == "I64":
            return raw.view("<i8").reshape(shape)
        raise S.ConvertError(f"{name} is {dt}")

    def need(self, name, dtype, shape=None):
        if name not in self.t:
            raise S.ConvertError(f"the checkpoint has no {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt != dtype or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape) if shape else ''}")


# ------------------------------------------------------------------ routed experts
def nvfp4_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Model Optimizer's NVFP4 rows -> Basalt's blocks. `codes` [rows, cols/2]: value 2i in the low nibble of byte i,
    2i+1 in the high one; `scales` [rows, cols/16] UE4M3. A Basalt block of 64 values is 4 scale bytes then 32 code
    bytes where sub-block s keeps value j in the low nibble of byte 8 s + j and value j + 8 in its high nibble."""
    rows, cols = codes.shape[0], codes.shape[1] * 2
    nb = cols // 64
    c32 = np.ascontiguousarray(codes, dtype=np.uint8).view(np.uint32).reshape(rows, nb, 4, 2)
    lo, hi = c32[..., 0], c32[..., 1]
    ev = (lo & np.uint32(0x0F0F0F0F)) | ((hi & np.uint32(0x0F0F0F0F)) << np.uint32(4))
    od = ((lo >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) | (hi & np.uint32(0xF0F0F0F0))
    out = np.empty((rows, nb, 36), np.uint8)
    out[..., :4] = scales.reshape(rows, nb, 4)
    q = out[..., 4:].reshape(rows, nb, 4, 4, 2)
    q[..., 0] = ev.view(np.uint8).reshape(rows, nb, 4, 4)
    q[..., 1] = od.view(np.uint8).reshape(rows, nb, 4, 4)
    return out.reshape(-1)


def nvfp4_quantize(w: np.ndarray, col_weight: np.ndarray | None = None,
                   hessian: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """A float matrix [rows, cols] (cols a multiple of 16) -> Model Optimizer's NVFP4 tensors: (codes U8 [rows, cols/2],
    UE4M3 scales U8 [rows, cols/16], the FP32 matrix scale).  The matrix scale is amax / (6 * 448); each block of 16
    values takes the UE4M3 scale of least squared error among half to four times amax(block) / 6, each column's error
    weighed by `col_weight` [cols] when given, and a value the nearest E2M1 magnitude (checkpoint_qwen35.fp4q_rows).
    With `hessian` [cols, cols] (the inputs' second moment) the values are rounded column by column with error feedback
    instead (checkpoint_qwen35.fp4q_gptq), the scales weighed by its diagonal."""
    import checkpoint_qwen35 as Q35      # it imports this module
    w = np.asarray(w, dtype=np.float32)
    if w.shape[1] % 16:
        raise S.ConvertError(f"an NVFP4 matrix has a multiple of 16 columns, not {w.shape[1]}")
    s2 = Q35.fp4q_global(float(np.abs(w).max()))
    codes, sc = Q35.fp4q_rows(w, s2, col_weight) if hessian is None else Q35.fp4q_gptq(w, s2, hessian)
    return codes, sc, s2


def mxfp8_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """MXFP8 rows -> Basalt's blocks (type 46). `codes` [rows, cols] E4M3; `scales` [rows, cols/32] UE8M0. A block of
    128 values is the 4 scale bytes of its 32-value sub-blocks, then the 128 code bytes."""
    rows, cols = codes.shape
    return np.concatenate([scales.reshape(rows, cols // 128, 4), codes.reshape(rows, cols // 128, 128)], axis=2).reshape(-1)


_E4M3_CHUNK = 65536
_FP8_ROW_CHUNK = 131072


def _e4m3_f32_into(flat: np.ndarray, out: np.ndarray, mag_buf: np.ndarray, tmp_buf: np.ndarray,
                   lsb_buf: np.ndarray, sub_buf: np.ndarray, keep_neg_zero: bool = False) -> None:
    """Native contiguous float32 1D `flat` -> E4M3FN codes in `out` via IEEE-754 RNE bit rounding."""
    n = flat.size
    step = mag_buf.size
    abs_mask = np.uint32(0x7FFFFFFF)
    max_u = np.uint32(0x43E00000)      # 448.0
    min_norm = np.uint32(0x3C800000)   # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint32(0x3BF80001)   # (120 << 23) - ((1 << 19) - 1): exponent rebias plus RNE half-ULP - 1
    sh = np.uint32(20)
    sh_s = np.uint32(24)
    one = np.uint32(1)
    sign_u = np.uint32(0x80)
    scale_sub = np.float32(512.0)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint32)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float32) * scale_sub).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))


def _e4m3_f64_into(flat: np.ndarray, out: np.ndarray, mag_buf: np.ndarray, tmp_buf: np.ndarray,
                   lsb_buf: np.ndarray, sub_buf: np.ndarray, keep_neg_zero: bool = False) -> None:
    """Native contiguous float64 1D `flat` -> E4M3FN codes in `out` via IEEE-754 RNE bit rounding."""
    n = flat.size
    step = mag_buf.size
    abs_mask = np.uint64(0x7FFFFFFFFFFFFFFF)
    max_u = np.uint64(0x407C000000000000)      # 448.0
    min_norm = np.uint64(0x3F90000000000000)   # 2^-6: smallest normal E4M3 value
    bias_rne = np.uint64(0x3F7F000000000001)   # (1016 << 52) - ((1 << 48) - 1): exponent rebias plus RNE half-ULP - 1
    sh = np.uint64(49)
    sh_s = np.uint64(56)
    one = np.uint64(1)
    sign_u = np.uint64(0x80)
    for i in range(0, n, step):
        j = min(i + step, n)
        k = j - i
        u = flat[i:j].view(np.uint64)
        m = mag_buf[:k]
        t = tmp_buf[:k]
        l = lsb_buf[:k]
        b = sub_buf[:k]
        o = out[i:j]
        np.bitwise_and(u, abs_mask, out=m)
        np.minimum(m, max_u, out=t)
        np.right_shift(t, sh, out=l)
        l &= one
        t -= bias_rne
        t += l
        t >>= sh
        np.right_shift(u, sh_s, out=l)
        l &= sign_u
        t |= l
        np.copyto(o, t, casting="unsafe")
        np.less(m, min_norm, out=b)
        if b.any():
            sc = np.rint(m[b].view(np.float64) * 512.0).astype(np.uint8)
            sb = ((u[b] >> sh_s) & sign_u).astype(np.uint8)
            o[b] = sc | sb if keep_neg_zero else sc | np.where(sc != 0, sb, np.uint8(0))


def mxfp8_matrix(x: np.ndarray) -> bytes:
    """[rows][K] values (K a multiple of 128) as MXFP8 (type 46): per 32 values the UE8M0 scale, the smallest power of
    two that brings the largest magnitude within E4M3's 448, then the codes to nearest (ties to even). E4M3's error is
    relative, so another power of two rounds a block no better short of its subnormal codes."""
    rows, K = x.shape
    nb = K // 128
    if rows == 0 or K == 0:
        return b""
    out = np.empty((rows, nb, 132), dtype=np.uint8)
    chunk_rows = max(1, min(rows, _FP8_ROW_CHUNK // K))
    e4m3_step = min(_E4M3_CHUNK, chunk_rows * K)
    if x.dtype == np.float32:
        mag_buf = np.empty(e4m3_step, dtype=np.uint32)
        tmp_buf = np.empty(e4m3_step, dtype=np.uint32)
        lsb_buf = np.empty(e4m3_step, dtype=np.uint32)
        sub_buf = np.empty(e4m3_step, dtype=np.bool_)
        work_buf = np.empty((chunk_rows, K // 32, 32), dtype=np.float32)
        codes_buf = np.empty(chunk_rows * K, dtype=np.uint8)
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            nr = r1 - r0
            xc = np.ascontiguousarray(x[r0:r1], dtype=np.float32)
            b = xc.reshape(nr, K // 32, 32)
            work = work_buf[:nr]
            np.abs(b, out=work)
            amax = work.max(axis=2)
            au = amax.view(np.uint32)
            exp = (au >> np.uint32(23)).astype(np.int32)
            mant = au & np.uint32(0x7FFFFF)
            # Smallest e with amax <= 448 * 2^e = 1.75 * 2^(e + 8): 0.75 in 23-bit mantissa is 0x600000.
            e = np.where(exp > 0, exp - 135 + (mant > np.uint32(0x600000)), -127)
            e = np.clip(e, -127, 127)
            if (e == 127).any():
                np.ldexp(b, -e[:, :, None], out=work)
            else:
                inv = ((127 - e).astype(np.uint32) << np.uint32(23)).view(np.float32)
                np.multiply(b, inv[:, :, None], out=work)
            codes = codes_buf[:nr * K]
            _e4m3_f32_into(work.reshape(-1), codes, mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=False)
            out[r0:r1, :, :4] = (e + 127).astype(np.uint8).reshape(nr, nb, 4)
            out[r0:r1, :, 4:] = codes.reshape(nr, nb, 128)
        return out.tobytes()
    mag_buf = np.empty(e4m3_step, dtype=np.uint64)
    tmp_buf = np.empty(e4m3_step, dtype=np.uint64)
    lsb_buf = np.empty(e4m3_step, dtype=np.uint64)
    sub_buf = np.empty(e4m3_step, dtype=np.bool_)
    work_buf = np.empty((chunk_rows, K // 32, 32), dtype=np.float64)
    codes_buf = np.empty(chunk_rows * K, dtype=np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        xc = np.ascontiguousarray(x[r0:r1], dtype=np.float64)
        b = xc.reshape(nr, K // 32, 32)
        work = work_buf[:nr]
        np.abs(b, out=work)
        amax = work.max(axis=2)
        au = amax.view(np.uint64)
        exp = (au >> np.uint64(52)).astype(np.int64)
        mant = au & np.uint64(0xFFFFFFFFFFFFF)
        e = np.where(exp > 0, exp - 1031 + (mant > np.uint64(0xC000000000000)), -127)
        e = np.clip(e, -127, 127)
        inv = ((1023 - e).astype(np.uint64) << np.uint64(52)).view(np.float64)
        np.multiply(b, inv[:, :, None], out=work)
        codes = codes_buf[:nr * K]
        _e4m3_f64_into(work.reshape(-1), codes, mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=False)
        out[r0:r1, :, :4] = (e + 127).astype(np.uint8).reshape(nr, nb, 4)
        out[r0:r1, :, 4:] = codes.reshape(nr, nb, 128)
    return out.tobytes()


def csf_decode(fixed: np.ndarray, exceptions: np.ndarray) -> np.ndarray:
    """A CSF stream pair (Model Optimizer's compressed block scales) -> the UE4M3 scale bytes [rows, cols] it holds.

    fixed       uint8 [rows / 16, 16 + 8 cols]: per slab of 16 rows, the rows' base bytes, then each row's cols 4-bit
                codes, two to a byte, low nibble first; a scale byte is base + code
    exceptions  uint32: low 24 bits the flat position row * cols + col, high 8 bits the scale byte there"""
    if fixed.ndim != 2 or fixed.shape[1] < 32 or fixed.shape[1] % 16:
        raise S.ConvertError(f"a CSF fixed stream of shape {list(fixed.shape)}")
    rows, cols = fixed.shape[0] * 16, (fixed.shape[1] // 16 - 1) * 2
    base = fixed[:, :16].reshape(rows, 1)
    if (base > 240).any():
        raise S.ConvertError("a CSF base byte above 240")
    packed = fixed[:, 16:].reshape(rows, cols // 2)
    out = np.empty((rows, cols), np.uint8)
    out[:, 0::2] = packed & np.uint8(15)
    out[:, 1::2] = packed >> np.uint8(4)
    out += base
    if exceptions.size:
        pos = exceptions & 0xFFFFFF
        if int(pos.max()) >= rows * cols:
            raise S.ConvertError("a CSF exception past the end of its matrix")
        out.reshape(-1)[pos] = (exceptions >> 24).astype(np.uint8)
    return out


def _scales(ent) -> np.ndarray:
    """An expert matrix's UE4M3 scale bytes: from the plain tensor, ent = (path, offset, shape), or from its CSF stream
    pair, ent = ((path, offset, shape), (path, offset, count))."""
    if len(ent) == 3:
        p, off, shape = ent
        return np.fromfile(p, dtype=np.uint8, count=shape[0] * shape[1], offset=off).reshape(shape)
    (fp, fo, fshape), (ep, eo, n) = ent
    fixed = np.fromfile(fp, dtype=np.uint8, count=fshape[0] * fshape[1], offset=fo).reshape(fshape)
    return csf_decode(fixed, np.fromfile(ep, dtype="<u4", count=n, offset=eo))


def _source_matrix(ent):
    """A BF16 or block-FP8 expert matrix as float32, or a message when it holds a non-finite value."""
    if ent[0] == "bf16":
        _, (wp, wo, (rows, cols)) = ent
        x = S._bf16_to_f32(np.fromfile(wp, dtype="<u2", count=rows * cols, offset=wo).reshape(rows, cols))
    else:
        _, (wp, wo, (rows, cols)), (sp, so, sdt) = ent
        sshape = (-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK))
        ns = sshape[0] * sshape[1]
        sc = (np.fromfile(sp, dtype="<f4", count=ns, offset=so) if sdt == "F32"
              else S._bf16_to_f32(np.fromfile(sp, dtype="<u2", count=ns, offset=so))).reshape(sshape)
        codes = np.fromfile(wp, dtype=np.uint8, count=rows * cols, offset=wo).reshape(rows, cols)
        x = fp8_block_dequant(codes, sc, np.arange(rows), cols)
    if not np.isfinite(x).all():
        return f"an expert matrix with a non-finite value at {wp.name}+{wo}"
    return x


def _expert_job(args):
    """Blobs of experts [s, s + n) of one layer: [gate | up | down] blocks, and for NVFP4 the FP32 scale tail."""
    entries, n = args[0], args[1]
    weights = args[2] if len(args) > 2 else None      # per expert (gate/up, down) column weights
    corr = args[3] if len(args) > 3 else None         # the layer's (gate/up, down) input correlation matrices
    down_h = args[4] if len(args) > 4 else None       # per expert, its own down input second moment
    out = []
    for e in range(n):
        parts, tail = [], []
        for r, ent in enumerate(entries[e]):
            if ent[0] in ("bf16", "fp8b"):     # a BF16 or block-FP8 matrix, quantized here
                x = _source_matrix(ent)
                if isinstance(x, str):
                    return x
                cw = None if weights is None else weights[e][r // 2]
                if r == 2 and down_h is not None:
                    w, sc, s2 = nvfp4_quantize(x, hessian=down_h[e])
                elif corr is None:
                    w, sc, s2 = nvfp4_quantize(x, cw)
                else:      # the expert's second moment: its own mean squares on the layer's correlations
                    sq = np.sqrt(cw.astype(np.float64))
                    w, sc, s2 = nvfp4_quantize(x, hessian=sq[:, None] * corr[r // 2] * sq[None, :])
                tail.append(s2)
                parts.append(nvfp4_rows(w, sc))
                continue
            (wp, wo, wshape), sent, (tp, to) = ent
            w = np.fromfile(wp, dtype=np.uint8, count=wshape[0] * wshape[1], offset=wo).reshape(wshape)
            try:
                sc = _scales(sent)
            except S.ConvertError as err:
                return f"{err} (the matrix at {wp.name}+{wo})"
            if (sc & 0x80).any() or (sc == 0x7F).any():
                return f"a UE4M3 scale with the sign bit set or NaN at {wp.name}+{wo}"
            tail.append(np.fromfile(tp, dtype="<f4", count=1, offset=to)[0])
            parts.append(nvfp4_rows(w, sc))
        t = np.array(tail + [0.0], dtype="<f4")
        if not (np.isfinite(t).all() and (t[:3] > 0).all()):
            return f"a weight_scale_2 that is not finite and positive: {t[:3].tolist()}"
        out.append(np.concatenate(parts).tobytes())
        out.append(t.tobytes())
    return b"".join(out)


bounded_imap = S.bounded_imap
STATS_PRIOR = 16       # routed tokens' worth of the layer's mean statistics added to each expert's own


def expert_stats(path: str, n_layers: int, n_expert: int, hidden: int, ff: int):
    """The routed experts' input statistics (a .npz: per layer l, x2_l [experts, hidden] the sum of x^2 over the tokens
    routed to each expert at its gate and up input, h2_l [experts, ff] the same at its down input, n_l [experts] those
    tokens) -> per-column weights ([layer][expert] gate/up [hidden], [layer][expert] down [ff], float32, mean 1): each
    expert's mean square, with STATS_PRIOR tokens of the layer's mean square added so a rarely routed expert leans on
    its layer. A file that also holds cx_l [hidden, hidden] and ch_l [ff, ff], the layer's sums of x x^T and h h^T over
    every routed token, adds per layer those matrices' correlations (float64): the rounding then feeds each column's
    error forward (nvfp4_quantize's hessian), each expert's second moment taken as its mean squares on them; and one that
    holds hh_l [experts, ff, ff], each expert's own sum of h h^T, gives the down matrices that second moment instead
    (with STATS_PRIOR tokens of the layer's)."""
    try:
        z = np.load(path)
    except (OSError, ValueError) as err:
        raise S.ConvertError(f"--expert-stats {path}: {err}")
    full, own = "cx_0" in z, "hh_0" in z
    out = ([], [], [] if full else None, [] if own else None)
    for l in range(n_layers):
        try:
            x2, h2, n = (np.asarray(z[f"{k}_{l}"], np.float64) for k in ("x2", "h2", "n"))
        except KeyError as err:
            raise S.ConvertError(f"--expert-stats {path}: no {err.args[0]}")
        if x2.shape != (n_expert, hidden) or h2.shape != (n_expert, ff) or n.shape != (n_expert,):
            raise S.ConvertError(f"--expert-stats {path}: layer {l} has shapes {x2.shape} {h2.shape} {n.shape}")
        if not (np.isfinite(x2).all() and np.isfinite(h2).all()) or (x2 < 0).any() or (h2 < 0).any() or n.sum() <= 0:
            raise S.ConvertError(f"--expert-stats {path}: layer {l} has a negative or non-finite sum, or no tokens")
        for s, dst in ((x2, out[0]), (h2, out[1])):
            c = (s + STATS_PRIOR * s.sum(0) / n.sum()) / (n + STATS_PRIOR)[:, None]
            dst.append((c / c.mean(1, keepdims=True)).astype(np.float32))
        if full:
            pair = []
            for k, m in (("cx", hidden), ("ch", ff)):
                c = np.asarray(z[f"{k}_{l}"], np.float64)
                if c.shape != (m, m) or not np.isfinite(c).all():
                    raise S.ConvertError(f"--expert-stats {path}: {k}_{l} is not a finite [{m}, {m}] matrix")
                d = np.sqrt(np.maximum(np.diag(c), 1e-30))
                pair.append(c / d[:, None] / d[None, :])
            out[2].append(tuple(pair))
        if own:
            hh = np.asarray(z[f"hh_{l}"], np.float32)
            if hh.shape != (n_expert, ff, ff) or not np.isfinite(hh).all():
                raise S.ConvertError(f"--expert-stats {path}: hh_{l} is not a finite [{n_expert}, {ff}, {ff}] array")
            mean = hh.sum(0) / np.float32(n.sum())
            out[3].append((hh + np.float32(STATS_PRIOR) * mean) / (n + STATS_PRIOR).astype(np.float32)[:, None, None])
    return out


class CheckpointExperts:
    """The `experts` section from the checkpoint's per-expert NVFP4 tensors (`input_scale` is not used), kept as
    NVFP4_PLANES blocks: codes and scales unchanged, the nibbles moved into 64-value blocks, and the FP32 scale tail
    {s_gate, s_up, s_down, 0} per expert."""

    ROLES = ("gate_proj", "up_proj", "down_proj")

    def __init__(self, ck: Checkpoint, stats: str | None = None, device: str = "cpu", batch: int = 32):
        tc = ck.text
        self.ck = ck
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["num_experts"])
        h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        shapes = {"gate_proj": (ff, h), "up_proj": (ff, h), "down_proj": (h, ff)}
        self.blob = 2 * ff * S.nvfp4_row_bytes(h) + h * S.nvfp4_row_bytes(ff) + S.NVFP4_TAIL
        self.gu_type = self.d_type = NVFP4
        known = {f"{r}.{k}" for r in self.ROLES for k in ("weight", "weight_scale", "weight_scale_2", "input_scale",
                                                          "weight_scale" + CSF_FIXED, "weight_scale" + CSF_EXC,
                                                          "weight_scale_inv")}
        for k in ck.t:
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)", k)
            if m and (int(m.group(1)) >= self.n_layers or int(m.group(2)) >= self.n_expert or m.group(3) not in known):
                raise S.ConvertError(f"unexpected expert tensor {k} (the model has {self.n_layers} layers of "
                                     f"{self.n_expert} experts)")
        self.entries, self.csf = [], False
        self.quantized = self._bf16_source(shapes)
        self.source_form = None if not self.quantized else \
            "fp8" if any(ex[r][0] == "fp8b" for ex in self.quantized[0] for r in self.ROLES) else "bf16"
        for l in range(self.n_layers):
            layer = []
            for e in range(self.n_expert):
                ex = []
                for r in self.ROLES:
                    if self.quantized:
                        ex.append(self.quantized[l][e][r])
                        continue
                    p = f"model.language_model.layers.{l}.mlp.experts.{e}.{r}."
                    rows, cols = shapes[r]
                    ck.need(p + "weight", "U8", (rows, cols // 2))
                    sc = self._scales_at(p + "weight_scale", rows, cols)
                    ck.need(p + "weight_scale_2", "F32", ())
                    w, t = ck.t[p + "weight"], ck.t[p + "weight_scale_2"]
                    ex.append(((w[0], w[1], w[3]), sc, (t[0], t[1])))
                layer.append(ex)
            self.entries.append(layer)
        self.layout = [(l, self.gu_type, self.d_type, l * self.blob * self.n_expert, self.blob)
                       for l in range(self.n_layers)]
        self.total = self.n_layers * self.n_expert * self.blob
        self.stats = None if stats is None else expert_stats(stats, self.n_layers, self.n_expert, h, ff)
        if self.stats is not None and not self.quantized:
            raise S.ConvertError("--expert-stats weighs the rounding of BF16 or FP8 experts; these experts are NVFP4 already")
        self.device, self.batch = device, batch
        if device == "cuda" and not self.quantized:
            raise S.ConvertError("--expert-device cuda rounds BF16 or FP8 experts; these experts are NVFP4 already")

    def _bf16_source(self, shapes):
        """The experts of a BF16 checkpoint, to be quantized to NVFP4 here: per-expert `{e}.{role}.weight` BF16 matrices,
        or transformers' fused `experts.gate_up_proj` [E, 2 ff, h] (gate rows, then up rows) and `experts.down_proj`
        [E, h, ff].  Returns None when the checkpoint's experts are NVFP4; else [layer][expert][role] = ("bf16",
        (path, offset, (rows, cols)))."""
        ck, ff = self.ck, shapes["gate_proj"][0]
        out = []
        for l in range(self.n_layers):
            p = f"model.language_model.layers.{l}.mlp.experts."
            fused = p + "gate_up_proj" in ck.t
            per = p + "0.gate_proj.weight" in ck.t and ck.t[p + "0.gate_proj.weight"][2] == "BF16"
            fp8 = p + "0.gate_proj.weight_scale_inv" in ck.t
            if fp8:     # Qwen's FP8 release: per-expert E4M3 matrices with 128 x 128 block scales, quantized to NVFP4 here
                layer = []
                for e in range(self.n_expert):
                    ex = {}
                    for r in self.ROLES:
                        n = f"{p}{e}.{r}.weight"
                        rows, cols = shapes[r]
                        ck.need(n, "F8_E4M3", shapes[r])
                        si = f"{p}{e}.{r}.weight_scale_inv"
                        if si not in ck.t or ck.t[si][2] not in ("F32", "BF16") or \
                                ck.t[si][3] != [-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)]:
                            raise S.ConvertError(f"{si}: expected an F32 [{-(-rows // FP8_BLOCK)}, {-(-cols // FP8_BLOCK)}] block scale")
                        ex[r] = ("fp8b", (ck.t[n][0], ck.t[n][1], shapes[r]), (ck.t[si][0], ck.t[si][1], ck.t[si][2]))
                    layer.append(ex)
                out.append(layer)
                continue
            if not fused and not per:
                if out:
                    raise S.ConvertError(f"layer {l} has NVFP4 experts after BF16 ones")
                return None
            layer = []
            if fused:
                gu, dn = ck.t[p + "gate_up_proj"], ck.t[p + "down_proj"] if p + "down_proj" in ck.t else None
                if dn is None:
                    raise S.ConvertError(f"the checkpoint has {p}gate_up_proj and no {p}down_proj")
                h = shapes["gate_proj"][1]
                for t, shp, nm in ((gu, [self.n_expert, 2 * ff, h], "gate_up_proj"), (dn, [self.n_expert, h, ff], "down_proj")):
                    if t[2] != "BF16" or t[3] != shp:
                        raise S.ConvertError(f"{p}{nm} is {t[2]} {t[3]}, expected BF16 {shp}")
                for e in range(self.n_expert):
                    gb = gu[1] + e * 2 * ff * h * 2
                    layer.append({"gate_proj": ("bf16", (gu[0], gb, (ff, h))),
                                  "up_proj": ("bf16", (gu[0], gb + ff * h * 2, (ff, h))),
                                  "down_proj": ("bf16", (dn[0], dn[1] + e * h * ff * 2, (h, ff)))})
            else:
                for e in range(self.n_expert):
                    ex = {}
                    for r in self.ROLES:
                        n = f"{p}{e}.{r}.weight"
                        ck.need(n, "BF16", shapes[r])
                        ex[r] = ("bf16", (ck.t[n][0], ck.t[n][1], shapes[r]))
                    layer.append(ex)
            out.append(layer)
        return out

    def _scales_at(self, s, rows, cols):
        """Where a matrix's UE4M3 scales are read (see _scales): the plain tensor, or the CSF stream pair stored in its
        place."""
        ck = self.ck
        if s + CSF_FIXED not in ck.t:
            ck.need(s, "F8_E4M3", (rows, cols // 16))
            return ck.t[s][0], ck.t[s][1], ck.t[s][3]
        if rows % 16:
            raise S.ConvertError(f"{s}{CSF_FIXED}: a CSF stream codes whole slabs of 16 rows, the matrix has {rows}")
        ck.need(s + CSF_FIXED, "U8", (rows // 16, 16 + cols // 2))
        ck.need(s + CSF_EXC, "U32")
        f, x = ck.t[s + CSF_FIXED], ck.t[s + CSF_EXC]
        if len(x[3]) != 1:
            raise S.ConvertError(f"{s}{CSF_EXC} has shape {x[3]}; it is one row of words")
        self.csf = True
        return (f[0], f[1], f[3]), (x[0], x[1], x[3][0])

    def repack_text(self) -> str:
        """How a BF16 or FP8 checkpoint's experts were rounded, for meta.checkpoint.experts.repack."""
        st = self.stats
        rule = "per 16 the UE4M3 scale of least squared error among half to four times amax / 6, nearest E2M1"
        if st is not None and st[2] is not None:
            rule = ("columns rounded in order with error feedback through the inverse of each expert's input second "
                    "moment (GPTQ, damp 0.01, blocks of 128), each 16 values' UE4M3 scale the one of least weighted "
                    "squared error among half to four times amax / 6 when its group is reached; gate and up: the "
                    "layer's routed input correlation scaled by the expert's own mean squares; down: "
                    + ("the expert's own routed second moment" if st[3] is not None else "the same for its inputs"))
        elif st is not None:
            rule += ", each column's error weighed by the mean square of the expert's routed inputs"
        return ("dequantized and quantized to NVFP4" + (" against calibration statistics (--expert-stats)" if st else "")
                + ": matrix scale amax / (6 * 448), " + rule)

    def layout_text(self) -> bytes:
        return S.nvfp4_layout_text(self.n_expert, self.total, self.layout)

    def jobs(self, group: int):
        for l in range(self.n_layers):
            for s in range(0, self.n_expert, group):
                n = min(group, self.n_expert - s)
                if self.stats is None:
                    yield self.entries[l][s:s + n], n
                    continue
                w = [(self.stats[0][l][e], self.stats[1][l][e]) for e in range(s, s + n)]
                yield (self.entries[l][s:s + n], n, w, None if self.stats[2] is None else self.stats[2][l],
                       None if self.stats[3] is None else self.stats[3][l][s:s + n])

    def chunks(self, pool, group: int | None = None, depth: int = 32):
        if self.device == "cuda":
            yield from self._cuda_chunks(pool)
            return
        for b in bounded_imap(pool, _expert_job, self.jobs(group or 32), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


    def _cuda_chunks(self, pool):
        """The experts rounded on the GPU (nvfp4_gptq_cuda), a layer at a time and `batch` experts of a role at once;
        the pool reads the matrices."""
        import nvfp4_gptq_cuda as G
        st = self.stats
        for l in range(self.n_layers):
            got = [[None] * 3 for _ in range(self.n_expert)]
            for r in range(3):
                for s in range(0, self.n_expert, self.batch):
                    ex = range(s, min(s + self.batch, self.n_expert))
                    xs = list(pool.imap(_source_matrix, [self.entries[l][e][r] for e in ex]))
                    for x in xs:
                        if isinstance(x, str):
                            raise S.ConvertError(x)
                    cw = h = corr = None
                    if st is not None:
                        cw = np.stack([st[r // 2][l][e] for e in ex])
                        if r == 2 and st[3] is not None:
                            h = st[3][l][s:s + len(ex)]
                        elif st[2] is not None:
                            corr = st[2][l][r // 2]
                    for e, q in zip(ex, G.quantize(np.stack(xs), cw, h, corr)):
                        got[e][r] = q
            out = []
            for e in range(self.n_expert):
                t = np.array([q[2] for q in got[e]] + [0.0], dtype="<f4")
                if not (np.isfinite(t).all() and (t[:3] > 0).all()):
                    raise S.ConvertError(f"layer {l} expert {e}: a matrix scale that is not finite and positive")
                out.append(np.concatenate([nvfp4_rows(q[0], q[1]) for q in got[e]]).tobytes())
                out.append(t.tobytes())
            yield b"".join(out)


MXFP8 = 46


def mxfp8_expert_bytes(h: int, ff: int) -> int:
    """An MXFP8 expert blob [gate | up | down]: 132 bytes per 128 values, no tail (h and ff multiples of 128)."""
    return 2 * ff * (h // 128 * 132) + h * (ff // 128 * 132)


def _mxfp8_expert_job(entries):
    """MXFP8 blobs of a run of BF16 experts ([expert][role] source entries), or a message on a non-finite value."""
    out = []
    for ex in entries:
        for ent in ex:
            x = _source_matrix(ent)
            if isinstance(x, str):
                return x
            out.append(mxfp8_matrix(x))
    return b"".join(out)


class ExpertsMxfp8:
    """The routed experts of `layers` rounded once from a BF16 checkpoint's weights to MXFP8 (mxfp8_matrix), gate, up
    and down alike; every other layer keeps its blobs in `base` (path, the experts section's offset, its layout lines)."""

    GROUP = 8      # experts a job rounds

    def __init__(self, ck: Checkpoint, layers: list[int], base_layout: list[tuple[int, int, int, int, int]] | None = None,
                 base: tuple | None = None):
        """`base_layout` and `base` (see above) are None for a pack whose every layer is MXFP8, with no other pack to keep."""
        ce = CheckpointExperts(ck)
        if not ce.quantized or ce.source_form != "bf16":
            raise S.ConvertError("--experts-mxfp8 rounds a BF16 checkpoint's experts; this checkpoint's are not BF16")
        tc = ck.text
        self.h, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        if self.h % 128 or self.ff % 128:
            raise S.ConvertError(f"MXFP8 experts need widths that are multiples of 128, not {self.h} x {self.ff}")
        self.n_layers, self.n_expert = ce.n_layers, ce.n_expert
        bad = sorted(set(layers) - set(range(self.n_layers)))
        if bad:
            raise S.ConvertError(f"--experts-mxfp8: layers {bad} do not exist (the model has {self.n_layers})")
        if base_layout is None:
            if sorted(set(layers)) != list(range(self.n_layers)):
                raise S.ConvertError(f"--experts-mxfp8 without a base pack names every layer (0-{self.n_layers - 1})")
            base_layout, base = [(l, MXFP8, MXFP8, 0, 0) for l in range(self.n_layers)], (None, 0)
        if [x[0] for x in base_layout] != list(range(self.n_layers)):
            raise S.ConvertError("the base pack's expert layout does not list every layer once, in order")
        self.layers = frozenset(layers)
        self.entries = [[[ex[r] for r in range(3)] for ex in layer] for layer in ce.entries]
        self.base_path, self.base_off = base
        self.blob = mxfp8_expert_bytes(self.h, self.ff)
        self.layout, off = [], 0
        for l, gt, dt, boff, bb in base_layout:
            if l in self.layers:
                gt, dt, bb = MXFP8, MXFP8, self.blob
            self.layout.append((l, gt, dt, off, bb, boff))
            off += bb * self.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        return S.nvfp4_layout_text(self.n_expert, self.total, [x[:5] for x in self.layout])

    def parts(self, pool, depth: int = 16):
        """The experts section as add_parts parts: a layer's MXFP8 blobs streamed, another layer's base bytes copied."""
        from model_file import Stream
        for l, _, _, _, bb, boff in self.layout:
            if l not in self.layers:
                yield (self.base_path, self.base_off + boff, bb * self.n_expert)
                continue

            def chunks(l=l):
                jobs = (self.entries[l][s:s + self.GROUP] for s in range(0, self.n_expert, self.GROUP))
                for b in bounded_imap(pool, _mxfp8_expert_job, jobs, depth):
                    if isinstance(b, str):
                        raise S.ConvertError(f"layer {l}: {b}")
                    yield b
            yield Stream(bb * self.n_expert, chunks())

    def repack_text(self) -> str:
        return ("layers " + ", ".join(map(str, sorted(self.layers))) + ": rounded once from the BF16 weights to MXFP8 "
                "(type 46; gate, up and down): per 32 values the UE8M0 scale that brings the largest magnitude within "
                "448, E4M3 to nearest (ties to even); no tail")


# ------------------------------------------------------------------ every other language-model tensor
# How each checkpoint tensor becomes a GGUF tensor: (GGUF name, stored type, transform). "MAT" is a projection
# quantized from BF16 (Q6_K when its rows are whole 256-value blocks and Q6_K is asked for, else Q8_0).
#   id     the values as they are             norm   + 1 (the RMSNorm weights are stored as offsets from 1)
#   heads  rows in the GGUF value-head order  negexp -exp, in the GGUF value-head order (A from A_log)
#   conv   [C, 1, K] -> [C, K]                gconv  conv, value-channel rows in the GGUF order
#   vrows  rows after the q and k parts in the GGUF value-head order;  zrows  all rows in it;  vcols  columns in it
LAYER = {
    "attn_hyper_connection.block_inject_weight.weight": ("hc_attn_inject.weight", "BF16", "id"),
    "attn_hyper_connection.hc_norm.weight": ("hc_attn_norm.weight", "F32", "norm"),
    "attn_hyper_connection.input_mix_weight_down.weight": ("hc_attn_down.weight", "BF16", "id"),
    "attn_hyper_connection.input_mix_weight_up.weight": ("hc_attn_up.weight", "BF16", "id"),
    "mlp_hyper_connection.block_inject_weight.weight": ("hc_ffn_inject.weight", "BF16", "id"),
    "mlp_hyper_connection.hc_norm.weight": ("hc_ffn_norm.weight", "F32", "norm"),
    "mlp_hyper_connection.input_mix_weight_down.weight": ("hc_ffn_down.weight", "BF16", "id"),
    "mlp_hyper_connection.input_mix_weight_up.weight": ("hc_ffn_up.weight", "BF16", "id"),
    "linear_attn.A_log": ("ssm_a", "F32", "negexp"),
    "linear_attn.conv1d.weight": ("ssm_conv1d.weight", "F32", "gconv"),
    "linear_attn.dt_bias": ("ssm_dt.bias", "F32", "heads"),
    "linear_attn.in_proj_a.weight": ("ssm_alpha.weight", "BF16", "heads"),
    "linear_attn.in_proj_b.weight": ("ssm_beta.weight", "BF16", "heads"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight", "MAT", "vrows"),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight", "MAT", "zrows"),
    "linear_attn.norm.weight": ("ssm_norm.weight", "F32", "id"),
    "linear_attn.out_proj.weight": ("ssm_out.weight", "MAT", "vcols"),
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "MAT", "id"),         # the dense architecture's MLP (no experts)
    "mlp.up_proj.weight": ("ffn_up.weight", "MAT", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "MAT", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "MAT", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "MAT", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
    "ple.conv1d.weight": ("ple_conv1d.weight", "F16", "conv"),
    "ple.key_proj.weight": ("ple_key.weight", "BF16", "id"),
    "ple.value_proj.weight": ("ple_value.weight", "BF16", "id"),
    "ple.norm_conv.weight": ("ple_norm_conv.weight", "F32", "norm"),
    "ple.norm_key.weight": ("ple_norm_key.weight", "F32", "norm"),
    "ple.norm_query.weight": ("ple_norm_query.weight", "F32", "norm"),
    "self_attn.indexer.k_layernorm.weight": ("indexer.k_norm.weight", "F32", "norm"),
    "self_attn.indexer.q_layernorm.weight": ("indexer.q_norm.weight", "F32", "norm"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32", "norm"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32", "norm"),
    "self_attn.k_proj.weight": ("attn_k.weight", "MAT", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "MAT", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "MAT", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "MAT", "id"),
}
# the indexer's fused projection: its first rows are q (heads x head width), the rest k
INDEXER_QK = "self_attn.indexer.index_qk_proj.weight"
GLOBAL = {
    "lm_head.weight": ("output.weight", "Q8_0", "id"),
    "model.language_model.embed_tokens.weight": ("token_embd.weight", "Q8_0", "id"),
    "model.language_model.hyper_connection_mixer.hc_norm.weight": ("output_hc_norm.weight", "F32", "norm"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": ("output_hc_down.weight", "BF16", "id"),
    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": ("output_hc_up.weight", "BF16", "id"),
}
# read for the metadata or written elsewhere (experts, the n-gram table); the drafter and vision come from the base pack
SKIP = re.compile(r"^(mtp\.|model\.visual\.|model\.language_model\.layers\.\d+\.(mlp\.experts\.|ple\.ple_embedding\.))")
QUANT_SIDE = re.compile(r"\.(weight_scale|weight_scale_2|input_scale|weight_global_scale|input_global_scale)$")
METHODS = {
    "id": "as stored",
    "norm": "bf16 + 1 in f32 (exact)",
    "heads": "value-head rows in the GGUF order",
    "negexp": "-exp(A_log), computed in f64 and rounded once to f32, value heads in the GGUF order",
    "conv": "[C, 1, K] -> [C, K]",
    "gconv": "[C, 1, K] -> [C, K], value channels in the GGUF head order",
    "vrows": "rows after q and k in the GGUF value-head order",
    "zrows": "rows in the GGUF value-head order",
    "vcols": "columns in the GGUF value-head order",
    "split": "the fused indexer projection split into q and k rows",
}


class Tensor:
    """One GGUF tensor made from a checkpoint tensor: `ne` is the GGUF shape (fastest dimension first)."""

    def __init__(self, name, type_name, src, how, ne, rows=None, qsrc=None):
        self.name, self.type_name, self.src, self.how, self.ne, self.rows = name, type_name, src, how, ne, rows
        self.qsrc = qsrc
        self.type_id = TYPE_ID[type_name]
        self.shape = ne

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "F16": 2 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34, "Q6_K": n // 256 * 210}[self.type_name]


def _index(how: str, n: int, first: int, v_heads: int = S.GDN_V_HEADS, k_heads: int = S.GDN_K_HEADS,
           head: int = S.GDN_HEAD) -> np.ndarray | None:
    if how in ("heads", "negexp"):
        return S.gdn_block_source(v_heads, k_heads)
    if how in ("vrows", "gconv"):
        return S.gdn_index(n, first, v_heads, k_heads, head)
    if how in ("zrows", "vcols"):
        return S.gdn_index(n, 0, v_heads, k_heads, head)
    return None


class CheckpointDense:
    """Every language-model tensor but the routed experts and the n-gram table, in the checkpoint's order, with
    `bytes(name)` the stored bytes of a float tensor and `chunks(name, pool)` the streamed bytes of a quantized one.
    `where` and `bytes` are what model_sections.Dense reads."""

    def __init__(self, ck: Checkpoint, q6k: bool = True, require_complete: bool = True):
        tc = ck.text
        self.ck, self.q6k = ck, q6k
        self.gdn = (int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"]), int(tc["linear_key_head_dim"]))
        if int(tc["linear_value_head_dim"]) != self.gdn[2] or self.gdn[1] % self.gdn[0]:
            raise S.ConvertError("the GDN heads: key and value heads must share a width, value heads a multiple of key heads")
        self.gdn_first = 2 * self.gdn[0] * self.gdn[2]      # q and k channels ahead of the value channels
        self.qk_rows = int(tc["indexer_n_heads"]) * int(tc["indexer_head_dim"])
        self.tensors: dict[str, Tensor] = {}
        self.sources: dict[str, str] = {}      # GGUF name -> how its checkpoint tensor stores its values
        unknown = []
        for k in ck.order:
            _, _, dt, shape, _ = ck.t[k]
            if SKIP.match(k):
                continue
            if QUANT_SIDE.search(k):     # a quantization sidecar: `_source` reads it with its tensor
                continue
            m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.+)", k)
            if m and m.group(2) == INDEXER_QK:
                rows = shape[0] - self.qk_rows
                qsrc, how = self._source(k, dt, shape)
                for nm, r in (("indexer.q_proj.weight", (0, self.qk_rows)), ("indexer.k_proj.weight", (self.qk_rows, shape[0]))):
                    self._add(f"blk.{m.group(1)}.{nm}", "BF16", k, "split", [shape[1], r[1] - r[0]], r, qsrc, how)
                continue
            rule = LAYER.get(m.group(2)) if m else GLOBAL.get(k)
            if rule is None:
                unknown.append(k)
                continue
            qsrc, how = self._source(k, dt, shape, f32=rule[1] == "F32")
            name = f"blk.{m.group(1)}.{rule[0]}" if m else rule[0]
            ty, transform = rule[1], rule[2]
            if transform in ("conv", "gconv"):
                if len(shape) != 3 or shape[1] != 1:
                    raise S.ConvertError(f"{k}: a conv weight of shape {shape}")
                ne = [shape[2], shape[0]]
            else:
                # an NVFP4 source stores two values per byte: its file shape is [rows, columns / 2]
                ne = [shape[1] * 2, shape[0]] if qsrc is not None and qsrc["kind"] == "nvfp4" \
                    else list(reversed(shape))
            if ty == "MAT":
                ty = self._mat_type(k, ne)
            if ty in ("Q8_0", "Q6_K") and (len(ne) != 2 or ne[0] % 32):
                raise S.ConvertError(f"{k}: rows of {ne[0]} values cannot be {ty}")
            self._add(name, ty, k, transform, ne, None, qsrc, how)
        if unknown:
            raise S.ConvertError("checkpoint tensors with no GGUF counterpart: " + ", ".join(unknown[:8])
                                 + (f" ... and {len(unknown) - 8} more" if len(unknown) > 8 else ""))
        if require_complete:
            self._check_complete(tc)
        self.where = {n: (None, t, ck.t[t.src][0]) for n, t in self.tensors.items()}

    def _mat_type(self, key, ne) -> str:
        """The type a projection `key` of GGUF shape `ne` is stored as."""
        return "Q6_K" if self.q6k and ne[0] % S.Q6K_BLOCK == 0 else "Q8_0"

    def _source(self, name, dt, shape, f32=False):
        """How a checkpoint tensor stores its values, and that in words: (qsrc or None, description). F32 is read only
        for a tensor the pack stores as F32 (`f32`)."""
        if dt == "BF16":
            return None, "bf16"
        if dt == "F32" and f32:
            return None, "f32"
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        scale = base + ".weight_scale"
        if dt == "F8_E4M3" and scale not in self.ck.t and base + ".weight_scale_inv" in self.ck.t:
            # Qwen's FP8 releases: one FP32 scale per 128 x 128 block (`weight_scale_inv`, the factor the codes are multiplied by)
            p, off, sdt, sshape, _ = self.ck.t[base + ".weight_scale_inv"]
            rows, cols = shape[0], int(np.prod(shape[1:]))
            if sdt not in ("F32", "BF16") or sshape != [-(-rows // FP8_BLOCK), -(-cols // FP8_BLOCK)]:
                raise S.ConvertError(f"{name}: a block FP8 scale must be F32 [{-(-rows // FP8_BLOCK)}, {-(-cols // FP8_BLOCK)}], "
                                     f"not {sdt} {sshape}")
            return {"kind": "fp8b", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                    "scales": np.asarray(self.ck.values(base + ".weight_scale_inv"), np.float32)}, \
                "fp8 (E4M3 codes, one FP32 scale per 128 x 128 block)"
        if dt == "F8_E4M3":
            if scale not in self.ck.t:
                raise S.ConvertError(f"{name} is F8_E4M3 and has no weight_scale")
            p, off, sdt, sshape, _ = self.ck.t[scale]
            rows, cols = shape[0], int(np.prod(shape[1:]))
            if sdt == "U8" and sshape == [rows, cols // 32]:
                return {"kind": "mxfp8", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scales": (p, off)}, "mxfp8 (E4M3 codes, one E8M0 scale per 32 values)"
            if sdt in ("F32", "BF16") and sshape in ([], [1]):
                return {"kind": "fp8", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scale": float(np.asarray(self.ck.values(scale)).reshape(-1)[0])}, \
                    f"fp8 (E4M3 codes, one {sdt} scale)"
            if sdt in ("F32", "BF16") and sshape in ([rows, 1], [rows]):      # llm-compressor's per-channel FP8
                return {"kind": "fp8c", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                        "scales": np.asarray(self.ck.values(scale), np.float32).reshape(rows, 1)}, \
                    f"fp8 (E4M3 codes, one {sdt} scale per output channel)"
            raise S.ConvertError(f"{name} is F8_E4M3 with a {sdt} weight_scale of shape {sshape}")
        if dt == "U8" and len(shape) == 2:
            rows, cols = shape[0], shape[1] * 2
            scale2 = base + ".weight_scale_2"
            if scale not in self.ck.t or scale2 not in self.ck.t:
                raise S.ConvertError(f"{name} is U8 (NVFP4 codes) and has no weight_scale and weight_scale_2")
            sp, soff, sdt, sshape, _ = self.ck.t[scale]
            if sdt != "F8_E4M3" or sshape != [rows, cols // 16]:
                raise S.ConvertError(f"{name}: an NVFP4 scale must be F8_E4M3 [{rows}, {cols // 16}], not {sdt} {sshape}")
            self.ck.need(scale2, "F32", ())
            return {"kind": "nvfp4", "codes": (self.ck.t[name][0], self.ck.t[name][1]),
                    "scales": (sp, soff), "scale": float(np.asarray(self.ck.values(scale2)).reshape(-1)[0])}, \
                "nvfp4 (E2M1 codes, one E4M3 scale per 16, one FP32 matrix scale)"
        raise S.ConvertError(f"{name} is {dt}; the dense tensors are read from BF16, MXFP8, FP8 or NVFP4, "
                             "the F32 ones also from F32")

    def _check_complete(self, tc):
        """Refuses a checkpoint that lacks a tensor the engine reads (each layer's by its type) or has a layer the
        config does not."""
        n_layers, kinds = int(tc["num_hidden_layers"]), tc["layer_types"]
        for name in self.tensors:
            m = re.match(r"blk\.(\d+)\.", name)
            if m and int(m.group(1)) >= n_layers:
                raise S.ConvertError(f"{self.tensors[name].src}: the config has {n_layers} layers")
        need = [rule[0] for rule in GLOBAL.values()]
        dense = tc.get("model_type") in Q.DENSE_TYPES
        ple_layers = {int(m.group(1)) for name in self.tensors for m in [re.match(r"blk\.(\d+)\.ple_", name)] if m}
        for l in range(n_layers):
            if kinds[l] != "linear_attention" and kinds[l] not in Q.QSA_NAMES:
                raise S.ConvertError(f"config.json: layer {l} is {kinds[l]}")
            for key, rule in LAYER.items():
                part = key.split(".")[0]
                routed = key.startswith(("mlp.gate.", "mlp.shared_expert"))   # the routed MLP's tensors; the dense MLP's are the others
                if part == "mlp" and routed == dense:
                    continue
                if part == "linear_attn" and kinds[l] != "linear_attention" \
                        or part == "self_attn" and kinds[l] == "linear_attention" \
                        or part == "ple" and l not in ple_layers:
                    continue
                need.append(f"blk.{l}.{rule[0]}")
            if kinds[l] in Q.QSA_NAMES:
                need += [f"blk.{l}.indexer.q_proj.weight", f"blk.{l}.indexer.k_proj.weight"]
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the engine reads: " + ", ".join(missing[:8])
                                 + (f" ... and {len(missing) - 8} more" if len(missing) > 8 else ""))

    def _add(self, name, ty, src, how, ne, rows=None, qsrc=None, source_how="bf16"):
        if name in self.tensors:
            raise S.ConvertError(f"two checkpoint tensors map to {name}")
        self.tensors[name] = Tensor(name, ty, src, how, ne, rows, qsrc)
        self.sources[name] = source_how

    def values(self, name) -> np.ndarray:
        """A float tensor's values in the GGUF order, as float32 [ne1, ne0]."""
        t = self.tensors[name]
        if t.qsrc is None:
            x = self.ck.values(t.src)
        else:
            _, _, _, shape, _ = self.ck.t[t.src]
            if len(shape) != 2:
                raise S.ConvertError(f"{t.src} is quantized and has {len(shape)} dimensions; the reader takes 2")
            cols = shape[1] * 2 if t.qsrc["kind"] == "nvfp4" else shape[1]
            x = _source_rows(t.qsrc, cols, shape[0], np.arange(shape[0]))
        if t.how in ("conv", "gconv"):
            x = x[:, 0, :]
        if t.how == "split":
            x = x[t.rows[0]:t.rows[1]]
        if t.how == "norm":
            x = x + np.float32(1)
        if t.how == "negexp":
            x = (-np.exp(x.astype(np.float64))).astype(np.float32)
        idx = _index(t.how, x.shape[0], self.gdn_first, self.gdn[1], self.gdn[0], self.gdn[2])
        if idx is not None:
            x = x[idx]
        return np.ascontiguousarray(x, dtype=np.float32)

    def bytes(self, name) -> np.ndarray:
        t = self.tensors[name]
        if t.type_name not in ("F32", "F16", "BF16"):
            raise S.ConvertError(f"{name} is {t.type_name}; read it with chunks()")
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        if t.type_name == "F32":
            out = x.astype("<f4")
        elif t.type_name == "F16":
            try:
                out = S.f16_values(x, name).astype("<f2")
            except ValueError as e:
                raise S.ConvertError(str(e)) from None
        else:
            u = x.view(np.uint32)
            if np.count_nonzero(u & 0xFFFF):
                raise S.ConvertError(f"{name}: a value that is not BF16")
            out = (u >> 16).astype("<u2")
        return np.frombuffer(out.tobytes(), dtype=np.uint8)

    def jobs(self, name):
        t = self.tensors[name]
        ne0, ne1 = t.ne
        step = max(1, VALUES_PER_JOB // ne0)
        kind = {"vrows": "rows", "zrows": "rows", "vcols": "cols"}.get(t.how)
        first = self.gdn_first if t.how == "vrows" else 0
        src = t.qsrc if t.qsrc is not None else {"kind": "bf16", "path": str(self.ck.t[t.src][0]),
                                                 "off": self.ck.t[t.src][1]}
        for r in range(0, ne1, step):
            yield (src, ne0, ne1, r, min(step, ne1 - r), kind, first, t.type_name, self.gdn)

    def chunks(self, name, pool, depth: int = 64):
        for b in bounded_imap(pool, _mat_job, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


I8_ALIGN = 256
F16_MIN_NORMAL = 2.0 ** -14
I8_SCALE_TYPES = {"fp32": np.float32, "fp16": np.float16}


def i8_quantize(x: np.ndarray, scale: str = "fp32") -> tuple[np.ndarray, np.ndarray]:
    """Rows [rows, K] float32 -> (int8 codes [rows, K], one scale per row [rows] as `scale`, fp32 or fp16): symmetric,
    a row scaled by amax / 127 rounded to the scale type, the codes rounded against that stored scale to nearest with
    ties to even and clamped to 127 (a zero scale's codes are 0)."""
    sq = (np.abs(x).max(1) / np.float32(127)).astype(I8_SCALE_TYPES[scale])
    s = sq.astype(np.float32)
    q = np.clip(np.rint(x / np.where(s > 0, s, 1)[:, None]), -127, 127) * (s > 0)[:, None]
    return q.astype(np.int8), sq


def _i8_job(args):
    """Rows [row0, row0 + rows) of a projection in the order the pack stores it -> (int8 codes bytes, scales [rows])."""
    src, ne0, src_rows, row0, rows, kind, first, base, (k_heads, v_heads, head), scale = args
    idx = np.arange(row0, row0 + rows)
    if kind == "rows":
        idx = S.gdn_index(src_rows, first, v_heads, k_heads, head)[idx]
    x = _source_rows(src, ne0, src_rows, idx + base)
    if kind == "cols":
        x = x[:, S.gdn_index(ne0, 0, v_heads, k_heads, head)]
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        return "a non-finite value"
    q, sc = i8_quantize(x, scale)
    return q.tobytes(), sc


class DenseInt8:
    """The `dense_i8` section: the dense projections as int8 for the engine's int8 GEMMs. The layers' projections the
    gguf section stores as Q6_K or Q8_0 and the QSA indexer's q and k (GGUF names, rows in the GGUF order), and the
    draft layer's projections mtp/dense stores as Q8_0 (named `mtp.` + their mtp/dense name, rows as stored), and the
    hyper-connections' down and up matrices (beside their BF16 copies, which stay). Per
    tensor, I8_ALIGN-aligned: the codes [out][in] row-major, then one scale per row [out], FP32 or FP16. `record()` is
    meta.dense_i8; `replaced` names the gguf tensors it stands in for: the layers' Q6_K / Q8_0 projections (the engine
    reads the indexer's BF16 q and k, the draft layer's Q8_0 and the hyper-connections' BF16 from their own copies)."""

    SECTION = "dense_i8"

    def __init__(self, dense: CheckpointDense, scale: str = "fp32"):
        if scale not in I8_SCALE_TYPES:
            raise S.ConvertError(f"an int8 scale is fp32 or fp16, not {scale}")
        self.dense, self.scale = dense, scale
        self.scale_bytes = np.dtype(I8_SCALE_TYPES[scale]).itemsize
        self.plan = []        # (name, in, out, job source)
        self.replaced = []
        for name, t in dense.tensors.items():
            if not name.startswith("blk.") or not (t.type_name in ("Q6_K", "Q8_0")
                                                   or name.endswith(("indexer.q_proj.weight", "indexer.k_proj.weight"))):
                continue      # the token embedding, the head and the small BF16 tensors stay where they are
            self.plan.append((name, int(t.ne[0]), int(t.ne[1]), ("gguf", name)))
            if t.type_name in ("Q6_K", "Q8_0"):
                self.replaced.append(name)
        for name, t in dense.tensors.items():      # the hyper-connections' mixing matrices; their BF16 copies stay (hc8)
            if re.fullmatch(r"blk\.\d+\.hc_(attn|ffn)_(down|up)\.weight", name):
                self.plan.append((name, int(t.ne[0]), int(t.ne[1]), ("gguf", name)))
        ck = dense.ck
        for n in sorted(ck.t):
            short = n[len("mtp."):] if n.startswith("mtp.") else None
            short = short[len("layers.0."):] if short and short.startswith("layers.0.") else short
            if short in S.MTP_Q8:
                shape = ck.t[n][3]
                self.plan.append(("mtp." + short, int(np.prod(shape[1:])), int(shape[0]), ("mtp", n)))
        self.tensors, at = {}, 0
        for name, k, n, _ in self.plan:
            scales = at + k * n + (-(k * n)) % I8_ALIGN
            self.tensors[name] = {"offset": at, "in": k, "out": n, "scales_offset": scales}
            at = scales + self.scale_bytes * n
            at += (-at) % I8_ALIGN
        self.total = at

    def jobs(self, k, n, where):
        d = self.dense
        if where[0] == "mtp":
            p, off, dt, shape, _ = d.ck.t[where[1]]
            if dt == "BF16":
                src = {"kind": "bf16", "path": str(p), "off": off}
            else:
                src, _ = d._source(where[1], dt, shape)
                if src is None:
                    raise S.ConvertError(f"{where[1]} is {dt}; the int8 copy reads BF16 or quantized projections")
            kind, first, base, src_rows = None, 0, 0, n
        else:
            t = d.tensors[where[1]]
            if t.how not in ("id", "vrows", "zrows", "vcols", "split"):
                raise S.ConvertError(f"{where[1]}: the int8 copy does not take the {t.how} transform")
            kind = {"vrows": "rows", "zrows": "rows", "vcols": "cols"}.get(t.how)
            first = d.gdn_first if t.how == "vrows" else 0
            base = t.rows[0] if t.how == "split" else 0
            src_rows = int(d.ck.t[t.src][3][0])
            src = t.qsrc if t.qsrc is not None else {"kind": "bf16", "path": str(d.ck.t[t.src][0]), "off": d.ck.t[t.src][1]}
        step = max(1, VALUES_PER_JOB // k)
        for r in range(0, n, step):
            yield (src, k, src_rows, r, min(step, n - r), kind, first, base, d.gdn, self.scale)

    def chunks(self, pool, depth: int = 64):
        at = 0
        for name, k, n, where in self.plan:
            scales = []
            for b in bounded_imap(pool, _i8_job, self.jobs(k, n, where), depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"{name}: {b}")
                yield b[0]
                scales.append(b[1])
            sq = np.concatenate(scales)
            rec = self.tensors[name]
            rec["scales_zero"] = int((sq == 0).sum())
            if self.scale == "fp16":
                rec["scales_subnormal"] = int(((sq > 0) & (sq < F16_MIN_NORMAL)).sum())
            pad = rec["scales_offset"] - rec["offset"] - k * n
            sc = np.ascontiguousarray(sq, dtype=sq.dtype.newbyteorder("<")).tobytes()      # [out]
            end = rec["scales_offset"] + len(sc)
            yield b"\0" * pad + sc + b"\0" * ((-end) % I8_ALIGN)
            at = end + (-end) % I8_ALIGN
        assert at == self.total

    def record(self, only: bool) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "block": "row", "scale": self.scale,
                "align": I8_ALIGN,
                "codes": "int8 [out][in] row-major; a layer tensor's rows in the GGUF order of its name, a draft "
                         "tensor's (mtp. + its mtp/dense name) as mtp/dense stores them",
                "scales": f"{self.scale} [out]: amax / 127 of each row, rounded to {self.scale}; the codes rounded "
                          "against it to nearest, ties to even, clamped to +-127",
                "only_copy": only, "from": "the checkpoint's projections as stored", "tensors": self.tensors}


class HeadInt8:
    """The `head_i8` section: the output head as int8 rows for the engine's W8A8 head GEMM, rounded once from the
    checkpoint's BF16 lm_head (never from the Q8_0 copy). Codes [vocab][in] row-major, I8_ALIGN-aligned, then one FP32
    scale per row: amax / 127 of the row, the codes rounded against it to nearest, ties to even, clamped to +-127."""

    SECTION = "head_i8"

    def __init__(self, ck: "Checkpoint"):
        if "lm_head.weight" not in ck.t:
            raise S.ConvertError("the checkpoint has no lm_head.weight")
        p, off, dt, shape, _ = ck.t["lm_head.weight"]
        if dt != "BF16" or len(shape) != 2:
            raise S.ConvertError(f"lm_head.weight is {dt} {shape}; the int8 head reads a BF16 matrix")
        self.src = {"kind": "bf16", "path": str(p), "off": off}
        self.n, self.k = int(shape[0]), int(shape[1])
        self.scales_offset = self.k * self.n + (-(self.k * self.n)) % I8_ALIGN
        end = self.scales_offset + 4 * self.n
        self.total = end + (-end) % I8_ALIGN

    def chunks(self, pool, depth: int = 64):
        step = max(1, VALUES_PER_JOB // self.k)
        jobs = ((self.src, self.k, self.n, r, min(step, self.n - r), None, 0, 0, (0, 0, 0), "fp32")
                for r in range(0, self.n, step))
        scales = []
        for b in bounded_imap(pool, _i8_job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"lm_head.weight: {b}")
            yield b[0]
            scales.append(b[1])
        sq = np.concatenate(scales).astype("<f4")
        pad = self.scales_offset - self.k * self.n
        sc = sq.tobytes()
        end = self.scales_offset + len(sc)
        yield b"\0" * pad + sc + b"\0" * ((-end) % I8_ALIGN)

    def record(self) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "in": self.k, "out": self.n, "align": I8_ALIGN,
                "scales_offset": self.scales_offset, "scale": "fp32",
                "codes": "int8 [out][in] row-major, the rows of the checkpoint's lm_head.weight",
                "scales": "fp32 [out]: amax / 127 of each row; the codes rounded against it to nearest, ties to even, "
                          "clamped to +-127",
                "from": "the checkpoint's BF16 lm_head.weight, rounded once"}


def fp8_row_quantize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """NInfer's row-scaled FP8 rounding (tools/convert/quantization/fp8_row.py, Apache-2.0): per row the BF16 scale
    RNE(amax / 448) (the smallest subnormal when that underflows), each value times the scale's FP32 reciprocal, clamped
    to +-448 and rounded to the nearest E4M3FN code, ties to even; an all-zero row is zero codes and a zero scale.
    x float32 [rows, cols] -> (codes uint8 [rows, cols], scales as BF16 words uint16 [rows])."""
    rows, cols = x.shape
    codes = np.empty((rows, cols), dtype=np.uint8)
    words = np.empty((rows,), dtype=np.uint16)
    if rows == 0 or cols == 0:
        words.fill(0)
        return codes, words
    chunk_rows = max(1, min(rows, _FP8_ROW_CHUNK // cols))
    e4m3_step = min(_E4M3_CHUNK, chunk_rows * cols)
    mag_buf = np.empty(e4m3_step, dtype=np.uint32)
    tmp_buf = np.empty(e4m3_step, dtype=np.uint32)
    lsb_buf = np.empty(e4m3_step, dtype=np.uint32)
    sub_buf = np.empty(e4m3_step, dtype=np.bool_)
    v_buf = np.empty((chunk_rows, cols), dtype=np.float32)
    is_f32 = x.dtype == np.float32
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        nr = r1 - r0
        xr = np.ascontiguousarray(x[r0:r1], dtype=np.float32) if is_f32 else x[r0:r1]
        v = v_buf[:nr]
        if is_f32:
            np.abs(xr, out=v)
            amax = v.max(axis=1)
        else:
            amax = np.max(np.abs(xr), axis=1)
        zero = amax == np.float32(0.0)
        raw = (amax.astype(np.float64) / 448.0).astype(np.float32)
        bits = raw.view(np.uint32).astype(np.uint64)
        w = ((bits + np.uint64(0x7FFF) + ((bits >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16)).astype(np.uint16)
        w[(w == 0) & ~zero] = 1
        scale = (w.astype(np.uint32) << np.uint32(16)).view(np.float32)
        recip = np.zeros(scale.shape, dtype=np.float32)
        recip[~zero] = (1.0 / scale[~zero].astype(np.float64)).astype(np.float32)
        if is_f32:
            np.multiply(xr, recip[:, None], out=v)
        else:
            np.copyto(v, (xr.astype(np.float64) * recip[:, None].astype(np.float64)).astype(np.float32))
        c_slice = codes[r0:r1]
        _e4m3_f32_into(v.reshape(-1), c_slice.reshape(-1), mag_buf, tmp_buf, lsb_buf, sub_buf, keep_neg_zero=True)
        if not np.isfinite(recip).all():
            nan = np.isnan(v)
            if nan.any():
                c_slice[nan] = np.uint8(0x7D) | np.where(np.signbit(v[nan]), np.uint8(0x80), np.uint8(0))
        if zero.any():
            c_slice[zero] = 0
            w[zero] = 0
        words[r0:r1] = w
    return codes, words


def _fp8_job(args):
    src, ne0, ne1, row0, rows = args
    x = np.ascontiguousarray(_source_rows(src, ne0, ne1, np.arange(row0, row0 + rows)), dtype=np.float32)
    if not np.isfinite(x).all():
        return "a non-finite value"
    q, w = fp8_row_quantize(x)
    return q.tobytes(), w


class HcFp8:
    """The `hc_fp8` section: the hyper-connections' down and up matrices (every layer's attn and ffn pair and the output
    mixer's, and the draft layer's under their hc8 names) as E4M3 codes with one BF16 scale per row, for the engine's FP8 mix chain (NInfer's), rounded once from the
    checkpoint's BF16 matrices. Per tensor, I8_ALIGN-aligned: codes [rows][cols] row-major, then the scales [rows]."""

    SECTION = "hc_fp8"

    def __init__(self, ck: "Checkpoint", draft_only: bool = False):
        """`draft_only`: the draft layer's matrices alone, the section's last tensors, at offsets from their first byte."""
        n_layers = 0 if draft_only else int(ck.text["num_hidden_layers"])
        pre = "model.language_model."
        names = []
        for l in range(n_layers):
            for half, hf in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
                for part in ("down", "up"):
                    names.append((f"blk.{l}.hc_{half}_{part}.weight", f"{pre}layers.{l}.{hf}.input_mix_weight_{part}.weight"))
        for part in () if draft_only else ("down", "up"):
            names.append((f"output_hc_{part}.weight", f"{pre}hyper_connection_mixer.input_mix_weight_{part}.weight"))
        for hf in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):   # the draft layer's
            for part in ("down", "up"):
                n = f"{hf}.input_mix_weight_{part}.weight"
                src = f"mtp.{n}" if hf == "hyper_connection_mixer" else f"mtp.layers.0.{n}"
                if src in ck.t:
                    names.append((f"mtp.{n}", src))
        self.plan, self.entries, off = [], {}, 0
        for gname, cname in names:
            if cname not in ck.t:
                raise S.ConvertError(f"the checkpoint has no {cname}")
            p, o, dt, shape, _ = ck.t[cname]
            if dt != "BF16" or len(shape) != 2:
                raise S.ConvertError(f"{cname} is {dt} {shape}; the FP8 copy reads a BF16 matrix")
            rows, cols = int(shape[0]), int(shape[1])
            codes = rows * cols
            scales = off + codes + (-codes) % I8_ALIGN
            end = scales + 2 * rows
            self.entries[gname] = {"rows": rows, "cols": cols, "codes": off, "scales": scales}
            self.plan.append(({"kind": "bf16", "path": str(p), "off": o}, cols, rows, off, scales, end + (-end) % I8_ALIGN))
            off = end + (-end) % I8_ALIGN
        self.total = off

    def chunks(self, pool, depth: int = 64):
        for src, cols, rows, off, scales_off, end in self.plan:
            step = max(1, VALUES_PER_JOB // cols)
            jobs = ((src, cols, rows, r, min(step, rows - r)) for r in range(0, rows, step))
            words = []
            for b in bounded_imap(pool, _fp8_job, jobs, depth):
                if isinstance(b, str):
                    raise S.ConvertError(f"hc_fp8: {b}")
                yield b[0]
                words.append(b[1])
            sc = np.concatenate(words).astype("<u2").tobytes()
            yield b"\0" * (scales_off - off - rows * cols) + sc + b"\0" * (end - scales_off - len(sc))

    def record(self) -> dict:
        return {"section": self.SECTION, "bytes": self.total, "align": I8_ALIGN, "scale": "bf16",
                "codes": "E4M3FN [rows][cols] row-major", "scales": "BF16 [rows]: RNE(amax / 448) of each row",
                "from": "the checkpoint's BF16 hyper-connection matrices, rounded once (NInfer's fp8_row rounding)",
                "tensors": self.entries}


def _source_rows(src, ne0, ne1, rows: np.ndarray) -> np.ndarray:
    """Rows `rows` of a checkpoint matrix [ne1, ne0] as float32, decoding its MXFP8, FP8 or NVFP4 codes."""
    kind = src["kind"]
    if kind == "bf16":
        mm = np.memmap(src["path"], dtype="<u2", mode="r", offset=src["off"], shape=(ne1, ne0))
        return S._bf16_to_f32(np.ascontiguousarray(mm[rows]))
    cp, co = src["codes"]
    if kind == "fp8":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return E4M3[codes] * np.float32(src["scale"])
    if kind == "fp8c":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return E4M3[codes] * src["scales"][rows]
    if kind == "fp8b":
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        return fp8_block_dequant(codes, src["scales"], rows, ne0)
    if kind == "mxfp8":
        sp, so = src["scales"]
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0))[rows]
        scales = np.memmap(sp, np.uint8, "r", offset=so, shape=(ne1, ne0 // 32))[rows]
        # E8M0: the byte is the exponent of 2, bias 127 (255 is NaN and never written by the producer)
        return E4M3[codes] * np.repeat(np.exp2(scales.astype(np.float32) - np.float32(127.0)), 32, axis=1)
    if kind == "nvfp4":
        sp, so = src["scales"]
        codes = np.memmap(cp, np.uint8, "r", offset=co, shape=(ne1, ne0 // 2))[rows]
        scales = np.memmap(sp, np.uint8, "r", offset=so, shape=(ne1, ne0 // 16))[rows]
        v = np.empty((codes.shape[0], ne0), np.float32)
        v[:, 0::2] = E2M1[codes & 15]
        v[:, 1::2] = E2M1[codes >> 4]
        return v * np.repeat(E4M3[scales] * np.float32(src["scale"]), 16, axis=1)
    raise S.ConvertError(f"unknown checkpoint form {kind}")


def _mat_job(args):
    """Rows [row0, row0 + rows) of a matrix [ne1, ne0] (rows or columns in the GGUF order) as Q6_K or Q8_0."""
    src, ne0, ne1, row0, rows, kind, first, ty, (k_heads, v_heads, head) = args
    idx = np.arange(row0, row0 + rows)
    if kind == "rows":
        idx = S.gdn_index(ne1, first, v_heads, k_heads, head)[idx]
    x = _source_rows(src, ne0, ne1, idx)
    if kind == "cols":
        x = x[:, S.gdn_index(ne0, 0, v_heads, k_heads, head)]
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all():
        return "a non-finite value"
    return S.q6_k(x) if ty == "Q6_K" else S.q8_0(x)


# ------------------------------------------------------------------ metadata and tokenizer
def front_matter(readme: pathlib.Path) -> dict:
    """The simple `key: value` / `key:\\n- item` YAML block at the top of a model card."""
    out, key = {}, None
    if not readme.is_file():
        return out
    lines = readme.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return out
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line.startswith("- ") and key:
            out.setdefault(key, []).append(line[2:].strip())
        elif ":" in line:
            key, v = (s.strip() for s in line.split(":", 1))
            if v:
                out[key] = v
    return out


def f32(v) -> float:
    return float(np.float32(v))


def tokenizer_kv(ck: Checkpoint, pre_name: str = "qwen35", split: str = QWEN35_HF_SPLIT,
                 n_vocab: int | None = None) -> dict:
    """The tokenizer as GGUF metadata (llama.cpp's gpt2 conversion): ids without a token become `[PADn]` (unused),
    added tokens are control tokens when marked special or written `<|...|>`, other added tokens user-defined.
    `pre_name` is the pre-tokenizer the engine runs, `split` the one regex the checkpoint's tokenizer.json must carry
    for it; `n_vocab` the ids kept (default the config's vocab_size)."""
    d = ck.dir
    n_vocab = int(ck.text["vocab_size"]) if n_vocab is None else int(n_vocab)
    if (d / "tokenizer.json").is_file() or not (d / "tiktoken.model").is_file():
        # Qwen4 checkpoints may keep the Hugging Face tokenizer.json in tokenizer-compat/
        td = d if (d / "tokenizer.json").is_file() or not (d / "tokenizer-compat" / "tokenizer.json").is_file() else d / "tokenizer-compat"
        tj = json.loads((td / "tokenizer.json").read_text(encoding="utf-8"))
    else:   # tiktoken-encoded (Qwen4's root): the vocabulary, merges and special tokens come from tiktoken.model and the config
        td, tj = d, TT.tokenizer_json(d, n_vocab)
    tcfg_path = td / "tokenizer_config.json" if (td / "tokenizer_config.json").is_file() else d / "tokenizer_config.json"
    tcfg = json.loads(tcfg_path.read_text(encoding="utf-8"))
    model = tj.get("model", {})
    # Qwen4 hashes like Qwen3.5 but is tiktoken-encoded: a piece that is a vocabulary entry is that token (ignore_merges)
    if pre_name == "qwen35" and model.get("ignore_merges"):
        pre_name = "qwen4"
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: a {model.get('type')} model; only byte-level BPE is converted")
    pre = tj.get("pre_tokenizer") or {}
    splits = [p.get("pattern", {}).get("Regex") for p in pre.get("pretokenizers", []) if p.get("type") == "Split"]
    if splits != [split]:
        raise S.ConvertError(f"tokenizer.json: the pre-tokenizer is not the {pre_name} split")
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    if max(rev) >= n_vocab:
        raise S.ConvertError(f"tokenizer.json: id {max(rev)} is beyond the vocabulary of {n_vocab}")
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(UNUSED)
            continue
        t = rev[i]
        tokens.append(t)
        if i in added:
            special = added[i].get("special") or (t.startswith("<|") and t.endswith("|>"))
            types.append(CONTROL if special else USER_DEFINED)
        else:
            types.append(NORMAL)
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    ids = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": pre_name, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    eos, pad = token_id("eos_token"), token_id("pad_token")
    bos = token_id("bos_token")
    if bos is None:
        bos = gen.get("bos_token_id", ck.text.get("bos_token_id"))
    for k, v in (("eos", eos), ("padding", pad), ("bos", bos)):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tpl = d / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if template:
        kv["tokenizer.chat_template"] = template
    # Qwen4 writes its chat with its own Python encoder (the Jinja template is for compatibility only); serve renders it
    if (d / "encoding_qwen4.py").is_file():
        kv["tokenizer.chat_protocol"] = "qwen4"
    return kv


def inference_kv(ck: Checkpoint) -> dict:
    """The GGUF metadata keys whose values steer inference (the shape of the model, its routing and RoPE, the token ids
    of the config), from config.json: what model_kv stores and what a pack made from another source is compared to."""
    c, tc = ck.config, ck.text
    dense = tc.get("model_type") in Q.DENSE_TYPES
    A = "qwen4exp."
    rope = tc.get("rope_parameters", {})
    head = int(tc["head_dim"])
    kv = {
        A + "block_count": int(tc["num_hidden_layers"]),
        A + "embedding_length": int(tc["hidden_size"]),
        A + "attention.head_count": int(tc["num_attention_heads"]),
        A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        A + "rope.dimension_sections": (list(rope.get("mrope_section", [])) + [0, 0, 0, 0])[:4],
        A + "rope.freq_base": f32(rope.get("rope_theta", tc.get("rope_theta"))),
        A + "attention.layer_norm_rms_epsilon": f32(tc["rms_norm_eps"]),
        A + "attention.key_length": head,
        A + "attention.value_length": head,
        A + "rope.dimension_count": int(head * float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor")))),
    }
    if dense:
        if "image_token_id" in c:
            kv[A + "image_token_id"] = int(c["image_token_id"])
        return kv
    kv.update({
        A + "expert_count": int(tc["num_experts"]),
        A + "expert_used_count": int(tc["num_experts_per_tok"]),
        A + "ple.eos_token_id": int(tc["eos_token_id"]),
        A + "ple.image_token_id": int(c["image_token_id"]),
    })
    return kv


def model_kv(ck: Checkpoint, file_type: int, name: str | None) -> dict:
    """The GGUF metadata the engine reads, from config.json, generation_config.json and the model card."""
    tc = ck.text
    try:
        spec = Q.Spec.from_text_config(tc)
    except Q.SpecError as e:
        raise S.ConvertError(f"config.json: {e}") from None
    A = spec.arch + "."
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = front_matter(d / "README.md")
    kinds = spec.kinds
    ik = inference_kv(ck)
    ple_layers = sorted({int(m.group(1)) for k in ck.t for m in [re.match(r"model\.language_model\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m})
    pes = [f"model.language_model.layers.{l}.ple.ple_embedding." for l in ple_layers]   # one n-gram table per PLE layer
    kv = {"general.architecture": spec.arch, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    bases = card.get("base_model") or []
    bases = [bases] if isinstance(bases, str) else bases
    if bases:
        kv["general.base_model.count"] = len(bases)
        for i, b in enumerate(bases):
            org, _, repo = b.rpartition("/")
            kv[f"general.base_model.{i}.name"] = repo.replace("-", " ")
            if org:
                kv[f"general.base_model.{i}.organization"] = org
            kv[f"general.base_model.{i}.repo_url"] = f"https://huggingface.co/{b}"
    tags = list(card.get("tags") or [])
    if card.get("pipeline_tag") and card["pipeline_tag"] not in tags:
        tags.append(card["pipeline_tag"])
    if tags:
        kv["general.tags"] = tags
    kv.update({
        A + "block_count": ik[A + "block_count"],
        A + "context_length": int(tc["max_position_embeddings"]),
        A + "embedding_length": ik[A + "embedding_length"],
        A + "attention.head_count": ik[A + "attention.head_count"],
        A + "attention.head_count_kv": ik[A + "attention.head_count_kv"],
        A + "rope.dimension_sections": ik[A + "rope.dimension_sections"],
        A + "rope.freq_base": ik[A + "rope.freq_base"],
        A + "attention.layer_norm_rms_epsilon": ik[A + "attention.layer_norm_rms_epsilon"],
        A + "attention.key_length": ik[A + "attention.key_length"],
        A + "attention.value_length": ik[A + "attention.value_length"],
        "general.file_type": file_type,
        A + "ssm.conv_kernel": int(tc["linear_conv_kernel_dim"]),
        A + "ssm.state_size": int(tc["linear_key_head_dim"]),
        A + "ssm.group_count": int(tc["linear_num_key_heads"]),
        A + "ssm.time_step_rank": int(tc["linear_num_value_heads"]),
        A + "ssm.inner_size": int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"]),
        A + "attention.recurrent_layers": [k == "linear_attention" for k in kinds],
        A + "full_attention_interval": next(i + 1 for i, k in enumerate(spec.kinds) if k == Q.QSA),
        A + "rope.dimension_count": ik[A + "rope.dimension_count"],
        A + "hyper_connection.count": int(tc["hc_count"]),
        A + "hyper_connection.low_rank": int(tc["hc_lowrank"]),
        A + "attention.indexer.head_count": int(tc["indexer_n_heads"]),
        A + "attention.indexer.key_length": int(tc["indexer_head_dim"]),
        A + "attention.indexer.top_k": int(tc["indexer_budget"]),
        A + "attention.compress_ratios": [spec.idx_ratio if k == Q.QSA else 0 for k in spec.kinds],
        A + "ssm.output_gate_activation": spec.gate_act,
        A + "rope.mrope_interleaved": spec.mrope_interleaved,
        "general.quantization_version": 2,
    })
    if spec.dense:
        kv[A + "feed_forward_length"] = spec.dense_ff
        if A + "image_token_id" in ik:
            kv[A + "image_token_id"] = ik[A + "image_token_id"]
    else:
        kv.update({
            A + "expert_count": ik[A + "expert_count"],
            A + "expert_used_count": ik[A + "expert_used_count"],
            A + "expert_feed_forward_length": int(tc["moe_intermediate_size"]),
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
            A + "expert_weights_norm": spec.norm_topk,
            A + "ple.eos_token_id": ik[A + "ple.eos_token_id"],
            A + "ple.image_token_id": ik[A + "ple.image_token_id"],
        })
    if ple_layers:     # a model without per-layer embeddings names none of these
        kv.update({
            A + "ple.layers": ple_layers,
            A + "ple.ngram_size": int(tc["ngram_size"]),
            A + "ple.heads_per_ngram": int(tc["heads_per_ngram"]),
            A + "ple.conv_kernel": int(tc["ple_conv_kernel_size"]),
            A + "embedding_length_per_layer_input": spec.ple_head_dim,
        })
        # the hash constants of each layer's table: the first table's keys carry no index, the k-th (k >= 1) is `ple.<k>.`
        for k, pe in enumerate(pes):
            q = A + "ple." + (f"{k}." if k else "")
            kv[q + "layer_multipliers"] = [int(v) for v in ck.values(pe + "layer_multipliers")]
            kv[q + "head_offsets"] = [int(v) for v in ck.values(pe + "ngram_heads_offsets")]
            kv[q + "head_vocab_sizes"] = [int(v) for v in ck.values(pe + "ngram_heads_vocab_sizes")]
    kv.update(tokenizer_kv(ck))
    return kv


class _PleView:
    """A checkpoint's tensors without the n-gram tables of the PLE layers other than `layer` (the readers below take the one
    table in view)."""

    def __init__(self, ck: Checkpoint, layer: int):
        mine = f".layers.{layer}.ple."
        self.dir, self.shards = ck.dir, ck.shards
        self.t = {k: v for k, v in ck.t.items() if ".ple.ple_embedding." not in k or mine in k}
        self._ck = ck

    def need(self, *a, **k):
        return self._ck.need(*a, **k)

    def values(self, name):
        return self._ck.values(name)


def ple_table(ck: Checkpoint, dim: int, quant: str = "q8_0", layer: int | None = None):
    """The n-gram table's reader (of PLE layer `layer`, when the checkpoint has several): NVFP4 shards with one FP32 weight_scale_2 (PleNvfp4), FP8 shards with one BF16
    weight_scale (model_sections.PleFp8, given the files that hold them; a release that consolidated its files may
    spread them over several), or BF16 / F32 shards (PleFloat). `dim` is one n-gram head's width (Spec.ple_head_dim)."""
    if layer is not None:
        ck = _PleView(ck, layer)
        if ck.t and any("ngram_embedding.weight_scale" in k and not k.endswith("weight_scale_2") for k in ck.t) \
                and not any(k.endswith("ngram_embedding.weight_scale_2") for k in ck.t):
            raise S.ConvertError("several PLE layers with FP8 n-gram tables are not supported")
    if any(k.endswith("ngram_embedding.weight_scale_2") for k in ck.t):
        return PleNvfp4(ck, dim=dim)
    if not any(k.endswith("ngram_embedding.weight_scale") for k in ck.t) \
            and any(re.search(r"ngram_embedding\.(shard_\d+\.)?weight$", k) for k in ck.t):
        return PleFloat(ck, dim, quant=quant)
    hits = sorted({ck.t[k][0] for k in ck.t
                   if "ngram_embedding.shard_" in k or k.endswith("ngram_embedding.weight_scale")})
    if not any(k.endswith("ngram_embedding.weight_scale") for k in ck.t):
        raise S.ConvertError(f"{ck.dir}: no ngram_embedding.weight_scale")
    if not hits:
        raise S.ConvertError(f"{ck.dir}: no ngram_embedding shards")
    return S.PleFp8([str(p) for p in hits], quant=quant, dim=dim)


class PleNvfp4:
    """The n-gram table of a checkpoint that stores it as NVFP4 shards (`...ngram_embedding.shard_K.weight`, E2M1 pairs,
    with `.weight_scale`, UE4M3 per 16 values) and one FP32 `...ngram_embedding.weight_scale_2`, as Q8_0 rows: values
    are code x block scale x weight_scale_2, re-blocked per 32 values. The shards may sit in several files."""

    def __init__(self, ck: Checkpoint, chunk_rows: int = 65536, dim: int = S.PLE_DIM):
        self.chunk_rows, self.dim = chunk_rows, dim
        g = [k for k in ck.t if k.endswith("ngram_embedding.weight_scale_2")]
        if len(g) != 1:
            raise S.ConvertError(f"{ck.dir}: {len(g)} ngram_embedding.weight_scale_2 tensors")
        stem = g[0][:-len("weight_scale_2")]
        ck.need(g[0], "F32", (1,))
        self.scale = float(ck.values(g[0])[0])
        found = {int(m.group(1)) for k in ck.t for m in [re.fullmatch(re.escape(stem) + r"shard_(\d+)\.weight", k)] if m}
        if not found:
            raise S.ConvertError(f"{ck.dir}: no n-gram table shards beside {g[0]}")
        missing = sorted(set(range(max(found) + 1)) - found)
        if missing:
            raise S.ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.shards = []
        for i in range(max(found) + 1):
            k = f"{stem}shard_{i}."
            shape = ck.t[k + "weight"][3]
            rows = shape[0] if shape else 0
            ck.need(k + "weight", "U8", (rows, dim // 2))
            ck.need(k + "weight_scale", "F8_E4M3", (rows, dim // 16))
            w, s = ck.t[k + "weight"], ck.t[k + "weight_scale"]
            self.shards.append((w[0], w[1], s[0], s[1], rows))
        self.paths = sorted({x for w, _, s, _, _ in self.shards for x in (w, s)} | {ck.t[g[0]][0]})
        self.rows = sum(sh[4] for sh in self.shards)
        self.nbytes = self.rows * (dim // 32 * 34)
        self.type_name, self.type_id = S.PLE_TYPES["q8_0"]
        self.conversion = {"src_type": "NVFP4", "dst_type": "Q8_0",
                           "method": "e2m1 code x ue4m3 scale per 16 x fp32 weight_scale_2, Q8_0 blocks of 32 "
                                     "(ggml reference rounding)", "scale": self.scale}

    def jobs(self):
        for wp, wo, sp, so, rows in self.shards:
            for r in range(0, rows, self.chunk_rows):
                n = min(self.chunk_rows, rows - r)
                yield (str(wp), wo + r * self.dim // 2, str(sp), so + r * self.dim // 16, n, self.scale, self.dim)

    def chunks(self, pool, depth: int = 16):
        """The Q8_0 rows in order, made on `pool` with at most `depth` chunks in flight."""
        yield from bounded_imap(pool, _ple_nvfp4_job, self.jobs(), depth)


class PleFloat:
    """The n-gram table of a checkpoint that stores it as BF16 or F32 shards (`...ngram_embedding.shard_K.weight`, rows
    of one head's width) or as one `...ngram_embedding.weight`, as rows of `quant` (Q8_0 or IQ4_NL) rounded once from
    the values."""

    def __init__(self, ck: Checkpoint, dim: int, chunk_rows: int = 65536, quant: str = "q8_0"):
        if quant not in S.PLE_ROW_BLOCK_BYTES:
            raise S.ConvertError(f"{quant}: the PLE is iq4_nl or q8_0")
        if dim % 32:
            raise S.ConvertError(f"PLE rows of {dim} values are not whole blocks of 32")
        self.chunk_rows, self.dim, self.quant = chunk_rows, dim, quant
        found = {int(m.group(1)): k for k in ck.t for m in [re.search(r"ngram_embedding\.shard_(\d+)\.weight$", k)] if m}
        whole = [k for k in ck.t if k.endswith("ngram_embedding.weight")]
        if whole and not found:   # one tensor: the table as the model holds it (padded rows included)
            found = {0: whole[0]}
        missing = sorted(set(range(max(found) + 1)) - set(found))
        if missing:
            raise S.ConvertError(f"the PLE table lacks shards {missing[:8]} of {max(found) + 1}")
        self.shards = []
        for i in range(max(found) + 1):
            _, _, dt, shape, _ = ck.t[found[i]]
            if dt not in ("BF16", "F32") or len(shape) != 2 or shape[1] != dim:
                raise S.ConvertError(f"{found[i]} is {dt} {shape}, expected BF16 or F32 rows of {dim}")
            self.shards.append((ck.t[found[i]][0], ck.t[found[i]][1], dt, shape[0]))
        self.paths = sorted({sh[0] for sh in self.shards})
        self.rows = sum(sh[3] for sh in self.shards)
        self.nbytes = self.rows * (dim // 32 * S.PLE_ROW_BLOCK_BYTES[quant])
        self.type_name, self.type_id = S.PLE_TYPES[quant]
        self.conversion = {"src_type": "BF16/F32", "dst_type": self.type_name,
                           "method": f"{self.type_name} {S.PLE_FP8_METHOD[quant]} from the stored values"}

    def jobs(self):
        for path, off, dt, rows in self.shards:
            w = 2 if dt == "BF16" else 4
            for r in range(0, rows, self.chunk_rows):
                yield (str(path), off + r * self.dim * w, dt, min(self.chunk_rows, rows - r), self.dim, self.quant)

    def chunks(self, pool, depth: int = 16):
        yield from bounded_imap(pool, _ple_float_job, self.jobs(), depth)


def _ple_float_job(args):
    path, off, dt, rows, dim, quant = args
    if dt == "BF16":
        x = S._bf16_to_f32(np.fromfile(path, dtype="<u2", count=rows * dim, offset=off))
    else:
        x = np.fromfile(path, dtype="<f4", count=rows * dim, offset=off)
    if not np.isfinite(x).all():
        raise S.ConvertError("the n-gram table holds a non-finite value")
    return S.iq4_nl(x) if quant == "iq4_nl" else S.q8_0(x)


def _ple_nvfp4_job(args):
    """Rows of an NVFP4 table shard as Q8_0. Code x block scale is exact in f32, so weight_scale_2 rounds each value
    once."""
    wp, wo, sp, so, rows, scale, dim = args
    codes = np.fromfile(wp, dtype=np.uint8, count=rows * dim // 2, offset=wo).reshape(rows, -1)
    sc = np.fromfile(sp, dtype=np.uint8, count=rows * dim // 16, offset=so).reshape(rows, -1)
    if (sc & 0x80).any() or (sc == 0x7F).any():
        raise S.ConvertError(f"a UE4M3 scale with the sign bit set or NaN at {pathlib.Path(sp).name}+{so}")
    v = np.empty((rows, dim), np.uint8)
    v[:, 0::2], v[:, 1::2] = codes & 15, codes >> 4
    x = E2M1[v] * np.repeat(E4M3[sc], 16, axis=1) * np.float32(scale)
    if not np.isfinite(x).all():
        raise S.ConvertError("the NVFP4 table holds a non-finite value")
    return S.q8_0(x)


# ------------------------------------------------------------------ the drafter (MTP layer) from the checkpoint
class CheckpointMtp:
    """The draft layer's sections (`mtp/dense`, its index, `mtp/experts`) from the checkpoint's own `mtp.*` tensors, in the
    layout model_sections.Mtp writes from a fetched directory: every tensor but the experts by name, each at a multiple of
    256 (norms F32 with the "+1" folded in, the projections MTP_Q8 names as Q8_0, the rest BF16), then one Q2_0 blob per
    expert at the model's widths.  BF16 or block-FP8 tensors (the latter are dequantized and rounded to BF16 once)."""

    tuned = None
    tuned_sha256 = None

    def __init__(self, ck: Checkpoint, held_elsewhere=frozenset()):
        """`held_elsewhere`: the mtp/dense names of tensors the pack keeps in another section alone (a --one-copy pack's
        hyper-connection matrices, in hc_fp8); they stay out of mtp/dense."""
        tc = ck.text
        self.ck = ck
        self.h, self.ff, self.ne = int(tc["hidden_size"]), int(tc["moe_intermediate_size"]), int(tc["num_experts"])
        self.names = sorted(n for n in ck.t if n.startswith("mtp.") and not n.endswith("weight_scale_inv")
                            and not re.match(r"mtp\.layers\.0\.mlp\.experts\.", n)
                            and self.dense_name(n) not in held_elsewhere)
        if not self.names:
            raise S.ConvertError("the checkpoint has no mtp.* tensors")
        p = "mtp.layers.0.mlp.experts."
        self.fused = p + "gate_up_proj" in ck.t
        if not self.fused and p + "0.gate_proj.weight" not in ck.t:
            raise S.ConvertError(f"the checkpoint's drafter has neither {p}gate_up_proj nor {p}<e>.gate_proj.weight")
        if self.fused:
            for n, shp in ((p + "gate_up_proj", [self.ne, 2 * self.ff, self.h]), (p + "down_proj", [self.ne, self.h, self.ff])):
                ck.need(n, "BF16", shp)
        self.dense_lines: list[str] = []
        self.dense_bytes = 0

    def source_sha256(self) -> str:
        """Hash the raw MTP tensors with the same digest format as the fetched manifest."""
        digests = {}
        for name, (path, offset, _, _, size) in self.ck.t.items():
            if not name.startswith("mtp."):
                continue
            if offset < 0 or size < 0:
                raise S.ConvertError(f"{path.name}: invalid byte range for draft tensor {name}")
            digest = hashlib.sha256()
            with path.open("rb") as f:
                f.seek(offset)
                remaining = size
                while remaining:
                    chunk = f.read(min(1 << 24, remaining))
                    if not chunk:
                        raise S.ConvertError(f"{path.name}: short read of draft tensor {name}")
                    digest.update(chunk)
                    remaining -= len(chunk)
            digests[name] = digest.hexdigest()
        return hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()

    def _bf16(self, name) -> np.ndarray:
        """A tensor's values as BF16 bits (uint16), shaped."""
        p, off, dt, shape, nb = self.ck.t[name]
        if dt == "BF16":
            return np.fromfile(p, dtype="<u2", count=nb // 2, offset=off).reshape(shape)
        base = name[:-len(".weight")] if name.endswith(".weight") else name
        if dt == "F8_E4M3" and base + ".weight_scale_inv" in self.ck.t and len(shape) == 2:
            sc = np.asarray(self.ck.values(base + ".weight_scale_inv"), np.float32)
            codes = np.fromfile(p, dtype=np.uint8, count=nb, offset=off).reshape(shape)
            x = fp8_block_dequant(codes, sc, np.arange(shape[0]), shape[1])
            return _round_bf16(x)
        if dt == "F32":
            return _round_bf16(np.fromfile(p, dtype="<f4", count=nb // 4, offset=off).reshape(shape))
        raise S.ConvertError(f"{name} is {dt}; the drafter's tensors are read from BF16, F32 or block FP8")

    @staticmethod
    def dense_name(name: str) -> str:
        """A checkpoint tensor's name in mtp/dense.index: without `mtp.` and the layer's `layers.0.`."""
        short = name[len("mtp."):]
        return short[len("layers.0."):] if short.startswith("layers.0.") else short

    def dense_chunks(self):
        off = 0
        for name in self.names:
            short = self.dense_name(name)
            u16 = self._bf16(name)
            if u16.ndim == 1:      # norm weights: the Gemma RMSNorm "+1"
                arr = S._bf16_to_f32(u16) + 1.0
                raw, kind, rows, cols = arr.astype(np.float32).tobytes(), "f32", 1, arr.size
            else:
                u16 = u16.reshape(u16.shape[0], -1)
                rows, cols = u16.shape
                if short in S.MTP_Q8:
                    raw, kind = S.q8_0(S._bf16_to_f32(u16)), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            pad = (-off) % 256
            if pad:
                yield b"\0" * pad
                off += pad
            yield raw
            self.dense_lines.append(f"{short} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
        self.dense_bytes = off

    def dense_index(self) -> bytes:
        return ("\n".join(self.dense_lines) + "\n").encode("utf-8")

    @property
    def expert_bytes(self) -> int:
        return self.ne * 3 * (self.h * self.ff * 18 // 64)

    def expert_chunks(self, pool=None, depth: int = 16):
        """One Q2_0 blob per expert, each quantized on its own."""
        p = "mtp.layers.0.mlp.experts."
        if self.fused:
            gu, dn = self.ck.t[p + "gate_up_proj"], self.ck.t[p + "down_proj"]
            jobs = (("fused", (gu[0], gu[1]), (dn[0], dn[1]), self.h, self.ff, e) for e in range(self.ne))
        else:
            def mats(e):
                return tuple(self._where(f"{p}{e}.{r}.weight") for r in ("gate_proj", "up_proj", "down_proj"))
            jobs = (("per", mats(e), None, self.h, self.ff, e) for e in range(self.ne))
        if pool is not None:
            yield from bounded_imap(pool, _ck_mtp_expert_job, jobs, depth)
            return
        for j in jobs:
            yield _ck_mtp_expert_job(j)

    def _where(self, name):
        p, off, dt, shape, nb = self.ck.t[name]
        base = name[:-len(".weight")]
        si = self.ck.t.get(base + ".weight_scale_inv")
        return (p, off, dt, tuple(shape), None if si is None else (si[0], si[1], si[2], tuple(si[3])))


def _round_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def _ck_mat(ent) -> np.ndarray:
    """One drafter expert matrix (BF16 or block FP8) as float32."""
    p, off, dt, shape, si = ent
    n = int(np.prod(shape))
    if dt == "BF16":
        return S._bf16_to_f32(np.fromfile(p, dtype="<u2", count=n, offset=off)).reshape(shape)
    if dt == "F8_E4M3" and si is not None:
        sp, so, sdt, sshape = si
        ns = int(np.prod(sshape))
        sc = (np.fromfile(sp, dtype="<f4", count=ns, offset=so) if sdt == "F32"
              else S._bf16_to_f32(np.fromfile(sp, dtype="<u2", count=ns, offset=so))).reshape(sshape)
        codes = np.fromfile(p, dtype=np.uint8, count=n, offset=off).reshape(shape)
        return fp8_block_dequant(codes, sc, np.arange(shape[0]), shape[1])
    raise ValueError(f"a drafter expert matrix is {dt}")


def _ck_mtp_expert_job(args):
    how, a, b, h, ff, e = args
    if how == "fused":
        (gp, go), (dp, do) = a, b
        g = S._bf16_to_f32(np.fromfile(gp, dtype="<u2", count=2 * ff * h, offset=go + e * 2 * ff * h * 2))
        d = S._bf16_to_f32(np.fromfile(dp, dtype="<u2", count=h * ff, offset=do + e * h * ff * 2))
    else:
        gate, up, down = (_ck_mat(m) for m in a)
        g, d = np.concatenate([gate, up]), down
    g = S.q2_0(g).reshape(2 * ff, h // 64, 18)
    d = S.q2_0(d).reshape(h, ff // 64, 18)
    return S.mtp_blob(g, d)
