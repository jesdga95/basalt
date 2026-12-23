"""A mistral5 pack from an Unsloth nemochonk GGUF (`general.architecture = nemochonk`): the IQ2/K-quant UD builds
(NemoChonk-Nano-95B-A7B-Preview) plus their mmproj (clip) and MTP (nextn) GGUFs, for tools/convert/convert.py.

The GGUF fuses mixer+FFN per block (40 blocks); the pack splits them into 72 sublayers via the layer pattern
('M' gdp / '*' sdsa mixer, 'E' MoE marker — the MoE tensors share the mixer sublayer, the 'E' sublayer is empty,
'-' dense MLP at mixer+1). Routed experts are copied as stored (IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S up, IQ1_S/IQ2_S/IQ2_XXS/
IQ2_XS down, no gate) into the `experts` section; the MTP experts are MXFP4. Everything else lands in the `gguf`
section: attention/gdp/sdsa/dense/moe projections as MXFP8 (own scales) or BF16, norms/convs/ports/router as F32,
token_embd as BF16, output as MXFP8. Hyper-connection gates (hc_*_read/write/mix) are inverted to the pack's
read/write/retain logits.

  experts             routed experts per layer (28 MoE blocks + the MTP block), [up | down] blobs copied as stored
  experts.layout      one `layer gu_type d_type offset blob_bytes` line per layer (28 + MTP = 29)
  gguf                every other tensor in Basalt's mistral5 names (raw bytes, no GGUF header)
  vision              v.* tensors from --mmproj (clip), plus mistral5.vision.* kv
  tokenizer/*, meta   extracted from the source GGUF

Needs numpy. The engine must accept the IQ2 expert types to LOAD this pack (see the phase-2 notes in the design);
the converter itself only writes the pack.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_mistral5 as M5
import hy4flash_bf16 as H
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import ggufq  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

ARCH = "mistral5"
MXFP4, MXFP8 = 39, 46
TYPE_ID = M5.TYPE_ID                       # {"F32": 0, "BF16": 30, "MXFP4": 39, "MXFP8": 46}
FLOAT_TYPES = ("F32", "BF16", "F16")
DEQUANT_TYPES = frozenset(t.name for t in ggufq.GGMLQuantizationType if t.name not in FLOAT_TYPES)

# Release constants the GGUF does not carry (verified against the official mistral5 pack / engine constants).
MAX_FORGET = 0.1                           # mistral5.residual.max_forget
ACTIVATION_CLAMP = 16.0                     # mistral5.activation_clamp (squared-relu tanh clamp)
GDP_K, GDP_V, GDP_N = 128, 64, 3            # gdp key/value length, householder count (engine kGdpK/kGdpV/kStreams)
NEXTN_DEPTH, NEXTN_PREDICT_LAYERS = 3, 1
IMAGE_TOKEN_ID, IMAGE_BREAK_TOKEN_ID, IMAGE_END_TOKEN_ID = 10, 12, 13
LOGIT_FLOOR = 16.75                         # saturated gates (GGUF 0/1) clamp to +-16.75, as the official pack does


def _gdp_hj(a: np.ndarray, heads: int, n: int, d: int) -> np.ndarray:
    """GDP k/v channels (and beta rows) from the GGUF's (householder j, head h, dim) order to the pack's (head h, j, dim)."""
    return a.reshape(n, heads, d, *a.shape[1:]).transpose(1, 0, 2, *range(3, a.ndim + 2)).reshape(a.shape)


def _f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (uint16) using round-to-nearest-even. (copied from inkling2_gguf.py)"""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4")
    lsb = (u >> 16) & 1
    rounded = u + np.uint32(0x7FFF) + lsb
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = (rounded >> 16).astype("<u2")
    if is_nan.any():
        out = np.where(is_nan, ((u >> 16) | np.uint32(0x0040)).astype("<u2"), out)
    return out


def logit(x: float) -> float:
    """ln(x/(1-x)), clamped at the ends: the GGUF stores saturated gates as 0/1 (float32 underflow)."""
    x = float(x)
    if x <= 0.0:
        return -LOGIT_FLOOR
    if x >= 1.0:
        return LOGIT_FLOOR
    return math.log(x / (1.0 - x))


def _row_bytes(type_name: str, cols: int) -> int:
    """Bytes of one row of `cols` values in a ggml type. (copied from inkling2_gguf.py)"""
    block_elems, block_bytes = BLOCK_GEOMETRY[type_name]
    if cols % block_elems:
        raise S.ConvertError(f"{type_name} width {cols} is not a multiple of {block_elems}")
    return cols // block_elems * block_bytes


def _strip_ones(ne) -> list:
    ne = list(ne)
    while len(ne) > 1 and ne[-1] == 1:
        ne.pop()
    return ne


def _plan_shape(ti: TensorInfo) -> list:
    """The pack's Plan shape: the GGUF `ne` (ne0 fastest) with trailing unit dims stripped, then reversed."""
    return list(reversed(_strip_ones(ti.shape)))


class _Reader:
    """Reads a GGUF's tensors to float32 (dequantizing K-quant/IQ as needed) and reshapes to the Plan shape."""

    def __init__(self, gguf: GGUFFile):
        self.gguf = gguf
        self.path = str(gguf.path)
        self.tmap: dict[str, TensorInfo] = {ti.name: ti for ti in gguf.tensors}

    def has(self, name: str) -> bool:
        return name in self.tmap

    def _values(self, name: str) -> np.ndarray:
        ti = self.tmap[name]
        raw = H.pread(self.path, self.gguf.data_start + ti.offset, ti.expected_bytes())
        tn = ti.type_name
        if tn == "F32":
            return np.frombuffer(raw, dtype="<f4").copy()
        if tn == "BF16":
            return H.bf16_values(raw)
        if tn == "F16":
            return np.frombuffer(raw, dtype="<f2").astype(np.float32)
        if tn in DEQUANT_TYPES:
            a = np.frombuffer(raw, dtype=np.uint8)
            return ggufq.dequantize(a, ggufq.GGMLQuantizationType[tn]).astype(np.float32).reshape(-1)
        if tn == "NVFP4":
            # ggml type 40: 64 values in 36 bytes: 4 UE4M3 sub-block scales (16 values each), then 32 code bytes.
            # Sub-block s reads qs[8s + j]: low nibble value j, high nibble value j + 8 (dequantize_row_nvfp4).
            from checkpoint_file import E2M1, E4M3
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 36)
            scale_code = blocks[:, :4] & 0x7F
            sc = E4M3[scale_code].astype(np.float32)
            sc[scale_code == 0x7F] = 0.0
            q = blocks[:, 4:].reshape(-1, 4, 8)
            codes = np.empty(q.shape[:2] + (16,), dtype=np.uint8)
            codes[..., :8] = q & 0x0F
            codes[..., 8:] = q >> 4
            return (E2M1[codes] * sc[:, :, None]).reshape(-1).astype(np.float32)
        raise S.ConvertError(f"unsupported tensor type {tn} for {name}")

    def arr(self, name: str) -> np.ndarray:
        """The tensor's values reshaped to the Plan shape (reversed stripped `ne`)."""
        if name not in self.tmap:
            raise S.ConvertError(f"missing tensor {name}")
        a = self._values(name).reshape(_plan_shape(self.tmap[name]))
        sc_name = f"{name}.scale"                   # per-row FP32 scale (e.g. a GGUF NVFP4 tensor)
        if sc_name in self.tmap:
            sc = self._values(sc_name).reshape(_plan_shape(self.tmap[sc_name]))
            if sc.shape == (a.shape[0],):
                a = a * sc.reshape((-1,) + (1,) * (a.ndim - 1))
        return a

    def vec(self, name: str) -> np.ndarray:
        return self.arr(name).reshape(-1)


def build(a, Job, source_paths, export_tokenizer, fingerprint, die) -> None:
    if getattr(a, "dry_run", False):
        die("--dry-run is not supported for nemochonk GGUF conversions")
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")

    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    if len(paths) != 1:
        die(f"nemochonk conversion expects a single (unsharded) GGUF, got {len(paths)} shards")
    main_path = paths[0]

    main = GGUFFile(main_path)
    src_kv = main.metadata
    if src_kv.get("general.architecture") != "nemochonk":
        die(f"{main_path.name}: expected architecture nemochonk, got {src_kv.get('general.architecture')!r}")
    R = _Reader(main)
    tmap = R.tmap

    # ---- geometry from the GGUF kv --------------------------------------------------
    def kvint(key):
        if key not in src_kv:
            die(f"missing GGUF metadata key {key}")
        v = src_kv[key]
        return int(v[0] if isinstance(v, list) and len(v) == 1 else v)

    def kvlist(key):
        v = src_kv.get(key)
        if not isinstance(v, list):
            die(f"GGUF metadata key {key} is not a per-block array")
        return v

    block_count = kvint("nemochonk.block_count")
    n_embd = kvint("nemochonk.embedding_length")
    n_head = kvint("nemochonk.attention.head_count")
    head_dim = kvint("nemochonk.attention.key_length")
    vocab = kvint("nemochonk.vocab_size")
    context_length = kvint("nemochonk.context_length")
    n_expert = kvint("nemochonk.expert_count")
    n_used = kvint("nemochonk.expert_used_count")
    n_shared = kvint("nemochonk.expert_shared_count")
    latent = kvint("nemochonk.moe_latent_size")
    idx_heads = kvint("nemochonk.attention.indexer.head_count")
    idx_dim = kvint("nemochonk.attention.indexer.key_length")
    idx_topk = kvint("nemochonk.attention.indexer.top_k")
    gdp_heads = kvint("nemochonk.ssm.group_count")
    gdp_conv = kvint("nemochonk.ssm.conv_kernel")
    streams = kvint("nemochonk.hyper_connection.count")
    rms_eps = float(src_kv["nemochonk.attention.layer_norm_rms_epsilon"])
    idx_eps = float(src_kv["nemochonk.attention.layer_norm_epsilon"])
    exp_wscale = float(src_kv["nemochonk.expert_weights_scale"])

    efl = kvlist("nemochonk.expert_feed_forward_length")     # >0 at MoE blocks
    ffl = kvlist("nemochonk.feed_forward_length")            # >0 at dense blocks
    if len(efl) != block_count or len(ffl) != block_count:
        die(f"per-block metadata arrays do not match block_count {block_count}")
    moe_ff = next((x for x in efl if x > 0), 0)
    dense_ff = next((x for x in ffl if x > 0), 0)
    if not moe_ff or not dense_ff:
        die("could not determine expert/dense feed-forward length from the GGUF")
    ff_exp, ff = int(moe_ff), int(dense_ff)

    # ---- MTP (auto-discovered beside the main GGUF, or embedded as the last block) ----
    mtp_path = None
    for cand in sorted(main_path.parent.glob("mtp-*.gguf")):
        mtp_path = cand
        break
    main_blocks = block_count
    if mtp_path is not None:
        mg = GGUFFile(mtp_path)
        if mg.metadata.get("general.architecture") != "nemochonk":
            die(f"{mtp_path.name}: expected architecture nemochonk, got {mg.metadata.get('general.architecture')!r}")
        M = _Reader(mg)
        mtp_b = 40                                    # the MTP GGUF's single block is blk.40
    else:
        # Embedded MTP: the main GGUF carries the nextn block (e.g. blk.40) after the model layers.
        mtp_b = next((b for b in range(block_count) if R.has(f"blk.{b}.nextn.enorm.weight")), None)
        if mtp_b is None:
            die(f"no mtp-*.gguf found beside {main_path.name} and no embedded nextn block (blk.N.nextn.enorm.weight) in it; "
                f"the MTP (nextn) GGUF is required")
        M = R
        main_blocks = mtp_b                         # blocks before the embedded MTP block are the model layers
    if not M.has(f"blk.{mtp_b}.ffn_up_exps.weight"):
        die(f"{mtp_path.name if mtp_path else main_path.name}: missing blk.{mtp_b}.ffn_up_exps.weight")

    # ---- block kinds, layer pattern, sublayer mapping --------------------------------
    # gdp blocks carry ssm_a; sdsa blocks carry an indexer and head_count_kv == 1.
    pattern, mixer_sub, dense_sub, moe_blocks = [], {}, {}, []
    s = 0
    for b in range(main_blocks):
        is_gdp = R.has(f"blk.{b}.ssm_a.weight")
        is_sdsa = any(n.startswith(f"blk.{b}.indexer.") for n in tmap)
        if is_gdp == is_sdsa:
            die(f"blk.{b}: expected exactly one of gdp (ssm_a) / sdsa (indexer), got gdp={is_gdp} sdsa={is_sdsa}")
        mixer_sub[b] = s
        pattern.append("M" if is_gdp else "*")
        s += 1
        if efl[b] > 0:
            moe_blocks.append(b)
            pattern.append("E")                          # MoE tensors share the mixer sublayer; 'E' is a marker
            s += 1
        elif ffl[b] > 0:
            dense_sub[b] = s
            pattern.append("-")
            s += 1
    pattern = "".join(pattern)
    n_moe = len(moe_blocks)
    if n_moe == 0:
        die("no MoE blocks found")

    # derived projection widths
    conv_q, conv_k, conv_v = gdp_heads * GDP_K, gdp_heads * GDP_N * GDP_K, gdp_heads * GDP_N * GDP_V
    gdp_out = gdp_heads * GDP_V
    q_rows = n_head * head_dim
    idx_q_rows = idx_heads * idx_dim

    name = a.name or src_kv.get("general.name") or main_path.stem

    # ---- mmproj (vision) -------------------------------------------------------------
    vision = not a.no_vision
    V = None
    mmproj_path = pathlib.Path(a.mmproj) if a.mmproj else None
    if vision:
        if not mmproj_path or not mmproj_path.is_file():
            die("--mmproj is required unless --no-vision")
        vg = GGUFFile(mmproj_path)
        if vg.metadata.get("general.architecture") != "clip":
            die(f"{mmproj_path.name}: expected architecture clip, got {vg.metadata.get('general.architecture')!r}")
        V = _Reader(vg)
        vkv = vg.metadata
        v_blocks = int(vkv["clip.vision.block_count"])
        v_width = int(vkv["clip.vision.embedding_length"])
        v_ff = int(vkv["clip.vision.feed_forward_length"])
        v_heads = int(vkv["clip.vision.attention.head_count"])
        v_patch = int(vkv["clip.vision.patch_size"])
        v_img = int(vkv["clip.vision.image_size"])
        v_merge = int(vkv["clip.vision.spatial_merge_size"])
        v_rope = float(vkv.get("clip.rope.freq_base", 10000.0))
    else:
        v_blocks = v_width = v_ff = v_heads = v_patch = v_img = v_merge = 0
        v_rope = 10000.0

    # ---- metadata kv ----------------------------------------------------------------
    import tokenizer as TK
    kv = {
        "general.architecture": ARCH,
        "general.type": "model",
        "general.name": name,
        "general.license": "mistral-5-ecosystem-open-weight-license",
        "general.sampling.temp": C.f32(1.0),
        "general.sampling.top_p": C.f32(1.0),
        "general.sampling.min_p": C.f32(0.005),
        "general.file_type": tmap[f"blk.{moe_blocks[0]}.ffn_up_exps.weight"].type_id,
        "general.quantization_version": 2,
    }
    kv.update({
        ARCH + ".block_count": len(pattern),
        ARCH + ".layer_pattern": pattern,
        ARCH + ".context_length": context_length,
        ARCH + ".embedding_length": n_embd,
        ARCH + ".feed_forward_length": ff,
        ARCH + ".vocab_size": vocab,
        ARCH + ".attention.head_count": n_head,
        ARCH + ".attention.head_count_kv": 1,
        ARCH + ".attention.key_length": head_dim,
        ARCH + ".attention.layer_norm_rms_epsilon": C.f32(rms_eps),
        ARCH + ".attention.indexer.head_count": idx_heads,
        ARCH + ".attention.indexer.key_length": idx_dim,
        ARCH + ".attention.indexer.top_k": idx_topk,
        ARCH + ".attention.indexer.layer_norm_epsilon": C.f32(idx_eps),
        ARCH + ".gdp.head_count": gdp_heads,
        ARCH + ".gdp.key_length": GDP_K,
        ARCH + ".gdp.value_length": GDP_V,
        ARCH + ".gdp.householder_count": GDP_N,
        ARCH + ".gdp.conv_kernel": gdp_conv,
        ARCH + ".residual.stream_count": streams,
        ARCH + ".residual.max_forget": C.f32(MAX_FORGET),
        ARCH + ".expert_count": n_expert,
        ARCH + ".expert_used_count": n_used,
        ARCH + ".expert_shared_count": n_shared,
        ARCH + ".expert_feed_forward_length": ff_exp,
        ARCH + ".expert_latent_length": latent,
        ARCH + ".expert_weights_scale": C.f32(exp_wscale),
        ARCH + ".expert_layer_count": n_moe,
        ARCH + ".activation_clamp": C.f32(ACTIVATION_CLAMP),
        ARCH + ".nextn_predict_layers": NEXTN_PREDICT_LAYERS,
        ARCH + ".nextn_depth": NEXTN_DEPTH,
        ARCH + ".tokenizer.pattern": TK.PRE_PATTERNS["mistral5"][0],
        ARCH + ".tokenizer.version": "v15",
    })
    if vision:
        kv.update({
            ARCH + ".vision.block_count": v_blocks,
            ARCH + ".vision.embedding_length": v_width,
            ARCH + ".vision.feed_forward_length": v_ff,
            ARCH + ".vision.head_count": v_heads,
            ARCH + ".vision.patch_size": v_patch,
            ARCH + ".vision.image_size": v_img,
            ARCH + ".vision.spatial_merge_size": v_merge,
            ARCH + ".vision.rope.freq_base": C.f32(v_rope),
            ARCH + ".vision.image_token_id": IMAGE_TOKEN_ID,
            ARCH + ".vision.image_break_token_id": IMAGE_BREAK_TOKEN_ID,
            ARCH + ".vision.image_end_token_id": IMAGE_END_TOKEN_ID,
        })
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.merges",
              "tokenizer.ggml.token_type", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
              "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id", "tokenizer.ggml.add_bos_token"):
        if k in src_kv:
            kv[k] = src_kv[k]
    kv["tokenizer.ggml.pre"] = ARCH                     # llama.cpp's 'tekken-num3' -> Basalt's 'mistral5'
    if "tokenizer.chat_template" in src_kv:
        kv["tokenizer.chat_template"] = src_kv["tokenizer.chat_template"]

    # ---- the gguf section: every non-expert tensor ----------------------------------
    # items: (name, type_name, plan_shape, how, data bytes). meta shape = reversed(plan_shape).
    items: list[tuple[str, str, list, str, bytes]] = []

    def emit(name_, type_name, plan_shape, how, data):
        items.append((name_, type_name, list(plan_shape), how, data))

    def emit_f32(name_, arr):
        arr = np.ascontiguousarray(arr, dtype="<f4")
        emit(name_, "F32", list(arr.shape), "f32", arr.tobytes())

    def emit_bf16(name_, arr):
        emit(name_, "BF16", list(arr.shape), "bf16", _f32_to_bf16(arr).tobytes())

    def emit_mx(name_, arr2d):
        arr2d = np.ascontiguousarray(arr2d, dtype=np.float32)
        emit(name_, "MXFP8", list(arr2d.shape), "mxfp8_own", M5.mxfp8_scaled(arr2d, None))

    def ports(rd, wr, mx):
        """Invert the GGUF hyper-connection gates to the pack's read/write/retain logits."""
        r = R.vec(rd)
        w = R.vec(wr)
        m = R.arr(mx).reshape(streams, streams)
        read_l = np.array([logit(r[i]) for i in range(streams)], dtype="<f4")
        write_l = np.array([logit(w[i] / 2.0) for i in range(streams)], dtype="<f4")
        diag = np.diag(m)
        p = (1.0 - diag) / MAX_FORGET
        retain_l = np.array([-logit(p[i]) for i in range(streams)], dtype="<f4")
        return read_l, write_l, retain_l

    def emit_attn_ports(prefix, b):
        rl, wl, tl = ports(f"blk.{b}.hc_attn_read.weight", f"blk.{b}.hc_attn_write.weight",
                           f"blk.{b}.hc_attn_mix.weight")
        emit_f32(prefix + "read", rl)
        emit_f32(prefix + "write", wl)
        emit_f32(prefix + "retain", tl)

    def emit_moe(b, ms):
        """MoE tensors at the mixer sublayer ms (the 'E' sublayer is empty)."""
        emit_f32(f"blk.{ms}.ffn_norm", R.vec(f"blk.{b}.ffn_norm.weight"))
        rl, wl, tl = ports(f"blk.{b}.hc_ffn_read.weight", f"blk.{b}.hc_ffn_write.weight",
                           f"blk.{b}.hc_ffn_mix.weight")
        emit_f32(f"blk.{ms}.ffn_read", rl)
        emit_f32(f"blk.{ms}.ffn_write", wl)
        emit_f32(f"blk.{ms}.ffn_retain", tl)
        emit_f32(f"blk.{ms}.moe_read", np.array([logit(x) for x in R.vec(f"blk.{b}.hc_moe_read.weight")],
                                                dtype="<f4"))
        emit_f32(f"blk.{ms}.moe_norm", R.vec(f"blk.{b}.ffn_pre_exp_norm.weight"))
        emit_bf16(f"blk.{ms}.moe_router", R.arr(f"blk.{b}.ffn_gate_inp.weight"))
        emit_f32(f"blk.{ms}.moe_router_bias", R.vec(f"blk.{b}.exp_probs_b.bias"))
        emit_bf16(f"blk.{ms}.moe_lat_down", R.arr(f"blk.{b}.ffn_latent_down.weight"))
        emit_f32(f"blk.{ms}.moe_lat_norm", R.vec(f"blk.{b}.ffn_routed_norm.weight"))
        emit_bf16(f"blk.{ms}.moe_lat_up", R.arr(f"blk.{b}.ffn_latent_up.weight"))
        emit_mx(f"blk.{ms}.shexp_up", R.arr(f"blk.{b}.ffn_up_shexp.weight"))
        emit_mx(f"blk.{ms}.shexp_down", R.arr(f"blk.{b}.ffn_down_shexp.weight"))

    for b in range(main_blocks):
        ms = mixer_sub[b]
        emit_f32(f"blk.{ms}.attn_norm", R.vec(f"blk.{b}.attn_norm.weight"))
        emit_attn_ports(f"blk.{ms}.attn_", b)
        if R.has(f"blk.{b}.ssm_a.weight"):                                   # gdp
            nq, nk = gdp_heads * GDP_K, gdp_heads * GDP_N * GDP_K
            ak = _gdp_hj(R.arr(f"blk.{b}.attn_k.weight"), gdp_heads, GDP_N, GDP_K)
            av = _gdp_hj(R.arr(f"blk.{b}.attn_v.weight"), gdp_heads, GDP_N, GDP_V)
            emit_mx(f"blk.{ms}.gdp_in", np.concatenate(
                [R.arr(f"blk.{b}.attn_q.weight"), ak, av, R.arr(f"blk.{b}.attn_gate.weight")], axis=0))
            beta = _gdp_hj(R.arr(f"blk.{b}.ssm_beta.weight"), gdp_heads, GDP_N, 1)
            emit_bf16(f"blk.{ms}.gdp_ab", np.concatenate([R.arr(f"blk.{b}.ssm_alpha.weight"), beta], axis=0))
            cv = R.arr(f"blk.{b}.ssm_conv1d.weight")                          # [channels, K]: q | k | v
            emit_f32(f"blk.{ms}.gdp_conv", np.concatenate(
                [cv[:nq], _gdp_hj(cv[nq:nq + nk], gdp_heads, GDP_N, GDP_K),
                 _gdp_hj(cv[nq + nk:], gdp_heads, GDP_N, GDP_V)], axis=0))
            emit_f32(f"blk.{ms}.gdp_a_log", np.log(-R.vec(f"blk.{b}.ssm_a.weight")))
            emit_f32(f"blk.{ms}.gdp_dt_bias", R.vec(f"blk.{b}.ssm_dt.bias"))
            emit_f32(f"blk.{ms}.gdp_norm", R.vec(f"blk.{b}.ssm_norm.weight"))
            emit_mx(f"blk.{ms}.gdp_out", R.arr(f"blk.{b}.attn_output.weight"))
        else:                                                                 # sdsa
            emit_mx(f"blk.{ms}.attn_qkv", np.concatenate(
                [R.arr(f"blk.{b}.attn_q.weight"), R.arr(f"blk.{b}.attn_k.weight"),
                 R.arr(f"blk.{b}.attn_v.weight")], axis=0))
            emit_mx(f"blk.{ms}.attn_out", R.arr(f"blk.{b}.attn_output.weight"))
            emit_mx(f"blk.{ms}.idx_q", R.arr(f"blk.{b}.indexer.attn_q_b.weight"))
            ikw = np.concatenate([R.arr(f"blk.{b}.indexer.attn_k.weight"), R.arr(f"blk.{b}.indexer.proj.weight")],
                                 axis=0)
            pad = np.zeros((16 - ikw.shape[0] % 16 if ikw.shape[0] % 16 else 0, ikw.shape[1]), dtype=np.float32)
            emit_bf16(f"blk.{ms}.idx_kw", np.concatenate([ikw, pad], axis=0) if pad.shape[0] else ikw)
            emit_f32(f"blk.{ms}.idx_q_norm", R.vec(f"blk.{b}.indexer.q_norm.weight"))
            emit_f32(f"blk.{ms}.idx_q_norm_b", R.vec(f"blk.{b}.indexer.q_norm.bias"))
            emit_f32(f"blk.{ms}.idx_k_norm", R.vec(f"blk.{b}.indexer.k_norm.weight"))
            emit_f32(f"blk.{ms}.idx_k_norm_b", R.vec(f"blk.{b}.indexer.k_norm.bias"))
        if efl[b] > 0:
            emit_moe(b, ms)
        elif ffl[b] > 0:
            ds = dense_sub[b]
            emit_f32(f"blk.{ds}.ffn_norm", R.vec(f"blk.{b}.ffn_norm.weight"))
            rl, wl, tl = ports(f"blk.{b}.hc_ffn_read.weight", f"blk.{b}.hc_ffn_write.weight",
                               f"blk.{b}.hc_ffn_mix.weight")
            emit_f32(f"blk.{ds}.ffn_read", rl)
            emit_f32(f"blk.{ds}.ffn_write", wl)
            emit_f32(f"blk.{ds}.ffn_retain", tl)
            emit_mx(f"blk.{ds}.ffn_up", R.arr(f"blk.{b}.ffn_up.weight"))
            emit_mx(f"blk.{ds}.ffn_down", R.arr(f"blk.{b}.ffn_down.weight"))

    # MTP (blk.40 -> mtp.*): no ports, no moe_read (wide=False)
    def m_arr(name):
        return M.arr(f"blk.{mtp_b}.{name}")

    def m_vec(name):
        return M.vec(f"blk.{mtp_b}.{name}")

    emit_f32("mtp.enorm", m_vec("nextn.enorm.weight"))
    emit_f32("mtp.hnorm", m_vec("nextn.hnorm.weight"))
    emit_f32("mtp.norm", m_vec("nextn.shared_head_norm.weight"))
    emit_mx("mtp.eh_proj", m_arr("nextn.eh_proj.weight"))
    emit_f32("mtp.attn_norm", m_vec("attn_norm.weight"))
    emit_mx("mtp.attn_qkv", np.concatenate([m_arr("attn_q.weight"), m_arr("attn_k.weight"),
                                            m_arr("attn_v.weight")], axis=0))
    emit_mx("mtp.attn_out", m_arr("attn_output.weight"))
    emit_mx("mtp.idx_q", m_arr("indexer.attn_q_b.weight"))
    ikw = np.concatenate([m_arr("indexer.attn_k.weight"), m_arr("indexer.proj.weight")], axis=0)
    pad = np.zeros((16 - ikw.shape[0] % 16 if ikw.shape[0] % 16 else 0, ikw.shape[1]), dtype=np.float32)
    emit_bf16("mtp.idx_kw", np.concatenate([ikw, pad], axis=0) if pad.shape[0] else ikw)
    emit_f32("mtp.idx_q_norm", m_vec("indexer.q_norm.weight"))
    emit_f32("mtp.idx_q_norm_b", m_vec("indexer.q_norm.bias"))
    emit_f32("mtp.idx_k_norm", m_vec("indexer.k_norm.weight"))
    emit_f32("mtp.idx_k_norm_b", m_vec("indexer.k_norm.bias"))
    emit_f32("mtp.ffn_norm", m_vec("ffn_norm.weight"))
    emit_f32("mtp.moe_norm", m_vec("ffn_pre_exp_norm.weight"))
    emit_bf16("mtp.moe_router", m_arr("ffn_gate_inp.weight"))
    emit_f32("mtp.moe_router_bias", m_vec("exp_probs_b.bias"))
    emit_bf16("mtp.moe_lat_down", m_arr("ffn_latent_down.weight"))
    emit_f32("mtp.moe_lat_norm", m_vec("ffn_routed_norm.weight"))
    emit_bf16("mtp.moe_lat_up", m_arr("ffn_latent_up.weight"))
    emit_mx("mtp.shexp_up", m_arr("ffn_up_shexp.weight"))
    emit_mx("mtp.shexp_down", m_arr("ffn_down_shexp.weight"))

    # vision (v.*)
    if vision:
        def v_arr(name):
            return V.arr(name)

        def v_vec(name):
            return V.vec(name)

        emit_bf16("v.patch_embd", v_arr("v.patch_embd.weight"))
        emit_f32("v.ln_pre", v_vec("v.pre_ln.weight"))
        emit_f32("v.pre_proj_norm", v_vec("mm.input_norm.weight"))
        emit_bf16("v.merger", v_arr("mm.patch_merger.weight"))
        emit_bf16("v.adapter_in", v_arr("mm.1.weight"))
        emit_bf16("v.adapter_out", v_arr("mm.2.weight"))
        for l in range(v_blocks):
            p, b = f"v.blk.{l}.", f"v.blk.{l}."
            emit_f32(b + "attn_norm", v_vec(f"v.blk.{l}.ln1.weight"))
            emit_f32(b + "ffn_norm", v_vec(f"v.blk.{l}.ln2.weight"))
            emit_bf16(b + "attn_qkv", np.concatenate(
                [v_arr(f"v.blk.{l}.attn_q.weight"), v_arr(f"v.blk.{l}.attn_k.weight"),
                 v_arr(f"v.blk.{l}.attn_v.weight")], axis=0))
            emit_bf16(b + "attn_out", v_arr(f"v.blk.{l}.attn_out.weight"))
            emit_bf16(b + "ffn_gate_up", np.concatenate(
                [v_arr(f"v.blk.{l}.ffn_gate.weight"), v_arr(f"v.blk.{l}.ffn_up.weight")], axis=0))
            emit_bf16(b + "ffn_down", v_arr(f"v.blk.{l}.ffn_down.weight"))

    # globals
    emit_f32("output_norm", R.vec("output_norm.weight"))
    emit_f32("readout", np.array([logit(x) for x in R.vec("hc_head_read.weight")], dtype="<f4"))
    emit_bf16("token_embd", R.arr("token_embd.weight"))
    emit_mx("output", R.arr("output.weight"))

    # ---- experts: per-layer [up | down] blobs copied as stored ----------------------
    layout_lines: list[tuple] = []
    layer_specs: list[tuple] = []            # (path, up_off, up_eb, dn_off, dn_eb) — absolute file offsets
    offset = 0

    def add_layer(li, up_ti, dn_ti, reader, path):
        nonlocal offset
        up_eb = up_ti.expected_bytes() // n_expert
        dn_eb = dn_ti.expected_bytes() // n_expert
        if up_ti.expected_bytes() != n_expert * up_eb or dn_ti.expected_bytes() != n_expert * dn_eb:
            die(f"layer {li}: expert tensor size is not a whole number of {n_expert} experts")
        blob = up_eb + dn_eb
        layout_lines.append((li, up_ti.type_id, dn_ti.type_id, offset, blob))
        offset += n_expert * blob
        base = reader.gguf.data_start
        layer_specs.append((path, base + up_ti.offset, up_eb, base + dn_ti.offset, dn_eb))

    for li, b in enumerate(moe_blocks):
        add_layer(li, tmap[f"blk.{b}.ffn_up_exps.weight"], tmap[f"blk.{b}.ffn_down_exps.weight"], R, R.path)
    add_layer(n_moe, M.tmap[f"blk.{mtp_b}.ffn_up_exps.weight"], M.tmap[f"blk.{mtp_b}.ffn_down_exps.weight"],
              M, M.path)
    total_exp = offset

    def expert_chunks():
        # read each layer's up/down tensors whole, then slice per expert (blob = up | down, copied as stored)
        for path, up_off, up_eb, dn_off, dn_eb in layer_specs:
            up = H.pread(path, up_off, n_expert * up_eb)
            dn = H.pread(path, dn_off, n_expert * dn_eb)
            for e in range(n_expert):
                yield bytes(up[e * up_eb:(e + 1) * up_eb]) + bytes(dn[e * dn_eb:(e + 1) * dn_eb])

    hdr = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_expert}, "
           f"total {total_exp}; blob [up | down], no gate)\n")
    layout_txt = hdr + "".join(f"{l} {gu} {dt} {off} {nb}\n" for l, gu, dt, off, nb in layout_lines)

    # ---- write ----------------------------------------------------------------------
    t0 = time.monotonic()
    partial, mw = S.stage_pack(out)
    job = Job(mw)
    ok = False
    try:
        with tempfile.TemporaryDirectory(prefix="basalt_nemochonk_") as tmp:
            tmp_dir = pathlib.Path(tmp)
            import tokenizer
            tokenizer.extract_metadata(kv, tmp_dir)
            for p in sorted(q for q in (tmp_dir / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            job.chunks("experts", expert_chunks(), total_exp)
            job.bytes("experts.layout", layout_txt.encode("utf-8"))

            parts = [it[4] for it in items]
            offs = mw.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", mw.entries[-1][2], time.time() - t0)
            tens: dict[str, dict] = {}
            for (name_, type_name, plan_shape, how, data), off in zip(items, offs):
                if len(data) != M5.Plan.type_bytes(type_name, plan_shape):
                    raise S.ConvertError(f"{name_}: {len(data)} bytes, expected "
                                         f"{M5.Plan.type_bytes(type_name, plan_shape)}")
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name],
                               "shape": list(reversed(plan_shape)), "bytes": len(data),
                               "offset": off, "how": how}
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                            for p in (main_path, mmproj_path, mtp_path) if p],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        mw.close()
        ok = True
    except BaseException:
        try:
            mw.f.close()
        finally:
            partial.unlink(missing_ok=True)
        raise

    S.publish_pack(partial, out, a.force)
    print(f"done: {out} ({out.stat().st_size / (1 << 30):.2f} GiB) in {time.monotonic() - t0:.1f} s")