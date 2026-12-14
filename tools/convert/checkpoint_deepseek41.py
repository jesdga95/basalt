"""A DeepSeek-V4.1 pack from a safetensors checkpoint, for tools/convert/convert.py --checkpoint DIR.

DeepSeek's release (deepseek-ai/DeepSeek-V4.1-Flash-*), without --sections-from: every section comes from DIR, and every
tensor holds the released values exactly (the metadata, the drafter's and the projector's maps:
tools/convert/deepseek41_release.py).
  experts / experts.layout  each routed expert's MXFP4 w1 (gate) | w3 (up) | w2 (down) as ggml MXFP4 rows (E2M1 codes
                            and E8M0 scales per 32 unchanged, the nibbles moved into ggml's blocks)
  gguf                      the FP8 projections (E4M3 codes, a UE8M0 scale per 32 x 32 block) as MXFP8 (type 46): the
                            codes as stored, each block's scale repeated on its 32 rows; BF16 where the engine reads BF16
                            (exact); BF16 and F32 tensors kept, or widened to F32 where the engine reads F32; the token
                            embedding and the output head BF16; the Engram gate the product of its query and key weights
  engram                    the Engram tables (E4M3 codes, an E8M0 scale per 32) as type 43 rows (per 32 values the scale,
                            then the codes), the layers' tables back to back
  dspark/gguf               the DSpark drafter (mtp.*) as a dflash GGUF, its tensors in the same forms; experts MXFP4
  vision/mmproj             the vision tower and aligner as a deepseek41v clip GGUF: BF16 matrices, F32 vectors
  tokenizer/*, meta         from config.json, tokenizer.json, tokenizer_config.json and chat_template.jinja

NVIDIA Model Optimizer's NVFP4 checkpoint (nvidia/DeepSeek-V4.1-Flash-1017-NVFP4), with --sections-from BASE.basalt:
  experts / experts.layout  each routed expert's NVFP4 w1 (gate) | w3 (up) | w2 (down) rows moved into Basalt's blocks
                            (codes and UE4M3 scales unchanged) with the FP32 tail {s_gate, s_up, s_down, 0} from
                            `weight_scale_2` (checkpoint.py's repack; `input_scale` is not used)
  gguf                      every other language-model tensor under the GGUF name BASE has it, from the checkpoint: the
                            FP8 projections as Q8_0 of their exact values, or BF16 where BASE reads BF16; BF16 and F32
                            tensors kept, or widened to F32 where BASE reads F32; the token embedding and the output head
                            Q8_0 from BF16; the Engram gate as above. Each tensor is checked against BASE's of the same name.
  engram                    the MXFP4 Engram tables (E2M1 codes, E8M0 scales per 32 values) as ggml MXFP4 rows, codes and
                            scales unchanged (checked against BASE's rows)
  The tokenizer, the metadata, the vision projector and the DSpark drafter come from BASE byte for byte (BASE: a
  deepseek41 pack of the same model, such as the UD-IQ1_M one).

The checkpoint's shards are read in file order. With --stream-shards they may arrive while the conversion runs (another
process downloads them in that order; a shard appears whole, as `hf download` writes it) and each is deleted once its
tensors are in the pack, so the disk holds the pack and a shard or two rather than the whole checkpoint. Tensors other
than the routed experts and the Engram tables are spooled under the temporary directory until the pack's last sections
are written. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import re
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ggufq  # noqa: E402
import model_sections as S  # noqa: E402
from checkpoint import _expert_job, bounded_imap  # noqa: E402
from checkpoint_experts import mxfp4_experts_job, mxfp4_rows, mxfp8_rows  # noqa: E402
from deepseek41_release import ENGRAM_GATE, GLOBAL, LAYER, ROLES  # noqa: E402
from model_file import TENSOR_ALIGN, ModelFile  # noqa: E402

MXFP4, F8_ROWS, MXFP8 = 39, 43, 46
ENGRAM_ROW = 256
EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale|weight_scale|weight_scale_2|input_scale)$")
ENGRAM_RE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
SIDE = re.compile(r"^(mtp\.|vision\.|aligner\.|image_)")   # the drafter and the vision encoder
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30, "MXFP4": MXFP4, "MXFP8": MXFP8}
QUANTIZED = {"Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_XS", "IQ4_NL"}   # BASE types the checkpoint's tensor becomes Q8_0 for
ROWS_PER_JOB = 1 << 13
ENGRAM_ROWS_PER_JOB = 1 << 20
EXPERTS_PER_JOB = 16
CHECK_RMS = 0.15                     # a tensor further than this from BASE's (relative RMS) is a layout error
METHODS = {
    "fp8_q8_0": "E4M3 code x 2^(E8M0 - 127) per 32 x 32 block (exact in f32), then Q8_0 (ggml reference rounding)",
    "fp8_bf16": "E4M3 code x 2^(E8M0 - 127) per 32 x 32 block, exact in BF16",
    "fp8_mxfp8": "E4M3 codes as stored, the E8M0 scale of each 32 x 32 block on each of its rows' 32 values (exact)",
    "bf16_q8_0": "BF16 to Q8_0 (ggml reference rounding)",
    "bf16": "as stored", "f32": "as stored", "bf16_f32": "BF16 widened to F32 (exact)",
    "gate_product": "q_weight x k_weight, exact in F32",
    "mxfp4": "E2M1 codes and E8M0 scales as stored, the nibbles moved into ggml MXFP4 blocks",
}


def _e4m3_table() -> np.ndarray:
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, m = (b >> 3) & 15, b & 7
        v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = -v if b >> 7 else v
    t[0x7F] = t[0xFF] = np.nan
    return t


E4M3 = _e4m3_table()


def fp8_values(codes: np.ndarray, scales: np.ndarray, skip: int = 0) -> np.ndarray:
    """E4M3 codes [n, C] times 2^(E8M0 - 127) of their 32 x 32 block, in f32 (exact). `scales` holds the block rows from
    the one the codes' first row is in, `skip` rows into it."""
    v = E4M3[codes]
    if np.isnan(v).any() or (scales == 255).any():
        raise S.ConvertError("a NaN E4M3 weight or E8M0 block scale")
    n, c = codes.shape
    s = np.ldexp(np.float32(1), scales.astype(np.int32) - 127).astype(np.float32)
    return v * np.repeat(np.repeat(s, 32, 0)[skip:skip + n], 32, 1)[:, :c]


def fp8_mxfp8(codes: np.ndarray, scales: np.ndarray, skip: int = 0) -> bytes:
    """E4M3 codes [n, C] with their 32 x 32 block scales (as fp8_values takes them) as MXFP8 rows (type 46): the codes
    unchanged, each value's block scale as its 32-value sub-block's scale. C is a multiple of 128."""
    if ((codes & 0x7F) == 0x7F).any() or (scales == 255).any():
        raise S.ConvertError("a NaN E4M3 weight or E8M0 block scale")
    n, c = codes.shape
    if c % 128:
        raise S.ConvertError(f"rows of {c} values are not whole MXFP8 blocks of 128")
    return mxfp8_rows(codes, np.ascontiguousarray(np.repeat(scales, 32, 0)[skip:skip + n, :c // 32])).tobytes()


MXFP4_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
MXFP4_CODES = MXFP4_VALUES * np.float32(2)     # the engine's kvalues_fp4: e2m1 doubled, against the halved scale


def mxfp4_values(rows: np.ndarray, width: int = ENGRAM_ROW) -> np.ndarray:
    """ggml MXFP4 rows (17-byte blocks, `width` values a row) as f32 [rows, width], decoded as the engine's
    dequantize_mxfp4: the e2m1 values doubled and e8m0_to_fp32_half's 2^(s - 128), so a scale byte 255 is 2^127, not
    inf."""
    b = rows.reshape(-1, width // 32, 17)
    with np.errstate(over="ignore"):
        d = np.ldexp(np.float32(1), b[..., 0].astype(np.int32) - 128).astype(np.float32)[..., None]
        q = b[..., 1:]
        v = np.concatenate([MXFP4_CODES[q & 15], MXFP4_CODES[q >> 4]], axis=-1) * d
    return v.reshape(-1, width)


def e4m3_scaled_values(raw: np.ndarray) -> np.ndarray:
    """ggml type 43 as the Engram table stores it (33 bytes a 32-value block: one E8M0 scale, then 32 E4M3 codes) as f32
    values, decoded as engram_rows.hpp reads them (the reserved E4M3 patterns and an E8M0 0xFF scale are 0, not NaN)."""
    b = raw.reshape(-1, 33)
    with np.errstate(over="ignore"):
        d = np.ldexp(np.float32(1), b[:, 0].astype(np.int32) - 127).astype(np.float32)
    d[b[:, 0] == 255] = 0.0
    return (np.nan_to_num(E4M3[b[:, 1:]], nan=0.0) * d[:, None]).reshape(-1)


def mxfp8_values(raw: np.ndarray) -> np.ndarray:
    """MXFP8 (type 46: 132 bytes a 128-value block, 4 UE8M0 scales then 128 E4M3 codes) as f32 values; a 0xFF scale
    is 0, as in the engine's blocks."""
    b = raw.reshape(-1, 132)
    s = b[:, :4].astype(np.int32)
    with np.errstate(over="ignore"):
        d = np.where(s == 255, np.float32(0), np.ldexp(np.float32(1), s - 127).astype(np.float32))
    return (E4M3[b[:, 4:]].reshape(-1, 4, 32) * d[:, :, None]).reshape(-1)


def pack_values(type_name: str, raw: np.ndarray) -> np.ndarray:
    """The values of a pack tensor stored as `type_name`, float32: MXFP4 (39), type 43 (F8_E4M3_RAW) and MXFP8 (46),
    which ggufq has no decoder for; every other name is ggufq's."""
    if type_name == "MXFP4":
        return mxfp4_values(raw).reshape(-1)
    if type_name == "F8_E4M3_RAW":
        return e4m3_scaled_values(raw)
    if type_name == "MXFP8":
        return mxfp8_values(raw)
    try:
        return ggufq.dequantize(raw, ggufq.GGMLQuantizationType[type_name]).astype(np.float32)
    except KeyError:
        raise S.ConvertError(f"no decoder for {type_name}")


def engram_rows(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """A checkpoint's Engram rows as the pack's: MXFP4 codes [rows, 128] as ggml MXFP4, E4M3 codes [rows, 256] as type
    43 (per 32 values the E8M0 scale, then the 32 codes); `scales` [rows, 8] E8M0."""
    if codes.shape[1] == ENGRAM_ROW // 2:
        return mxfp4_rows(codes, scales)
    rows = codes.shape[0]
    out = np.empty((rows, ENGRAM_ROW // 32, 33), np.uint8)
    out[..., 0] = scales
    out[..., 1:] = codes.reshape(rows, ENGRAM_ROW // 32, 32)
    return out.reshape(-1)


def _engram_job(args):
    w_path, w_off, width, s_path, s_off, r0, n = args
    codes = np.fromfile(w_path, np.uint8, n * width, offset=w_off + r0 * width).reshape(n, width)
    scales = np.fromfile(s_path, np.uint8, n * 8, offset=s_off + r0 * 8).reshape(n, 8)
    if (scales == 255).any():
        return f"{pathlib.Path(s_path).name}: an Engram scale is NaN"
    return engram_rows(codes, scales).tobytes()


def _dense_job(args):
    """Rows [r0, r0 + n) of a 2-D BF16 or FP8 tensor [R, C] as `how` makes them."""
    w_path, w_off, dt, c, s_path, s_off, how, r0, n = args
    try:
        if dt == "F8_E4M3":
            codes = np.fromfile(w_path, np.uint8, n * c, offset=w_off + r0 * c).reshape(n, c)
            sc_cols = (c + 31) // 32
            b0, b1 = r0 // 32, (r0 + n + 31) // 32
            sc = np.fromfile(s_path, np.uint8, (b1 - b0) * sc_cols, offset=s_off + b0 * sc_cols).reshape(b1 - b0, sc_cols)
            if how == "fp8_mxfp8":
                return fp8_mxfp8(codes, sc, r0 - b0 * 32)
            x = fp8_values(codes, sc, r0 - b0 * 32)
        else:
            x = S._bf16_to_f32(np.fromfile(w_path, "<u2", n * c, offset=w_off + r0 * c * 2)).reshape(n, c)
    except S.ConvertError as e:
        return str(e)
    if not np.isfinite(x).all():
        return "a non-finite value"
    if how in ("fp8_q8_0", "bf16_q8_0"):
        return S.q8_0(x)
    u = np.ascontiguousarray(x).view(np.uint32)
    if np.count_nonzero(u & 0xFFFF):
        return "a value that is not BF16"
    return (u >> 16).astype("<u2").tobytes()


class Shards:
    """The checkpoint's shards by `model.safetensors.index.json`; a shard's header is read when it is first used (with
    `stream`, once the shard is there), and `release` deletes it (with `stream`)."""

    def __init__(self, d, stream: bool, record):
        self.dir, self.stream, self.record = pathlib.Path(d), stream, record
        for f in ("config.json", "model.safetensors.index.json"):
            if not (self.dir / f).is_file():
                raise S.ConvertError(f"{self.dir / f} not found")
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.where = json.loads((self.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        self.heads: dict[str, tuple[dict, int]] = {}
        self.records: list[dict] = []

    def header(self, f: str):
        if f not in self.heads:
            p = self.dir / f
            if self.stream and not p.is_file():
                print(f"  waiting for {f} ...", flush=True)
                while not p.is_file():
                    time.sleep(5)
            if not p.is_file():
                raise S.ConvertError(f"{p} not found")
            self.heads[f] = S.read_safetensors_header(p)
            self.records.append(self.record(p))
        return self.heads[f]

    def t(self, name: str):
        """(path, absolute offset, dtype, shape, bytes) of a tensor, its shard's header read."""
        f = self.where[name]
        head, base = self.header(f)
        v = head[name]
        a, b = v["data_offsets"]
        return str(self.dir / f), base + a, v["dtype"], list(v["shape"]), b - a

    def need(self, name, dtype, shape=None):
        _, _, dt, sh, _ = self.t(name)
        if dt != dtype or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape) if shape is not None else ''}")

    def release(self, f: str):
        if self.stream:
            (self.dir / f).unlink(missing_ok=True)


class Plan:
    """What the pack takes from which shard: the routed experts by layer, the Engram tables, and every other tensor
    (`items`: key -> (kind, checkpoint names, extra); with the release, the drafter's and the projector's too) with the
    shard whose arrival completes it. `base_meta` is the --sections-from BASE's meta (NVIDIA's checkpoint), None for
    DeepSeek's release."""

    def __init__(self, ck: Shards, base_meta: dict | None = None):
        tc = ck.config.get("text_config", ck.config)
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["n_routed_experts"])
        self.h, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        self.nvfp4 = base_meta is not None
        if self.nvfp4 != any(n.endswith(".weight_scale_2") for n in ck.where):
            raise S.ConvertError("--sections-from converts NVIDIA's NVFP4 checkpoint; DeepSeek's release converts without it"
                                 if self.nvfp4 else "an NVFP4 checkpoint converts with --sections-from BASE.basalt")
        if base_meta is not None:
            geo = base_meta["geometry"]
            mine = (self.n_layers, self.n_expert, self.h, self.ff)
            theirs = (geo.get("block_count"), geo.get("expert_count"), geo.get("embedding_length"), geo.get("expert_feed_forward_length"))
            if mine != theirs:
                raise S.ConvertError(f"the checkpoint is {mine} (layers, experts, hidden, expert FF), BASE {theirs}")
        if self.nvfp4:
            self.blob = 2 * self.ff * S.nvfp4_row_bytes(self.h) + self.h * S.nvfp4_row_bytes(self.ff) + S.NVFP4_TAIL
        else:
            self.blob = (2 * self.ff * self.h + self.h * self.ff) // 32 * 17
        self.layer_file = {}
        for name, f in ck.where.items():
            m = EXPERT_RE.match(name)
            if not m:
                continue
            l, e = int(m.group(1)), int(m.group(2))
            if l >= self.n_layers or e >= self.n_expert:
                raise S.ConvertError(f"unexpected expert tensor {name}")
            if self.layer_file.setdefault(l, f) != f:
                raise S.ConvertError(f"layer {l}'s experts span two shards ({self.layer_file[l]}, {f})")
        if sorted(self.layer_file) != list(range(self.n_layers)):
            raise S.ConvertError("the checkpoint lacks the experts of some layers")
        files = [self.layer_file[l] for l in range(self.n_layers)]
        if files != sorted(files) or len(set(files)) != len(files):
            raise S.ConvertError("each layer's experts are read from a shard of their own, in file order")
        self.items: dict[str, tuple] = {}
        engram_w: dict[int, str] = {}
        engram_s: dict[int, str] = {}
        unknown = []
        gate: dict[int, list[str]] = {}
        for name in ck.where:
            if SIDE.match(name) or EXPERT_RE.match(name):
                continue
            m = ENGRAM_RE.match(name)
            if m:
                (engram_w if m.group(2) == "weight" else engram_s)[int(m.group(1))] = ck.where[name]
                continue
            if name.endswith(".scale") and name[:-6] + ".weight" in ck.where:
                continue
            m = re.match(r"^layers\.(\d+)\.(.+)$", name)
            if m and m.group(2) in ENGRAM_GATE:
                gate.setdefault(int(m.group(1)), []).append(name)
                continue
            gname = (f"blk.{m.group(1)}.{LAYER[m.group(2)]}" if m and m.group(2) in LAYER else
                     GLOBAL.get(name) if not m else None)
            if gname is None:
                unknown.append(name)
                continue
            self.items[gname] = ("src", [name], None)
        for l, names in gate.items():
            if len(names) != 2:
                raise S.ConvertError(f"layer {l}: incomplete engram gate weights {names}")
            self.items[f"blk.{l}.engram_gate.weight"] = ("gate_product", sorted(names, key=lambda n: n.endswith("k_weight")), None)
        if unknown:
            raise S.ConvertError("checkpoint tensors with no GGUF counterpart: " + ", ".join(sorted(unknown)[:8]))
        if base_meta is not None:
            base_t = base_meta["tensors"]
            missing = sorted(set(base_t) - set(self.items) - {base_meta["engram"]["tensor"]})
            extra = sorted(set(self.items) - set(base_t))
            if missing or extra:
                raise S.ConvertError(f"the checkpoint's tensors differ from BASE's: missing {missing[:8]}, extra {extra[:8]}")
        else:
            import deepseek41_release as R
            self.items.update(R.side_items(ck.where, tc))
        if set(engram_w) != set(engram_s):
            raise S.ConvertError("an Engram layer lacks its weight or scale tensor")
        self.engram: list[tuple[int, str]] = sorted((l, max(engram_w[l], engram_s[l])) for l in engram_w)
        if base_meta is not None and [l for l, _ in self.engram] != list(base_meta["engram"]["ple.layers"]):
            raise S.ConvertError(f"the checkpoint's Engram layers {[l for l, _ in self.engram]} are not BASE's")
        # every shard read, the one each item waits for (the last of its tensors and their scales), and when each
        # shard is no longer needed
        deps = {k: {ck.where[n] for n in srcs} | {ck.where[n[:-7] + ".scale"] for n in srcs
                                                 if n.endswith(".weight") and n[:-7] + ".scale" in ck.where}
                for k, (_, srcs, _) in self.items.items()}
        self.files = sorted(set(files) | {f for d in deps.values() for f in d} | set(engram_w.values()) | set(engram_s.values()))
        last = self.files.index(files[-1])
        self.before, self.after = self.files[:last + 1], self.files[last + 1:]
        if any(f in self.before for _, f in self.engram):
            raise S.ConvertError("an Engram table comes before the last layer's experts in file order")
        order = {f: i for i, f in enumerate(self.files)}
        last_use = dict(order)
        self.trigger = {k: max(d, key=order.get) for k, d in deps.items()}
        for k, d in deps.items():
            for f in d:
                last_use[f] = max(last_use[f], order[self.trigger[k]])
        for l, trig in self.engram:
            for shard in (engram_w[l], engram_s[l]):
                last_use[shard] = max(last_use[shard], order[trig])
        self.release_at: dict[str, list[str]] = {}
        for u, idx in last_use.items():
            self.release_at.setdefault(self.files[idx], []).append(u)

    def layout(self):
        t = S.NVFP4 if self.nvfp4 else MXFP4
        return [(l, t, t, l * self.blob * self.n_expert, self.blob) for l in range(self.n_layers)]


def gguf_how(src_dtype: str, base_type: str) -> tuple[str, str]:
    """(method, stored type) of a checkpoint tensor whose BASE counterpart is `base_type`."""
    if base_type in QUANTIZED:
        return ("fp8_q8_0" if src_dtype == "F8_E4M3" else "bf16_q8_0"), "Q8_0"
    if base_type == "BF16":
        return ("fp8_bf16" if src_dtype == "F8_E4M3" else "bf16"), "BF16"
    if base_type == "F32":
        return ("f32" if src_dtype == "F32" else "bf16_f32"), "F32"
    raise S.ConvertError(f"no conversion of {src_dtype} to a tensor BASE keeps as {base_type}")


class Converter:
    def __init__(self, a, pool, record, base: ModelFile | None = None, base_meta: dict | None = None):
        self.a, self.base, self.base_meta, self.pool = a, base, base_meta, pool
        self.ck = Shards(a.checkpoint, a.stream_shards, record)
        self.plan = Plan(self.ck, base_meta)
        if base_meta is None:
            import arch as A
            self.arch = A.for_architecture("deepseek41")
        self.spool = pathlib.Path(tempfile.mkdtemp(prefix="ds41-spool-"))
        self.out: dict[str, tuple[str, int, str, list[int]]] = {}   # key -> (spool file, bytes, stored type, GGUF shape)
        self.records: list[dict] = []

    def form(self, key, dt, shape) -> tuple[str, str, list[int]]:
        if self.base_meta is None:
            import deepseek41_release as R
            return R.form(key, dt, shape, self.arch)
        bt = self.base_meta["tensors"][key]
        if list(reversed(shape)) != [int(d) for d in bt["shape"]]:
            raise S.ConvertError(f"{self.plan.items[key][1][0]} {shape} does not match BASE's {key} {bt['shape']}")
        return (*gguf_how(dt, bt["type"]), [int(d) for d in bt["shape"]])

    # ---------------------------------------------------------------- the other tensors
    def spool_shard(self, f: str):
        """Every item whose last shard is `f`, converted into the spool."""
        for key, (kind, srcs, extra) in self.plan.items.items():
            if self.plan.trigger[key] != f or key in self.out:
                continue
            if kind == "gate_product":
                q, k = (self.ck_values(n) for n in srcs)
                self.put(key, (q * k).astype("<f4").tobytes(), "F32", "gate_product", srcs, list(reversed(q.shape)))
            elif kind == "experts":
                self.spool_experts(key, srcs)
            else:
                self.spool_tensor(key, srcs[0], extra if kind == "rows" else None)

    def spool_tensor(self, key, src, half):
        path, off, dt, shape, _ = self.ck.t(src)
        method, ty, ne = self.form(key, dt, shape)
        r0, n = 0, shape[0]
        if half is not None:             # one half of the rows, as a matrix of its own
            n = shape[0] // 2
            r0, ne = half * n, [ne[0], n]
        if len(shape) != 2 or method in ("f32", "bf16_f32"):
            x = self.ck_values(src)
            if ty != "F32":
                raise S.ConvertError(f"{src}: a {len(shape)}-D tensor kept as {ty}")
            self.put(key, x.astype("<f4").tobytes(), ty, method, [src], ne)
            return
        if dt == "F8_E4M3":
            s_name = src[:-7] + ".scale"
            if s_name not in self.ck.where:
                raise S.ConvertError(f"{src} is F8_E4M3 and has no {s_name}")
            self.ck.need(s_name, "F8_E8M0", [(shape[0] + 31) // 32, (shape[1] + 31) // 32])
            s_path, s_off = self.ck.t(s_name)[:2]
        elif dt == "BF16":
            s_path, s_off = "", 0
        else:
            raise S.ConvertError(f"{src} is {dt}")
        jobs = [(path, off, dt, shape[1], s_path, s_off, method, r, min(ROWS_PER_JOB, r0 + n - r))
                for r in range(r0, r0 + n, ROWS_PER_JOB)]
        self.spool_jobs(key, _dense_job, jobs, src, ty, ne, {"from": [src], "src_type": dt, "dst_type": ty, "method": method})
        if self.base_meta is not None:
            self.check(key)
        elif method in ("fp8_mxfp8", "fp8_bf16"):
            self.check_exact(key, path, off, shape, s_path, s_off)

    def spool_experts(self, key, srcs):
        """A drafter stage's routed experts of one role: [cols, rows, experts] MXFP4."""
        spec = []
        for i in range(0, len(srcs), 2):
            w, s = self.ck.t(srcs[i]), self.ck.t(srcs[i + 1])
            rows, cols = w[3][0], w[3][1] * 2
            self.ck.need(srcs[i], "I8", (rows, cols // 2))
            self.ck.need(srcs[i + 1], "F8_E8M0", (rows, cols // 32))
            spec.append((srcs[i], [(w[0], w[1], s[0], s[1], rows, cols)]))
        jobs = [spec[e:e + EXPERTS_PER_JOB] for e in range(0, len(spec), EXPERTS_PER_JOB)]
        self.spool_jobs(key, mxfp4_experts_job, jobs, key, "MXFP4", [cols, rows, len(spec)],
                        {"from": [srcs[0], "..."], "src_type": "I8 + F8_E8M0", "dst_type": "MXFP4", "method": "mxfp4"})

    def spool_jobs(self, key, fn, jobs, what, ty, ne, record):
        p = self.spool / f"{len(self.out):05d}"
        n = 0
        with open(p, "wb") as fo:
            for b in bounded_imap(self.pool, fn, jobs, 32):
                if isinstance(b, str):
                    raise S.ConvertError(f"{what}: {b}")
                fo.write(b)
                n += len(b)
        self.out[key] = (str(p), n, ty, ne)
        self.records.append({"name": key, **record})

    def ck_values(self, name) -> np.ndarray:
        path, off, dt, shape, n = self.ck.t(name)
        raw = np.fromfile(path, np.uint8, n, offset=off)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").reshape(shape)
        raise S.ConvertError(f"{name} is {dt}")

    def put(self, key, data: bytes, ty, method, srcs, ne):
        if ty == "F32" and not np.isfinite(np.frombuffer(data, "<f4")).all():
            raise S.ConvertError(f"{key}: a non-finite value")
        p = self.spool / f"{len(self.out):05d}"
        p.write_bytes(data)
        self.out[key] = (str(p), len(data), ty, ne)
        self.records.append({"name": key, "from": srcs, "dst_type": ty, "method": method})
        if self.base_meta is not None:
            self.check(key)

    def check_exact(self, key, path, off, shape, s_path, s_off):
        """The first and last rows of a converted FP8 tensor decoded again: their values are the checkpoint's."""
        p, n, ty, ne = self.out[key]
        rows, cols = shape
        row_bytes = n // rows
        for r0 in sorted({0, max(0, rows - 32)}):
            k = min(32, rows - r0)
            codes = np.fromfile(path, np.uint8, k * cols, offset=off + r0 * cols).reshape(k, cols)
            sc_cols, nb = (cols + 31) // 32, (r0 % 32 + k + 31) // 32
            sc = np.fromfile(s_path, np.uint8, nb * sc_cols, offset=s_off + r0 // 32 * sc_cols).reshape(nb, sc_cols)
            want = fp8_values(codes, sc, r0 % 32)
            raw = np.fromfile(p, np.uint8, k * row_bytes, offset=r0 * row_bytes)
            got = mxfp8_values(raw) if ty == "MXFP8" else S._bf16_to_f32(raw.view("<u2"))
            if not np.array_equal(got.reshape(k, cols), want):
                raise S.ConvertError(f"{key}: the stored values are not the checkpoint's")
        self.records[-1]["exact"] = True

    def base_values(self, gname, rows: int | None = None) -> np.ndarray:
        bt = self.base_meta["tensors"][gname]
        off, _ = self.base.section(bt.get("section", "gguf"))
        ne0 = int(bt["shape"][0])
        n = bt["bytes"] if rows is None else bt["bytes"] // int(np.prod(bt["shape"][1:] or [1])) * rows
        raw = np.fromfile(self.base.path, np.uint8, n, offset=off + bt["offset"])
        return pack_values(bt["type"], raw).reshape(-1, ne0)

    def check(self, gname):
        """The converted tensor against BASE's of the same name: a layout or naming error shows as a large distance."""
        p, n, ty, _ = self.out[gname]
        bt = self.base_meta["tensors"][gname]
        ne0 = int(bt["shape"][0])
        rows = min(int(np.prod(bt["shape"][1:] or [1])), 4096)
        raw = np.fromfile(p, np.uint8, min(n, n // int(np.prod(bt["shape"][1:] or [1])) * rows))
        mine = pack_values(ty, raw).astype(np.float64).reshape(-1, ne0)
        theirs = self.base_values(gname, rows).astype(np.float64)
        d = float(np.sqrt(((mine - theirs) ** 2).sum() / max((theirs ** 2).sum(), 1e-30)))
        if not d < CHECK_RMS:
            raise S.ConvertError(f"{gname}: {d:.3f} relative RMS from BASE's {bt['type']} values; a layout error")
        self.records[-1]["rel_rms_vs_sections_from"] = round(d, 5)

    # ---------------------------------------------------------------- experts and Engram
    def expert_chunks(self):
        P, ck = self.plan, self.ck
        for f in P.before:
            ck.header(f)
            self.spool_shard(f)
            for l in [l for l, lf in P.layer_file.items() if lf == f]:
                jobs = self.expert_jobs(l)
                for b in bounded_imap(self.pool, _expert_job if P.nvfp4 else mxfp4_experts_job, jobs, 32):
                    if isinstance(b, str):
                        raise S.ConvertError(f"layer {l}: {b}")
                    yield b
                print(f"  layer {l} experts written", flush=True)
            for u in P.release_at.get(f, ()):
                ck.release(u)

    def expert_jobs(self, l):
        P, ck = self.plan, self.ck
        entries = []
        for e in range(P.n_expert):
            ex = []
            for r in ROLES:
                p = f"layers.{l}.ffn.experts.{e}.{r}."
                rows, cols = (P.ff, P.h) if r != "w2" else (P.h, P.ff)
                if P.nvfp4:
                    ck.need(p + "weight", "U8", (rows, cols // 2))
                    ck.need(p + "weight_scale", "F8_E4M3", (rows, cols // 16))
                    ck.need(p + "weight_scale_2", "F32", ())
                    w, s, t = (ck.t(p + k) for k in ("weight", "weight_scale", "weight_scale_2"))
                    ex.append(((pathlib.Path(w[0]), w[1], w[3]), (pathlib.Path(s[0]), s[1], s[3]), (pathlib.Path(t[0]), t[1])))
                else:
                    ck.need(p + "weight", "I8", (rows, cols // 2))
                    ck.need(p + "scale", "F8_E8M0", (rows, cols // 32))
                    w, s = ck.t(p + "weight"), ck.t(p + "scale")
                    ex.append((w[0], w[1], s[0], s[1], rows, cols))
            entries.append(ex if P.nvfp4 else (f"layer {l} expert {e}", ex))
        if P.nvfp4:
            return ((entries[s:s + 16], min(16, P.n_expert - s)) for s in range(0, P.n_expert, 16))
        return (entries[s:s + EXPERTS_PER_JOB] for s in range(0, P.n_expert, EXPERTS_PER_JOB))

    def engram_chunks(self):
        P, ck = self.plan, self.ck
        sizes = []
        for f in P.after:
            ck.header(f)
            self.spool_shard(f)
            for l in [l for l, lf in P.engram if lf == f]:
                w, s = f"layers.{l}.engram.embed.weight", f"layers.{l}.engram.embed.scale"
                w_path, w_off, dt, shape, _ = ck.t(w)
                rows = shape[0]
                width = ENGRAM_ROW // 2 if P.nvfp4 else ENGRAM_ROW
                ck.need(w, "U8" if P.nvfp4 else "F8_E4M3", (rows, width))
                ck.need(s, "F8_E8M0", (rows, ENGRAM_ROW // 32))
                s_path, s_off = ck.t(s)[:2]
                if self.base_meta is not None:
                    self.check_engram(w_path, w_off, s_path, s_off, rows, sum(sizes))
                jobs = ((w_path, w_off, width, s_path, s_off, r, min(ENGRAM_ROWS_PER_JOB, rows - r))
                        for r in range(0, rows, ENGRAM_ROWS_PER_JOB))
                for b in bounded_imap(self.pool, _engram_job, jobs, 8):
                    if isinstance(b, str):
                        raise S.ConvertError(b)
                    yield b
                sizes.append(rows)
                print(f"  layer {l} Engram table written ({rows} rows)", flush=True)
            for u in P.release_at.get(f, ()):
                ck.release(u)
        self.engram_rows = sizes

    def check_engram(self, w_path, w_off, s_path, s_off, rows, first):
        """Rows of the table spread over it against BASE's rows of the same ids."""
        e = self.base_meta["engram"]
        off, _ = self.base.section(e["section"])
        ids = np.linspace(0, rows - 1, 64).astype(np.int64)
        mine, theirs = [], []
        for r in ids:
            got = _engram_job((w_path, w_off, ENGRAM_ROW // 2, s_path, s_off, int(r), 1))
            if isinstance(got, str):
                raise S.ConvertError(got)
            mine.append(mxfp4_values(np.frombuffer(got, np.uint8))[0])
            raw = np.fromfile(self.base.path, np.uint8, e["row_bytes"], offset=off + (first + int(r)) * e["row_bytes"])
            theirs.append(pack_values(e["type"], raw))
        m, t = np.array(mine, np.float64), np.array(theirs, np.float64)
        d = float(np.sqrt(((m - t) ** 2).sum() / max((t ** 2).sum(), 1e-30)))
        if not d < 0.3:
            raise S.ConvertError(f"the Engram rows of {pathlib.Path(w_path).name} are {d:.3f} relative RMS from BASE's; a layout error")
        print(f"  Engram rows vs BASE's: {d:.4f} relative RMS", flush=True)
        self.engram_check = round(d, 5)

    def close(self):
        for p in self.spool.iterdir():
            p.unlink()
        self.spool.rmdir()


def write_experts(job, c: Converter):
    """The experts section and its layout."""
    P, w = c.plan, job.w
    job.chunks("experts", c.expert_chunks())
    if w.entries[-1][2] != P.n_layers * P.n_expert * P.blob:
        raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {P.n_layers * P.n_expert * P.blob} planned")
    total = P.n_layers * P.n_expert * P.blob
    if P.nvfp4:
        job.bytes("experts.layout", S.nvfp4_layout_text(P.n_expert, total, P.layout()))
    else:
        head = f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {P.n_expert}, total {total})\n"
        job.bytes("experts.layout", (head + "".join("%d %d %d %d %d\n" % x for x in P.layout())).encode("utf-8"))


def write_gguf(job, c: Converter, order) -> dict:
    """The gguf section from the spooled tensors `order`: their meta.tensors entries (offset, bytes, type)."""
    t = time.time()
    offs = job.w.add_parts("gguf", [(c.out[n][0], 0, c.out[n][1]) for n in order], TENSOR_ALIGN)
    job._report("gguf", job.w.entries[-1][2], time.time() - t)
    return {n: {"type": c.out[n][2], "type_id": TYPE_ID[c.out[n][2]], "bytes": c.out[n][1], "offset": o} for n, o in zip(order, offs)}


def build(a, Job, fingerprint, source_record) -> None:
    """--sections-from BASE.basalt --checkpoint DIR for a deepseek41 BASE."""
    out, src = pathlib.Path(a.out), pathlib.Path(a.sections_from)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    base = ModelFile(str(src))
    base_meta = json.loads(base.read("meta"))
    with multiprocessing.Pool(a.workers) as pool:
        try:
            c = Converter(a, pool, source_record, base, base_meta)
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        partial, w = S.stage_pack(out)
        job = Job(w)
        ok = False
        try:
            print("writing sections:", flush=True)
            for name in base.names():
                if name.startswith("tokenizer/"):
                    job.file(name, src, *base.section(name))
            write_experts(job, c)
            replaced = {"experts", "experts.layout", "meta"}
            meta = dict(base_meta)
            job.chunks("engram", c.engram_chunks())
            order = sorted(base_meta["tensors"], key=lambda n: base_meta["tensors"][n]["offset"])
            order = [n for n in order if base_meta["tensors"][n].get("section", "gguf") == "gguf"]
            tens = {n: {**base_meta["tensors"][n], **v} for n, v in write_gguf(job, c, order).items()}
            e = dict(base_meta["engram"])
            rows = sum(c.engram_rows)
            if rows != e["rows"]:
                raise S.ConvertError(f"the Engram tables hold {rows} rows, BASE's {e['rows']}")
            e.update(type="MXFP4", type_id=MXFP4, row_bytes=ENGRAM_ROW // 32 * 17, bytes=rows * (ENGRAM_ROW // 32 * 17))
            tens[e["tensor"]] = {**base_meta["tensors"][e["tensor"]], "type": "MXFP4", "type_id": MXFP4, "bytes": e["bytes"]}
            meta["tensors"], meta["engram"] = tens, e
            meta["conversions"] = {"compat_bf16": False, "tensors": c.records}
            kv = dict(base_meta["gguf_kv"])
            for k in ("general.quantized_by", "general.tags", "general.file_type"):
                kv.pop(k, None)
            meta["gguf_kv"] = kv
            meta["license"] = {k: v for k, v in base_meta["license"].items() if k != "quantized_by"}
            replaced |= {"gguf", "engram", "dense", "dense.index"}
            copied = []
            for name in base.names():
                if name in replaced or name.startswith("tokenizer/"):
                    continue
                job.file(name, src, *base.section(name))
                if w.entries[-1][3] != base.sections[name][2]:
                    raise S.ConvertError(f"section {name}: the copy's SHA-256 differs from {src}'s")
                copied.append(name)
            meta.update({
                "name": a.name or base_meta.get("name"),
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": c.ck.records,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((pathlib.Path(a.checkpoint) / "config.json").read_bytes()).hexdigest(),
                    "experts": {"format": "nvfp4", "source": "w1 (gate), w3 (up), w2 (down): weight (E2M1 pairs), "
                                "weight_scale (UE4M3 per 16), weight_scale_2 (FP32); input_scale unused",
                                "repack": "codes and scales unchanged, nibbles moved into 64-value blocks",
                                "tail": "fp32 {s_gate, s_up, s_down, 0} per expert"},
                    "dense": {"transforms": {k: METHODS[k] for k in sorted({r["method"] for r in c.records})},
                              "checked": f"every tensor within {CHECK_RMS} relative RMS of {src.name}'s"},
                    "engram": {"format": "mxfp4", "source": "embed.weight (E2M1 pairs), embed.scale (E8M0 per 32)",
                               "repack": "codes and scales unchanged, into ggml MXFP4 blocks",
                               "rel_rms_vs_sections_from": c.engram_check},
                },
                "sections_from": {"path": src.name, "size": src.stat().st_size,
                                  "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src), "copied": copied},
            })
            meta.pop("dense_requant", None)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            w.close()
            ok = True
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        finally:
            c.close()
            if not ok:
                try:
                    w.f.close()
                except OSError:
                    pass
                partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def side_gguf(c: Converter, prefix: str, kv: dict):
    """A GGUF file of the spooled `prefix/` tensors (the drafter's or the projector's), with typed metadata `kv`."""
    from gguf_writer import GGUFWriter
    g = GGUFWriter()
    for k, (t, v) in kv.items():
        g.add(k, v, t)
    for key in sorted((k for k in c.out if k.startswith(prefix)), key=lambda k: (not k.endswith("_exps.weight"), k)):
        p, _, ty, ne = c.out[key]
        g.add_file(key[len(prefix):], ne, ty, p)
    return g


def build_release(a, Job, fingerprint, source_record) -> None:
    """--checkpoint DIR of DeepSeek's release: the whole pack from DIR."""
    import arch as A
    import deepseek41_release as R
    import tokenizer
    from arch.deepseek41 import ENGRAM_TENSOR
    from gguf_reader import TensorInfo
    out, d = pathlib.Path(a.out), pathlib.Path(a.checkpoint)
    if out.exists() and not a.force:
        raise SystemExit(f"convert: {out} exists (use --force to overwrite)")
    arch = A.for_architecture("deepseek41")
    with multiprocessing.Pool(a.workers) as pool:
        try:
            for f in ("tokenizer.json", "tokenizer_config.json"):
                if not (d / f).is_file():
                    raise S.ConvertError(f"{d / f} not found")
            c = Converter(a, pool, source_record)
            name = a.name or d.name
            typed_tok, kv = R.model_kv(d, c.ck.config, name)
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        partial, w = S.stage_pack(out)
        job = Job(w)
        ok = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tokenizer.extract_metadata(kv, pathlib.Path(tmp))
                print("writing sections:", flush=True)
                for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                    job.file(f"tokenizer/{p.name}", p)
            write_experts(job, c)
            job.chunks("engram", c.engram_chunks())
            missing = sorted(set(c.plan.items) - set(c.out))
            if missing:
                raise S.ConvertError(f"tensors never converted: {missing[:8]}")
            order = [k for k in c.plan.items if "/" not in k]
            tens = write_gguf(job, c, order)
            for n in order:
                tens[n]["shape"] = c.out[n][3]
            rows = sum(c.engram_rows)
            et = TensorInfo(ENGRAM_TENSOR, [ENGRAM_ROW, rows], F8_ROWS, "F8_E4M3_RAW", 0)
            info = {n: TensorInfo(n, t["shape"], t["type_id"], t["type"], 0) for n, t in tens.items()}
            arch.check(kv, {et.name: et})
            arch.check_tensors(info)
            engram_bytes = arch.own_section_bytes(et.name, et)
            tens[et.name] = {"type": et.type_name, "type_id": F8_ROWS, "shape": et.shape, "bytes": engram_bytes,
                             "offset": 0, "section": "engram"}
            dspark = side_gguf(c, "dspark/", R.dspark_kv(c.ck.config, typed_tok, name))
            job.chunks("dspark/gguf", dspark.chunks())
            mmproj = side_gguf(c, "vision/", R.mmproj_kv(c.ck.config, name))
            job.chunks("vision/mmproj", mmproj.chunks())
            sizes = {e[0]: e[2] for e in w.entries}
            meta = {
                "format": "basalt", "version": 2, "name": name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": c.ck.records,
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": False, "tensors": c.records},
                "license": arch.license(kv),
                **arch.meta_extra(kv, info, {et.name: et}),
                "mtp": None,
                "vision": {"mmproj": "vision/mmproj", "mmproj_bytes": sizes["vision/mmproj"], "extra": []},
                "dspark": {"section": "dspark/gguf", "bytes": sizes["dspark/gguf"], "architecture": "dflash"},
                "checkpoint": {
                    "dir": d.name,
                    "config_sha256": hashlib.sha256((d / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((d / "tokenizer.json").read_bytes()).hexdigest(),
                    "experts": {"format": "mxfp4", "source": "w1 (gate), w3 (up), w2 (down): weight (E2M1 pairs), "
                                "scale (E8M0 per 32)", "repack": METHODS["mxfp4"]},
                    "transforms": {k: METHODS[k] for k in sorted({r["method"] for r in c.records})},
                    "engram": {"format": "type 43 rows (E8M0 scale, 32 E4M3 codes)",
                               "source": "embed.weight (E4M3), embed.scale (E8M0 per 32)", "repack": "codes and scales unchanged"},
                },
            }
            if sizes["engram"] != engram_bytes:
                raise S.ConvertError(f"engram: {sizes['engram']} bytes written, {engram_bytes} planned")
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
            w.close()
            ok = True
        except S.ConvertError as e:
            raise SystemExit(f"convert: {e}")
        finally:
            c.close()
            if not ok:
                try:
                    w.f.close()
                except OSError:
                    pass
                partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
