"""Reference forward of the DFlash 2 block drafter Mistral 5 runs (src/models/mistral5/dflash.cpp), in numpy on the CPU.

The oracle of tests/models/mistral5/dflash_parity_test.py: float32 formulas over the drafter's tensors as stored, from
its checkpoint (model.safetensors + config.json) or from a pack's `dflash2` section (meta.dflash2, every stored type).

    python tools/dflash2_reference.py CKPT_DIR --selftest                 # every tensor read, one block, the rounding's reach
    python tools/dflash2_reference.py --make-pack OUT.basalt [--drafter CKPT_DIR] [--seed N]   # a mini pack: meta + dflash2
    python tools/dflash2_reference.py --pack PACK --make-case CASE.bin [--seed N] [--target-rows N]
    python tools/dflash2_reference.py --pack PACK --case CASE.bin --out REF.npz

The formulas, as SpecForge trains the drafter (specforge/modeling/draft, sgl-project/SpecForge) and its card states them
(huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2):
  context   c = hidden_norm(fc(taps side by side)), one row per committed position; layer l keeps k = rope(k_norm(k_proj c))
            and v = v_proj c of it (no layer norm, no convolution: target_features.py, attention/gqa.py)
  block     the anchor's embedding row then the mask token's, at positions pos .. pos + n (no scale, no norm)
  layer     x += finish(attention(prepare(input_layernorm x))); x += finish(mlp(prepare(post_attention_layernorm x)))
            (layers/decoder.py); prepare and finish are the two sides of one grouped two-tap convolution along the
            block's rows, both kernels from one projection of the normed rows: side s, tap t, group g at
            base_kernel[s][t][channel] + projection[s][t][g], y[r] = k[r][0] x[r] + k[r][1] x[r - 1], x[-1] = 0
            (layers/conv/grouped_causal.py)
  attention q and k normed per head, then RoPE over the whole head (halves i and i + 64); softmax(q k / sqrt(128)); row r
            at position p sees a context position c with p - c < window (the window counts the row itself) and, causal,
            the block rows up to itself (attention/masks.py: ContextBlocks, is_causal, sliding_window; the dflash2
            objective sets no context_window)
  mlp       down(silu(gate x) * up x)
  head      h = norm(x); a row's candidates are the top_k tokens of the target head's logits over h
  walk      row j picks the best of logit + <predecessor[prev] * hidden_projection(h[j]), successor[candidate]>, prev the
            pick before it (the anchor first) (heads/candidate_selector.py); its chance is its softmax share of the
            row's scores, the engine's figure (kernels::candidate_path), where SGLang's greedy walk keeps a point mass
Every norm is x * rsqrt(mean(x^2) + eps) * weight.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SECTION = "dflash2"
MAGIC, VERSION = 0x43324644, 1   # a case file: "DF2C"
COMMIT, DRAFT = 1, 2
LOGIT_STD = 4.0                  # the random target's logits: a head's row over a normed row spreads about this much
SETTINGS = ("layers", "block", "mask_token_id", "window", "heads", "kv_heads", "head_dim", "ff", "conv_group", "rank", "top_k",
            "rope_theta", "eps", "causal", "target_layers")
LAYER_TENSORS = ("input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                 "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.q_norm.weight",
                 "self_attn.k_norm.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
                 "attention_conv.base_kernel", "attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
                 "mlp_conv.kernel_projection.weight")
SELECTOR = "candidate_selector."
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def die(msg: str):
    raise SystemExit(f"dflash2_reference: {msg}")


# ------------------------------------------------------------------ stored formats
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """To nearest, ties to even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def e4m3_table() -> np.ndarray:
    """An E4M3 code's value (the two NaN codes read as 0)."""
    c = np.arange(256)
    e, m = (c >> 3) & 15, c & 7
    v = np.where(e == 0, m / 8 * 2.0 ** -6, (1 + m / 8) * 2.0 ** (e - 7.0))
    v[[0x7F, 0xFF]] = 0
    return np.where(c & 0x80, -v, v).astype(np.float32)


E4M3 = e4m3_table()


def mxfp8_values(raw: bytes, rows: int, K: int) -> np.ndarray:
    """An MXFP8 matrix (type 46): per 128 values 4 UE8M0 scales of its 32-value groups, then the 128 E4M3 codes."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, K // 128, 132)
    scale = np.exp2(b[:, :, :4].astype(np.float32) - 127)
    return (E4M3[b[:, :, 4:]].reshape(rows, K // 128, 4, 32) * scale[..., None]).reshape(rows, K)


def mxfp8_bytes(x: np.ndarray) -> bytes:
    """[rows][K] as MXFP8: a group's scale the power of two that brings its largest magnitude within 448, codes to nearest."""
    rows, K = x.shape
    g = np.asarray(x, dtype=np.float64).reshape(rows, K // 128, 4, 32)
    amax = np.abs(g).max(-1)
    e = np.where(amax > 0, np.ceil(np.log2(np.maximum(amax, 1e-300) / 448.0)), 0.0)
    v = g / np.exp2(e)[..., None]
    mag = E4M3[:127].astype(np.float64)
    code = np.searchsorted((mag[1:] + mag[:-1]) / 2, np.abs(v)).astype(np.uint8) | np.where(v < 0, 0x80, 0).astype(np.uint8)
    out = np.empty((rows, K // 128, 132), dtype=np.uint8)
    out[:, :, :4] = (e + 127).astype(np.uint8)
    out[:, :, 4:] = code.reshape(rows, K // 128, 128)
    return out.tobytes()


def q8_values(raw: bytes, shape) -> np.ndarray:
    """Q8_0 blocks: an fp16 scale, then 32 int8 values."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(shape)


def planes_values(raw: bytes, shape, scale: float) -> np.ndarray:
    """NVFP4 planes (tools/convert/dflash2_attach.py): the E2M1 codes [rows][K / 2], value 2i in byte i's low nibble, then
    the UE4M3 scales of 16 values in tiles (checkpoint_qwen35.nvfp4_scale_tiles); `scale` multiplies the matrix."""
    rows, K = shape
    b = np.frombuffer(raw, dtype=np.uint8)
    codes = b[: rows * K // 2].reshape(rows, K // 2)
    sc = b[rows * K // 2:].reshape(rows // 128, K // 64, 32, 4, 4).transpose(0, 3, 2, 1, 4).reshape(rows, K // 16)
    v = np.empty((rows, K), dtype=np.float32)
    v[:, 0::2], v[:, 1::2] = E2M1[codes & 15], E2M1[codes >> 4]
    return v * np.repeat(E4M3[sc], 16, axis=1) * np.float32(scale)


def stored_values(kind: str, raw: bytes, shape, scale) -> np.ndarray:
    if kind == "BF16":
        return bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(shape)
    if kind == "Q8_0":
        return q8_values(raw, shape)
    if kind == "NVFP4_PLANES":
        return planes_values(raw, shape, scale)
    die(f"a tensor stored as {kind}")


# ------------------------------------------------------------------ the drafter's tensors
def tensor_names(layers: int) -> set[str]:
    names = {"fc.weight", "hidden_norm.weight", "norm.weight", SELECTOR + "hidden_projection.weight",
             SELECTOR + "predecessor_codebook", SELECTOR + "successor_codebook"}
    return names | {f"layers.{i}.{s}" for i in range(layers) for s in LAYER_TENSORS}


class Weights:
    """The drafter's tensors as float32 values, read from the file where they lie. `table`: name -> type, offset in
    the file, bytes, shape and, for the planes, scale. `used`: the names read so far."""

    def __init__(self, path: Path, table: dict):
        self.data = np.memmap(path, dtype=np.uint8, mode="r")
        self.table = table
        self.used: set[str] = set()
        self.cache: dict[str, np.ndarray] = {}

    def shape(self, name: str) -> list[int]:
        return self.table[name]["shape"]

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.cache:
            t = self.table[name]
            raw = self.data[t["offset"]: t["offset"] + t["bytes"]].tobytes()
            self.cache[name] = stored_values(t.get("type", "BF16"), raw, t["shape"], t.get("scale"))
            self.used.add(name)
        return self.cache[name]

    def rows(self, name: str, ids) -> np.ndarray:
        """Rows of a BF16 table too large to widen whole (a codebook)."""
        t = self.table[name]
        if t.get("type", "BF16") != "BF16":
            die(f"{name} is stored as {t['type']}; the codebooks stay BF16")
        table = self.data[t["offset"]: t["offset"] + t["bytes"]].view(np.uint16).reshape(t["shape"])
        self.used.add(name)
        return bf16_to_f32(table[np.asarray(ids, dtype=np.int64)])


def read_safetensors(path: Path) -> tuple[dict, int]:
    """The header of a safetensors file and the offset its tensors' bytes start at."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head, 8 + n


def checkpoint_settings(cfg: dict) -> dict:
    """config.json as the settings the formulas run by; a setting they do not cover is refused."""
    dc = cfg.get("dflash_config") or {}
    rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
    layers = int(cfg["num_hidden_layers"])
    plain = (cfg.get("architectures") == ["DFlash2DraftModel"] and cfg.get("hidden_act", "silu") == "silu"
             and cfg.get("layer_types") == ["sliding_attention"] * layers and int(dc.get("conv_kernel_size") or 0) == 2
             and float(dc.get("output_multiplier", 1.0)) == 1.0 and dc.get("final_logit_softcapping") is None
             and float(cfg.get("partial_rotary_factor", 1.0)) == 1.0 and rope.get("rope_type", "default") == "default"
             and dc.get("tap_mode") == "readout" and not cfg.get("attention_bias"))
    if not plain:
        die("config.json is not a DFlash2DraftModel's the formulas cover (sliding layers, two-tap convolutions, plain RoPE, "
            "readout taps, no logit transform)")
    return {"layers": layers, "block": int(dc["block_size"]), "mask_token_id": int(dc["mask_token_id"]),
            "window": int(cfg["sliding_window"]), "heads": int(cfg["num_attention_heads"]),
            "kv_heads": int(cfg["num_key_value_heads"]), "head_dim": int(cfg["head_dim"]), "ff": int(cfg["intermediate_size"]),
            "conv_group": int(dc["conv_group_size"]), "rank": int(dc["selector_rank"]), "top_k": int(dc["selector_top_k"]),
            "rope_theta": float(cfg.get("rope_theta") or rope["rope_theta"]), "eps": float(cfg.get("rms_norm_eps", 1e-6)),
            "causal": bool(cfg.get("is_causal", False)), "target_layers": [int(x) for x in dc["target_layer_ids"]]}


def expected_shapes(c: dict, H: int, vocab: int) -> dict[str, list[int]]:
    """Every tensor's shape for the settings `c`, a drafter H wide over `vocab` tokens."""
    q, kv, G = c["heads"] * c["head_dim"], c["kv_heads"] * c["head_dim"], H // c["conv_group"]
    layer = {"input_layernorm.weight": [H], "post_attention_layernorm.weight": [H], "self_attn.q_proj.weight": [q, H],
             "self_attn.k_proj.weight": [kv, H], "self_attn.v_proj.weight": [kv, H], "self_attn.o_proj.weight": [H, q],
             "self_attn.q_norm.weight": [c["head_dim"]], "self_attn.k_norm.weight": [c["head_dim"]],
             "mlp.gate_proj.weight": [c["ff"], H], "mlp.up_proj.weight": [c["ff"], H], "mlp.down_proj.weight": [H, c["ff"]],
             "attention_conv.base_kernel": [2, 2, H], "attention_conv.kernel_projection.weight": [4 * G, H],
             "mlp_conv.base_kernel": [2, 2, H], "mlp_conv.kernel_projection.weight": [4 * G, H]}
    out = {"fc.weight": [H, H * len(c["target_layers"])], "hidden_norm.weight": [H], "norm.weight": [H],
           SELECTOR + "hidden_projection.weight": [c["rank"], H], SELECTOR + "predecessor_codebook": [vocab, c["rank"]],
           SELECTOR + "successor_codebook": [vocab, c["rank"]]}
    out.update({f"layers.{i}.{k}": v for i in range(c["layers"]) for k, v in layer.items()})
    return out


def check_tensors(table: dict, c: dict):
    """The file holds exactly the drafter's tensors, each of the shape the settings give."""
    names = tensor_names(c["layers"])
    if set(table) != names:
        die(f"tensors differ from the drafter's: missing {sorted(names - set(table))[:4]}, extra {sorted(set(table) - names)[:4]}")
    H = table["hidden_norm.weight"]["shape"][0]
    want = expected_shapes(c, H, table[SELECTOR + "predecessor_codebook"]["shape"][0])
    wrong = {k: (table[k]["shape"], v) for k, v in want.items() if list(table[k]["shape"]) != v}
    if wrong:
        die(f"tensor shapes differ from the settings': {dict(list(wrong.items())[:4])}")


def load_checkpoint(folder: Path) -> tuple[Weights, dict]:
    """A drafter's model.safetensors and config.json."""
    path = folder / "model.safetensors"
    c = checkpoint_settings(json.loads((folder / "config.json").read_text(encoding="utf-8")))
    head, base = read_safetensors(path)
    table = {}
    for name, t in head.items():
        if t["dtype"] != "BF16":
            die(f"{path}: {name} is {t['dtype']}, not BF16")
        table[name] = {"type": "BF16", "offset": base + t["data_offsets"][0], "shape": t["shape"],
                       "bytes": t["data_offsets"][1] - t["data_offsets"][0]}
    check_tensors(table, c)
    return Weights(path, table), c


def load_pack(path: Path) -> tuple[Weights, dict]:
    """A pack's `dflash2` section by its meta.dflash2 record."""
    sys.path.insert(0, str(HERE))
    from model_file import ModelFile
    m = ModelFile(str(path))
    rec = json.loads(m.read("meta")).get(SECTION)
    if rec is None or SECTION not in m.names():
        die(f"{path} has no {SECTION} section")
    file, base, _ = m.at(SECTION)
    table = {k: dict(t, offset=base + t["offset"]) for k, t in rec["tensors"].items()}
    c = {k: rec[k] for k in SETTINGS}
    check_tensors(table, c)
    return Weights(Path(file), table), c


# ------------------------------------------------------------------ the formulas
def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(eps)) * w


def rope(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """x [rows][heads][hd] turned by its row's position: the pair (i, i + hd / 2) by pos * theta^(-2 i / hd)."""
    half = x.shape[-1] // 2
    inv = np.float32(theta) ** (-(np.arange(half, dtype=np.float32) * 2 / x.shape[-1]))
    ang = np.asarray(pos, dtype=np.float32)[:, None] * inv
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)


def conv2(x: np.ndarray, dyn: np.ndarray, base: np.ndarray, group: int) -> np.ndarray:
    """One side of the block's convolution: x [T][H], its rows' kernels dyn [T][2][H / group] over base [2][H]."""
    k = base[None] + np.repeat(dyn, group, axis=-1)
    before = np.concatenate([np.zeros_like(x[:1]), x[:-1]])
    return k[:, 0] * x + k[:, 1] * before


def silu(x: np.ndarray) -> np.ndarray:
    return x * np.float32(0.5) * (1 + np.tanh(np.float32(0.5) * x))


class Ring:
    """What a session's rings hold: the fused row of every committed position. A position's keys and values come from
    its own row alone, so the reference keys the rows a block sees when it reads them."""

    def __init__(self, width: int):
        self.rows = np.zeros((0, width), dtype=np.float32)
        self.start = self.end = 0

    def reset(self, pos: int):
        self.rows = self.rows[:0]
        self.start = self.end = pos

    def commit(self, rows: np.ndarray, pos: int):
        """`rows` become positions pos ..: a step back replaces what stood from pos on, a gap drops what precedes it."""
        if not self.start <= pos <= self.end:
            self.reset(pos)
        self.rows = np.concatenate([self.rows[: pos - self.start], rows])
        self.end = pos + len(rows)

    def before(self, pos: int, window: int) -> tuple[np.ndarray, np.ndarray]:
        """The rows a block at `pos` can see and their positions: those above pos - window."""
        lo = max(self.start, pos - window + 1)
        return self.rows[lo - self.start: pos - self.start], np.arange(lo, pos)


class Drafter:
    """`rounded`: with the engine's rounding (a product's activations BF16, the rings' keys and values fp16), to see how
    far it moves the scores; the oracle is the plain float32 run."""

    def __init__(self, w: Weights, c: dict, rounded: bool = False):
        self.w, self.c, self.rounded = w, c, rounded
        self.H = w.shape("hidden_norm.weight")[0]

    def act(self, x: np.ndarray) -> np.ndarray:
        """Rows as a product reads them."""
        return bf16_to_f32(f32_to_bf16(x)).reshape(x.shape) if self.rounded else x

    def prod(self, name: str, x: np.ndarray) -> np.ndarray:
        return self.act(x) @ self.w[name].T

    def context(self, taps: np.ndarray) -> np.ndarray:
        """taps [rows][readouts][H] -> the fused rows [rows][H]."""
        x = np.asarray(taps, dtype=np.float32).reshape(len(taps), -1)
        return rms_norm(self.prod("fc.weight", x), self.w["hidden_norm.weight"], self.c["eps"])

    def keys(self, l: int, x: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Layer l's keys and values of rows x at positions pos: [rows][kv_heads][head_dim] each."""
        c, p = self.c, f"layers.{l}.self_attn."
        shape = (len(x), c["kv_heads"], c["head_dim"])
        k = rms_norm(self.prod(p + "k_proj.weight", x).reshape(shape), self.w[p + "k_norm.weight"], c["eps"])
        k, v = rope(k, pos, c["rope_theta"]), self.prod(p + "v_proj.weight", x).reshape(shape)
        if self.rounded:
            k, v = k.astype(np.float16).astype(np.float32), v.astype(np.float16).astype(np.float32)
        return k, v

    def seen(self, pos: np.ndarray, ctx_pos: np.ndarray) -> np.ndarray:
        """[rows][context rows + rows]: whether a block row sees a context row, then a row of its own block."""
        ctx = pos[:, None] - ctx_pos[None, :] < self.c["window"]
        own = pos[:, None] >= pos[None, :] if self.c["causal"] else np.ones((len(pos), len(pos)), dtype=bool)
        return np.concatenate([ctx, own], axis=1)

    def attend(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """q [T][heads][hd] over k, v [J][kv_heads][hd] (head h reads kv head h / (heads / kv_heads)) -> [T][heads hd]."""
        c = self.c
        qg = q.reshape(len(q), c["kv_heads"], c["heads"] // c["kv_heads"], c["head_dim"])
        s = np.einsum("tgrd,jgd->tgrj", qg, k) / np.float32(np.sqrt(c["head_dim"]))
        s = np.where(seen[:, None, None, :], s, -np.inf)
        p = np.exp(s - s.max(axis=-1, keepdims=True))
        return np.einsum("tgrj,jgd->tgrd", p / p.sum(axis=-1, keepdims=True), v).reshape(len(q), -1)

    def attention(self, l: int, a: np.ndarray, pos: np.ndarray, ctx: np.ndarray, ctx_pos: np.ndarray) -> np.ndarray:
        c, p = self.c, f"layers.{l}.self_attn."
        q = self.prod(p + "q_proj.weight", a).reshape(len(a), c["heads"], c["head_dim"])
        q = rope(rms_norm(q, self.w[p + "q_norm.weight"], c["eps"]), pos, c["rope_theta"])
        ck, cv = self.keys(l, ctx, ctx_pos)
        bk, bv = self.keys(l, a, pos)
        o = self.attend(q, np.concatenate([ck, bk]), np.concatenate([cv, bv]), self.seen(pos, ctx_pos))
        return self.prod(p + "o_proj.weight", o)

    def mlp(self, l: int, m: np.ndarray) -> np.ndarray:
        p = f"layers.{l}.mlp."
        return self.prod(p + "down_proj.weight", silu(self.prod(p + "gate_proj.weight", m)) * self.prod(p + "up_proj.weight", m))

    def sublayer(self, l: int, x: np.ndarray, norm: str, conv: str, inner) -> np.ndarray:
        """x + finish(inner(prepare(norm x))), the convolution's two sides from one projection of the normed rows."""
        c, p = self.c, f"layers.{l}."
        u = rms_norm(x, self.w[p + norm], c["eps"])
        dyn = self.prod(p + conv + ".kernel_projection.weight", u).reshape(len(x), 2, 2, -1)
        base = self.w[p + conv + ".base_kernel"]
        y = inner(conv2(u, dyn[:, 0], base[0], c["conv_group"]))
        return x + conv2(y, dyn[:, 1], base[1], c["conv_group"])

    def block(self, x: np.ndarray, pos: np.ndarray, ctx: np.ndarray, ctx_pos: np.ndarray) -> np.ndarray:
        """The block's embedding rows x at positions pos over the context rows -> the rows the head reads."""
        for l in range(self.c["layers"]):
            x = self.sublayer(l, x, "input_layernorm.weight", "attention_conv",
                              lambda a, l=l: self.attention(l, a, pos, ctx, ctx_pos))
            x = self.sublayer(l, x, "post_attention_layernorm.weight", "mlp_conv", lambda m, l=l: self.mlp(l, m))
        return rms_norm(x, self.w["norm.weight"], self.c["eps"])

    def scores(self, logits: np.ndarray, hp: np.ndarray, prev: list[int]) -> np.ndarray:
        """Every token's score at each row (logits [n][tokens], hidden projections [n][rank]) after the row's `prev`."""
        a = self.w.rows(SELECTOR + "predecessor_codebook", prev) * hp
        return logits + a @ self.w.rows(SELECTOR + "successor_codebook", np.arange(logits.shape[1])).T

    def walk(self, logits: np.ndarray, hidden: np.ndarray, anchor: int) -> dict:
        """The path through the rows' candidates (each row's top_k tokens by logit, ties to the lower token) after
        `anchor`: picks, chances and, what tells whether a rounding can turn a pick, every token's score after the pick
        before its row. `hp`: the rows' hidden projections."""
        hp = self.prod(SELECTOR + "hidden_projection.weight", hidden)
        listed = np.argsort(-logits, axis=1, kind="stable")[:, : self.c["top_k"]]
        picks, chance, scores, prev = [], [], [], anchor
        for j in range(len(logits)):
            s = self.scores(logits[j: j + 1], hp[j: j + 1], [prev])[0]
            prev = int(listed[j][np.argmax(s[listed[j]])])
            chance.append(1.0 / float(np.exp(s[listed[j]] - s[prev]).sum()))
            scores.append(s)
            picks.append(prev)
        return {"ids": np.array(picks, dtype=np.int32), "chance": np.array(chance, dtype=np.float32), "hp": hp,
                "scores": np.array(scores, dtype=np.float32).reshape(logits.shape)}

    def commit(self, ring: Ring, taps: np.ndarray, pos: int):
        ring.commit(self.context(taps), pos)

    def draft(self, ring: Ring, anchor: int, n: int, emb: np.ndarray, head: np.ndarray) -> dict:
        """`n` drafts after `anchor`, the token at ring.end: the block's rows (hidden), the scored rows' logits, and the
        walk. Head row r is token r."""
        pos = ring.end + np.arange(n + 1)
        ctx, ctx_pos = ring.before(ring.end, self.c["window"])
        hidden = self.block(emb[[anchor] + [self.c["mask_token_id"]] * n], pos, ctx, ctx_pos)
        logits = self.act(hidden[1:]) @ head.T
        return {"anchor": anchor, "hidden": hidden, "logits": logits, **self.walk(logits, hidden[1:], anchor)}


# ------------------------------------------------------------------ a mini pack and a case
SYNTHETIC = {"layers": 2, "block": 16, "mask_token_id": 999, "window": 32, "heads": 4, "kv_heads": 2, "head_dim": 128,
             "ff": 512, "conv_group": 16, "rank": 32, "top_k": 8, "rope_theta": 10000.0, "eps": 1e-6, "causal": True,
             "target_layers": [0, 1, 3, 4, 6]}
SYNTHETIC_H, SYNTHETIC_VOCAB = 256, 1024


def synthetic_tensors(seed: int, c: dict = SYNTHETIC, H: int = SYNTHETIC_H, vocab: int = SYNTHETIC_VOCAB) -> dict:
    """Random tensors of the settings' shapes, scaled so that no stage saturates: norms near 1, projections of unit
    gain, base kernels near (1, 0), codebooks that move a score by about a unit."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in expected_shapes(c, H, vocab).items():
        x = rng.standard_normal(shape, dtype=np.float32)
        if name.endswith("base_kernel"):
            x = 0.1 * x + np.array([1.0, 0.0], dtype=np.float32)[None, :, None]
        elif name.endswith("codebook"):
            x *= 0.5
        elif name.endswith("kernel_projection.weight"):
            x *= 0.3 / np.sqrt(shape[1])
        elif len(shape) == 2:
            x /= np.sqrt(shape[1])
        else:
            x = 1 + 0.1 * x
        out[name] = x
    return out


def checkpoint_tensors(folder: Path) -> tuple[dict, dict]:
    """A checkpoint's tensors as stored (BF16 bits) and its settings."""
    w, c = load_checkpoint(folder)
    return {k: w.data[t["offset"]: t["offset"] + t["bytes"]].view(np.uint16).reshape(t["shape"]) for k, t in w.table.items()}, c


def write_pack(path: Path, tensors: dict, c: dict):
    """A pack of `meta` and the `dflash2` section, every tensor BF16 at a 256-byte boundary (float32 arrays are rounded).
    meta.gguf_kv says what the engine's harness needs of the target: its width, its vocabulary and a layer pattern, here
    one of mixers only as long as the last readout asks (the drafter reads taps, whatever sublayers made them)."""
    sys.path.insert(0, str(HERE))
    from model_file import ModelWriter
    table, at = {}, 0
    for name, x in tensors.items():
        at += -at % 256
        table[name] = {"type": "BF16", "offset": at, "bytes": x.size * 2, "shape": list(x.shape)}
        at += x.size * 2

    def chunks():
        end = 0
        for name, x in tensors.items():
            yield b"\0" * (table[name]["offset"] - end)
            yield (x if x.dtype == np.uint16 else f32_to_bf16(x)).tobytes()
            end = table[name]["offset"] + table[name]["bytes"]

    H, vocab = table["hidden_norm.weight"]["shape"][0], table[SELECTOR + "predecessor_codebook"]["shape"][0]
    meta = {"arch": "mistral5",
            "gguf_kv": {"general.architecture": "mistral5", "mistral5.embedding_length": H, "mistral5.vocab_size": vocab,
                        "mistral5.layer_pattern": "M" * max(c["target_layers"])},
            SECTION: {"section": SECTION, "format": "tensors", **c, "tensors": table, "bytes": at}}
    w = ModelWriter(str(path))
    w.add_bytes("meta", json.dumps(meta, separators=(",", ":")).encode("utf-8"))
    w.add_chunks(SECTION, chunks())
    w.close()


def case_steps(c: dict) -> list[tuple]:
    """The steps of a case, one session from position 0: (COMMIT, rows) appends rows at the end, (COMMIT, rows, pos) steps
    back to pos, (DRAFT, n). A full block; fewer drafts than the block; kept rows after rejected drafts, then a step
    back; more rows than a ring's cells, in pieces; one more row."""
    B, cells = c["block"], c["window"] + 64
    wrap = [cells, 1, 37, 2 * B + 7]
    return [(COMMIT, 25), (COMMIT, 15), (DRAFT, B - 1), (DRAFT, min(5, B - 1)),
            (COMMIT, 3), (DRAFT, B - 1), (COMMIT, 4, 38), (DRAFT, B - 1),
            *[(COMMIT, n) for n in wrap], (DRAFT, B - 1), (COMMIT, 1), (DRAFT, B - 1)]


def random_target(w: Weights, rows: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """A target's embedding rows and head rows for `rows` tokens, the head scaled to logits of LOGIT_STD."""
    H = w.shape("norm.weight")[0]
    rms = float(np.sqrt(np.mean(w["norm.weight"] ** 2)))
    emb = rng.standard_normal((rows, H), dtype=np.float32)
    return emb, np.float32(LOGIT_STD / (rms * np.sqrt(H))) * rng.standard_normal((rows, H), dtype=np.float32)


def make_case(path: Path, w: Weights, c: dict, target_rows: int, seed: int):
    """A case file: a random target (embedding rows BF16 and an MXFP8 head over its first `target_rows` tokens) and the
    steps with their taps and anchors.  int32 magic, version, H, readouts, target_rows, steps; the embedding; the head;
    per step int32 kind, n, anchor, pad, int64 pos, then a commit's taps BF16 [n][readouts][H]."""
    rng = np.random.default_rng(seed)
    H, vocab = w.shape("norm.weight")[0], w.shape(SELECTOR + "predecessor_codebook")[0]
    R = len(c["target_layers"])
    if not c["mask_token_id"] < target_rows <= vocab:
        die(f"the target's {target_rows} rows do not hold the mask token {c['mask_token_id']} of {vocab} tokens")
    with open(path, "wb") as f:
        steps = case_steps(c)
        f.write(struct.pack("<6i", MAGIC, VERSION, H, R, target_rows, len(steps)))
        emb, head = random_target(w, target_rows, rng)
        f.write(f32_to_bf16(emb).tobytes())
        f.write(mxfp8_bytes(head))
        end = 0
        for kind, n, *at in steps:
            pos = at[0] if at else end
            anchor = int(rng.integers(0, target_rows)) if kind == DRAFT else 0
            f.write(struct.pack("<4iq", kind, n, anchor, 0, pos))
            if kind == COMMIT:
                f.write(f32_to_bf16(rng.standard_normal((n, R, H), dtype=np.float32)).tobytes())
                end = pos + n


def read_case(path: Path) -> dict:
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    magic, version, H, R, rows, n_steps = struct.unpack_from("<6i", raw, 0)
    if magic != MAGIC or version != VERSION:
        die(f"{path} is not a drafter case")
    at = 24
    emb = bf16_to_f32(raw[at: at + rows * H * 2].view(np.uint16)).reshape(rows, H)
    at += rows * H * 2
    head = mxfp8_values(raw[at: at + rows * (H // 128) * 132].tobytes(), rows, H)
    at += rows * (H // 128) * 132
    steps = []
    for _ in range(n_steps):
        kind, n, anchor, _, pos = struct.unpack_from("<4iq", raw, at)
        at += 24
        taps = None
        if kind == COMMIT:
            taps = bf16_to_f32(raw[at: at + n * R * H * 2].view(np.uint16)).reshape(n, R, H)
            at += n * R * H * 2
        steps.append((kind, n, anchor, pos, taps))
    if at != len(raw):
        die(f"{path}: {len(raw) - at} trailing bytes")
    return {"emb": emb, "head": head, "steps": steps}


def run_case(d: Drafter, case: dict) -> list[dict]:
    """Every draft of the case, in order."""
    ring, out = Ring(d.H), []
    for kind, n, anchor, pos, taps in case["steps"]:
        if kind == COMMIT:
            d.commit(ring, taps, pos)
        else:
            if pos != ring.end:
                die(f"a draft at {pos}, the context ends at {ring.end}")
            out.append(d.draft(ring, anchor, n, case["emb"], case["head"]))
    return out


def rounding_reach(d: Drafter, plain: list[dict], rounded: list[dict]) -> str:
    """How far the engine's rounding (Drafter's `rounded`) moves a case's drafts: what a tolerance has to leave room for.
    The scores are those after the plain run's picks."""
    logit, score, same = 0.0, 0.0, []
    for a, b in zip(plain, rounded):
        logit = max(logit, float(np.abs(a["logits"] - b["logits"]).max()))
        s = d.scores(b["logits"], b["hp"], [a["anchor"], *a["ids"][:-1].tolist()])
        score = max(score, float(np.abs(s - a["scores"]).max()))
        same.append(int(np.cumprod(a["ids"] == b["ids"]).sum()))
    return (f"BF16 activations and fp16 keys move the logits by at most {logit:.3e}, the scores by {score:.3e}; "
            f"drafts equal up to {same} of {[len(a['ids']) for a in plain]}")


def save_drafts(path: Path, drafts: list[dict], width: int, top_k: int):
    """REF.npz: top_k, n [drafts], ids and chance [drafts][width], logits and scores [drafts][width][tokens] (a draft's
    first n rows hold)."""
    def pad(key):
        out = np.zeros((len(drafts), width, *drafts[0][key].shape[1:]), dtype=drafts[0][key].dtype)
        for i, r in enumerate(drafts):
            out[i, : len(r[key])] = r[key]
        return out
    np.savez(path, top_k=np.int32(top_k), n=np.array([len(r["ids"]) for r in drafts], dtype=np.int32),
             **{k: pad(k) for k in ("ids", "chance", "logits", "scores")})


# ------------------------------------------------------------------ the self test
def selftest(w: Weights, c: dict, seed: int, rows: int, target_rows: int) -> int:
    """One block over random taps and a random target: every tensor is read, every value is finite, and the engine's
    rounding moves the walk's scores by the printed amount."""
    rng = np.random.default_rng(seed)
    H, R, n = w.shape("hidden_norm.weight")[0], len(c["target_layers"]), c["block"] - 1
    taps = bf16_to_f32(f32_to_bf16(rng.standard_normal((rows, R, H), dtype=np.float32))).reshape(rows, R, H)
    emb, head = random_target(w, target_rows, rng)
    runs = []
    for rounded in (False, True):
        d, ring = Drafter(w, c, rounded), Ring(H)
        d.commit(ring, taps, 0)
        runs.append(d.draft(ring, 7, n, emb, head))
    plain, rnd = runs
    unused = sorted(set(w.table) - w.used)
    finite = all(np.isfinite(plain[k]).all() for k in ("hidden", "logits", "chance"))
    moved = float(np.abs(rnd["hidden"] - plain["hidden"]).max() / np.abs(plain["hidden"]).max())
    print(f"tensors {len(w.table)}, read {len(w.used)}, unread {unused}")
    print(f"context {rows} rows x {R} taps x {H}; block {n + 1} rows; hidden {plain['hidden'].shape}, logits {plain['logits'].shape}")
    print(f"drafts {plain['ids'].tolist()}")
    print(f"chance {[round(float(p), 4) for p in plain['chance']]}")

    print(f"logits std {float(plain['logits'].std()):.2f}; hidden max rel moved by the engine's rounding {moved:.3e}")
    print(rounding_reach(d, [plain], [rnd]))
    ok = finite and not unused
    print("selftest ok" if ok else "selftest FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ckpt", nargs="?", type=Path, help="a drafter's folder: model.safetensors and config.json")
    ap.add_argument("--pack", type=Path, help="a pack with a dflash2 section")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--make-pack", type=Path, metavar="OUT")
    ap.add_argument("--drafter", type=Path, help="--make-pack: a checkpoint's tensors as stored instead of synthetic ones")

    ap.add_argument("--make-case", type=Path, metavar="OUT")
    ap.add_argument("--case", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rows", type=int, default=40, help="--selftest: context rows")
    ap.add_argument("--target-rows", type=int, default=1024, help="the random target's tokens (embedding and head rows)")
    a = ap.parse_args()
    if a.make_pack:
        tensors, c = checkpoint_tensors(a.drafter) if a.drafter else (synthetic_tensors(a.seed), SYNTHETIC)
        write_pack(a.make_pack, tensors, c)
        print(f"{a.make_pack}: {len(tensors)} tensors, {a.make_pack.stat().st_size} bytes")
        return 0
    if not a.pack and not a.ckpt:
        die("give a drafter's folder or --pack")
    w, c = load_pack(a.pack) if a.pack else load_checkpoint(a.ckpt)
    if a.selftest:
        return selftest(w, c, a.seed, a.rows, a.target_rows)
    if a.make_case:
        make_case(a.make_case, w, c, a.target_rows, a.seed)
        print(f"{a.make_case}: {a.make_case.stat().st_size} bytes")
        return 0
    if not a.case or not a.out:
        die("--case needs --out")
    case = read_case(a.case)
    d = Drafter(w, c)
    drafts = run_case(d, case)
    save_drafts(a.out, drafts, c["block"] - 1, c["top_k"])
    for i, r in enumerate(drafts):
        print(f"draft {i}: {len(r['ids'])} ids {r['ids'].tolist()}")
    print(rounding_reach(d, drafts, run_case(Drafter(w, c, rounded=True), case)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
