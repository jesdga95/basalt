"""A museglimmer pack (Meta's Muse Glimmer 1.5: a dense decoder of gated attention layers, three sliding-window layers
to one global layer without rotary positions, sandwich norms, a SwiGLU MLP) straight from Meta's NVFP4 release
(meta-models/Muse-Glimmer-1.5-30B-NVFP4: NVIDIA Model Optimizer's MIXED_PRECISION export of the quantization-aware
trained weights), for tools/convert/convert.py. The vision tower's tensors are written by checkpoint_museglimmer_vision.py. With
--drafter DIR, Meta's DFlash 2 drafter for it (the -assistant release) as dflash.* tensors (checkpoint_museglimmer_drafter.py).

  gguf                every text tensor in GGUF names:
                        NVFP4 projections, the token embedding and the output head: NVFP4_PLANES (type 45), the E2M1
                          code plane as stored, then the UE4M3 scales (one per 16 values) in 128-row x 4-group tiles,
                          unchanged; the FP32 `weight_scale_2` as `<name>.scale` (F32 [1]). A matrix whose rows are not
                          a multiple of 128 (the embedding and the head: 202,048 rows) is padded with zero rows.
                        an attention layer's q, gate, k and v projections as one matrix `attn_qgkv` (rows q, then gate,
                          then k, then v), moved whole: the four share one `weight_scale_2` (checked)
                        the MLP's `input_scale` (the release's static activation scales) as `<name>.input_scale` (F32 [1]),
                          kept with the release's bytes; the engine rounds the MLP's prompt activations with them
                        norms BF16 as stored (a layer's four centered norms hold w; the engine applies 1 + w)
                        the vision tower under v.* (checkpoint_museglimmer_vision.py): MXFP8 in blocks, fc1 NVFP4_PLANES,
                          the rest BF16 as stored
                      Every value is the release's bytes: the codes and the tensor scales copied, the block scales moved
                      into tiles, rows padded with zeros. verify_museglimmer.py undoes those moves and compares bytes.
  tokenizer/*, meta   from config.json, generation_config.json, the tokenizer files, the chat template and the card

A BF16 checkpoint of the model (meta-models/Muse-Glimmer-1.5-30B, or a tune of it: config.json names no quantization)
becomes an 8-bit pack instead: every text matrix MXFP8 (type 46), rounded here as checkpoint_mistral5.py rounds (one
power-of-two scale per 32 values from their largest magnitude, E4M3 codes to nearest even), the gate and up projections
stacked as `ffn_gate_up`, no `.scale` or `.input_scale`; norms BF16 as stored. Its vision tower is not rounded here: with
--vision-from DIR it is the NVFP4 release's, byte for byte as above; without, the pack has none. --drafter-from-basalt and
--vision-from-basalt take the drafter and the tower from a pack that holds them (checkpoint_museglimmer_pack.py).

With --mx8-layers SPEC only the layers it names (mx8_layers) are MXFP8. The others are rounded here from the same BF16
weights to NVFP4_PLANES as checkpoint_qwen35.py rounds (fp4q_rows: the tensor scale from the largest magnitude, each
16-value group's scale the one of least squared error), a layer's q, gate, k and v under one tensor scale, `ffn_gate` and
`ffn_up` apart, each with its `.scale`. They have no `.input_scale`: the checkpoint holds no calibrated one, and without it
the engine scales the MLP's prompt activations by each token's row. The embedding and the head stay MXFP8 unless
--embd-nvfp4.

Needs numpy.
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_museglimmer_drafter as D
import checkpoint_museglimmer_pack as PK
import checkpoint_museglimmer_vision as V
import checkpoint_qwen35 as Q
import model_sections as S
from fp8_fp4_codecs import mxfp8_scaled

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "museglimmer"
TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4_PLANES": 45, "MXFP8": V.MXFP8}
TEXT = "model.language_model."
# the pre-tokenizer split of the release's tokenizer.json (OpenAI's o200k expression, digits in threes from the left)
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
         r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
CODE_CHUNK = 64 << 20          # bytes of code rows read at once
MX8_CHUNK = 32 << 20           # BF16 bytes of rows rounded to MXFP8 at once
QGKV = ("q_proj", "gate_proj", "k_proj", "v_proj")
# what the tower's release and a BF16 checkpoint must agree on for the one's tower to serve the other's text model
TOWER_KEYS = ("vision_config", "projector_hidden_size", "out_hidden_size", "projector_hidden_act", "image_token_id",
              "video_token_id")


def pad128(n: int) -> int:
    return (n + 127) // 128 * 128


def planes_bytes(rows: int, K: int) -> int:
    """Bytes of an NVFP4_PLANES matrix of `rows` (a multiple of 128) x K: the codes, then the scales."""
    return rows * K // 2 + rows * K // 16


def scale_tiles(sc: np.ndarray) -> np.ndarray:
    """UE4M3 scales [rows, K/16] (rows in 128s) -> the NVFP4_PLANES scale tiles: per 128 rows and 4 groups a 512-byte tile
    (tiles row-block major), byte (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4 (include/basalt/kernels/nvfp4_planes.hpp)."""
    rows, groups = sc.shape
    return np.ascontiguousarray(sc.reshape(rows // 128, 4, 32, groups // 4, 4).transpose(0, 3, 2, 1, 4)).reshape(-1)


def mx8_layers(spec: str, kinds: list[str]) -> list[int]:
    """--mx8-layers -> the 8-bit layers, ascending: "all"; a list of layers and ranges ("0-5,7,50-51"); or "auto:N", N
    layers picked by place alone: the global layers, then the sliding-window ones, each kind from both ends of the model
    inward. `kinds` are config.json's layer_types."""
    n, s = len(kinds), spec.strip()
    if s == "all":
        return list(range(n))
    if s.startswith("auto:"):
        count = s[len("auto:"):]
        if not count.isdecimal() or int(count) > n:
            raise S.ConvertError(f"--mx8-layers {spec}: auto:N takes 0 to {n} layers")
        order = sorted(range(n), key=lambda l: (kinds[l] != "full_attention", min(l, n - 1 - l), l))
        return sorted(order[:int(count)])
    out = set()
    for part in s.split(","):
        lo, dash, hi = (x.strip() for x in part.partition("-"))
        if not lo.isdecimal() or (dash and not hi.isdecimal()):
            raise S.ConvertError(f"--mx8-layers {spec}: {part.strip()!r} is not a layer or a range of layers")
        a, b = int(lo), int(hi or lo)
        if a > b or b >= n:
            raise S.ConvertError(f"--mx8-layers {spec}: {part.strip()} is not within layers 0-{n - 1}")
        out.update(range(a, b + 1))
    return sorted(out)


class Checkpoint(C.Checkpoint):
    """The release's shards; `need` checks a tensor's dtype and shape."""

    def need(self, name: str, dtype: str, shape: list[int] | None = None):
        if name not in self.t:
            raise S.ConvertError(f"{self.dir.name}: no tensor {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt != dtype or (shape is not None and sh != shape):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {shape}")

    def raw_rows(self, name: str, row0: int, rows: int, row_bytes: int) -> np.ndarray:
        p, off, _, _, _ = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=rows * row_bytes, offset=off + row0 * row_bytes).reshape(rows, row_bytes)

    def raw(self, name: str) -> bytes:
        p, off, _, _, n = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            return f.read(n)

    def f32(self, name: str) -> float:
        p, off, dt, sh, n = self.t[name]
        if dt != "F32" or n != 4:
            raise S.ConvertError(f"{name} is {dt} {sh}, expected one F32")
        return float(np.fromfile(p, dtype="<f4", count=1, offset=off)[0])


class Geometry:
    """The text model's shape from config.json, checked against what the engine runs."""

    def __init__(self, ck: Checkpoint):
        c, tc = ck.config, ck.text
        if c.get("model_type") != "muse_glimmer" or tc.get("model_type") != "muse_glimmer_text":
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')} / {tc.get('model_type')}, expected "
                                 "muse_glimmer / muse_glimmer_text")
        for k, want in (("attention_bias", False), ("hidden_activation", "silu"), ("tie_word_embeddings", False)):
            if tc.get(k, want) != want:
                raise S.ConvertError(f"config.json: {k} = {tc.get(k)!r}; the engine runs {want!r}")
        self.n_layers = int(tc["num_hidden_layers"])
        self.h = int(tc["hidden_size"])
        self.ff = int(tc["intermediate_size"])
        self.n_vocab = int(tc["vocab_size"])
        self.n_head = int(tc["num_attention_heads"])
        self.n_kv = int(tc["num_key_value_heads"])
        self.hd = int(tc["head_dim"])
        self.window = int(tc["sliding_window"])
        self.kinds = list(tc["layer_types"])
        self.thetas = [float(t) for t in tc["layer_rope_theta"]]
        rope = tc.get("rope_parameters", {})
        if rope.get("rope_type", "default") != "default":
            raise S.ConvertError(f"config.json: rope_type {rope.get('rope_type')}; the engine runs the default rotation")
        self.theta = float(rope["rope_theta"])
        if len(self.kinds) != self.n_layers or len(self.thetas) != self.n_layers:
            raise S.ConvertError("config.json: layer_types / layer_rope_theta do not cover every layer")
        for l, (k, t) in enumerate(zip(self.kinds, self.thetas)):
            # a sliding-window layer turns every pair at the model's base; a full layer has no rotary positions
            if (k, t) not in (("sliding_attention", self.theta), ("full_attention", 0.0)):
                raise S.ConvertError(f"config.json: layer {l} is {k} with rope theta {t}; the engine runs sliding "
                                     f"layers at {self.theta} and full layers without rotary positions")
        if self.h % 256 or self.ff % 256 or (self.n_head * self.hd) % 256:
            raise S.ConvertError("config.json: widths must be multiples of 256 (the prompt's FP4 products)")
        if self.hd != 128:
            raise S.ConvertError(f"config.json: head_dim {self.hd}; the engine runs 128")
        self.eps = float(tc["rms_norm_eps"])
        self.post_eps = float(tc["post_norm_eps"])
        self.q_scale = float(tc["qk_scale_factor"])
        self.out_mult = float(tc["output_multiplier"])
        self.softcap = float(tc["final_logit_softcapping"])
        self.context = int(tc["max_position_embeddings"])
        q = c.get("quantization_config") or {}
        self.mx8 = not q                 # BF16 weights: the text matrices are rounded to MXFP8 here
        self.eight = frozenset(range(self.n_layers)) if self.mx8 else frozenset()   # the layers that are (mix)
        self.embd_mx8 = self.mx8         # and whether the embedding and the head are
        if self.mx8:
            return
        if q.get("quant_method") != "modelopt" or q.get("quant_algo") != "MIXED_PRECISION":
            raise S.ConvertError("config.json: not Model Optimizer's MIXED_PRECISION export (the NVFP4 release)")
        layers = q.get("quantized_layers", {})
        for l in range(self.n_layers):
            P = f"{TEXT}layers.{l}."
            for n in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                if layers.get(P + n, {}).get("quant_algo") != "NVFP4":
                    raise S.ConvertError(f"quantization_config: {P + n} is not NVFP4")
            for n in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
                if layers.get(f"{P}self_attn.{n}", {}).get("quant_algo") != "W4A16_NVFP4":
                    raise S.ConvertError(f"quantization_config: {P}self_attn.{n} is not W4A16_NVFP4")
        for n in (TEXT + "embed_tokens", "lm_head"):
            if layers.get(n, {}).get("quant_algo") != "W4A16_NVFP4":
                raise S.ConvertError(f"quantization_config: {n} is not W4A16_NVFP4")

    def mix(self, layers, embd_nvfp4: bool) -> None:
        """A BF16 checkpoint's text model in two formats: `layers` MXFP8 (None: every layer) and the rest NVFP4, the
        embedding and the head NVFP4 with `embd_nvfp4`."""
        if not self.mx8:
            raise S.ConvertError("--mx8-layers and --embd-nvfp4 go with a BF16 checkpoint; the NVFP4 release's weights are kept")
        if layers is not None:
            self.eight = frozenset(layers)
        self.embd_mx8 = not embd_nvfp4

    @property
    def mixed(self) -> bool:
        """A BF16 checkpoint of which some matrix is rounded to NVFP4."""
        return self.mx8 and not (self.embd_mx8 and len(self.eight) == self.n_layers)


class Plan:
    """The pack's `gguf` tensors in order: (name, type, ne [K, rows] or [n], bytes function or chunk generator, how, the
    checkpoint tensors it holds). `dpart` and `vpart` are the drafter and the tower of an existing pack
    (checkpoint_museglimmer_pack.PackPart), in place of `dck` and `vck`."""

    def __init__(self, ck: Checkpoint, g: Geometry, dck: Checkpoint | None = None, vck: Checkpoint | None = None,
                 dpart: PK.PackPart | None = None, vpart: PK.PackPart | None = None):
        self.ck, self.g = ck, g
        self.parts = [p for p in (dpart, vpart) if p is not None]
        self.pool = None                 # the processes that round BF16 to NVFP4 (rounding), None: this one
        self.items: list[tuple] = []
        if g.mx8:
            self.text_own()
        else:
            self.text_fp4()
        used = {s for it in self.items for s in it[5]}
        left = [k for k in ck.t if k.startswith((TEXT, "lm_head")) and k not in used]
        if left:
            raise S.ConvertError("checkpoint tensors with no pack counterpart: " + ", ".join(left[:8]))
        self.dg = None
        if dck is not None:
            D.add(self, dck)
        elif dpart is not None:
            dpart.add(self)
        self.vck = tower(ck, g, vck)
        if self.vck is not None:
            V.add(self, self.vck)
        elif vpart is not None:
            vpart.add(self)

    @contextlib.contextmanager
    def rounding(self, workers: int):
        """Within it, the matrices rounded to NVFP4 here are rounded by `workers` processes."""
        if workers < 2 or not self.g.mixed:
            yield
            return
        with multiprocessing.Pool(workers) as self.pool:
            try:
                yield
            finally:
                self.pool = None

    def text_fp4(self):
        """The NVFP4 release's text tensors, every value its bytes."""
        ck, g = self.ck, self.g
        h, P = g.h, TEXT
        self.fp4("token_embd", [P + "embed_tokens"], h)
        self.fp4("output", ["lm_head"], h)
        self.norm("output_norm.weight", P + "norm.weight")
        qd, kd = g.n_head * g.hd, g.n_kv * g.hd
        for l in range(g.n_layers):
            L, b = f"{P}layers.{l}.", f"blk.{l}."
            self.norm(b + "attn_norm.weight", L + "input_layernorm.weight")
            self.fp4(b + "attn_qgkv", [L + "self_attn." + n for n in QGKV], h, rows=[qd, qd, kd, kd])
            self.fp4(b + "attn_output", [L + "self_attn.o_proj"], qd, rows=[h])
            self.norm(b + "post_attention_norm.weight", L + "post_attention_layernorm.weight")
            self.norm(b + "ffn_norm.weight", L + "pre_feedforward_layernorm.weight")
            for n, src, K, r in (("ffn_gate", "gate_proj", h, g.ff), ("ffn_up", "up_proj", h, g.ff), ("ffn_down", "down_proj", g.ff, h)):
                self.fp4(b + n, [L + "mlp." + src], K, rows=[r])
                self.scalar(b + n + ".input_scale", L + "mlp." + src + ".input_scale")
            self.norm(b + "post_ffw_norm.weight", L + "post_feedforward_layernorm.weight")
            # the gate and up products share one tensor scale (the window products' SwiGLU takes one each, so this is a
            # check of the release, not a need)
            if ck.f32(L + "mlp.gate_proj.weight_scale_2") != ck.f32(L + "mlp.up_proj.weight_scale_2"):
                raise S.ConvertError(f"layer {l}: the MLP's gate and up projections have different tensor scales")
            # the prompt path rounds the MLP's input to FP4 once for both products, with gate's static scale
            if ck.f32(L + "mlp.gate_proj.input_scale") != ck.f32(L + "mlp.up_proj.input_scale"):
                raise S.ConvertError(f"layer {l}: the MLP's gate and up projections have different input scales")

    def text_own(self):
        """A BF16 checkpoint's text tensors, the tensors in text_fp4's order: each layer's matrices, and the embedding and
        the head, rounded to MXFP8 or to NVFP4 (Geometry.mix). An 8-bit layer's gate and up projections are one matrix
        (the prompt's fused SwiGLU product takes them stacked)."""
        g, P = self.g, TEXT
        h, qd, kd = g.h, g.n_head * g.hd, g.n_kv * g.hd
        table = functools.partial(self.mx8, pad=True) if g.embd_mx8 else self.fp4_own
        table("token_embd", [P + "embed_tokens"], h, [g.n_vocab])
        table("output", ["lm_head"], h, [g.n_vocab])
        self.norm("output_norm.weight", P + "norm.weight")
        for l in range(g.n_layers):
            L, b = f"{P}layers.{l}.", f"blk.{l}."
            mat = self.mx8 if l in g.eight else self.fp4_own
            self.norm(b + "attn_norm.weight", L + "input_layernorm.weight")
            mat(b + "attn_qgkv", [L + "self_attn." + n for n in QGKV], h, [qd, qd, kd, kd])
            mat(b + "attn_output", [L + "self_attn.o_proj"], qd, [h])
            self.norm(b + "post_attention_norm.weight", L + "post_attention_layernorm.weight")
            self.norm(b + "ffn_norm.weight", L + "pre_feedforward_layernorm.weight")
            if l in g.eight:
                mat(b + "ffn_gate_up", [L + "mlp.gate_proj", L + "mlp.up_proj"], h, [g.ff, g.ff])
            else:
                mat(b + "ffn_gate", [L + "mlp.gate_proj"], h, [g.ff])
                mat(b + "ffn_up", [L + "mlp.up_proj"], h, [g.ff])
            mat(b + "ffn_down", [L + "mlp.down_proj"], g.ff, [h])
            self.norm(b + "post_ffw_norm.weight", L + "post_feedforward_layernorm.weight")

    def add(self, name, type_name, ne, fn, how, srcs):
        self.items.append((name, type_name, ne, fn, how, srcs))

    def norm(self, name, src):
        """A norm's BF16 weights, as stored."""
        self.ck.need(src, "BF16", [self.g.h])
        self.add(name, "BF16", [self.g.h], lambda: self.ck.raw(src), "as_stored", [src])

    def scalar(self, name, src):
        """One F32 value, as stored."""
        self.ck.need(src, "F32", [])
        self.add(name, "F32", [1], lambda: self.ck.raw(src), "as_stored", [src])

    def fp4(self, name, bases, K, rows=None, ck=None):
        """NVFP4 matrices `bases` (each `<base>.weight` U8 [r][K/2], `.weight_scale` F8_E4M3 [r][K/16], `.weight_scale_2`
        F32) of `ck` (the model's release by default) stacked by rows into one NVFP4_PLANES matrix, padded to whole
        128-row tiles, and its shared tensor scale."""
        ck = ck or self.ck
        if rows is None:
            rows = [ck.t[bases[0] + ".weight"][3][0]]
        for b, r in zip(bases, rows):
            ck.need(b + ".weight", "U8", [r, K // 2])
            ck.need(b + ".weight_scale", "F8_E4M3", [r, K // 16])
        s2 = [ck.f32(b + ".weight_scale_2") for b in bases]
        if len(set(s2)) != 1:
            raise S.ConvertError(f"{name}: {', '.join(bases)} have different tensor scales {s2}")
        if not np.isfinite(s2[0]) or s2[0] <= 0:
            raise S.ConvertError(f"{name}: tensor scale {s2[0]}")
        n, R = sum(rows), pad128(sum(rows))

        def chunks():
            for b, r in zip(bases, rows):
                step = max(1, CODE_CHUNK // (K // 2))
                for r0 in range(0, r, step):
                    yield ck.raw_rows(b + ".weight", r0, min(step, r - r0), K // 2).tobytes()
            if R > n:
                yield bytes((R - n) * K // 2)
            sc = np.zeros((R, K // 16), np.uint8)
            at = 0
            for b, r in zip(bases, rows):
                u = ck.raw_rows(b + ".weight_scale", 0, r, K // 16)
                if (u & 0x80).any() or (u == 0x7F).any():
                    raise S.ConvertError(f"{b}.weight_scale: a UE4M3 scale with the sign bit set or NaN")
                sc[at:at + r] = u
                at += r
            yield scale_tiles(sc).tobytes()
        self.add(name + ".weight", "NVFP4_PLANES", [K, R], chunks, "nvfp4_as_stored",
                 [b + s for b in bases for s in (".weight", ".weight_scale")])
        self.add(name + ".scale", "F32", [1], lambda b=bases[0]: ck.raw(b + ".weight_scale_2"), "weight_scale_2",
                 [b + ".weight_scale_2" for b in bases])

    def mx8(self, name, bases, K, rows, pad=False):
        """BF16 matrices `bases` (each `<base>.weight` [r][K]) stacked by rows into one MXFP8 matrix with scales computed
        here; with `pad`, zero rows to a multiple of 128 (the embedding and the head keep the rows an NVFP4 pack has)."""
        ck = self.ck
        for b, r in zip(bases, rows):
            ck.need(b + ".weight", "BF16", [r, K])
        n = sum(rows)
        R = pad128(n) if pad else n

        def chunks():
            step = max(1, MX8_CHUNK // (2 * K))
            for b, r in zip(bases, rows):
                for r0 in range(0, r, step):
                    u = ck.raw_rows(b + ".weight", r0, min(step, r - r0), 2 * K).view("<u2")
                    try:
                        yield mxfp8_scaled((u.astype(np.uint32) << np.uint32(16)).view(np.float32), None)
                    except S.ConvertError as e:
                        raise S.ConvertError(f"{b}.weight: {e}") from None
            if R > n:
                yield bytes((R - n) * K // 128 * 132)     # what zero rows round to: scale byte 0, code 0
        self.add(name + ".weight", "MXFP8", [K, R], chunks, "mxfp8_own", [b + ".weight" for b in bases])

    def fp4_own(self, name, bases, K, rows):
        """BF16 matrices `bases` stacked by rows into one NVFP4_PLANES matrix, padded to whole 128-row tiles, and its
        tensor scale: one for the stack, from its largest magnitude."""
        ck = self.ck
        for b, r in zip(bases, rows):
            ck.need(b + ".weight", "BF16", [r, K])
        n, R = sum(rows), pad128(sum(rows))
        srcs = [b + ".weight" for b in bases]

        @functools.cache
        def tensor_scale() -> np.float32:
            amax = max(Q._bf16_amax(ck.t[s][0], ck.t[s][1], (r, K)) for s, r in zip(srcs, rows))
            if not np.isfinite(amax):
                raise S.ConvertError(f"{name}: non-finite weight in {', '.join(srcs)}")
            return Q.fp4q_global(amax)

        def chunks():
            gs = float(tensor_scale())
            step = max(1, MX8_CHUNK // (2 * K))
            jobs = (("fp4q", str(ck.t[s][0]), ck.t[s][1], K, r0, min(step, r - r0), gs)
                    for s, r in zip(srcs, rows) for r0 in range(0, r, step))
            sc = np.zeros((R, K // 16), np.uint8)
            at = 0
            for done in S.bounded_imap(self.pool, Q._job, jobs, 64) if self.pool else map(Q._job, jobs):
                if isinstance(done, str):
                    raise S.ConvertError(f"{name}: non-finite weight in {', '.join(srcs)}")
                codes, u = done
                sc[at:at + len(u)] = u
                at += len(u)
                yield codes
            if R > n:
                yield bytes((R - n) * K // 2)
            yield scale_tiles(sc).tobytes()
        self.add(name + ".weight", "NVFP4_PLANES", [K, R], chunks, "nvfp4_own", srcs)
        self.add(name + ".scale", "F32", [1], lambda: np.array([tensor_scale()], "<f4").tobytes(), "nvfp4_own_scale", srcs)

    @staticmethod
    def type_bytes(type_name, ne):
        if type_name == "NVFP4_PLANES":
            return planes_bytes(ne[1], ne[0])
        if type_name == "MXFP8":
            return V.type_bytes(type_name, ne)
        return (2 if type_name == "BF16" else 4) * int(np.prod(ne))

    def tensor_bytes(self, item):
        """A tensor's bytes, whole or as chunks (Stream)."""
        name, type_name, ne, fn, _, _ = item
        n = self.type_bytes(type_name, ne)
        if type_name in ("NVFP4_PLANES", "MXFP8"):
            return Stream(n, fn())
        b = fn()
        if len(b) != n:
            raise S.ConvertError(f"{name}: {len(b)} bytes, expected {n}")
        return b


def tower(ck: Checkpoint, g: Geometry, vck: Checkpoint | None) -> Checkpoint | None:
    """The checkpoint the pack's vision tower is taken from: the NVFP4 release's own; for a BF16 checkpoint the release
    given with --vision-from (checked to be the same tower for the same text width), else none: a BF16 tower is not
    rounded here."""
    if not g.mx8:
        if vck is not None:
            raise S.ConvertError("--vision-from goes with a BF16 checkpoint; the NVFP4 release carries its own tower")
        return ck if V.present(ck) else None
    if vck is None:
        return None
    if not V.present(vck):
        raise S.ConvertError(f"{vck.dir.name}: no vision tower (config.json has no vision_config)")
    for k in TOWER_KEYS:
        if ck.config.get(k) != vck.config.get(k):
            raise S.ConvertError(f"--vision-from: config.json's {k} differs from the checkpoint's")
    if ck.text.get("hidden_size") != vck.text.get("hidden_size"):
        raise S.ConvertError("--vision-from: the text model's hidden_size differs from the checkpoint's")
    a, b = ck.dir / "processor_config.json", vck.dir / "processor_config.json"
    if a.is_file() and (not b.is_file() or json.loads(a.read_text(encoding="utf-8")) != json.loads(b.read_text(encoding="utf-8"))):
        raise S.ConvertError("--vision-from: processor_config.json differs from the checkpoint's")
    return vck


def model_kv(ck: Checkpoint, g: Geometry, name: str, dg=None, vck: Checkpoint | None = None, parts=()) -> dict:
    """The GGUF metadata the engine reads, from config.json, generation_config.json, the tokenizer and the card; `parts`
    (Plan.parts) add an existing pack's drafter and tower settings."""
    c, d = ck.config, ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    A = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    if "license" in card:
        kv["general.license"] = card["license"]
    for k, key in (("top_k", "general.sampling.top_k"), ("top_p", "general.sampling.top_p"),
                   ("temperature", "general.sampling.temp")):
        if k in gen:
            kv[key] = int(gen[k]) if k == "top_k" else C.f32(gen[k])
    bm = card.get("base_model")
    if bm:
        b = bm if isinstance(bm, str) else bm[0]
        org, _, repo = b.rpartition("/")
        kv.update({"general.base_model.count": 1, "general.base_model.0.name": repo.replace("-", " "),
                   "general.base_model.0.organization": org, "general.base_model.0.repo_url": f"https://huggingface.co/{b}"})
    kv.update({
        A + "block_count": g.n_layers,
        A + "context_length": g.context,
        A + "embedding_length": g.h,
        A + "feed_forward_length": g.ff,
        A + "vocab_size": g.n_vocab,
        A + "attention.head_count": g.n_head,
        A + "attention.head_count_kv": g.n_kv,
        A + "attention.key_length": g.hd,
        A + "attention.value_length": g.hd,
        A + "attention.sliding_window": g.window,
        A + "attention.sliding_window_pattern": [k == "sliding_attention" for k in g.kinds],
        A + "attention.layer_norm_rms_epsilon": C.f32(g.eps),
        A + "attention.post_norm_epsilon": C.f32(g.post_eps),
        A + "attention.q_scale": C.f32(g.q_scale),
        A + "rope.freq_base": C.f32(g.theta),
        A + "output_multiplier": C.f32(g.out_mult),
        A + "final_logit_softcapping": C.f32(g.softcap),
        A + "image_token_id": int(c["image_token_id"]),
        A + "video_token_id": int(c["video_token_id"]),
        "general.file_type": TYPE_ID["MXFP8" if g.eight or g.embd_mx8 else "NVFP4_PLANES"],
        "general.quantization_version": 2,
    })
    if dg is not None:
        kv.update(D.kv(dg))
    vck = tower(ck, g, vck)
    if vck is not None:
        kv.update(V.kv(vck))
    for p in parts:
        kv.update(p.kv)
    kv.update(C.tokenizer_kv(ck, ARCH, SPLIT))
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        g = Geometry(ck)
        if a.mx8_layers is not None or a.embd_nvfp4:
            g.mix(None if a.mx8_layers is None else mx8_layers(a.mx8_layers, g.kinds), a.embd_nvfp4)
        dck = Checkpoint(a.drafter, single=True) if D.present(a) else None
        vck = Checkpoint(a.vision_from) if getattr(a, "vision_from", None) else None
        dpart = PK.drafter(a.drafter_from_basalt, g) if a.drafter_from_basalt else None
        vpart = PK.tower(a.vision_from_basalt, ck, g) if a.vision_from_basalt else None
        plan = Plan(ck, g, dck, vck, dpart, vpart)
        name = a.name or "Muse Glimmer 1.5 30B " + ("MXFP8 + NVFP4" if g.mixed else "MXFP8" if g.mx8 else "NVFP4")
        kv = model_kv(ck, g, name, plan.dg, vck, plan.parts)
    except S.ConvertError as e:
        die(str(e))
    if g.mixed:
        text = sum(Plan.type_bytes(it[1], it[2]) for it in plan.items if not it[0].startswith(("dflash.", "v.")))
        print(f"mixed: {len(g.eight)} of {g.n_layers} layers MXFP8 ({', '.join(map(str, sorted(g.eight))) or 'none'}), the others "
              f"NVFP4; embedding and head {'MXFP8' if g.embd_mx8 else 'NVFP4'}; text model {text / (1 << 30):.2f} GiB", flush=True)
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, plan.rounding(a.workers):
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", [plan.tensor_bytes(it) for it in plan.items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, ne, _, how, _), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": [int(x) for x in ne],
                               "bytes": Plan.type_bytes(type_name, ne), "offset": off, "how": how}
            meta = meta_json(a, ck, kv, tens, name, fingerprint, g, dck, plan.vck, dpart, vpart)
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def meta_json(a, ck: Checkpoint, kv: dict, tens: dict, name: str, fingerprint, g: Geometry, dck=None, vck=None, dpart=None,
              vpart=None) -> dict:
    """The pack's meta; for a BF16 checkpoint's pack `vck` is the release its tower came from (--vision-from), recorded as
    the drafter's is, and `dpart` and `vpart` the pack they were copied from (Plan). A mixed pack's `checkpoint.mx8_layers`
    and `embd_nvfp4` are what verify_museglimmer repeats the conversion with."""
    meta = {
        "format": "basalt",
        "version": 2,
        "name": name,
        "arch": ARCH,
        "converter": {"tool": "tools/convert/convert.py"},
        "sources": [{"path": p.name, "size": p.stat().st_size,
                     "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
        "gguf_kv": kv,
        "tensors": tens,
        "license": {"name": "Apache-2.0"},
        "checkpoint": {
            "dir": pathlib.Path(a.checkpoint).name,
            "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            "nvfp4": "NVFP4_PLANES: weight (E2M1 pairs) as stored, then weight_scale (UE4M3 per 16) in 128-row x 4-group "
                     "tiles, unchanged; weight_scale_2 (FP32) as <name>.scale; q, gate, k and v of a layer stacked by rows "
                     "as attn_qgkv (one shared weight_scale_2); the embedding and the head padded with zero rows to whole "
                     "128-row tiles; the MLP's input_scale as <name>.input_scale",
            "norms": "BF16 as stored (the engine applies 1 + w for a layer's centered norms)",
            "bits": "every value the release's bytes: codes and tensor scales copied, block scales tiled, zero padding",
            "vision": "v.*: the q, k, v, proj and fc2 projections MXFP8 (type 46: per 128 values the 4 UE8M0 scales, then "
                      "the 128 E4M3 codes, as stored), q, k and v stacked by rows as attn_qkv and their biases one after the "
                      "other; fc1 NVFP4_PLANES as the text model's; everything else BF16 as stored",
        },
    }
    if dck is not None:
        meta["drafter"] = D.record(dck, fingerprint)
    elif dpart is not None:
        meta["drafter"] = dpart.record(fingerprint)
    if g.mx8:
        vision = meta["checkpoint"]["vision"]
        meta["checkpoint"] = {
            "dir": meta["checkpoint"]["dir"],
            "config_sha256": meta["checkpoint"]["config_sha256"],
            "mxfp8": "MXFP8 (type 46) rounded from the checkpoint's BF16 weights: per 128 values the 4 UE8M0 scale bytes of "
                     "its 32-value groups (the smallest power of two that brings the group's largest magnitude within "
                     "448), then the 128 E4M3 codes (nearest even); q, gate, k and v of a layer stacked by rows as "
                     "attn_qgkv, the MLP's gate and up as ffn_gate_up; the embedding and the head padded with zero rows to "
                     "a multiple of 128; no .scale and no .input_scale",
            "norms": meta["checkpoint"]["norms"],
        }
        if vck is not None:
            meta["checkpoint"]["vision"] = vision
            meta["vision"] = V.record(vck, fingerprint)
        elif vpart is not None:
            meta["checkpoint"]["vision"] = vision
            meta["vision"] = vpart.record(fingerprint)
        if g.mixed:
            meta["checkpoint"].update({
                "mx8_layers": sorted(g.eight),
                "embd_nvfp4": not g.embd_mx8,
                "nvfp4": "the layers not in mx8_layers (and with embd_nvfp4 the embedding and the head) NVFP4_PLANES rounded "
                         "from the checkpoint's BF16 weights: <name>.scale the largest magnitude / (6 x 448), each 16-value "
                         "group's UE4M3 scale the one of least squared error near its largest magnitude / 6, E2M1 codes "
                         "(nearest even); q, gate, k and v of a layer stacked by rows as attn_qgkv under one scale, the "
                         "MLP's gate and up apart; no .input_scale (a prompt's MLP activations are scaled per token)"})
    return meta
