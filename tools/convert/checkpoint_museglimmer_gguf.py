"""An NVFP4 Muse Glimmer 1.5 GGUF (llama.cpp's `muse-glimmer`, and its DFlash 2 drafter's `dflash`) read as the release it
was converted from, for checkpoint_museglimmer.py: a tune published only as a GGUF becomes a pack through the same plan as
Meta's own release.

  convert.py --gguf MODEL.gguf [--drafter DRAFTER.gguf] --checkpoint RELEASE_DIR --out MODEL.basalt

  from the GGUF       every text weight, tensor scale and input scale, the tokenizer, the chat template and the sampling
                      defaults. llama.cpp's moves are undone, none of them rounds: an NVFP4 block's nibbles and scales go back
                      to rows, the text model's q and k rows back from the rotary pairs' order, the norms back from 1 + w
                      in F32 to a BF16 w with that 1 + w (refused where there is none).
  from RELEASE_DIR    config.json (the settings the GGUF leaves out; where both have one they must agree), the vision tower,
                      and the token embedding when the GGUF holds it as Q8_0: the engine reads NVFP4, so the release's is
                      taken after every value of the GGUF's is found within Q8_0's rounding of it. A tune that changed its
                      embedding is refused. The directory needs only the shards with those tensors.

The drafter's q and k rows are in the release's order in its GGUF; llama.cpp counts its target layers from one.
Needs numpy.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

import checkpoint as C
import checkpoint_museglimmer as M
import checkpoint_museglimmer_drafter as D
import model_sections as S

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gguf_reader import GGUFFile  # noqa: E402

ARCH, DRAFT_ARCH = "muse-glimmer", "dflash"
ROWS = 8192                    # rows read at once
FP4 = {   # GGUF name under blk.N. -> release name under layers.N.
    "attn_q": "self_attn.q_proj", "attn_gate": "self_attn.gate_proj", "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}
NORMS = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
         "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}
DRAFT_GLOBAL = {   # GGUF name -> drafter release name
    "enc.output_norm.weight": "hidden_norm.weight", "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
DRAFT_LAYER = {
    "attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_conv_base": "attention_conv.base_kernel", "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel", "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}


def is_gguf(path) -> bool:
    p = pathlib.Path(path)
    if not p.is_file():
        return False
    with p.open("rb") as f:
        return f.read(4) == b"GGUF"


def block_codes(blocks: np.ndarray) -> np.ndarray:
    """ggml NVFP4 blocks [rows][K/64][36] -> E2M1 pairs [rows][K/2], value 2b in byte b's low nibble. In a block, byte j
    of a 16-value group's 8 holds value j (low nibble) and value j + 8 (high)."""
    q = blocks[:, :, 4:].reshape(blocks.shape[0], -1, 8)
    lo, hi = q & 15, q >> 4
    out = np.empty_like(q)
    out[:, :, :4] = lo[:, :, 0::2] | lo[:, :, 1::2] << 4
    out[:, :, 4:] = hi[:, :, 0::2] | hi[:, :, 1::2] << 4
    return out.reshape(blocks.shape[0], -1)


def rotary_rows(rows: np.ndarray, hd: int) -> np.ndarray:
    """The GGUF rows that hold the release's `rows` of a q or k projection: llama.cpp puts a head's rotary partners i and
    i + hd / 2 side by side, at 2 i and 2 i + 1."""
    i = rows % hd
    return rows - i + 2 * (i % (hd // 2)) + i // (hd // 2)


def exact_bf16(v: np.ndarray, name: str) -> bytes:
    u = np.ascontiguousarray(v, "<f4").view("<u4")
    if (u & 0xFFFF).any() or not np.isfinite(v).all():
        raise S.ConvertError(f"{name}: values that are not BF16; the conversion would round them")
    return (u >> 16).astype("<u2").tobytes()


class GgufTensors(M.Checkpoint):
    """A checkpoint some of whose tensors are views of a GGUF's; self.t names them all in the release's terms."""

    def open_gguf(self, path, arch: str):
        self.gguf = GGUFFile(pathlib.Path(path))
        self.md = self.gguf.metadata
        if self.md.get("general.architecture") != arch:
            raise S.ConvertError(f"{path}: architecture {self.md.get('general.architecture')!r}, expected {arch!r}")
        self.src = {t.name: t for t in self.gguf.tensors}
        end = max(t.offset + (t.expected_bytes() or 0) for t in self.gguf.tensors)
        if self.gguf.path.stat().st_size < self.gguf.data_start + end:
            raise S.ConvertError(f"{path}: truncated")
        self.map = np.memmap(self.gguf.path, np.uint8, "r")
        self.views: dict = {}
        self.taken: set = set()

    def key(self, name: str):
        k = f"{self.md['general.architecture']}.{name}"
        if k not in self.md:
            raise S.ConvertError(f"{self.gguf.path.name}: no {k}")
        return self.md[k]

    def take(self, name: str, types, shape=None):
        t = self.src.get(name)
        if t is None:
            raise S.ConvertError(f"{self.gguf.path.name}: no tensor {name}")
        if t.type_name not in types or (shape is not None and t.shape != list(shape)):
            raise S.ConvertError(f"{name} is {t.type_name} {t.shape}, expected {' or '.join(types)} {list(shape or [])}")
        self.taken.add(name)
        return t

    def data(self, t) -> np.ndarray:
        at = self.gguf.data_start + t.offset
        return self.map[at:at + t.expected_bytes()]

    def view(self, name: str, dtype: str, shape: list[int], nbytes: int, rows):
        """`rows(r0, n)`: the bytes of rows r0 .. r0 + n (a tensor without rows is one row)."""
        self.t[name] = (self.gguf.path, None, dtype, shape, nbytes)
        self.views[name] = rows

    def raw_rows(self, name, row0, rows, row_bytes):
        if name not in self.views:
            return super().raw_rows(name, row0, rows, row_bytes)
        b = self.views[name](row0, rows)
        if b.shape != (rows, row_bytes):
            raise S.ConvertError(f"{name}: rows of {b.shape[1]} bytes, expected {row_bytes}")
        return b

    def raw(self, name) -> bytes:
        if name not in self.views:
            return super().raw(name)
        n = self.t[name][3][0] if len(self.t[name][3]) == 2 else 1
        return b"".join(self.views[name](r, min(ROWS, n - r)).tobytes() for r in range(0, n, ROWS))

    def f32(self, name) -> float:
        if name not in self.views:
            return super().f32(name)
        return float(np.frombuffer(self.raw(name), "<f4")[0])

    def whole(self, name: str, dtype: str, shape: list[int], raw: bytes):
        self.view(name, dtype, shape, len(raw), lambda r, n: np.frombuffer(raw, np.uint8)[None])

    def scalar(self, src: str, name: str):
        self.whole(name, "F32", [], self.data(self.take(src, ["F32"], [1])).tobytes())

    def fp4(self, src: str, base: str, head_dim: int = 0):
        """An NVFP4 matrix as the release's three tensors; `head_dim`: its rows are in rotary order within heads of that."""
        t = self.take(src + ".weight", ["NVFP4"])
        K, R = t.shape
        if K % 64 or (head_dim and R % head_dim):
            raise S.ConvertError(f"{src}.weight: {t.shape} is not whole blocks and heads")
        b = self.data(t).reshape(R, K // 64, 36)

        def rows(r0, n):
            return b[rotary_rows(np.arange(r0, r0 + n), head_dim)] if head_dim else b[r0:r0 + n]
        self.view(base + ".weight", "U8", [R, K // 2], R * K // 2, lambda r0, n: block_codes(rows(r0, n)))
        self.view(base + ".weight_scale", "F8_E4M3", [R, K // 16], R * K // 16,
                  lambda r0, n: np.ascontiguousarray(rows(r0, n)[:, :, :4]).reshape(n, -1))
        self.scalar(src + ".scale", base + ".weight_scale_2")

    def bf16(self, src: str, name: str, centered: bool = False):
        """A BF16 tensor, stored as such or widened to F32; `centered`: the GGUF holds 1 + w."""
        t = self.take(src, ["BF16", "F32"])
        b = self.data(t)
        if t.type_name == "F32":
            v = b.view("<f4")
            b = np.frombuffer(exact_bf16(v - np.float32(1) if centered else v, src), np.uint8)
            if centered and not np.array_equal(S._bf16_to_f32(b.view("<u2")) + np.float32(1), v):
                raise S.ConvertError(f"{src}: 1 + w does not come back from w")
        elif centered:
            raise S.ConvertError(f"{src}: a BF16 1 + w; the release's w cannot be read back from it")
        shape = list(reversed(t.shape))
        if len(shape) == 2:
            m = b.reshape(shape[0], -1)
            self.view(name, "BF16", shape, b.size, lambda r0, n: m[r0:r0 + n])
        else:
            self.whole(name, "BF16", shape, b.tobytes())

    def all_taken(self):
        left = [n for n in self.src if n not in self.taken]
        if left:
            raise S.ConvertError(f"{self.gguf.path.name}: tensors with no pack counterpart: " + ", ".join(left[:8]))


class GgufCheckpoint(GgufTensors):
    """The model's GGUF over the release directory `d`."""

    def __init__(self, path, d):
        super().__init__(d)
        self.open_gguf(path, ARCH)
        release, tc = dict(self.t), self.text
        embed, hd = M.TEXT + "embed_tokens", int(tc["head_dim"])
        self.t = {k: v for k, v in release.items() if not k.startswith((M.TEXT, "lm_head"))}
        self.settings()
        self.fp4("output", "lm_head")
        self.bf16("output_norm.weight", M.TEXT + "norm.weight")
        for l in range(int(tc["num_hidden_layers"])):
            b, P = f"blk.{l}.", f"{M.TEXT}layers.{l}."
            for g, r in FP4.items():
                self.fp4(b + g, P + r, hd if g in ("attn_q", "attn_k") else 0)
                if g.startswith("ffn_"):
                    self.scalar(b + g + ".input_scale", P + r + ".input_scale")
            for g, r in NORMS.items():
                self.bf16(b + g + ".weight", P + r + ".weight", centered=True)
            for g, want in (("attn_q_norm", tc["qk_scale_factor"]), ("attn_k_norm", 1.0)):   # llama.cpp's form of the constants
                if (self.data(self.take(b + g + ".weight", ["F32"], [hd])).view("<f4") != np.float32(want)).any():
                    raise S.ConvertError(f"{b}{g}.weight is not the constant {want}")
        if self.src.get("token_embd.weight") is not None and self.src["token_embd.weight"].type_name == "NVFP4":
            self.fp4("token_embd", embed)
        else:
            for s in (".weight", ".weight_scale", ".weight_scale_2"):
                if embed + s not in release:
                    raise S.ConvertError(f"{self.dir.name}: no {embed + s}; the GGUF's embedding is not NVFP4, so the "
                                         "release's shard with it is needed")
                self.t[embed + s] = release[embed + s]
            self.same_embedding(embed)
        self.all_taken()
        self.shards = [self.gguf.path] + self.shards

    def settings(self):
        """Every setting both files hold must agree: the pack takes them from config.json."""
        g = M.Geometry(self)
        for k, want in (("block_count", g.n_layers), ("context_length", g.context), ("embedding_length", g.h),
                        ("feed_forward_length", g.ff), ("attention.head_count", g.n_head), ("attention.head_count_kv", g.n_kv),
                        ("attention.key_length", g.hd), ("attention.value_length", g.hd),
                        ("attention.sliding_window", g.window), ("rope.freq_base", C.f32(g.theta)),
                        ("attention.sliding_window_pattern", [k == "sliding_attention" for k in g.kinds]),
                        ("attention.layer_norm_rms_epsilon", C.f32(g.eps)), ("logit_scale", C.f32(g.out_mult)),
                        ("final_logit_softcapping", C.f32(g.softcap))):
            if self.key(k) != want:
                raise S.ConvertError(f"{ARCH}.{k} is {self.key(k)}, config.json has {want}")
        if len(self.md.get("tokenizer.ggml.tokens", [])) != g.n_vocab:
            raise S.ConvertError(f"the GGUF's vocabulary is not config.json's {g.n_vocab} tokens")

    def same_embedding(self, base: str):
        """The GGUF's Q8_0 embedding is the release's NVFP4 one, rounded: every value within its rounding."""
        rows, half = self.t[base + ".weight"][3]
        K = 2 * half
        b = self.data(self.take("token_embd.weight", ["Q8_0"], [K, rows])).reshape(rows, K // 32, 34)
        s2 = np.float32(self.f32(base + ".weight_scale_2"))
        for r0 in range(0, rows, ROWS):
            n = min(ROWS, rows - r0)
            q = b[r0:r0 + n]
            d = np.ascontiguousarray(q[:, :, :2]).view("<f2")
            step = d.astype(np.float32)
            if not np.isfinite(step).all():     # a NaN allowance would let any value pass
                row = r0 + int(np.argwhere(~np.isfinite(step))[0, 0])
                raise S.ConvertError(f"token_embd.weight: row {row} has a Q8_0 scale that is not finite")
            c = self.raw_rows(base + ".weight", r0, n, half)
            v = np.stack([C.E2M1[c & 15], C.E2M1[c >> 4]], axis=2).reshape(n, K // 16, 16)
            v *= (C.E4M3[self.raw_rows(base + ".weight_scale", r0, n, K // 16)] * s2)[:, :, None]
            v = v.reshape(n, K // 32, 32)
            expected = np.abs(v).max(axis=2, keepdims=True) / np.float32(127)
            if not np.isfinite(expected).all():
                row = r0 + int(np.argwhere(~np.isfinite(expected))[0, 0])
                raise S.ConvertError(f"token_embd.weight: row {row} of the release is not finite")
            # Check the scale itself before allowing half a step of error: a huge scale could hide a zeroed block.
            # Half an FP16 ulp plus leeway for FP32 arithmetic, including at subnormal and maximum finite scales.
            _, exponent = np.frexp(np.maximum(expected, np.float32(np.finfo(np.float16).tiny)))
            delta = np.abs(step - expected)
            bad_scale = delta > 0.501 * np.ldexp(np.float32(1), exponent - 11)
            # Quantizers can round codes against either the original or the stored scale.
            room = 0.501 * np.maximum(step, expected) + 127 * delta
            off = bad_scale | (np.abs(q[:, :, 2:].view(np.int8) * step - v) > room)
            if off.any():
                row = r0 + int(np.argwhere(off.any(axis=(1, 2)))[0, 0])
                raise S.ConvertError(f"token_embd.weight: row {row} is not the release's; this model's embedding was "
                                     "changed and is only there as Q8_0")

    def tokenizer_kv(self) -> dict:
        """The GGUF's tokenizer and chat template, and its sampling defaults."""
        kv = {k: v for k, v in self.md.items() if k.startswith(("general.sampling.", "tokenizer."))}
        if kv.get("tokenizer.ggml.pre") not in ("inkling2", "gpt-4o"):     # the o200k split, by llama.cpp's names
            raise S.ConvertError(f"tokenizer.ggml.pre {kv.get('tokenizer.ggml.pre')!r}: not the split the model was trained with")
        kv["tokenizer.ggml.pre"] = M.ARCH
        return kv


class GgufDrafter(GgufTensors):
    """The drafter's GGUF; its config is written from the GGUF's metadata."""

    def __init__(self, path, text: dict):
        self.open_gguf(path, DRAFT_ARCH)
        self.dir, self.shards, self.t = self.gguf.path.parent, [self.gguf.path], {}
        k = self.key
        layers = int(k("block_count"))
        self.config = {
            "architectures": ["DFlash2DraftModel"], "num_hidden_layers": layers, "hidden_size": k("embedding_length"),
            "intermediate_size": k("feed_forward_length"), "vocab_size": len(self.md["tokenizer.ggml.tokens"]),
            "num_attention_heads": k("attention.head_count"), "num_key_value_heads": k("attention.head_count_kv"),
            "head_dim": k("attention.key_length"), "rms_norm_eps": k("attention.layer_norm_rms_epsilon"),
            "rope_parameters": {"rope_type": "default", "rope_theta": k("rope.freq_base")},
            "sliding_window": k("attention.sliding_window"), "is_causal": k("attention.causal"),
            "layer_types": ["sliding_attention" if s else "full_attention" for s in k("attention.sliding_window_pattern")],
            "num_target_layers": text["num_hidden_layers"],
            "dflash_config": {
                "block_size": k("block_size"), "mask_token_id": self.md["tokenizer.ggml.mask_token_id"],
                "target_layer_ids": [int(t) - 1 for t in k("target_layers")], "conv_kernel_size": k("conv_kernel_size"),
                "conv_group_size": k("conv_group_size"), "selector_rank": k("selector_rank"),
                "selector_top_k": k("selector_top_k")},
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16},
        }
        self.text = self.config
        self.fp4("fc", "fc")
        for g, r in DRAFT_GLOBAL.items():
            self.bf16(g, r)
        for l in range(layers):
            for g, r in D.FP4.items():
                self.fp4(f"blk.{l}.{g}", f"layers.{l}.{r}")
            for g, r in DRAFT_LAYER.items():
                self.bf16(f"blk.{l}.{g}", f"layers.{l}.{r}")
        self.all_taken()

    def config_bytes(self) -> bytes:
        return json.dumps(self.config, sort_keys=True).encode("utf-8")
