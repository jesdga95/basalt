"""A whole llama pack (dense LlamaForCausalLM: plain GQA attention layers, SwiGLU FFN,
no GDN, no q/k norms, no attention gate, no experts) straight from an NVFP4 checkpoint,
for tools/convert/convert.py: compressed-tensors' (as sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4:
weight_packed, weight_scale, weight_global_scale, its reciprocal the tensor scale) or NVIDIA
Model Optimizer's (weight, weight_scale, weight_scale_2). A BF16 or F16 checkpoint of the same
architecture converts too (its projections become Q8_0).

  gguf                every language-model tensor in GGUF names:
                        NVFP4 projections (attention q/k/v/o, MLP gate/up/down):
                          NVFP4_PLANES (type 45): the E2M1 code plane as stored, then the
                          UE4M3 scales in 128-row x 4-group tiles (unchanged values); the
                          FP32 tensor scale as `<name>.scale` (F32 [1]) — 1 / weight_global_scale
                          (compressed-tensors) or weight_scale_2 (Model Optimizer), rounded once
                        a BF16 or F16 head (lm_head): rounded once to F8_E4M3 rows, each row's FP32
                          scale its amax / 448 as `output.scale` (F32 [rows]), the codes to
                          nearest; with --head nvfp4 to NVFP4_PLANES (FP4Q)
                        a BF16 or F16 projection (an unquantized checkpoint): Q8_0
                        token embedding: BF16 as stored; from an F16 checkpoint the values that are not BF16-exact
                          are rounded once, to nearest with ties to even (the engine reads the embedding as BF16 rows)
                        norms F32 as stored: a plain llama's RMSNorm multiplies by its weight directly, so the
                        qwen35 family's "+1" offset fold does not apply here
  tokenizer/*, meta   from config.json, generation_config.json, the tokenizer files (a
                        Metaspace pre-tokenizer becomes the `llama` pre mode; <0xNN> byte
                        fallback tokens are marked type 6) and the model card

The qwen35 converter's helpers (Tensor, the rounding and tiling functions, the streamed
jobs) are imported from checkpoint_qwen35: the NVFP4 mechanics are the same family, only the
name tables, the geometry checks and the metadata keys differ.

Needs numpy.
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

import checkpoint as C
import model_sections as S
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# the NVFP4 mechanics are shared with the qwen35 converter (same family, same rounding)
from checkpoint_qwen35 import E2M1  # noqa: E402
from checkpoint_qwen35 import E4M3  # noqa: E402
from checkpoint_qwen35 import LICENSE  # noqa: E402
from checkpoint_qwen35 import ROWS_PER_JOB  # noqa: E402
from checkpoint_qwen35 import Tensor  # noqa: E402
from checkpoint_qwen35 import _bf16_amax  # noqa: E402
from checkpoint_qwen35 import _bf16_row_amax  # noqa: E402
from checkpoint_qwen35 import _job  # noqa: E402
from checkpoint_qwen35 import bf16_round  # noqa: E402
from checkpoint_qwen35 import f8q_row_scales  # noqa: E402
from checkpoint_qwen35 import fp4q_global  # noqa: E402
from checkpoint_qwen35 import nvfp4_scale_tiles  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "llama"
# The Split regex a Llama-3 checkpoint's tokenizer.json carries (Llama-3.1-8B and its finetunes). The engine runs it as
# `llama3`, whose rule is pretok_glm4.cpp; the pieces are byte-mapped by the tokenizer's own byte-level path, so the
# checkpoint must follow the Split with tokenizers' ByteLevel.
LLAMA3_HF_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def hf_pre(ck: C.Checkpoint) -> tuple[str, str]:
    """The pre-tokenizer the checkpoint names, as (the name the engine runs, the regex it must carry).

    A Metaspace vocabulary (the plain-llama family as Nanbeige4.3-33B: the space written U+2581, `<0xNN>` byte
    fallbacks) becomes `llama`; a byte-level vocabulary whose tokenizer.json chains a Split regex to ByteLevel
    (Llama-3.1-8B) becomes `llama3`. Anything else converts as neither, so it is refused here rather than silently
    tokenizing the request text by the wrong rule."""
    tj = json.loads((ck.dir / "tokenizer.json").read_text(encoding="utf-8"))
    pre = tj.get("pre_tokenizer") or {}
    if pre.get("type") == "Metaspace":
        return (
            "llama",
            C.QWEN35_HF_SPLIT,
        )  # tokenizer_kv ignores the regex for `llama`, which runs Metaspace
    if pre.get("type") == "Sequence":
        steps = pre.get("pretokenizers") or []
        kinds = [p.get("type") for p in steps]
        if "ByteLevel" not in kinds:
            raise S.ConvertError(
                "tokenizer.json: the sequence has no ByteLevel step; the engine maps pieces to bytes"
                " from the byte-level alphabet, so a Split without it does not convert"
            )
        return "llama3", LLAMA3_HF_SPLIT
    raise S.ConvertError(
        f"tokenizer.json: a {pre.get('type')} pre-tokenizer; the llama family converts Metaspace"
        " (`llama`) or a Split regex followed by ByteLevel (`llama3`)"
    )


# checkpoint tensor (after `model.layers.N.`) -> (GGUF name, form, transform)
#   forms as checkpoint_qwen35 names them: Q8 (Q8_0 from BF16 or F16; FP8 projections become F8, their
#   codes kept; NVFP4 ones FP4), FP4 (NVFP4 kept, as planes; the head when the checkpoint has it
#   in BF16 or F16: F8Q — E4M3 rows with a scale per row — or FP4Q with --head nvfp4), BF16, F32
LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32", "id"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32", "id"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8", "id"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8", "id"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8", "id"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8", "id"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8", "id"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8", "id"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8", "id"),
}
GLOBAL = {
    "model.embed_tokens.weight": ("token_embd.weight", "BF16", "id"),
    "model.norm.weight": ("output_norm.weight", "F32", "id"),
    "lm_head.weight": ("output.weight", "FP4", "id"),
}
QUANT_SIDE = re.compile(
    r"\.(weight_scale|weight_scale_2|input_scale|weight_global_scale|input_global_scale)$"
)
METHODS = dict(C.METHODS, id="as stored")
LAYER_RE = re.compile(r"model\.layers\.(\d+)\.(.+)")


class Plan:
    """The pack's `gguf` tensors in checkpoint order, each with how it is made."""

    ARCH = ARCH
    TEXT_TYPE = "llama"
    RULES, GLOBALS = LAYER, GLOBAL

    def keys(self, ck: C.Checkpoint) -> list[str]:
        """The checkpoint tensors this plan maps, in order."""
        return ck.order

    def make_kv(self, name: str | None) -> dict:
        return model_kv(self.ck, name)

    def write_sections(self, job, w, pool) -> dict:
        """Sections beyond `gguf` (a plain llama pack has none yet: the drafters arrive later)."""
        return {}

    def __init__(self, ck: C.Checkpoint, head: str | None = None):
        tc = ck.text
        self.ck = ck
        if tc.get("model_type") != self.TEXT_TYPE:
            raise S.ConvertError(
                f"config.json: text model_type {tc.get('model_type')}, expected {self.TEXT_TYPE}"
            )
        for k in (
            "num_experts",
            "hc_count",
            "linear_num_key_heads",
            "mtp_num_hidden_layers",
        ):
            if k in tc:
                raise S.ConvertError(
                    f"config.json: {k} is not a plain dense llama field"
                )
        if tc.get("attn_output_gate"):
            raise S.ConvertError(
                "config.json: gated attention is not a plain llama layer"
            )
        n_head, n_kv = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"])
        if n_kv <= 0 or n_head % n_kv:
            raise S.ConvertError(
                f"config.json: {n_head} query heads over {n_kv} kv heads do not divide"
            )
        hd = int(tc.get("head_dim", tc.get("kv_channels", 0)))
        if hd <= 0:
            raise S.ConvertError("config.json: no head_dim")
        rope = tc.get("rope_parameters") or {}
        if rope.get("rope_theta", tc.get("rope_theta")) is None:
            raise S.ConvertError("config.json: no rope theta")
        if head not in (None, "nvfp4"):
            raise S.ConvertError(
                f"--head {head}: a llama head is FP8 rows (the default) or, with --head nvfp4, NVFP4"
            )
        self.tensors: dict[str, Tensor] = {}
        # NVFP4 tensor -> (its tensor-scale source, True when that holds the reciprocal: compressed-tensors'
        # weight_global_scale, Model Optimizer's weight_scale_2 is the scale); F8 tensor -> (its weight_scale, False)
        self.scales: dict[str, tuple[str, bool]] = {}
        self.amax: dict[str, float] = {}  # FP4Q tensor -> its largest |value|
        self.row_scale: dict[str, np.ndarray] = (
            {}
        )  # F8Q tensor -> its rows' scales (float32)
        unknown = []
        for k in self.keys(ck):
            if QUANT_SIDE.search(k):
                continue
            key = (
                k[: -len("_packed")] if k.endswith(".weight_packed") else k
            )  # compressed-tensors' NVFP4 codes
            m = LAYER_RE.fullmatch(key)
            if m:
                rule, name = (
                    self.RULES.get(m.group(2)),
                    lambda r: f"blk.{m.group(1)}.{r}",
                )
            else:
                rule, name = self.GLOBALS.get(key), lambda r: r
            if rule is None:
                unknown.append(k)
                continue
            gname, form, how = rule[0], rule[1], rule[2]
            gname = name(gname)
            _, _, dt, shape, _ = ck.t[k]
            packed = dt == "U8"
            if form == "Q8" and dt == "F8_E4M3":
                form = "F8"  # FP8 projections keep their codes and scale
            if form == "Q8" and packed:
                form = "FP4"  # NVFP4 projections keep their codes and scales
            if gname == "output.weight" and form == "FP4" and dt in ("BF16", "F16"):
                form = (
                    "FP4Q" if head == "nvfp4" else "F8Q"
                )  # a BF16 or F16 head: rounded once
            if form == "FP4" and not packed:
                raise S.ConvertError(f"{k} is {dt}; NVFP4 codes are U8")
            cols = shape[1] * 2 if packed and len(shape) == 2 else shape[-1]
            if form in ("FP4", "FP4Q") and (shape[0] % 128 or cols % 64):
                raise S.ConvertError(
                    f"{k}: NVFP4 planes need rows in 128s and 64-value groups, not {shape}"
                )
            ne = [cols, shape[0]] if packed else list(reversed(shape))
            if form == "Q8" and (len(ne) != 2 or ne[0] % 32):
                raise S.ConvertError(f"{k}: rows of {ne[0]} values cannot be Q8_0")
            if form == "Q8" and dt not in ("BF16", "F16"):
                raise S.ConvertError(
                    f"{k} is {dt}; projections are read from FP8, BF16 or F16"
                )
            if form in ("F32", "BF16") and dt not in ("BF16", "F16"):
                raise S.ConvertError(f"{k} is {dt}, expected BF16 or F16")
            if gname in self.tensors:
                raise S.ConvertError(f"two checkpoint tensors map to {gname}")
            t = self.tensors[gname] = Tensor(gname, form, k, how, ne)
            if packed:
                t.packed = True
                base = key[: -len(".weight")]
                ck.need(base + ".weight_scale", "F8_E4M3", (shape[0], cols // 16))
                if base + ".weight_global_scale" in ck.t:
                    ck.need(base + ".weight_global_scale", "F32", (1,))
                    self.scales[gname] = (base + ".weight_global_scale", True)
                else:
                    ck.need(base + ".weight_scale_2", "F32", ())
                    self.scales[gname] = (base + ".weight_scale_2", False)
            if form == "FP4Q":
                self.amax[gname] = _bf16_amax(ck.t[k][0], ck.t[k][1], shape, dt)
            if form == "F8Q":
                if cols % 256:
                    raise S.ConvertError(
                        f"{k}: F8_E4M3 rows of {cols} values (the kernels read multiples of 256)"
                    )
                self.row_scale[gname] = f8q_row_scales(
                    _bf16_row_amax(ck.t[k][0], ck.t[k][1], shape, dt)
                )
            if dt == "F8_E4M3":
                ck.need(k[: -len(".weight")] + ".weight_scale", "F32", ())
                self.scales[gname] = (k[: -len(".weight")] + ".weight_scale", False)
        if unknown:
            raise S.ConvertError(
                "checkpoint tensors with no GGUF counterpart: " + ", ".join(unknown[:8])
            )
        self._check_complete(tc)

    def _check_complete(self, tc):
        """Every layer carries its nine tensors and the globals are all there."""
        n_layers = int(tc["num_hidden_layers"])
        need = [r[0] for r in self.GLOBALS.values()]
        for layer in range(n_layers):
            for rule in self.RULES.values():
                need.append(f"blk.{layer}.{rule[0]}")
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(
                f"the checkpoint lacks {len(missing)} tensors the engine reads: "
                + ", ".join(missing[:8])
            )

    # ---- float tensors
    def values(self, name) -> np.ndarray:
        t = self.tensors[name]
        x = self.nvfp4_values(name) if t.packed else self.ck.values(t.src)
        return np.ascontiguousarray(x, dtype=np.float32)

    def float_bytes(self, name) -> bytes:
        x = self.values(name)
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        if self.tensors[name].type_name == "F32":
            return x.astype("<f4").tobytes()
        u = x.view(np.uint32)
        if np.count_nonzero(u & 0xFFFF):
            # an F16 checkpoint (Llama-3.1 exports as ChiKoi7's do hold fp16): the pack holds BF16 rows, so the
            # values that are not BF16-exact are rounded once, to nearest with ties to even
            if self.ck.t[self.tensors[name].src][2] != "F16":
                raise S.ConvertError(f"{name}: a value that is not BF16")
            out = bf16_round(x.astype(np.float64))
            if not np.isfinite(S._bf16_to_f32(out)).all():
                raise S.ConvertError(f"{name} has a value BF16 cannot hold")
            return out.tobytes()
        return (u >> 16).astype("<u2").tobytes()

    def scale_value(self, name) -> np.ndarray:
        if self.tensors[name].form == "FP4Q":
            return np.array([fp4q_global(self.amax[name])], "<f4")
        if self.tensors[name].form == "F8Q":
            return self.row_scale[name].astype("<f4")
        src, reciprocal = self.scales[name]
        v = self.ck.values(src).astype(np.float64).reshape(1)
        if not (np.isfinite(v).all() and v[0] > 0):
            raise S.ConvertError(f"{src} is not finite and positive")
        return (1 / v if reciprocal else v).astype("<f4")

    def nvfp4_values(self, name) -> np.ndarray:
        """An NVFP4 tensor's values (code x group scale x tensor scale, exact in float64), [rows, K]."""
        t = self.tensors[name]
        rows, K = t.ne[1], t.ne[0]
        codes = self.ck.raw(t.src).reshape(rows, K // 2)
        base = (
            t.src[: -len(".weight_packed")]
            if t.src.endswith("_packed")
            else t.src[: -len(".weight")]
        )
        sc = self.ck.raw(base + ".weight_scale").reshape(rows, K // 16)
        if (sc & 0x80).any() or (sc == 0x7F).any():
            raise S.ConvertError(f"{t.src}: a UE4M3 scale with the sign bit set or NaN")
        v = np.empty((rows, K), np.float64)
        v[:, 0::2], v[:, 1::2] = E2M1[codes & 15], E2M1[codes >> 4]
        src, reciprocal = self.scales[name]
        g = np.float64(self.ck.values(src).reshape(1)[0])
        x = v * np.repeat(E4M3[sc], 16, axis=1)
        return x / g if reciprocal else x * g

    # ---- quantized tensors, streamed
    def jobs(self, name):
        t = self.tensors[name]
        p, off, dt, shape, _ = self.ck.t[t.src]
        ne0, ne1 = t.ne
        step = max(128, ROWS_PER_JOB // ne0 // 128 * 128)
        if t.form == "FP4":  # the code plane, then the scale plane in 128-row tiles
            base = (
                t.src[: -len(".weight_packed")]
                if t.src.endswith("_packed")
                else t.src[: -len(".weight")]
            )
            sp, soff = self.ck.t[base + ".weight_scale"][:2]
            for r in range(0, ne1, step):
                yield ("fp4c", str(p), off, ne0, ne1, r, min(step, ne1 - r), None, 0, 1)
            for r in range(0, ne1, step):
                yield (
                    "fp4s",
                    str(sp),
                    soff,
                    ne0,
                    ne1,
                    r,
                    min(step, ne1 - r),
                    None,
                    0,
                    1,
                )
            return
        if (
            t.form == "FP4Q"
        ):  # (codes, scales) per row block: chunks() writes the codes, then the scale plane
            gs = float(fp4q_global(self.amax[name]))
            for r in range(0, ne1, step):
                yield ("fp4q", str(p), off, ne0, r, min(step, ne1 - r), gs, dt)
            return
        step = max(1, ROWS_PER_JOB // ne0)
        if t.form == "F8Q":  # BF16 or F16 rows rounded to E4M3 against their row scales
            for r in range(0, ne1, step):
                yield (
                    "f8q",
                    str(p),
                    off,
                    ne0,
                    r,
                    self.row_scale[name][r : r + step],
                    dt,
                )
            return
        scale = (
            float(self.ck.values(t.src[: -len(".weight")] + ".weight_scale"))
            if dt == "F8_E4M3"
            else None
        )
        for r in range(0, ne1, step):
            yield (
                "f8" if t.form == "F8" else "q8",
                str(p),
                off,
                dt,
                scale,
                ne0,
                ne1,
                r,
                min(step, ne1 - r),
                None,
                0,
                1,
            )

    def chunks(self, name, pool, depth: int = 64):
        scales = []
        for b in S.bounded_imap(pool, _job, self.jobs(name), depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            if isinstance(
                b, tuple
            ):  # FP4Q: the codes now, the scales once every row is done
                scales.append(b[1])
                b = b[0]
            yield b
        if scales:
            yield nvfp4_scale_tiles(np.concatenate(scales)).tobytes()


# ------------------------------------------------------------------ metadata
def model_kv(ck: C.Checkpoint, name: str | None, arch: str = ARCH) -> dict:
    """The pack's GGUF metadata: the model's shape and RoPE, the license and base model, the tokenizer."""
    tc = ck.text
    A = arch + "."
    d = ck.dir
    gen = (
        json.loads((d / "generation_config.json").read_text(encoding="utf-8"))
        if (d / "generation_config.json").is_file()
        else {}
    )
    card = C.front_matter(d / "README.md")
    rope = tc.get("rope_parameters") or {}
    hd = int(tc.get("head_dim", tc.get("kv_channels")))
    kv: dict[str, object] = {"general.architecture": arch, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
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
    kv.update(
        {
            A + "block_count": int(tc["num_hidden_layers"]),
            A + "context_length": int(tc["max_position_embeddings"]),
            A + "embedding_length": int(tc["hidden_size"]),
            A + "feed_forward_length": int(tc["intermediate_size"]),
            A + "attention.head_count": int(tc["num_attention_heads"]),
            A + "attention.head_count_kv": int(tc["num_key_value_heads"]),
            A + "attention.key_length": hd,
            A + "attention.value_length": hd,
            A + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
            A + "rope.dimension_count": hd,  # full rotary: every head dimension rotates
            A + "rope.freq_base": C.f32(rope.get("rope_theta", tc.get("rope_theta"))),
            A + "nextn_predict_layers": 0,
            "general.file_type": 40,
            "general.quantization_version": 2,
        }
    )
    pre, split = hf_pre(ck)
    kv.update(C.tokenizer_kv(ck, pre_name=pre, split=split))
    return kv


# ------------------------------------------------------------------ the pack
def build(a, Job, fingerprint, die, plan_cls=Plan) -> None:
    """Convert one checkpoint directory into one .basalt pack (no vision, no drafter yet)."""
    import tokenizer

    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        d = pathlib.Path(a.checkpoint)
        ck = C.Checkpoint(a.checkpoint, single=(d / "model.safetensors").is_file())
        plan = plan_cls(ck, getattr(a, "head", None))
        if getattr(a, "drafter", None):
            raise S.ConvertError(
                "a llama pack takes its drafter from the dflash phase (not wired yet)"
            )
        bm = C.front_matter(ck.dir / "README.md").get("base_model")
        if bm:
            stem = (bm if isinstance(bm, str) else bm[0]).split("/")[-1]
        else:
            stem = ck.dir.name.removesuffix(
                "-ct"
            )  # a checkpoint with no README: name it after the folder
        quant = "NVFP4" if any(t[2] == "U8" for t in ck.t.values()) else "Q8_0"
        name = a.name or f"{stem} {quant}"
        kv = plan.make_kv(name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(
            a.workers
        ) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(
                q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()
            ):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names, scale_n = [], [], {}
            for n, info in plan.tensors.items():
                if info.type_name in ("Q8_0", "NVFP4_PLANES", "F8_E4M3"):
                    parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)))
                else:
                    parts.append(plan.float_bytes(n))
                names.append(n)
                if info.type_name in ("NVFP4_PLANES", "F8_E4M3"):
                    sv = plan.scale_value(n)
                    parts.append(sv.tobytes())
                    names.append(n[: -len(".weight")] + ".scale")
                    scale_n[names[-1]] = sv.size
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for n, off in zip(names, offs):
                if n in plan.tensors:
                    t_ = plan.tensors[n]
                    tens[n] = {
                        "type": t_.type_name,
                        "type_id": t_.type_id,
                        "shape": [int(x) for x in t_.ne],
                        "bytes": t_.expected_bytes(),
                        "offset": off,
                    }
                else:
                    tens[n] = {
                        "type": "F32",
                        "type_id": 0,
                        "shape": [scale_n[n]],
                        "bytes": 4 * scale_n[n],
                        "offset": off,
                    }
            used = sorted({t_.how for t_ in plan.tensors.values()})
            lic = kv.get("general.license", "")
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": plan.ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [
                    {
                        "path": p.name,
                        "size": p.stat().st_size,
                        "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p),
                    }
                    for p in ck.shards
                ],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": LICENSE.get(lic, lic)},
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256(
                        (ck.dir / "config.json").read_bytes()
                    ).hexdigest(),
                    "nvfp4": "NVFP4_PLANES: weight / weight_packed (E2M1 pairs) as stored, then weight_scale (UE4M3 per "
                    "16) in 128-row x 4-group tiles, unchanged; weight_scale_2, or 1 / weight_global_scale "
                    "(FP32, rounded once), as <name>.scale; input_scale / input_global_scale unused",
                    **(
                        {
                            "bf16_to_nvfp4": "BF16 "
                            + ", ".join(
                                n for n, t_ in plan.tensors.items() if t_.form == "FP4Q"
                            )
                            + ": NVFP4_PLANES, tensor scale amax / (6 x 448), per 16 values the UE4M3 scale "
                            "of least squared error among half to four times amax / 6, E2M1 to nearest"
                        }
                        if plan.amax
                        else {}
                    ),
                    **(
                        {
                            "bf16_to_fp8": "BF16 "
                            + ", ".join(plan.row_scale)
                            + ": F8_E4M3 rows, each row's FP32 scale "
                            "its amax / 448 as <name>.scale (F32 [rows]), E4M3 codes to nearest"
                        }
                        if plan.row_scale
                        else {}
                    ),
                    "bf16_projections": "Q8_0 (ggml reference rounding)",
                    "transforms": {k: METHODS[k] for k in used},
                },
            }
            job.bytes(
                "meta",
                json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode(
                    "utf-8"
                ),
            )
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
    print(
        f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}"
    )
