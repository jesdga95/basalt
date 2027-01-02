"""DeepSeek-V4.1-Flash (GGUF architecture `deepseek41`).

Every tensor is stored as published: the float tensors in `dense`, the quantized non-expert tensors in `gguf`, the routed
experts in `experts`, and the Engram table (`per_layer_token_embd.weight`, rows of 256 IQ4_NL, Q5_K, Q6_K,
MXFP4, MXFP8, Q2_0 or Q4_K values) in a section of its own so it can be read by row with O_DIRECT. There is no hc8 section.
`--mmproj` adds the vision projector GGUF as the `vision/mmproj` section, `--dspark` the DSpark drafter GGUF as
`dspark/gguf` (meta.dspark).
"""
from __future__ import annotations

import os
import re
import struct
from contextlib import nullcontext
from pathlib import Path
from typing import BinaryIO

from . import Arch, gguf_stem, register

ENGRAM_TENSOR = "per_layer_token_embd.weight"
ENGRAM_SECTION = "engram"
ENGRAM_ROW_VALUES = 256
IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8, Q2_0, Q4_K = 20, 13, 14, 39, 43, 42, 12
# the Engram types the engine reads: ggml type -> (values in a block, bytes in a block). Keep in sync with
# engram_block in src/models/deepseek41/engram_rows.hpp. MXFP8 is type 43 as Unsloth's standalone table
# stores it (one E8M0 scale, then 32 E4M3 codes), which is not what the type's GGUF block geometry says
# (one byte per value).
ENGRAM_BLOCKS = {IQ4_NL: (32, 18), Q5_K: (256, 176), Q6_K: (256, 210), MXFP4: (32, 17), MXFP8: (32, 33),
                 Q2_0: (64, 18), Q4_K: (256, 144)}
ENGRAM_TYPES = "IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8, Q2_0 or Q4_K"

# The LICENSE file of the official model repository, with LF line endings.
MIT = """MIT License

Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

P = "deepseek41."
# GGUF keys of the geometry, copied to meta.geometry under the key without the prefix
GEOMETRY_KEYS = (
    "block_count", "context_length", "embedding_length", "attention.head_count", "attention.head_count_kv",
    "attention.key_length", "attention.value_length", "attention.q_lora_rank", "attention.sliding_window",
    "attention.output_group_count", "attention.output_lora_rank", "rope.dimension_count", "rope.freq_base",
    "attention.compress_rope_freq_base", "rope.scaling.factor", "rope.scaling.original_context_length",
    "attention.layer_norm_rms_epsilon",
    "expert_count", "expert_used_count", "expert_shared_count", "expert_feed_forward_length", "expert_gating_func",
    "expert_weights_scale", "expert_weights_norm", "swiglu_clamp_exp", "swiglu_clamp_shexp",
    "attention.indexer.head_count", "attention.indexer.key_length", "attention.indexer.top_k",
    "attention.compress_ratios", "hyper_connection.count", "hyper_connection.sinkhorn_iterations",
    "hyper_connection.epsilon", "embedding_length_out", "hash_layer_count",
)
# the hash and layout constants of the Engram row lookup, copied to meta.engram (the token map stays in gguf_kv)
ENGRAM_KEYS = (
    "ple.layers", "ple.ngram_size", "ple.heads_per_ngram", "ple.layer_multipliers", "ple.head_offsets",
    "ple.head_vocab_sizes", "embedding_length_per_layer_input", "engram.vocab_size", "engram.pad_token_id",
    "engram.compressed_vocab_size",
)


def engram_row_bytes(type_id: int, row_values: int) -> int:
    """Bytes of one Engram row of `type_id` holding `row_values` values; 0 for a type the rows cannot have, and for a
    row that is not whole blocks of it. The engine's own check (src/models/deepseek41/engram_rows.hpp) is the same."""
    block = ENGRAM_BLOCKS.get(type_id)
    if block is None or row_values <= 0 or row_values % block[0]:
        return 0
    return row_values // block[0] * block[1]


class DeepSeek41(Arch):
    name = "deepseek41"
    not_in_dense = frozenset({ENGRAM_TENSOR})
    own_sections = {ENGRAM_TENSOR: ENGRAM_SECTION}
    side_sections = False
    mmproj_only = True
    dspark_ok = True
    projector_type = "deepseek41v"
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 1.0, "general.sampling.top_k": 0}

    def check_drafter(self, base, kv, tensors):
        if base is not None and "dspark/gguf" not in base.sections:
            return
        _check_target(kv, {name: {"type_id": t.type_id, "shape": t.shape, "bytes": t.expected_bytes()}
                           for name, t in tensors.items() if name in SHARED_WEIGHTS})
        if base is not None:
            path, offset, size = base.at("dspark/gguf")
            check_dspark(Path(path), kv, section=(offset, size))

    def license(self, kv):
        lic = {"name": "MIT", "text": MIT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        base = kv.get("general.name") or "DeepSeek-V4.1-Flash"
        stem = gguf_stem(first_gguf)
        rest = stem[len(base):] if stem.startswith(base) else ""
        tail = rest.strip("-_. ") if not rest or rest[0] in "-_. " else ""   # the base must end at a boundary
        return f"{base} {tail}" if tail else base

    def check(self, kv, own):
        from model_sections import ConvertError
        t = own.get(ENGRAM_TENSOR)
        if t is None:
            raise ConvertError(f"the model has no {ENGRAM_TENSOR} (the Engram table)")
        if engram_row_bytes(t.type_id, ENGRAM_ROW_VALUES) == 0 or len(t.shape) != 2 \
                or int(t.shape[0]) != ENGRAM_ROW_VALUES or self.own_section_bytes(ENGRAM_TENSOR, t) is None:
            raise ConvertError(f"{ENGRAM_TENSOR} is {t.type_name} {list(t.shape)}; expected rows of "
                               f"{ENGRAM_ROW_VALUES} {ENGRAM_TYPES} values")
        want = kv.get(P + "embedding_length_per_layer_input")
        if want is not None and int(want) != ENGRAM_ROW_VALUES:
            raise ConvertError(f"embedding_length_per_layer_input is {want}, the Engram rows hold {ENGRAM_ROW_VALUES}")
        sizes = kv.get(P + "ple.head_vocab_sizes")
        if sizes and sum(int(x) for x in sizes) != int(t.shape[1]):
            raise ConvertError(f"the Engram heads hold {sum(int(x) for x in sizes)} rows, the table {int(t.shape[1])}")

    # Tensors whose kernels read raw F32 (type 0) or BF16 (type 30) directly without a quantized matvec path.
    # Keep in sync with validate_tensor_type in src/models/deepseek41/pack.cpp.
    F32_GLOBAL = frozenset({"output_norm.weight"})
    F32_LAYER = frozenset({
        "attn_norm.weight", "ffn_norm.weight", "attn_kv_a_norm.weight", "attn_q_a_norm.weight",
        "attn_compressor_norm.weight", "indexer.k_norm.weight", "attn_sinks.weight", "engram_gate.weight",
        "exp_probs_b.bias", "exp_probs_b_vl.bias",
        "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight",
        "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight",
    })
    F32_OR_BF16_LAYER = frozenset({"ffn_gate_inp.weight"})
    BF16_LAYER = frozenset({
        "attn_compressor_kv.weight", "attn_compressor_gate.weight",
        "indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
    })

    def check_tensors(self, tensors: dict) -> None:
        from model_sections import ConvertError
        for name, t in tensors.items():
            want = None
            ok = True
            if name in self.F32_GLOBAL:
                ok = t.type_id == 0
                want = "F32 (type 0)"
            elif name.startswith("blk."):
                parts = name.split(".", 2)
                if len(parts) == 3 and parts[1].isascii() and parts[1].isdigit():
                    suf = parts[2]
                    if suf in self.F32_LAYER:
                        ok = t.type_id == 0
                        want = "F32 (type 0)"
                    elif suf in self.F32_OR_BF16_LAYER:
                        ok = t.type_id in (0, 30)
                        want = "F32 (type 0) or BF16 (type 30)"
                    elif suf in self.BF16_LAYER:
                        ok = t.type_id == 30
                        want = "BF16 (type 30)"
            if not ok:
                raise ConvertError(f"{name} is {t.type_name} (type {t.type_id}); expected {want}")

    def meta_extra(self, kv, tensors, own):
        t = own[ENGRAM_TENSOR]
        row_bytes = engram_row_bytes(t.type_id, ENGRAM_ROW_VALUES)
        return {
            "arch": self.name,
            "geometry": {k: kv[P + k] for k in GEOMETRY_KEYS if P + k in kv},
            "engram": {"section": ENGRAM_SECTION, "tensor": ENGRAM_TENSOR, "type": t.type_name, "type_id": t.type_id,
                       "rows": int(t.shape[1]), "row_values": ENGRAM_ROW_VALUES, "row_bytes": row_bytes,
                       "bytes": int(t.shape[1]) * row_bytes,
                       **{k: kv[P + k] for k in ENGRAM_KEYS if P + k in kv},
                       "token_map": "gguf_kv:" + P + "engram.token_map"},
            }

    def own_section_bytes(self, name, tensor):
        if name == ENGRAM_TENSOR:
            geom = ENGRAM_BLOCKS.get(tensor.type_id)
            if geom is not None:
                vals, nbytes = geom
                return tensor.elements // vals * nbytes
        # a type the rows cannot have keeps the GGUF geometry, so `check` reports it
        return tensor.expected_bytes()


TOKENS = "tokenizer.ggml.tokens"
SHARED_WEIGHTS = ("token_embd.weight", "output.weight")
DENSE_TYPES = {"Q4_0", "Q5_0", "Q5_1", "Q8_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL",
               "IQ4_XS", "Q2_0", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ1_M", "BF16", "MXFP8"}


def _check_target(kv: dict, tensors: dict) -> None:
    from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES
    from model_sections import ConvertError
    tokens = kv.get(TOKENS)
    if not isinstance(tokens, list) or not tokens or not all(isinstance(t, str) for t in tokens):
        raise ConvertError("invalid or missing DSpark target vocabulary")
    layers = kv.get(P + "block_count")
    if type(layers) is not int or not 0 < layers <= 0x7fffffff:
        raise ConvertError("DSpark target block_count must be a positive integer")
    width = kv.get(P + "embedding_length")
    if type(width) is not int or width != 5120:
        raise ConvertError("DSpark target embedding_length must be 5120")
    for name in SHARED_WEIGHTS:
        t = tensors.get(name) if isinstance(tensors, dict) else None
        shape = t.get("shape") if isinstance(t, dict) else None
        if shape != [width, len(tokens)] or not all(type(d) is int for d in shape):
            raise ConvertError(f"DSpark target {name} must have shape [{width}, {len(tokens)}]")
        kind = t.get("type_id")
        ty = GGML_TYPES.get(kind) if type(kind) is int else None
        supported = {"Q5_K", "Q6_K", "Q8_0", "BF16"} if name == "token_embd.weight" else DENSE_TYPES
        if ty not in supported:
            raise ConvertError(f"unsupported DSpark target type for {name}")
        values, size = BLOCK_GEOMETRY[ty]
        if width % values or type(t.get("bytes")) is not int or t["bytes"] != width // values * size * len(tokens):
            raise ConvertError(f"invalid DSpark target storage length for {name}")


def dspark_target(meta: dict) -> dict:
    """The runtime reads layer count and width from geometry, and the token table from gguf_kv."""
    from model_sections import ConvertError
    kv, geometry = meta.get("gguf_kv"), meta.get("geometry", {})
    if not isinstance(kv, dict):
        raise ConvertError("DSpark target vocabulary is missing")
    if not isinstance(geometry, dict):
        raise ConvertError("invalid DSpark target geometry")
    target = kv.copy()
    for key in ("block_count", "embedding_length"):
        target[P + key] = geometry.get(key)
    _check_target(target, meta.get("tensors"))
    return target


class _UniqueMetadata(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(f"duplicate GGUF metadata key {key}")
        super().__setitem__(key, value)


def _dspark_geometry(t) -> tuple[int, int] | None:
    from gguf_reader import BLOCK_GEOMETRY
    # The C++ GGUF reader also applies its storage checks to unused tensors.
    if t.type_id == 24:
        return (1, 1)
    if 181 <= t.type_id <= 188 and t.shape and 0 < t.shape[0] <= 65536 and t.shape[0] % 16 == 0:
        width = t.shape[0]
        return (width, 2 + width * (t.type_id - 180) // 8)
    if t.type_id in (28, 43):
        return None
    return BLOCK_GEOMETRY.get(t.type_name)


def check_dspark(path: Path, target_kv: dict | None = None, *, stream: BinaryIO | None = None,
                 section: tuple[int, int] | None = None) -> None:
    """Check a standalone or embedded drafter and its payload bounds without reading weights."""
    from gguf_reader import GGUFFile
    from model_sections import ConvertError

    class DSparkGGUF(GGUFFile):
        max_metadata_array = 1 << 24  # Match the runtime GGUF reader.

        def _parse(self, fh):
            # A duplicate key would otherwise select a different value in the runtime reader.
            self.metadata = _UniqueMetadata()
            super()._parse(fh)

    try:
        with (path.open("rb") if stream is None else nullcontext(stream)) as f:
            file_size = os.fstat(f.fileno()).st_size
            offset, size = section if section is not None else (0, file_size)
            if offset < 0 or size < 0 or offset + size > file_size:
                raise ValueError("DSpark section runs beyond the file")
            g = DSparkGGUF(path, stream=f, section=(offset, size))
            available = size - g.data_start
    except (ValueError, KeyError, OSError, struct.error, OverflowError) as e:
        raise ConvertError(f"{path}: {e}") from e
    check_dspark_tensors(g, target_kv, available=available)


def check_dspark_tensors(g, target_kv: dict | None = None, *, available: int | None = None) -> None:
    """Check a drafter header against the runtime, the target and the available payload bytes."""
    from model_sections import ConvertError
    from tiktoken_tokenizer import same_tokens

    # The layout read by src/models/deepseek41/dspark_load.cpp.
    N, FF, STAGES, EXPERTS, USED, BLOCK, MARKOV_RANK = 5120, 2304, 3, 128, 3, 5, 256
    INT_TYPES = {"u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"}
    ROUTED = re.compile(r"blk\.\d+\.ffn_.+_exps\.weight")
    PROJECTIONS = {
        "attn_q_a.weight": (N, 1280),
        "attn_q_b.weight": (1280, 64 * 512),
        "attn_kv.weight": (N, 512),
        "attn_output_a.weight": (4096, 8 * 1024),
        "attn_output_b.weight": (8 * 1024, N),
        "ffn_gate_shexp.weight": (N, FF),
        "ffn_up_shexp.weight": (N, FF),
        "ffn_down_shexp.weight": (FF, N),
    }
    FP32 = {
        "attn_q_a_norm.weight": 1280, "attn_kv_a_norm.weight": 512, "attn_sinks.weight": 64,
        "attn_norm.weight": N, "ffn_norm.weight": N,
        "hc_attn_scale.weight": 3, "hc_attn_base.weight": 24,
        "hc_ffn_scale.weight": 3, "hc_ffn_base.weight": 24, "exp_probs_b.bias": EXPERTS,
    }
    FP32_MATRICES = {
        "hc_attn_fn.weight": [4 * N, 24],
        "hc_ffn_fn.weight": [4 * N, 24],
        "ffn_gate_inp.weight": [N, EXPERTS],
    }
    UINT64_MAX = (1 << 64) - 1
    INT32_MAX = (1 << 31) - 1
    MASK = "tokenizer.ggml.mask_token_id"
    LAYERS = "dflash.target_layers"

    def fail(msg):
        raise ConvertError(f"{g.path}: DSpark {msg}")

    def integer(key):
        if g.meta_types.get(key) not in INT_TYPES:
            fail(f"{key} must be an integer")
        return g.metadata[key]

    if g.metadata.get("general.architecture") != "dflash":
        fail("architecture is not dflash")
    for key, expected in (("block_count", STAGES), ("embedding_length", N), ("expert_count", EXPERTS),
                          ("expert_used_count", USED), ("block_size", BLOCK)):
        if integer(f"dflash.{key}") != expected:
            fail(f"dflash.{key} must be {expected}")
    for key, expected in (("dflash.expert_feed_forward_length", FF), ("dflash.attention.sliding_window", 128),
                          ("dflash.expert_gating_func", 4)):
        if key in g.metadata and integer(key) != expected:
            fail(f"{key} must be {expected}")
    norm = "dflash.expert_weights_norm"
    if norm in g.metadata and (g.meta_types.get(norm) != "bool" or g.metadata[norm] is not True):
        fail(f"{norm} must be the boolean true")
    scale = "dflash.expert_weights_scale"
    if scale in g.metadata and (g.meta_types.get(scale) not in {"f32", "f64"} or g.metadata[scale] != 1.5):
        fail(f"{scale} must be the float 1.5")
    for key in ("dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"):
        if key in g.metadata and (g.meta_types.get(key) not in {"array:f32", "array:f64"} or
                                  g.metadata[key] != [10.0] * STAGES):
            fail(f"{key} must be a float array with {STAGES} entries of 10.0")
    single = "dflash.hyper_connection.single_pass"
    if g.meta_types.get(single) not in INT_TYPES | {"bool"} or g.metadata[single] != 1:
        fail(f"{single} must be true")
    alignment = "general.alignment"
    if alignment in g.metadata and integer(alignment) <= 0 and g.meta_types[alignment].startswith("i"):
        fail("general.alignment must be positive for a signed integer")
    if g.meta_types.get(LAYERS) not in {f"array:{kind}" for kind in INT_TYPES}:
        fail(f"{LAYERS} must be an integer array")
    layers = g.metadata[LAYERS]
    # The C++ GGUF reader retains the first 64 elements of any metadata array.
    if not 0 < len(layers) <= 64 or len(set(layers)) != len(layers) or any(not 0 <= i < INT32_MAX for i in layers):
        fail(f"{LAYERS} must contain distinct nonnegative layer indices")
    mask = integer(MASK)
    if not 0 <= mask < INT32_MAX:
        fail(f"{MASK} is outside the token id range")

    target = target_kv or {}
    for key, expect in {
        "deepseek41.embedding_length": N,
        "deepseek41.dspark.block_size": BLOCK,
        "deepseek41.dspark.expert_count": EXPERTS,
        "deepseek41.dspark.expert_used_count": USED,
        "deepseek41.dspark.markov_rank": MARKOV_RANK,
        "deepseek41.dspark.noise_token_id": mask,
        "deepseek41.dspark.target_layers": layers,
    }.items():
        if key in target:
            value = target[key]
            if isinstance(expect, list):
                matches = isinstance(value, list) and all(type(i) is int for i in value) and value == expect
            else:
                matches = type(value) is int and value == expect
            if not matches:
                fail(f"{key} in the target must match {expect}")
    if "deepseek41.block_count" in target:
        count = target["deepseek41.block_count"]
        if type(count) is not int or count <= max(layers):
            fail(f"{LAYERS} includes a layer outside the target block count")

    truncated = None
    tensors = {}
    spans = []
    for t in g.tensors:
        if t.name in tensors:
            fail(f"duplicate tensor {t.name}")
        tensors[t.name] = t
        geometry = _dspark_geometry(t)
        if not geometry or not 1 <= len(t.shape) <= 4 or 0 in t.shape:
            fail(f"tensor {t.name} has an invalid shape or unsupported storage type {t.type_name}")
        block_elems, block_bytes = geometry
        if t.shape[0] % block_elems:
            fail(f"tensor {t.name} row width {t.shape[0]} is not a multiple of the {block_elems}-value block")
        size = t.elements // block_elems * block_bytes
        if t.elements > UINT64_MAX or size > UINT64_MAX:
            fail(f"tensor {t.name} has an overflowing payload size")
        end = t.offset + size
        if available is not None and end > available:
            truncated = t.name
        spans.append((t.offset, end, t.name))

    def get(name):
        t = tensors.get(name)
        if t is None:
            fail(f"missing tensor {name}")
        return t

    def projection(name, width, rows):
        t = get(name)
        if t.type_name not in DENSE_TYPES:
            fail(f"projection {name} has unsupported type {t.type_name}")
        if t.shape[0] != width or t.elements != width * rows:
            fail(f"projection {name} has shape {t.shape}, expected {width} input values and {rows} rows")

    def fp32(name, elements):
        t = get(name)
        if t.type_name != "F32" or t.elements != elements:
            fail(f"tensor {name} must be F32 with {elements} elements")

    routed = {name for name in tensors if ROUTED.fullmatch(name)}
    for stage in range(STAGES):
        blk = f"blk.{stage}."
        for name, (width, rows) in PROJECTIONS.items():
            projection(blk + name, width, rows)
        for name, elements in FP32.items():
            fp32(blk + name, elements)
        for name, shape in FP32_MATRICES.items():
            t = get(blk + name)
            if t.type_name != "F32" or t.shape != shape:
                fail(f"tensor {t.name} must be F32 with shape {shape}, found {t.type_name} {t.shape}")
        types = set()
        for role, shape in (("gate", [N, FF, EXPERTS]), ("up", [N, FF, EXPERTS]), ("down", [FF, N, EXPERTS])):
            name = blk + f"ffn_{role}_exps.weight"
            t = get(name)
            routed.remove(name)
            if t.shape != shape:
                fail(f"routed tensor {name} has shape {t.shape}, expected {shape}")
            if t.type_name not in ("MXFP4", "IQ2_XXS"):
                fail(f"routed tensor {name} is {t.type_name}, expected MXFP4 or IQ2_XXS")
            types.add(t.type_name)
        if len(types) != 1:
            fail(f"stage {stage} has mixed gate/up/down types, expected all MXFP4 or all IQ2_XXS")
    if routed:
        fail(f"unexpected routed tensor {min(routed)}")

    projection("fc.weight", N * len(layers), N)
    for name in ("enc.output_norm.weight", "output_norm.weight"):
        fp32(name, N)
    fp32("conf_proj.weight", N + MARKOV_RANK)
    m1, m2 = get("markov_w1.weight"), get("markov_w2.weight")
    if (m1.type_name != "BF16" or m2.type_name != "BF16" or len(m1.shape) != 2 or
            m1.shape[0] != MARKOV_RANK or m1.shape != m2.shape or m1.shape[1] > INT32_MAX):
        fail(f"Markov tables must be matching BF16 tensors of rank {MARKOV_RANK} by vocabulary size")
    vocab = m1.shape[1]
    if TOKENS in g.metadata and g.meta_types.get(TOKENS) != "array:string":
        fail("drafter vocabulary must be a string array")
    for label, kv in (("drafter", g.metadata), ("target", target)):
        if TOKENS not in kv:
            continue
        tokens = kv[TOKENS]
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            fail(f"{label} vocabulary must be a string array")
        if len(tokens) != vocab:
            fail(f"Markov vocabulary size {vocab} does not match the {label} vocabulary")
    if TOKENS in g.metadata and TOKENS in target and not same_tokens(g.metadata[TOKENS], target[TOKENS]):
        fail("drafter vocabulary order does not match the target vocabulary")
    if mask >= vocab:
        fail(f"{MASK} is outside the vocabulary of {vocab} tokens")
    if truncated is not None:
        fail(f"tensor {truncated} has a truncated payload or runs beyond the data section")
    spans.sort()
    for (_, end, name), (next_start, _, next_name) in zip(spans, spans[1:]):
        if next_start < end:
            fail(f"tensor {name} overlaps tensor {next_name}")


register(DeepSeek41())
