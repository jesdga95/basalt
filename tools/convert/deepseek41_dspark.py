"""Header-only preflight for a standalone DeepSeek 4.1 DSpark GGUF."""
from __future__ import annotations

import re
import struct
from pathlib import Path

from convert_job import die
from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo
from tiktoken_tokenizer import same_tokens

# The layout read by src/models/deepseek41/dspark_load.cpp.
N, FF, STAGES, EXPERTS, USED, BLOCK, MARKOV_RANK = 5120, 2304, 3, 128, 3, 5, 256
INT_TYPES = {"u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"}
DENSE_TYPES = {"Q4_0", "Q5_0", "Q5_1", "Q8_0", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_NL",
               "IQ4_XS", "Q2_0", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ3_S", "IQ2_S", "IQ1_M", "BF16", "MXFP8"}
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
TOKENS = "tokenizer.ggml.tokens"
MASK = "tokenizer.ggml.mask_token_id"
LAYERS = "dflash.target_layers"


class _UniqueMetadata(dict):
    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(f"duplicate GGUF metadata key {key}")
        super().__setitem__(key, value)


class _StandaloneGGUF(GGUFFile):
    def _parse(self, fh):
        # A duplicate key would otherwise select a different value in the runtime reader.
        self.metadata = _UniqueMetadata()
        super()._parse(fh)


def _block_geometry(t: TensorInfo) -> tuple[int, int] | None:
    # The C++ GGUF reader also applies its storage checks to unused tensors.
    if t.type_id == 24:
        return (1, 1)
    if 181 <= t.type_id <= 188 and t.shape and 0 < t.shape[0] <= 65536 and t.shape[0] % 16 == 0:
        width = t.shape[0]
        return (width, 2 + width * (t.type_id - 180) // 8)
    if t.type_id in (28, 43):
        return None
    return BLOCK_GEOMETRY.get(t.type_name)


def check_dspark(path: Path, target_kv: dict | None = None) -> None:
    """Check a standalone drafter and its payload bounds without reading weights."""
    if not path.is_file():
        die(f"missing input: {path}")
    try:
        g = _StandaloneGGUF(path)
        available = path.stat().st_size - g.data_start
    except (ValueError, KeyError, OSError, struct.error, OverflowError) as e:
        die(f"{path}: {e}")
    check_dspark_tensors(g, path, target_kv)
    for t in g.tensors:
        block_elems, block_bytes = _block_geometry(t)
        if t.offset + t.elements // block_elems * block_bytes > available:
            die(f"{path}: DSpark tensor {t.name} has a truncated payload or runs beyond the data section")


def check_dspark_tensors(g: GGUFFile, path: Path, target_kv: dict | None = None) -> None:
    """Check runtime metadata and tensor geometry independently of the payload."""
    def fail(msg):
        die(f"{path}: DSpark {msg}")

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
    if ("dflash.expert_feed_forward_length" in g.metadata and integer("dflash.expert_feed_forward_length") != FF):
        fail(f"dflash.expert_feed_forward_length must be {FF}")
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

    tensors = {}
    for t in g.tensors:
        if t.name in tensors:
            fail(f"duplicate tensor {t.name}")
        tensors[t.name] = t
        geometry = _block_geometry(t)
        if not geometry or not 1 <= len(t.shape) <= 4 or 0 in t.shape:
            fail(f"tensor {t.name} has an invalid shape or unsupported storage type {t.type_name}")
        block_elems, block_bytes = geometry
        if t.shape[0] % block_elems:
            fail(f"tensor {t.name} row width {t.shape[0]} is not a multiple of the {block_elems}-value block")
        if t.elements > UINT64_MAX or t.elements // block_elems * block_bytes > UINT64_MAX:
            fail(f"tensor {t.name} has an overflowing payload size")

    def get(name):
        t = tensors.get(name)
        if t is None:
            fail(f"missing tensor {name}")
        return t

    def projection(name, width, rows):
        t = get(name)
        # Standalone fc.weight is supplied pre-quantized.
        if t.type_name not in DENSE_TYPES or (name == "fc.weight" and t.type_name == "BF16"):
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
