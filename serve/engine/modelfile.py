"""Engine settings, tokenizer and vision inputs for a .basalt model file. Nothing is unpacked: the tokenizer is read from
its sections into memory, and the vision programs open the projector inside the file themselves."""
from __future__ import annotations

import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelFile  # noqa: E402
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.engine.flags import flag_value  # noqa: E402

VISION_EXE = "basalt-vision"
# llama.cpp's sampling keys in the GGUF metadata -> the request field each one defaults
GGUF_SAMPLING = {"general.sampling.temp": "temperature", "general.sampling.top_p": "top_p",
                 "general.sampling.top_k": "top_k", "general.sampling.min_p": "min_p",
                 "general.sampling.penalty_repeat": "repetition_penalty",
                 "general.sampling.penalty_last_n": "penalty_last_n"}


def cache_root() -> Path:
    return Path.home() / ".cache" / "basalt"


def cache_dir(mf: ModelFile) -> Path:
    """One cache directory per model, named by the meta section's sha256 prefix."""
    return cache_root() / mf.sections["meta"][2].hex()[:16]


def with_conversation_dir(words: list[str], cdir: Path) -> list[str]:
    """`words` plus the default conversation directory (inside the model cache folder `cdir`) when the disk budget
    is above zero and no directory is named."""
    budget = flag_value(words, "--conversation-cache-disk-mib")
    if budget and budget.isdigit() and int(budget) > 0 and not flag_value(words, "--conversation-cache-dir"):
        return words + ["--conversation-cache-dir", str(cdir / "conversations")]
    return words


def _short(v):
    """A GGUF float32 as the shortest decimal that is the same float32 (0.949999988079071 -> 0.95)."""
    if not isinstance(v, float):
        return v
    bits = struct.pack("<f", v)
    for digits in range(1, 10):
        s = float(f"{v:.{digits}g}")
        if struct.pack("<f", s) == bits:
            return s
    return v


def sampling_defaults(meta: dict) -> dict:
    """The model's sampling defaults: the general.sampling.* keys of meta.gguf_kv, by request field."""
    kv = meta.get("gguf_kv") or {}
    return {field: _short(kv[key]) for key, field in GGUF_SAMPLING.items() if kv.get(key) is not None}


TOKENIZER_SECTIONS = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")


def tokenizer_files(mf: ModelFile) -> dict[str, bytes]:
    """The `tokenizer/*` sections the server reads, by file name (those a pack lacks are absent)."""
    if "tokenizer/vocab.json" not in mf.sections:
        raise ValueError(f"{mf.path}: no tokenizer sections")
    return {n: mf.read("tokenizer/" + n) for n in TOKENIZER_SECTIONS if "tokenizer/" + n in mf.sections}


def vision_config(mf: ModelFile, engine_bin: str, sidecar: bool = True) -> dict:
    """The vision sidecar's config, which names the model file (the sidecar opens `vision/mmproj` inside it);
    ValueError names what is missing."""
    engine = Path(engine_bin).resolve()
    side = engine.parent / (VISION_EXE + engine.suffix)   # with the engine's suffix: basalt-vision.exe on Windows
    if "vision/mmproj" not in mf.sections:
        raise ValueError("this model file has no vision projector (vision/mmproj); drop --vision")
    if sidecar and not side.is_file():
        raise ValueError(f"{side} not found (build the vision sidecar), or drop --vision")
    return {"vision_bin": str(side), "model": os.path.abspath(mf.path)}


@dataclass(frozen=True)
class ModelSpec:
    """One model the server runs. `engine_words` are its engine flags as given. `vision`: a GPU number as a string, "cpu"
    or "dynamic". `gpu`: as --gpu."""
    path: str
    alias: str | None = None
    gpu: object = None
    vision: bool | str = False
    engine_words: tuple[str, ...] = ()


# the model family each supported architecture belongs to; an architecture not listed reads as its leading letters
FAMILIES = {"qwen35": "qwen", "qwen4exp": "qwen", "gemma4": "gemma", "inkling2": "inkling", "deepseek41": "deepseek",
            "ernie55": "ernie", "hy4flash": "hunyuan", "hy_v4_flash": "hunyuan"}


def expert_bytes(layout: str, n_embd: int, n_ff: int) -> tuple[dict[str, int], int, bool]:
    """The bytes of each encoding in a model file's routed experts and the weight values they hold, from its
    `experts.layout` (header `# experts vN: ... (n_expert E, ...)`, then `layer gu_type d_type offset blob_bytes`, from
    v7 also `up_type`; as include/basalt/kernels/cpu/expert_layout.hpp reads it). Each expert holds gate and up
    (`n_ff x n_embd`) and down (`n_embd x n_ff`); bytes past the three matrices (v6+: an NVFP4 blob's 16-byte FP32 scale
    tail) are scales, not weights, and are not counted. The last value is False when anything could not be accounted
    for exactly: a newer layout version, an unknown encoding, a missing geometry or a blob of another size."""
    head = re.search(r"#\s*experts v(\d+)", layout)
    count_m = re.search(r"n_expert (\d+)", layout)
    version, n_expert = (int(head.group(1)) if head else 0), (int(count_m.group(1)) if count_m else 0)
    if not layout.strip():
        return {}, 0, True
    if not (0 < version <= 7) or n_expert <= 0 or n_embd <= 0 or n_ff <= 0:
        return {}, 0, False
    values = n_embd * n_ff                                  # one matrix
    sizes: dict[str, int] = {}
    count = 0
    for line in layout.splitlines():
        words = line.split()
        if line.startswith("#") or not words:
            continue
        if len(words) < 5:
            return {}, 0, False
        gu, d = GGML_TYPES.get(int(words[1])), GGML_TYPES.get(int(words[2]))
        up = GGML_TYPES.get(int(words[5])) if version >= 7 and len(words) > 5 else gu
        if any(t not in BLOCK_GEOMETRY or values % BLOCK_GEOMETRY[t][0] for t in (gu, up, d)):
            return {}, 0, False
        part = {t: values // BLOCK_GEOMETRY[t][0] * BLOCK_GEOMETRY[t][1] for t in {gu, up, d}}
        tail = int(words[4]) - part[gu] - part[up] - part[d]
        if not (tail == 0 or (tail == 16 and version >= 6 and "NVFP4" in (gu, up, d))):
            return {}, 0, False
        for t in (gu, up, d):
            sizes[t] = sizes.get(t, 0) + part[t] * n_expert
        count += 3 * values * n_expert
    return sizes, count, True


def model_facts(meta: dict, expert_layout: str | None = None) -> dict:
    """What a model file says it is, for /v1/models: its architecture and family; its weights' quantization (the
    encoding holding the most bytes of the 2-D and larger tensors and the routed experts, the largest encodings' shares
    and the mean bits per weight value); and its parameters: every weight value, and for a mixture of experts the values
    one token uses (the non-expert weights and its share of the routed experts). An embedding table a token reads one
    row of counts in the total only, unless the model has no output matrix and multiplies by it too. Weight facts are
    omitted when any part of the file could not be accounted for exactly; absent facts are omitted."""
    kv, hf = meta.get("gguf_kv") or {}, meta.get("hf_config") or {}
    arch = meta.get("arch") or kv.get("general.architecture")
    facts: dict = {}
    if isinstance(arch, str) and arch:
        lead = re.match(r"[a-z]+", arch.lower())
        facts["architecture"] = arch
        facts["family"] = FAMILIES.get(arch) or (lead.group(0) if lead else arch)
    pick = lambda *vals: next((v for v in vals if isinstance(v, int) and v > 0), 0)
    sizes: dict[str, int] = {}
    count = every = lookup = 0      # 2-D+ values; all tensor values; of those, tables a token reads one row of
    tensors = meta.get("tensors")
    items = list(tensors.items()) if isinstance(tensors, dict) else list(enumerate(tensors or []))
    tied = not any(str(name) == "output.weight" for name, _ in items)
    for name, t in items:
        if not (isinstance(t, dict) and isinstance(t.get("shape"), list)):
            continue
        n = 1
        for dim in t["shape"]:
            n *= int(dim)
        every += n
        if str(name).endswith("per_layer_token_embd.weight") or (str(name) == "token_embd.weight" and not tied):
            lookup += n
        if len(t["shape"]) >= 2 and isinstance(t.get("type"), str):
            sizes[t["type"]] = sizes.get(t["type"], 0) + int(t.get("bytes") or 0)
            count += n
    experts, expert_count, exact = expert_bytes(expert_layout or "", pick(kv.get(f"{arch}.embedding_length"),
                                                hf.get("hidden_size")),
                                                pick(kv.get(f"{arch}.expert_feed_forward_length"),
                                                     hf.get("moe_intermediate_size")))
    if not exact:
        return facts
    for kind, n in experts.items():
        sizes[kind] = sizes.get(kind, 0) + n
    count += expert_count
    if every + expert_count > 0:
        facts["parameters"] = every + expert_count
        total_experts = pick(kv.get(f"{arch}.expert_count"), hf.get("n_routed_experts"), hf.get("num_experts"))
        used = pick(kv.get(f"{arch}.expert_used_count"), hf.get("num_experts_per_tok"), hf.get("top_k_experts"))
        if expert_count and total_experts and 0 < used <= total_experts:
            facts["active_parameters"] = every - lookup + round(expert_count * used / total_experts)
    total = sum(sizes.values())
    if total > 0:
        mix = sorted(sizes.items(), key=lambda kv_: -kv_[1])
        facts["quantization"] = mix[0][0]
        facts["quantization_mix"] = {k: round(v / total, 3) for k, v in mix[:4]}
        if count > 0:
            facts["bits_per_weight"] = round(8 * total / count, 2)
    return facts


def model_config(spec: ModelSpec, engine_bin: str) -> dict:
    """The engine settings a model implies; its `engine_words` follow its arguments as given (the engine's parser lets
    a later flag win), its `vision` adds the sidecar or, "dynamic", the in-engine encoder (ValueError if it cannot be
    set up)."""
    path, vision = spec.path, spec.vision
    mf = ModelFile(path)
    meta = json.loads(mf.read("meta"))
    path = os.path.abspath(path)
    cdir = cache_dir(mf)
    words = with_conversation_dir(list(spec.engine_words), cdir)
    args = ["--model", path]   # settings come from the engine defaults and the server
    args += words
    cdir.mkdir(parents=True, exist_ok=True)
    cfg = {"engine_bin": os.path.abspath(engine_bin), "args": args, "model_name": spec.alias or meta.get("name") or "basalt",
           "sampling": sampling_defaults(meta),
           "arch": (meta.get("gguf_kv") or {}).get("general.architecture"), "log": str(cdir / "engine.log"),
           "tokenizer": tokenizer_files(mf), "facts": model_facts(meta, mf.read("experts.layout").decode("utf-8", "replace")
                                  if "experts.layout" in mf.sections else None)}
    if vision and dialect_for(cfg["arch"]).in_engine_vision:
        if vision != "dynamic":
            raise ValueError(f"this model's images are encoded in the engine: --vision dynamic, not {vision}")
        if "vision/mmproj" not in mf.sections:
            raise ValueError("this model file has no vision projector (vision/mmproj); drop --vision")
        args.append("--vision")
        cfg["vision"] = {"mode": "dynamic", "gpu": True}
        return cfg
    v = vision_config(mf, engine_bin, sidecar=vision != "dynamic") if vision else None
    if v:
        v["mode"] = vision
        v["gpu"] = vision != "cpu"
        cfg["vision"] = v
        # dynamic: the engine encodes, opening the projector inside the model file itself; else the sidecar's
        # embeddings come in with each image
        if vision == "dynamic" and "--vision" not in args:
            args.append("--vision")
        elif vision != "dynamic" and "--vision-external" not in args:
            args.append("--vision-external")
    return cfg
