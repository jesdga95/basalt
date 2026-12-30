"""An embedded audio tower and its matching CTC head, in a single GGUF v3 section."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import TYPE_CHECKING

if __package__:
    from .gguf_reader import GGUFFile
    from .model_file import HEADER_BYTES, ModelFile
else:  # tools/convert/convert.py
    from gguf_reader import GGUFFile
    from model_file import HEADER_BYTES, ModelFile

if TYPE_CHECKING:
    import numpy as np

SECTION = "audio/mmproj"
SCHEMA = "qwen3-asr-1.7b-ctc-v1"
GLM = "glm-asr-nano-2512-ctc-v1"
GLM_BLANK = 59263
DTYPES = {"BF16": "<u2", "F32": "<f4", "F16": "<f2"}
BLANK = 72466
UNKNOWN = BLANK + 1
HEADER_LIMIT = 4 << 20


def host_arch(meta: dict) -> str | None:
    """Both architecture fields must agree when present; older packs may only carry one."""
    if not isinstance(meta, dict) or not isinstance(meta.get("gguf_kv", {}), dict):
        return None
    arch = meta.get("gguf_kv", {}).get("general.architecture", meta.get("arch"))
    if arch in ("qwen4exp", "mistral5", "museglimmer") and meta.get("arch", arch) == arch:
        return arch
    return None


def special_ids(schema: str) -> dict[str, int]:
    if schema == SCHEMA:
        return {"blank_id": BLANK, "unk_id": UNKNOWN}
    if schema == GLM:
        return {"blank_id": GLM_BLANK}
    raise ValueError(f"unknown audio schema: {schema!r}")


def check_metadata(metadata: dict) -> str:
    schema = metadata.get("basalt_audio.schema")
    ids = special_ids(schema)
    if ({k.removeprefix("basalt_audio.") for k in metadata if k.startswith("basalt_audio.")} != {"schema", "tokens", *ids}
            or any(metadata["basalt_audio." + key] != value for key, value in ids.items())):
        raise ValueError("invalid embedded audio metadata")
    return schema


def check_tokens(tokens: list[str], schema: str = SCHEMA) -> None:
    count = special_ids(schema)["blank_id"]
    if (not isinstance(tokens, list) or len(tokens) != count
            or not all(isinstance(t, str) and t for t in tokens) or len(set(tokens)) != count):
        raise ValueError(f"invalid {schema} byte-BPE vocabulary")


def check_tensors(tensors: dict, schema: str = SCHEMA) -> None:
    from serve.engine.acoustic import shapes

    expected = shapes(glm=schema == GLM)
    for name, shape in expected.items():
        if name not in tensors:
            raise ValueError(f"missing audio tensor: {name}")
        dtype, dims = tensors[name]
        if dtype not in DTYPES or shape != dims:
            raise ValueError(f"{name}: expected BF16/F16/F32 {shape}, got {dtype} {dims}")
    extra = tensors.keys() - expected.keys()
    if extra:
        raise ValueError(f"unexpected audio tensor: {min(extra)}")


def read_projector(path: Path, offset: int, size: int) -> GGUFFile:
    """Parse only the bounded section header; tensor offsets never escape this GGUF."""
    if offset < 0 or size < 24 or offset + size > path.stat().st_size:
        raise ValueError(f"{path}: invalid audio projector bounds")
    with path.open("rb") as f:
        f.seek(offset)
        header = f.read(min(size, HEADER_LIMIT))
    try:
        g = GGUFFile(path, header=header)
    except (struct.error, KeyError, OverflowError, TypeError) as e:
        raise ValueError(f"{path}: malformed or truncated audio GGUF header") from e
    m = g.metadata
    if m.get("general.architecture") != "basalt_audio" or g.alignment != 32:
        raise ValueError(f"{path}: expected a Basalt audio GGUF")
    schema = check_metadata(m)
    check_tokens(m["basalt_audio.tokens"], schema)
    info = {t.name: (t.type_name, tuple(reversed(t.shape))) for t in g.tensors}
    if len(info) != len(g.tensors):
        raise ValueError(f"{path}: duplicate audio tensor")
    check_tensors(info, schema)
    end = 0
    for t in sorted(g.tensors, key=lambda t: t.offset):
        if t.offset != end:
            raise ValueError(f"{path}: invalid offset for {t.name}")
        end += t.expected_bytes()
        end += -end % g.alignment
    if g.data_start + end != size:
        raise ValueError(f"{path}: wrong audio GGUF length")
    return g


def has_audio(model_path: Path) -> bool:
    return SECTION in ModelFile(str(model_path)).sections


def load_audio(model_path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """Read-only views into one mapping. BF16 stays bit-exact as little-endian uint16."""
    import numpy as np

    model = ModelFile(str(model_path))
    if SECTION not in model.sections:
        raise ValueError(f"{model_path}: no embedded {SECTION}")
    path, offset, size = model.at(SECTION)
    if offset < HEADER_BYTES:
        raise ValueError(f"{model_path}: audio overlaps the pack header")
    g = read_projector(Path(path), offset, size)
    if not model.verify(SECTION):
        raise ValueError(f"{model_path}: {SECTION} SHA-256 mismatch")
    raw = np.memmap(path, mode="r", dtype="u1", offset=offset + g.data_start, shape=(size - g.data_start,))
    weights = {t.name: raw[t.offset:t.offset + t.expected_bytes()].view(DTYPES[t.type_name]).reshape(t.shape[::-1])
               for t in g.tensors}
    return weights, g.metadata["basalt_audio.tokens"]
