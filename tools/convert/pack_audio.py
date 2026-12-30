"""Stream a speech tower and its matching CTC adapter into a Basalt audio GGUF."""
from __future__ import annotations

import json
import math
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # serve.engine.acoustic
import audio_pack as A  # noqa: E402
from convert_args import checkpoint_model_type, is_mistral5_checkpoint  # noqa: E402
from qwen4moe_spec import TEXT_TYPES as MODEL_TYPES  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402
from model_sections import ConvertError, read_safetensors_header  # noqa: E402

SHARD = "basalt-audio.safetensors"
PREFIX = "basalt_audio."
TYPE_ID = {"BF16": 30, "F16": 1, "F32": 0}


@dataclass(frozen=True)
class Tensor:
    path: Path
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]

    def chunks(self):
        with self.path.open("rb") as f:
            f.seek(self.offset)
            remaining = self.size
            while remaining:
                buf = f.read(min(remaining, 8 << 20))
                if not buf:
                    raise ValueError(f"{self.path}: truncated while reading tensor")
                yield buf
                remaining -= len(buf)


def tensors(path: Path, prefix: str, target: str, into: dict[str, Tensor]) -> dict:
    header, start = read_safetensors_header(path)
    meta = header.pop("__metadata__", {})
    end = 0
    for key, item in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        lo, hi = item["data_offsets"]
        if type(lo) is not int or type(hi) is not int or lo != end:
            raise ValueError(f"{path}: invalid tensor offset for {key}")
        end = hi
        if not key.startswith(prefix):
            if target == "tower.":  # donor also contains decoder weights
                continue
            raise ValueError(f"{path}: unexpected tensor {key}")
        name = target + key[len(prefix):]
        if name in into:
            raise ValueError(f"{path}: duplicate audio tensor {key}")
        dt, shape = item["dtype"], tuple(item["shape"])
        if (dt not in TYPE_ID or not all(type(d) is int and d > 0 for d in shape)
                or hi - lo != math.prod(shape) * (4 if dt == "F32" else 2)):
            raise ValueError(f"{path}: invalid audio tensor {key}")
        into[name] = Tensor(path, start + lo, hi - lo, dt, shape)
    if end + start != path.stat().st_size:
        raise ValueError(f"{path}: unindexed bytes in safetensors")
    return meta


def glm_tokens(tower: Path, head: Path) -> list[str]:
    from tools.tokenizer import BYTE_TO_UNICODE, UNICODE_TO_BYTE

    # The head's Unicode labels alone collapse distinct UTF-8 fragments to U+FFFD.
    tok = json.loads((tower / "tokenizer.json").read_bytes())
    if not isinstance(tok, dict) or not isinstance(tok["model"], dict) or not isinstance(tok["model"]["vocab"], dict):
        raise TypeError("invalid GLM tokenizer")
    pieces = {idx: piece for piece, idx in tok["model"]["vocab"].items()}
    for token in tok["added_tokens"]:
        content = token["content"]
        if not isinstance(content, str):
            raise TypeError("invalid GLM added token")
        pieces[token["id"]] = "".join(BYTE_TO_UNICODE[b] for b in content.encode())
    if (len(tok["model"]["vocab"]) + len(tok["added_tokens"]) != A.GLM_BLANK
            or set(pieces) != set(range(A.GLM_BLANK))):
        raise ValueError("inconsistent GLM byte vocabulary")
    labels = {}
    with (head / "tokens-phase2.txt").open(encoding="utf-8") as f:
        for line in f:
            label, idx = line.rstrip("\n").rsplit("\t", 1)
            token_id = int(idx)
            if token_id in labels:
                raise ValueError("duplicate GLM CTC label")
            labels[token_id] = json.loads(label)
    if len(labels) != A.GLM_BLANK + 1 or labels.get(A.GLM_BLANK) != "<blank>":
        raise ValueError("invalid GLM CTC labels or blank")
    for i, piece in pieces.items():
        if bytes(UNICODE_TO_BYTE[c] for c in piece).decode("utf-8", "replace") != labels.get(i):
            raise ValueError(f"GLM CTC label {i} disagrees with the donor vocabulary")
    return [pieces[i] for i in range(A.GLM_BLANK)]


@dataclass
class Projector:
    weights: dict[str, Tensor]
    tokens: list[str]
    schema: str = A.SCHEMA

    def __post_init__(self):
        A.check_tokens(self.tokens, self.schema)
        A.check_tensors({k: (v.dtype, v.shape) for k, v in self.weights.items()}, self.schema)

    @classmethod
    def from_donors(cls, tower: Path, head: Path):
        config = {}
        if (head / "config.json").is_file():
            config = json.loads((head / "config.json").read_bytes())
        if not isinstance(config, dict):
            raise TypeError(f"{head}: invalid CTC configuration")
        glm = config.get("encoder_family") == "glm-asr-nano"
        schema = A.GLM if glm else A.SCHEMA
        expected = {"sample_rate": 16000, **A.special_ids(schema), "num_heads": 8}
        if glm:
            expected.update(encoder_dim=1280, vocab_size=A.GLM_BLANK + 1, frame_rate_hz=50,
                            base_encoder="zai-org/GLM-ASR-Nano-2512")
        else:
            expected.update(encoder_family="qwen3-asr", vocab_size=A.UNKNOWN + 1)
        for key, value in expected.items():
            if (glm or key in config) and config.get(key) != value:
                raise ValueError(f"{head}: expected {key}={value} for {schema}")
        weights = {}
        for p in sorted(tower.glob("*.safetensors")):
            tensors(p, "audio_tower." if glm else "thinker.audio_tower.", "tower.", weights)
        if not weights:
            raise ValueError(f"{tower}: no matching audio tower for {schema}")
        tensors(head / "ctc_head.safetensors", "", "head.", weights)
        if glm:
            return cls(weights, glm_tokens(tower, head), schema)
        compact = json.loads((head / "vocab_compact.json").read_bytes())
        if compact["blank_id"] != A.BLANK or compact["unk_id"] != A.UNKNOWN:
            raise ValueError("wrong CTC blank or unknown token id")
        # Store byte-BPE spellings: the host and donor have different vocabularies.
        vocab = json.loads((tower / "vocab.json").read_bytes())
        ids = {i: s for s, i in vocab.items()}
        kept = compact["compact_to_qwen"]
        if (not isinstance(kept, list) or len(ids) != len(vocab)
                or not all(type(i) is int and i in ids for i in kept)):
            raise ValueError("compact CTC IDs do not match the donor vocabulary")
        if "qwen_to_compact" in compact and compact["qwen_to_compact"] != {str(i): j for j, i in enumerate(kept)}:
            raise ValueError("inconsistent compact CTC token maps")
        return cls(weights, [ids[i] for i in kept])

    @classmethod
    def from_checkpoint(cls, folder: Path):
        weights = {}
        meta = tensors(folder / SHARD, PREFIX, "", weights)
        if meta.get("schema") not in (A.SCHEMA, A.GLM):
            raise ValueError(f"{folder}: missing or incompatible {SHARD} metadata")
        return cls(weights, json.loads(meta["tokens"]), meta["schema"])

    @classmethod
    def from_gguf(cls, path: Path):
        g = A.read_projector(path, 0, path.stat().st_size)
        weights = {t.name: Tensor(path, g.data_start + t.offset, t.expected_bytes(), t.type_name, tuple(t.shape[::-1]))
                   for t in g.tensors}
        return cls(weights, g.metadata["basalt_audio.tokens"], g.metadata["basalt_audio.schema"])

    def layout(self, prefix="", offset=0, alignment=32):
        """GGUF metadata and tensor directory; a merged model retains the host's architecture and alignment."""
        w = GGUFWriter()
        if not prefix:
            w.add("general.architecture", "basalt_audio")
        w.add("basalt_audio.schema", self.schema)
        for key, value in A.special_ids(self.schema).items():
            w.add(PREFIX + key, value, "u32")
        w.add("basalt_audio.tokens", self.tokens)
        meta = b"".join(w._kv_bytes(k, *entry) for k, entry in w.metadata.items())
        directory = bytearray()
        for name, t in self.weights.items():
            directory += w._scalar("string", prefix + name)
            directory += struct.pack(f"<I{len(t.shape)}QIQ", len(t.shape), *reversed(t.shape), TYPE_ID[t.dtype], offset)
            offset += t.size + (-t.size % alignment)
        return len(w.metadata), meta, directory

    def header(self) -> bytes:
        count, meta, directory = self.layout()
        data = struct.pack("<4sIQQ", b"GGUF", 3, len(self.weights), count) + meta + directory
        data += bytes(-len(data) % 32)
        if len(data) > A.HEADER_LIMIT:
            raise ValueError("audio GGUF header exceeds the reader's limit")
        return bytes(data)

    def chunks(self, header: bytes, alignment=32):
        yield header
        for t in self.weights.values():
            yield from t.chunks()
            if t.size % alignment:
                yield bytes(-t.size % alignment)

    def write_shard(self, path: Path) -> dict:
        header = {"__metadata__": {"schema": self.schema, "tokens": json.dumps(self.tokens, separators=(",", ":"))}}
        offset = 0
        for name, t in self.weights.items():
            header[PREFIX + name] = {"dtype": t.dtype, "shape": t.shape, "data_offsets": [offset, offset + t.size]}
            offset += t.size
        info = json.dumps(header, separators=(",", ":")).encode()
        info += b" " * (-len(info) % 8)
        with path.open("xb") as f:
            f.write(struct.pack("<Q", len(info)))
            f.write(info)
            for t in self.weights.values():
                f.writelines(t.chunks())
        return {PREFIX + name: path.name for name in self.weights}


def check_checkpoint(path: Path):
    cfg = json.loads((path / "config.json").read_bytes())
    if cfg.get("text_config", cfg).get("model_type", cfg.get("model_type")) not in MODEL_TYPES:
        raise ValueError(f"{path}: expected a Qwen4-Exp language checkpoint")


def resolve(a):
    if getattr(a, "audio", None) is not None:
        return Path(a.audio)
    if getattr(a, "checkpoint", None) and (Path(a.checkpoint) / SHARD).is_file():
        return Path(a.checkpoint)
    return None


def prepare_audio(ap, a) -> None:
    """Validate an explicit projector or detect a patched host before the expensive conversion."""
    path = resolve(a)
    if path is None:
        return
    if not a.out or a.requant_dense_q6k or bool(a.gguf) == bool(a.checkpoint):
        ap.error("--audio needs --out and a language model (--gguf or --checkpoint)")
    if any(getattr(a, key, None) for key in ("splice", "verify", "into", "exl3", "nvfp4")):
        ap.error("--audio needs a --gguf or --checkpoint conversion")
    try:
        if a.checkpoint:
            src = Path(a.checkpoint)
            if checkpoint_model_type(src) == "muse_glimmer" or is_mistral5_checkpoint(src):
                if a.sections_from:
                    ap.error("Mistral 5 and Muse Glimmer take --audio without --sections-from")
            else:
                check_checkpoint(src)
        if path.is_dir():
            Projector.from_checkpoint(path)
            path = path / SHARD
        else:
            A.read_projector(path, 0, path.stat().st_size)
        if Path(a.out).resolve() == path.resolve():
            ap.error("--out would overwrite the audio input")
    except (ValueError, OSError, KeyError, TypeError, ConvertError) as exc:
        ap.error(f"invalid audio input: {exc}")


def add_audio(job, a, base=None, embedded=None) -> list[str]:
    """Prefer explicit input, then a patched checkpoint, otherwise inherit the original section."""
    path = resolve(a)
    name = A.SECTION
    try:
        if path is not None or embedded is not None:
            if embedded is not None or path.is_dir():
                projector = embedded or Projector.from_checkpoint(path)
                header = projector.header()
                size = len(header) + sum(t.size + (-t.size % 32) for t in projector.weights.values())
                job.chunks(name, projector.chunks(header), size=size)
            else:
                size = path.stat().st_size
                A.read_projector(path, 0, size)
                job.file(name, path, 0, size)
            return []
        if base is None or not any(n.startswith("audio/") for n in base.names()):
            return []
        if name not in base.sections:
            raise ValueError(f"{base.path}: incompatible audio; supply a native projector via --audio")
        job.file(name, *base.at(name))
        if not job.dry and job.w.entries[-1][3] != base.sections[name][2]:
            raise ValueError(f"section {name}: SHA-256 mismatch copying from {base.path}")
        return [name]
    except (ValueError, OSError, KeyError, TypeError, ConvertError) as exc:
        raise SystemExit(f"convert: {exc}") from exc
