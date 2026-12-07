"""The converter's sources recognised by themselves (convert.py --source), and the weight-only quantized checkpoints read back
to BF16 so that the --checkpoint path converts them like any other.

  detect(path)       what `path` is: one GGUF (or the parts of a split one, with an mmproj beside it), an Ollama model (its
                     name, like qwen3:8b, or its manifest file), a Hugging Face checkpoint directory (BF16, FP8, NVFP4: read
                     by --checkpoint as it is), an EXL3 directory (--exl3), or a GPTQ, AWQ or MLX checkpoint (read back to
                     BF16 first); an EXL2 checkpoint is recognised and refused with what to use instead.
  dequantize(...)    writes a BF16 checkpoint (model-NNNNN-of-NNNNN.safetensors and its index, the other files copied, the
                     quantization block taken out of config.json) from a GPTQ, AWQ or MLX one.

Formats, as their reference implementations write them:

  GPTQ   qweight int32 [in*bits/32, out], `bits` (2, 4 or 8) per input row packed along the input from bit 0; qzeros int32
         [groups, out*bits/32] packed along the output; scales fp16 [groups, out]; g_idx int32 [in] the group of each input
         (act-order), else input // group_size.  W[k, n] = (q[k, n] - z[g, n]) * s[g, n], with z stored minus one unless
         quantization_config.checkpoint_format is "gptq_v2".
  AWQ    (GEMM)  qweight int32 [in, out/8], 4 bits per output column packed in the order 0 2 4 6 1 3 5 7; qzeros int32
         [groups, out/8] packed the same way; scales fp16 [groups, out].  W[k, n] = (q - z) * s, group = k // group_size.
  MLX    weight uint32 [out, in*bits/32] packed along the input from bit 0 of each little-endian word; scales and biases
         [out, in/group_size]; group_size and bits from config.json's `quantization`, per layer where it names one.
         w = q * scale + bias.  A mixture of experts keeps its experts stacked under
         `switch_mlp` ([experts, out, in]); they are written back one per expert, as `experts.E.*`.

The result is the weights the quantizer chose, rounded to BF16: converting it quantizes them a second time, so a pack made
from a quantized checkpoint is never closer to the original model than that checkpoint was.  Needs numpy.
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import struct

import numpy as np

import model_sections as S

GGUF_MAGIC = b"GGUF"
OLLAMA_MODEL = "application/vnd.ollama.image.model"
OLLAMA_PROJECTOR = "application/vnd.ollama.image.projector"
OLLAMA_ADAPTER = "application/vnd.ollama.image.adapter"
AWQ_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)            # the output column each nibble of an AWQ word holds, nibble i at bit 4 i
SHARD_BYTES = 4 << 30
ROWS_PER_STEP = 1 << 12                         # output rows read back at a time
DTYPE_SIZE = {"BF16": 2, "F16": 2, "F32": 4, "I64": 8, "I32": 4, "U32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1}


# ------------------------------------------------------------------ what a source is
def _is_gguf(p: pathlib.Path) -> bool:
    try:
        with open(p, "rb") as f:
            return f.read(4) == GGUF_MAGIC
    except OSError:
        return False


def _gguf_parts(p: pathlib.Path) -> list[str]:
    """A GGUF and, for a split one (NAME-00001-of-00003.gguf), all its parts in order."""
    m = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", p.name)
    if not m:
        return [str(p)]
    parts = [p.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)]
    missing = [q.name for q in parts if not q.is_file()]
    if missing:
        raise S.ConvertError(f"{p.name} is part of a split GGUF and {', '.join(missing)} is missing")
    return [str(q) for q in parts]


def ollama_models_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("OLLAMA_MODELS") or pathlib.Path.home() / ".ollama" / "models")


def ollama_manifest(name: str, models: pathlib.Path | None = None) -> pathlib.Path:
    """The manifest of an Ollama model named like `qwen3:8b`, `library/qwen3`, or `host/namespace/model:tag`."""
    models = models or ollama_models_dir()
    ref, _, tag = name.partition(":")
    parts = ref.split("/")
    host, ns, model = ("registry.ollama.ai", "library", parts[0]) if len(parts) == 1 else \
                      ("registry.ollama.ai", parts[0], parts[1]) if len(parts) == 2 else (parts[0], parts[1], "/".join(parts[2:]))
    path = models / "manifests" / host / ns / model / (tag or "latest")
    if not path.is_file():
        raise S.ConvertError(f"no Ollama model {name}: {path} is not there (OLLAMA_MODELS points elsewhere?)")
    return path


def ollama_layers(manifest: pathlib.Path) -> dict:
    """The model GGUF and the vision projector of an Ollama manifest, as blob paths."""
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise S.ConvertError(f"{manifest} is not an Ollama manifest ({e})") from None
    root = next((p for p in manifest.parents if p.name == "manifests"), None)
    blobs = (root.parent if root is not None else manifest.parent) / "blobs"      # models/manifests/... -> models/blobs
    out: dict = {"gguf": [], "mmproj": None}
    for layer in data.get("layers") or []:
        kind, digest = layer.get("mediaType"), str(layer.get("digest") or "")
        path = blobs / digest.replace(":", "-")
        if kind == OLLAMA_ADAPTER:
            raise S.ConvertError(f"{manifest.name}: the model carries a LoRA adapter layer, which the converter does not merge")
        if kind not in (OLLAMA_MODEL, OLLAMA_PROJECTOR):
            continue
        if not path.is_file():
            raise S.ConvertError(f"the blob {path} named by {manifest} is missing")
        if not _is_gguf(path):
            raise S.ConvertError(f"{path} is not a GGUF (a safetensors-based Ollama model is not read here)")
        if kind == OLLAMA_MODEL:
            out["gguf"].append(str(path))
        else:
            out["mmproj"] = str(path)
    if not out["gguf"]:
        raise S.ConvertError(f"{manifest} names no model layer")
    return out


def _tensor_names(d: pathlib.Path) -> set[str]:
    names: set[str] = set()
    for p in sorted(d.glob("*.safetensors")):
        head, _ = S.read_safetensors_header(p)
        names.update(k for k in head if k != "__metadata__")
    return names


def detect(path: str) -> dict:
    """{"kind": ..., and the paths that kind needs}: gguf (gguf, mmproj), ollama (gguf, mmproj), checkpoint (dir), exl3 (dir),
    gptq / awq / mlx (dir, config)."""
    p = pathlib.Path(path)
    if p.is_file():
        if _is_gguf(p):
            near = sorted(q for q in p.parent.glob("*mmproj*.gguf") if q != p)
            return {"kind": "gguf", "gguf": _gguf_parts(p), "mmproj": str(near[0]) if len(near) == 1 else None}
        if "manifests" in p.parts:
            return {"kind": "ollama", **ollama_layers(p)}
        raise S.ConvertError(f"{p} is neither a GGUF nor an Ollama manifest")
    if not p.exists():
        if re.fullmatch(r"[\w.\-/]+(:[\w.\-]+)?", path) and not re.match(r"[A-Za-z]:[\\/]", path):
            return {"kind": "ollama", **ollama_layers(ollama_manifest(path))}
        raise S.ConvertError(f"{path} is not a file, a directory or an Ollama model name")
    cfg_path = p / "config.json"
    if not cfg_path.is_file():
        ggufs = sorted(q for q in p.glob("*.gguf") if "mmproj" not in q.name.lower())
        if ggufs:
            first = next((q for q in ggufs if re.search(r"-00001-of-\d{5}\.gguf$", q.name)), ggufs[0])
            if len({re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", q.name) for q in ggufs}) > 1:
                raise S.ConvertError(f"{p} holds several GGUF models: name the one to convert")
            mm = sorted(p.glob("*mmproj*.gguf"))
            return {"kind": "gguf", "gguf": _gguf_parts(first), "mmproj": str(mm[0]) if mm else None}
        raise S.ConvertError(f"{p} has no config.json and no GGUF")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config") or {}
    method = str(qc.get("quant_method") or "").lower()
    names = _tensor_names(p)
    if method == "exl3" or any(n.endswith(".trellis") for n in names):
        return {"kind": "exl3", "dir": str(p)}
    if method == "exl2" or any(n.endswith(".q_scale_max") for n in names):
        raise S.ConvertError(f"{p} is an EXL2 checkpoint: its weights are not read here; convert the original BF16 checkpoint "
                             "(--checkpoint) or an EXL3 one (--exl3)")
    if method == "gptq" or any(n.endswith(".g_idx") for n in names):
        return {"kind": "gptq", "dir": str(p), "config": cfg}
    if method == "awq":
        return {"kind": "awq", "dir": str(p), "config": cfg}
    if isinstance(cfg.get("quantization"), dict) and any(n.endswith(".biases") for n in names):
        return {"kind": "mlx", "dir": str(p), "config": cfg}
    if method in ("compressed-tensors", "bitsandbytes", "hqq", "aqlm", "quanto", "eetq"):
        raise S.ConvertError(f"{p} is quantized with {method}, which the converter does not read; convert the BF16 checkpoint")
    return {"kind": "checkpoint", "dir": str(p)}


# ------------------------------------------------------------------ reading quantized weights back
def _unpack_rows(words: np.ndarray, bits: int, count: int) -> np.ndarray:
    """The `count` values of `bits` bits packed from bit 0 along the last axis of uint32 words (each value inside one word)."""
    per = 32 // bits
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    vals = (words[..., :, None] >> shifts) & np.uint32((1 << bits) - 1)
    return vals.reshape(*words.shape[:-1], -1)[..., :count]


def _unpack_bitstream(words: np.ndarray, bits: int, count: int) -> np.ndarray:
    """The `count` values of `bits` bits in the little-endian bit stream of each row of uint32 words (values may cross words)."""
    b = np.unpackbits(np.ascontiguousarray(words.astype("<u4")).view(np.uint8), axis=-1, bitorder="little")
    b = b[..., :count * bits].reshape(*words.shape[:-1], count, bits).astype(np.uint32)
    return (b << np.arange(bits, dtype=np.uint32)).sum(axis=-1, dtype=np.uint32)


def gptq_rows(qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray, g_idx: np.ndarray | None, bits: int,
              group_size: int, cols: slice, zero_plus_one: bool) -> np.ndarray:
    """Output rows `cols` of a GPTQ layer as float32 [len(cols), in] (the Hugging Face weight layout)."""
    if bits not in (2, 4, 8):
        raise S.ConvertError(f"GPTQ with {bits} bits is not read here (2, 4 or 8)")
    n_in = qweight.shape[0] * 32 // bits
    q = _unpack_rows(np.ascontiguousarray(np.asarray(qweight[:, cols]).T), bits, n_in).astype(np.float32)     # [c, in]
    c0, c1 = cols.start, cols.stop
    per = 32 // bits
    zw = np.asarray(qzeros[:, c0 // per:(c1 + per - 1) // per])
    z = _unpack_rows(zw, bits, zw.shape[1] * per)[:, c0 % per:c0 % per + (c1 - c0)].astype(np.float32)   # [groups, c]
    if zero_plus_one:
        z = z + 1
    s = np.asarray(scales[:, c0:c1], dtype=np.float32)
    g = np.asarray(g_idx, dtype=np.int64) if g_idx is not None else np.arange(n_in) // group_size
    return (q - z.T[:, g]) * s.T[:, g]


def awq_rows(qweight: np.ndarray, qzeros: np.ndarray, scales: np.ndarray, group_size: int, cols: slice) -> np.ndarray:
    """Output rows `cols` (whole groups of 8) of an AWQ GEMM layer as float32 [len(cols), in]."""
    inv = np.argsort(AWQ_ORDER)                                 # output column o of a word is its nibble inv[o]

    def unpack(words):
        words = np.asarray(words)
        nib = _unpack_rows(words, 4, words.shape[-1] * 8).reshape(*words.shape[:-1], words.shape[-1], 8)
        return nib[..., inv].reshape(*words.shape[:-1], -1)
    c0, c1 = cols.start, cols.stop
    q = unpack(qweight[:, c0 // 8:c1 // 8]).astype(np.float32)                     # [in, c]
    z = unpack(qzeros[:, c0 // 8:c1 // 8]).astype(np.float32)                      # [groups, c]
    s = scales[:, c0:c1].astype(np.float32)
    g = np.arange(q.shape[0]) // group_size
    return np.ascontiguousarray(((q - z[g]) * s[g]).T)


def mlx_params(cfg: dict, base: str) -> tuple[int, int]:
    """(group_size, bits) of an MLX matrix: the model's, or the ones its config gives that layer (mlx-lm's mixed quantization)."""
    q = cfg.get("quantization") or {}
    own = q.get(base)
    if isinstance(own, dict):
        return int(own.get("group_size", q.get("group_size", 64))), int(own.get("bits", q.get("bits", 4)))
    return int(q.get("group_size", 64)), int(q.get("bits", 4))


def mlx_rows(weight: np.ndarray, scales: np.ndarray, biases: np.ndarray, rows: slice, group_size: int, bits: int) -> np.ndarray:
    """Rows `rows` of an MLX quantized matrix [out, in] as float32."""
    groups = scales.shape[-1]
    n_in = groups * group_size
    if weight.shape[-1] * 32 != n_in * bits:
        raise S.ConvertError(f"an MLX matrix of {weight.shape[-1]} words does not hold {groups} groups of {group_size} values of {bits} bits")
    w = np.asarray(weight[rows])
    q = _unpack_rows(w, bits, n_in) if 32 % bits == 0 else _unpack_bitstream(w, bits, n_in)
    sc = np.asarray(scales[rows], dtype=np.float32)
    return (q.astype(np.float32).reshape(q.shape[0], groups, group_size) * sc[..., None]
            + np.asarray(biases[rows], dtype=np.float32)[..., None]).reshape(q.shape[0], n_in)


# ------------------------------------------------------------------ the BF16 checkpoint written from it
class _Source:
    """The tensors of the source checkpoint: name -> (path, absolute offset, dtype, shape)."""

    def __init__(self, d: pathlib.Path):
        self.t: dict[str, tuple] = {}
        self.order: list[str] = []
        for p in sorted(d.glob("*.safetensors")):
            head, base = S.read_safetensors_header(p)
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
                self.t[k] = (p, base + v["data_offsets"][0], v["dtype"], list(v["shape"]))
                self.order.append(k)

    def array(self, name: str) -> np.ndarray:
        p, off, dt, shape = self.t[name]
        np_dt = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I64": "<i8", "I32": "<i4", "U32": "<u4", "I16": "<i2", "I8": "i1",
                 "U8": "u1", "BOOL": "u1", "F8_E4M3": "u1"}[dt]
        return np.memmap(p, dtype=np_dt, mode="r", offset=off, shape=tuple(shape) or (1,))


def _bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2")


def _plan(src: _Source, kind: str, cfg: dict) -> list[tuple]:
    """(output name, dtype, shape, writer) for every tensor of the BF16 checkpoint; writer(f) writes its bytes."""
    qc = cfg.get("quantization_config") or {}
    out: list[tuple] = []
    made: dict[str, list] = {}                                  # a quantized matrix's own tensor -> what it becomes, written in its place
    skip: set[str] = set()                                      # the tensors that only serve one of them

    def passthrough(name):
        p, off, dt, shape = src.t[name]
        if dt == "F16":                                          # the --checkpoint path reads BF16 and F32
            def w(f, name=name):
                a = src.array(name)
                for i in range(0, a.shape[0] if a.ndim else 1, ROWS_PER_STEP):
                    f.write(_bf16(np.asarray(a[i:i + ROWS_PER_STEP] if a.ndim else a, dtype=np.float32)).tobytes())
            return (name, "BF16", shape, w)
        n = int(np.prod(shape)) * DTYPE_SIZE[dt] if shape else DTYPE_SIZE[dt]

        def w(f, p=p, off=off, n=n):
            with open(p, "rb") as g:
                g.seek(off)
                left = n
                while left:
                    chunk = g.read(min(left, 64 << 20))
                    f.write(chunk)
                    left -= len(chunk)
        return (name, dt, shape, w)

    def rows_writer(n_out, fn):
        def w(f):
            for r0 in range(0, n_out, ROWS_PER_STEP):
                f.write(_bf16(fn(slice(r0, min(n_out, r0 + ROWS_PER_STEP)))).tobytes())
        return w

    if kind == "gptq":
        bits, gs = int(qc.get("bits", 4)), int(qc.get("group_size", 128))
        plus_one = str(qc.get("checkpoint_format") or "gptq").lower() != "gptq_v2"
        for name in src.order:
            if not name.endswith(".qweight"):
                continue
            base = name[:-len(".qweight")]
            qw, qz, sc = src.array(name), src.array(base + ".qzeros"), src.array(base + ".scales")
            gi = src.array(base + ".g_idx") if base + ".g_idx" in src.t else None
            n_in, n_out = qw.shape[0] * 32 // bits, qw.shape[1]
            g = -1 if gs <= 0 else gs
            fn = (lambda cols, qw=qw, qz=qz, sc=sc, gi=gi, g=g, n_in=n_in:
                  gptq_rows(qw, qz, sc, gi, bits, n_in if g == -1 else g, cols, plus_one))
            made[name] = [(base + ".weight", "BF16", [n_out, n_in], rows_writer(n_out, fn))]
            skip.update({name, base + ".qzeros", base + ".scales", base + ".g_idx"})
    elif kind == "awq":
        version = str(qc.get("version") or "gemm").lower()
        if version != "gemm" or int(qc.get("bits", qc.get("w_bit", 4))) != 4:
            raise S.ConvertError(f"AWQ {version} with {qc.get('bits', qc.get('w_bit'))} bits is not read here (GEMM, 4 bits)")
        gs = int(qc.get("group_size", qc.get("q_group_size", 128)))
        for name in src.order:
            if not name.endswith(".qweight"):
                continue
            base = name[:-len(".qweight")]
            qw, qz, sc = src.array(name), src.array(base + ".qzeros"), src.array(base + ".scales")
            n_in, n_out = qw.shape[0], qw.shape[1] * 8
            step = ROWS_PER_STEP

            def w(f, qw=qw, qz=qz, sc=sc, n_out=n_out, step=step):
                for r0 in range(0, n_out, step):
                    f.write(_bf16(awq_rows(qw, qz, sc, gs, slice(r0, min(n_out, r0 + step)))).tobytes())
            made[name] = [(base + ".weight", "BF16", [n_out, n_in], w)]
            skip.update({name, base + ".qzeros", base + ".scales"})
    elif kind == "mlx":
        for name in src.order:
            if not name.endswith(".weight") or name[:-len(".weight")] + ".biases" not in src.t or src.t[name][2] != "U32":
                continue
            base = name[:-len(".weight")]
            wq, sc, bi = src.array(name), src.array(base + ".scales"), src.array(base + ".biases")
            skip.update({name, base + ".scales", base + ".biases"})
            gs, bits = mlx_params(cfg, base)
            n_in = sc.shape[-1] * gs
            m = re.match(r"(.*)\.switch_mlp\.(\w+)$", base)
            if wq.ndim == 3:                                    # stacked experts: one matrix per expert, under experts.E
                if not m:
                    raise S.ConvertError(f"{name} is a stack of matrices outside switch_mlp")
                for e in range(wq.shape[0]):
                    fn = (lambda rows, e=e, wq=wq, sc=sc, bi=bi, gs=gs, bits=bits: mlx_rows(wq[e], sc[e], bi[e], rows, gs, bits))
                    made.setdefault(name, []).append((f"{m.group(1)}.experts.{e}.{m.group(2)}.weight", "BF16", [wq.shape[1], n_in], rows_writer(wq.shape[1], fn)))
            else:
                fn = (lambda rows, wq=wq, sc=sc, bi=bi, gs=gs, bits=bits: mlx_rows(wq, sc, bi, rows, gs, bits))
                made[name] = [(name, "BF16", [wq.shape[0], n_in], rows_writer(wq.shape[0], fn))]
    else:
        raise S.ConvertError(f"{kind} checkpoints are not read back here")
    for name in src.order:
        if name in made:
            out.extend(made[name])
            continue
        if name in skip:
            continue
        p, off, dt, shape = src.t[name]
        m = re.match(r"(.*)\.switch_mlp\.(\w+)\.(weight|bias)$", name) if kind == "mlx" else None
        if m and len(shape) >= 2:                                # an unquantized expert stack, split the same way
            a = src.array(name)
            for e in range(shape[0]):
                def w(f, a=a, e=e):
                    f.write(_bf16(np.asarray(a[e], dtype=np.float32) if src.t[name][2] != "BF16" else S._bf16_to_f32(np.asarray(a[e]))).tobytes())
                out.append((f"{m.group(1)}.experts.{e}.{m.group(2)}.{m.group(3)}", "BF16", shape[1:], w))
            continue
        out.append(passthrough(name))
    return out


def _size(dt: str, shape: list[int]) -> int:
    return int(np.prod(shape)) * DTYPE_SIZE[dt] if shape else DTYPE_SIZE[dt]


def dequantize(info: dict, out_dir: str, say=print) -> str:
    """Writes the BF16 checkpoint of a GPTQ, AWQ or MLX one into `out_dir` (made, or empty) and returns it."""
    d, out = pathlib.Path(info["dir"]), pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise S.ConvertError(f"{out} is not empty")
    src = _Source(d)
    plan = _plan(src, info["kind"], info["config"])
    shards, cur, size = [], [], 0
    for item in plan:
        n = _size(item[1], item[2])
        if cur and size + n > SHARD_BYTES:
            shards.append(cur)
            cur, size = [], 0
        cur.append(item)
        size += n
    if cur:
        shards.append(cur)
    weight_map = {}
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        head, at = {}, 0
        for name, dt, shape, _ in shard:
            n = _size(dt, shape)
            head[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [at, at + n]}
            at += n
            weight_map[name] = fname
        hb = json.dumps(head).encode("utf-8")
        hb += b" " * (-len(hb) % 8)
        with open(out / fname, "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
            for name, dt, shape, writer in shard:
                start = f.tell()
                writer(f)
                if f.tell() - start != _size(dt, shape):
                    raise S.ConvertError(f"{name}: wrote {f.tell() - start} bytes, its header says {_size(dt, shape)}")
        say(f"  {fname}: {len(shard)} tensors")
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1), encoding="utf-8")
    cfg = dict(info["config"])
    cfg.pop("quantization_config", None)
    cfg.pop("quantization", None)
    cfg["torch_dtype"] = "bfloat16"
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"] = {k: v for k, v in cfg["text_config"].items() if k not in ("quantization_config", "quantization")}
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for p in d.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in ("config.json", "model.safetensors.index.json",
                                                                          "quantize_config.json", "quant_config.json"):
            shutil.copy2(p, out / p.name)
    return str(out)
