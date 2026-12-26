"""A Dory 2.0 pack (model_type "dory2", the BF16 Hugging Face safetensors checkpoint) for tools/convert/convert.py.
  gguf                every tensor under Basalt's dory2 names, in the checkpoint's order: matrices BF16 bit for bit,
                      norms, biases, A_log, dt_bias, base_alpha_raw F32 and conv1d (squeezed to [channels][4]) F32,
                      widened exactly from BF16
                      with per_tensor_quantization: each matrix as its allocation file names it, NVFP4 (type 40, an
                      F32 `X.scale` after it) or MXFP8 (type 46); blocks made of the checkpoint's bytes, never re-rounded
  tokenizer/*, meta   from config.json (meta.geometry), tokenizer.json, chat_template.jinja or tokenizer_config.json
Shapes come from config.json; a checkpoint whose tensors differ from them is refused.
Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import checkpoint as C  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402
from checkpoint_experts import mxfp8_rows, nvfp4_rows  # noqa: E402

ARCH = "dory2"
LICENSE_NAME = "OpenMDW-1.1"
TYPE_ID = {"F32": 0, "BF16": 30, "NVFP4": 40, "MXFP8": 46}
FORMATS = ("NVFP4", "MXFP8", "BF16")
# bytes an element takes, by safetensors dtype
ITEM_BYTES = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
              "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
BLOCK = {"NVFP4": 64, "MXFP8": 128}     # n_in must be a multiple of this
EMBED = "model.embed_tokens.weight"
ROW_VALUES = 1 << 22                    # values per conversion chunk
KINDS = {"linear_attention": "gdp", "full_attention": "attn", "mlp": "ffn"}
# The checkpoint's pre-tokenizer: pretok_cased without the contraction suffix, one digit per token (\p{N}).
DORY2_SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
               r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
               r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class DoryCheckpoint:
    """Safetensors directory reader: every tensor's file, data offset, dtype, shape and byte count."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        try:
            self.text = json.loads(cfg.read_text(encoding="utf-8"))
        except ValueError as e:
            raise S.ConvertError(f"{cfg}: not JSON ({e})") from None
        if not isinstance(self.text, dict):
            raise S.ConvertError(f"{cfg}: not a JSON object")
        if self.text.get("model_type") != ARCH:
            raise S.ConvertError(f"config.json: model_type {self.text.get('model_type')!r}, expected {ARCH!r}")
        self.files = sorted(self.dir.glob("*.safetensors"))
        if not self.files:
            raise S.ConvertError(f"{self.dir}: no safetensors files")
        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        for p in self.files:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                if k in self.t:
                    raise S.ConvertError(f"{p.name}: duplicate tensor {k}")
                try:
                    a, b = v["data_offsets"]
                    dt, shape = v["dtype"], list(v["shape"])
                except (KeyError, TypeError, ValueError) as e:
                    raise S.ConvertError(f"{p.name}: {k} has a bad header entry ({e})") from None
                if dt not in ITEM_BYTES:
                    raise S.ConvertError(f"{p.name}: {k} has dtype {dt!r}, not a safetensors dtype")
                if not all(type(d) is int and d >= 0 for d in shape):
                    raise S.ConvertError(f"{p.name}: {k} has shape {shape}")
                want = math.prod(shape) * ITEM_BYTES[dt]
                if b - a != want:
                    raise S.ConvertError(f"{p.name}: {k} has {b - a} bytes, its shape {shape} and {dt} need {want}")
                self.t[k] = (p, base + a, dt, shape, b - a)

    def raw(self, name: str) -> np.ndarray:
        p, off, _, _, n = self.t[name]
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def rows(self, name: str, r0: int, r1: int) -> np.ndarray:
        """Rows [r0, r1) of a tensor as bytes, shape [r1 - r0, bytes per row]."""
        p, off, _, shape, n = self.t[name]
        rb = n // shape[0]
        return np.fromfile(p, dtype=np.uint8, count=(r1 - r0) * rb, offset=off + r0 * rb).reshape(r1 - r0, rb)


def allocation(ck: DoryCheckpoint):
    """(formats, file name, sha256) from config.json's per_tensor_quantization, or None for a BF16 checkpoint."""
    q = ck.text.get("per_tensor_quantization")
    if q is None:
        return None
    if not isinstance(q, dict):
        raise S.ConvertError("config.json: per_tensor_quantization: only BF16 or an object with an allocation file is supported")
    v = q.get("version")
    if isinstance(v, bool) or v != 1:
        raise S.ConvertError(f"config.json: per_tensor_quantization version {v!r}, expected 1")
    if q.get("activations") != "bfloat16":
        raise S.ConvertError(f"config.json: per_tensor_quantization activations {q.get('activations')!r}, expected 'bfloat16'")
    name = q.get("allocation")
    if not isinstance(name, str) or name in ("", ".", "..") or "/" in name or "\\" in name:
        raise S.ConvertError("config.json: per_tensor_quantization allocation must be a plain file name in the checkpoint folder")
    path = ck.dir / name
    if not path.is_file():
        raise S.ConvertError(f"{name} not found")
    raw = path.read_bytes()
    try:
        alloc = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise S.ConvertError(f"{name}: not JSON ({e})") from None
    formats = alloc.get("formats") if isinstance(alloc, dict) else None
    if not isinstance(formats, dict):
        raise S.ConvertError(f"{name}: formats is not an object")
    return formats, name, hashlib.sha256(raw).hexdigest()


def check_config(c: dict) -> None:
    if c["hidden_act"] != "relu2":
        raise S.ConvertError(f"config.json: hidden_act {c['hidden_act']!r}, expected 'relu2'")
    if c.get("tie_word_embeddings"):
        raise S.ConvertError("config.json: tie_word_embeddings: the Dory 2.0 head is untied")
    if not c.get("loop_input_mixing"):
        raise S.ConvertError("config.json: loop_input_mixing is off, the model needs it")
    n = c["num_hidden_layers"]
    types = c["layer_types"]
    if len(types) != n:
        raise S.ConvertError(f"config.json: layer_types has {len(types)} entries, num_hidden_layers is {n}")
    for t in sorted(set(types) - set(KINDS)):
        raise S.ConvertError(f"config.json: layer_types {t!r} is not one of {sorted(KINDS)}")
    parts = c["n_input_layers"] + c["n_recurrent_layers"] + c["n_output_layers"]
    if parts != n:
        raise S.ConvertError(f"config.json: input + recurrent + output layers is {parts}, num_hidden_layers is {n}")
    if c["linear_num_value_heads"] % c["linear_num_key_heads"]:
        raise S.ConvertError("config.json: linear_num_value_heads is not divisible by linear_num_key_heads")


def schema(c: dict) -> list[tuple[str, str, str, tuple, tuple]]:
    """(checkpoint name, pack name, pack dtype, checkpoint shape, pack shape) for every tensor the config implies."""
    D, V, F = c["hidden_size"], c["vocab_size"], c["intermediate_size"]
    H, KV, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    Ck = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    Hv = c["linear_num_value_heads"]
    Cv = Hv * c["linear_value_head_dim"]
    nh, K = c["linear_num_householder"], c["linear_conv_kernel_dim"]
    Cc, R = c["loop_conditioning_hidden_size"], c["loop_adapter_rank"]
    out = []

    def add(hf, pack, shape, vec=False, pack_shape=None):
        out.append((hf, pack, "F32" if vec else "BF16", tuple(shape), tuple(pack_shape or shape)))

    add("model.embed_tokens.weight", "token_embd.weight", (V, D))
    add("lm_head.weight", "output.weight", (V, D))
    add("model.norm_f.weight", "output_norm.weight", (D,), vec=True)
    for p in range(c["num_hidden_layers"]):
        b, m = f"blk.{p}.", f"model.layers.{p}."
        add(m + "norm.weight", b + "norm.weight", (D,), vec=True)
        kind = KINDS[c["layer_types"][p]]
        x = m + "mixer."
        if kind == "gdp":
            conv = Ck + nh * Ck + nh * Cv
            add(x + "q_proj.weight", b + "gdp_q.weight", (Ck, D))
            add(x + "k_proj.weight", b + "gdp_k.weight", (nh * Ck, D))
            add(x + "v_proj.weight", b + "gdp_v.weight", (nh * Cv, D))
            add(x + "z_proj.weight", b + "gdp_z.weight", (Cv, D))
            add(x + "a_proj.weight", b + "gdp_a.weight", (Hv, D))
            add(x + "b_proj.weight", b + "gdp_b.weight", (nh * Hv, D))
            add(x + "out_proj.weight", b + "gdp_out.weight", (D, Cv))
            add(x + "conv1d.weight", b + "gdp_conv.weight", (conv, 1, K), vec=True, pack_shape=(conv, K))
            add(x + "A_log", b + "gdp_a_log", (Hv,), vec=True)
            add(x + "dt_bias", b + "gdp_dt", (Hv,), vec=True)
            add(x + "norm.weight", b + "gdp_norm.weight", (Cv,), vec=True)
        elif kind == "attn":
            add(x + "q_proj.weight", b + "attn_q.weight", (H * hd, D))
            add(x + "k_proj.weight", b + "attn_k.weight", (KV * hd, D))
            add(x + "v_proj.weight", b + "attn_v.weight", (KV * hd, D))
            add(x + "o_proj.weight", b + "attn_output.weight", (D, H * hd))
        else:
            add(x + "up_proj.weight", b + "ffn_up.weight", (F, D))
            add(x + "down_proj.weight", b + "ffn_down.weight", (D, F))
        if p >= c["n_input_layers"]:
            x = m + "loop_conditioning."
            for hf, pk, shape in (("gamma_head", "cond_gamma", (D, Cc)), ("beta_head", "cond_beta", (D, Cc)),
                                  ("gate_head", "cond_gate", (D, Cc)), ("adapter_gate", "cond_adapter_gate", (R, Cc))):
                add(x + hf + ".weight", b + pk + ".weight", shape)
                add(x + hf + ".bias", b + pk + ".bias", (shape[0],), vec=True)
            add(x + "up_proj.weight", b + "adapter_up.weight", (D, R))
            add(x + "down_proj.weight", b + "adapter_down.weight", (R, D))
    add("model.loop_conditioner.mlp.0.weight", "cond_mlp_0.weight", (Cc, 2 * Cc))
    add("model.loop_conditioner.mlp.0.bias", "cond_mlp_0.bias", (Cc,), vec=True)
    add("model.loop_conditioner.mlp.2.weight", "cond_mlp_2.weight", (Cc, Cc))
    add("model.loop_conditioner.mlp.2.bias", "cond_mlp_2.bias", (Cc,), vec=True)
    for hf, pk in (("entry_gamma", "loop_entry_gamma"), ("entry_beta", "loop_entry_beta"), ("exit_gate", "loop_exit_gate"),
                   ("input_mix", "loop_input_mix")):
        add(f"model.loop_seam.{hf}.weight", pk + ".weight", (D, Cc))
        add(f"model.loop_seam.{hf}.bias", pk + ".bias", (D,), vec=True)
    add("model.loop_seam.entry_norm.weight", "loop_entry_norm.weight", (D,), vec=True)
    add("model.state_update.proj.weight", "state_update.weight", (D, D))
    add("model.state_update.proj.bias", "state_update.bias", (D,), vec=True)
    add("model.state_update.base_alpha_raw", "state_alpha", (D,), vec=True)
    return out


class Plan:
    """The checkpoint's tensors in pack order; refuses a checkpoint whose names, dtypes or shapes differ from the config
    and, when it is quantized, from its allocation."""

    def __init__(self, ck: DoryCheckpoint):
        self.ck = ck
        try:
            check_config(ck.text)
            self.tensors = schema(ck.text)
            self.alloc = allocation(ck)
        except KeyError as e:
            raise S.ConvertError(f"config.json: missing key {e}") from None
        except (TypeError, ValueError, ZeroDivisionError, AttributeError) as e:
            raise S.ConvertError(f"config.json: {e}") from None
        self.fmt: dict[str, str] = {}                     # quantized matrix -> NVFP4 or MXFP8
        self.expect: dict[str, tuple[str, tuple]] = {}    # checkpoint tensor -> (dtype, shape)
        if self.alloc is None:
            for hf, _, _, shape, _ in self.tensors:
                self.expect[hf] = ("BF16", tuple(shape))
        else:
            self._allocate(self.alloc[0])
        for k in sorted(set(ck.t) - set(self.expect)):
            raise S.ConvertError(f"unexpected tensor {k}")
        for k in sorted(set(self.expect) - set(ck.t)):
            raise S.ConvertError(f"missing tensor {k}")
        for k, (want_dt, want_shape) in self.expect.items():
            _, _, dt, sh, _ = ck.t[k]
            if dt != want_dt:
                raise S.ConvertError(f"{k}: dtype {dt}, expected {want_dt}")
            if tuple(sh) != want_shape:
                raise S.ConvertError(f"{k}: shape {sh}, expected {list(want_shape)}")

    def _allocate(self, formats: dict) -> None:
        """The checkpoint tensors each format needs: every *.weight is named, matrices get NVFP4, MXFP8 or BF16;
        the vectors may be named, as BF16."""
        names = {hf for hf, _, _, _, _ in self.tensors}
        for k in sorted(formats):
            if k not in names:
                raise S.ConvertError(f"allocation names {k}, which is not a tensor of the model")
            if not k.endswith(".weight") and formats[k] != "BF16":
                raise S.ConvertError(f"{k}: format {formats[k]!r}, only matrices are packed")
        for hf, _, _, shape, _ in self.tensors:
            if not hf.endswith(".weight"):
                self.expect[hf] = ("BF16", tuple(shape))
                continue
            if hf not in formats:
                raise S.ConvertError(f"{hf}: not named by the allocation")
            f = formats[hf]
            if f not in FORMATS:
                raise S.ConvertError(f"{hf}: unknown format {f!r}")
            if hf == EMBED and f != "BF16":
                raise S.ConvertError(f"{hf}: format {f}, expected BF16")
            if len(shape) != 2 and f != "BF16":
                raise S.ConvertError(f"{hf}: format {f} is for matrices, shape is {list(shape)}")
            if f == "BF16":
                self.expect[hf] = ("BF16", tuple(shape))
                continue
            out, n_in = shape
            if n_in % BLOCK[f]:
                raise S.ConvertError(f"{hf}: n_in {n_in} is not a multiple of {BLOCK[f]} ({f})")
            self.fmt[hf] = f
            if f == "NVFP4":
                self.expect[hf] = ("U8", (out, n_in // 2))
                self.expect[hf + "_scale"] = ("F8_E4M3", (out, n_in // 16))
                self.expect[hf + "_scale_2"] = ("F32", ())
            else:
                self.expect[hf] = ("F8_E4M3", (out, n_in))
                self.expect[hf + "_scale"] = ("U8", (out, n_in // 32))

    def items(self) -> list[tuple[str, str, list[int], bytes]]:
        """(pack name, pack type, pack shape, bytes) in pack order."""
        out = []
        for hf, pk, dt, shape, pshape in self.tensors:
            f = self.fmt.get(hf)
            if f == "NVFP4":
                out.append((pk, "NVFP4", list(reversed(shape)), self.nvfp4(hf, shape)))
                out.append((pk[:-len(".weight")] + ".scale", "F32", [1], self.scale2(hf)))
            elif f == "MXFP8":
                out.append((pk, "MXFP8", list(reversed(shape)), self.mxfp8(hf, shape)))
            else:
                out.append((pk, dt, list(reversed(pshape or shape)), self.data(hf, dt)))
        return out

    @staticmethod
    def chunks(n_out: int, n_in: int) -> list[tuple[int, int]]:
        step = max(1, ROW_VALUES // n_in)
        return [(r, min(n_out, r + step)) for r in range(0, n_out, step)]

    def nvfp4(self, hf: str, shape: tuple) -> bytes:
        """Type 40 blocks of an NVFP4 matrix: codes and scales moved, never re-rounded; rows in chunks."""
        sc = hf + "_scale"
        parts = []
        for r0, r1 in self.chunks(*shape):
            s = self.ck.rows(sc, r0, r1)
            if (s & 0x80).any():
                raise S.ConvertError(f"{sc}: a scale with its sign bit set")
            if ((s & 0x7F) == 0x7F).any():
                raise S.ConvertError(f"{sc}: a NaN scale")
            parts.append(nvfp4_rows(self.ck.rows(hf, r0, r1), s).tobytes())
        return b"".join(parts)

    def scale2(self, hf: str) -> bytes:
        v = self.ck.raw(hf + "_scale_2").view("<f4")
        if not np.isfinite(v).all():
            raise S.ConvertError(f"{hf}_scale_2 has a non-finite value")
        return v.astype("<f4").tobytes()

    def mxfp8(self, hf: str, shape: tuple) -> bytes:
        """Type 46 blocks of an MXFP8 matrix: codes and exponents moved, never re-rounded; rows in chunks."""
        sc = hf + "_scale"
        parts = []
        for r0, r1 in self.chunks(*shape):
            c = self.ck.rows(hf, r0, r1)
            if ((c & 0x7F) == 0x7F).any():
                raise S.ConvertError(f"{hf}: a NaN code")
            parts.append(mxfp8_rows(c, self.ck.rows(sc, r0, r1)).tobytes())
        return b"".join(parts)

    def data(self, hf: str, dtype: str) -> bytes:
        raw = self.ck.raw(hf)
        if dtype == "BF16":
            return raw.tobytes()
        f32 = S._bf16_to_f32(np.frombuffer(raw, dtype="<u2"))
        if not np.isfinite(f32).all():
            raise S.ConvertError(f"{hf} has a non-finite value")
        return np.ascontiguousarray(f32, dtype="<f4").tobytes()


def model_kv(ck: DoryCheckpoint, name: str) -> dict:
    c = ck.text
    A = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name, "general.license": LICENSE_NAME}
    kv.update({
        A + "block_count": int(c["num_hidden_layers"]),
        A + "context_length": int(c["max_position_embeddings"]),
        A + "embedding_length": int(c["hidden_size"]),
        A + "feed_forward_length": int(c["intermediate_size"]),
        A + "attention.head_count": int(c["num_attention_heads"]),
        A + "attention.head_count_kv": int(c["num_key_value_heads"]),
        A + "attention.key_length": int(c["head_dim"]),
        A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"]),
    })
    kv.update(C.tokenizer_kv(ck, pre_name=ARCH, split=DORY2_SPLIT))
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if a.drafter or a.head:
        die("--drafter and --head go with a qwen35 checkpoint")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = DoryCheckpoint(a.checkpoint)
        plan = Plan(ck)
        name = a.name or "Dory 2.0"
        kv = model_kv(ck, name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            items = plan.items()
            offs = w.add_parts("gguf", [b for *_, b in items], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (pack, dtype, shape, data), off in zip(items, offs):
                tens[pack] = {"type": dtype, "type_id": TYPE_ID[dtype], "shape": shape,
                              "bytes": len(data), "offset": off}
            checkpoint = {
                "dir": pathlib.Path(a.checkpoint).name,
                "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
            }
            geometry = ck.text
            if plan.alloc is None:
                checkpoint["bf16"] = "matrices BF16 as stored; norms, biases, A_log, dt_bias, base_alpha_raw, conv1d F32 (exact)"
            else:
                geometry = dict(ck.text, per_tensor_quantization=True)
                checkpoint.update({
                    "allocation": plan.alloc[1], "allocation_sha256": plan.alloc[2],
                    "matrices": "NVFP4, MXFP8 or BF16 as the allocation names them; norms, biases, A_log, dt_bias, "
                                "base_alpha_raw, conv1d F32 (exact)",
                })
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.files],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": LICENSE_NAME},
                "geometry": geometry,
                "checkpoint": checkpoint,
            }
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
