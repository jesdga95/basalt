"""NemoChonk GGUF with matching GGUF sidecars or native release components."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import numpy as np

import checkpoint_mistral5 as M
import gguf_rows as R
import model_sections as S
from gguf_reader import GGUFFile

# Native expert rows supported by both grouped products and the CPU pool.
EXPERT_TYPES = {8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39}


def head_major(x, heads, steps):
    """Undo the GGUF update-major permutation of GDP K, V and beta rows."""
    return x.reshape(steps, heads, -1, x.shape[1]).swapaxes(0, 1).reshape(x.shape)


def residual_logits(x, kind, forget):
    """Reconstruct the logits consumed by read_norm and write_streams from folded coefficients."""
    if kind == "retain":
        matrix = x.reshape(3, 3)
        if np.any(matrix != np.diag(np.diag(matrix))) or forget <= 0:
            raise S.ConvertError("expected diagonal residual retention")
        x = 1 - (1 - matrix.diagonal()) / forget
    elif kind == "write":
        x = x / 2
    if not np.isfinite(x).all() or np.any((x < -0.005) | (x > 1.005)):
        raise S.ConvertError(f"invalid residual {kind} coefficients")
    # F16 rounding of the diagonal can put an endpoint just outside [0, 1].
    p = np.clip(x.astype(np.float64), 1e-12, 1 - 1e-12)
    return (np.log(p) - np.log1p(-p)).astype("<f4")


def dense_job(args):
    path, offset, dtype, cols, count, out, heads, steps = args
    x = R.read_f32(path, offset, count * R.row_bytes(dtype, cols), dtype).reshape(count, cols)
    if heads:
        x = head_major(x, heads, steps)
    if out == "BF16":
        return R.f32_to_bf16(x).tobytes()
    return M.mxfp8_scaled(x, None)


class Source:
    def __init__(self, paths, g=None, arch="nemochonk"):
        self.tensors = {}
        self.used = set()
        files = []
        for path in paths:
            try:
                files.append(GGUFFile(path))
            except (ValueError, KeyError, struct.error, OSError) as exc:
                raise S.ConvertError(f"{path}: invalid GGUF header: {exc}") from exc
        S.check_split(files)
        self.kv = files[0].metadata
        if self.kv.get("general.architecture") != arch:
            raise S.ConvertError(f"{paths[0]}: expected {arch}")
        for path, f in zip(paths, files):
            if f.metadata.get("general.architecture", "nemochonk") != arch:
                raise S.ConvertError(f"{path}: expected {arch}")
            end = path.stat().st_size
            previous = f.data_start
            for t in sorted(f.tensors, key=lambda t: t.offset):
                off = f.data_start + t.offset
                n = t.expected_bytes()
                if not n or off < previous or off + n > end or t.name in self.tensors:
                    raise S.ConvertError(f"{path}: invalid, truncated or duplicate tensor {t.name}")
                self.tensors[t.name] = (str(path), off, t)
                previous = off + n

        if g:
            self.validate(g)

    def validate(self, g):
        blocks = re.findall(r"[M*][-E]?", g.pattern)
        self.leave_out_drafter(len(blocks))
        self.block = [i for i, b in enumerate(blocks) for _ in b]
        for key, expected in {
            "block_count": len(blocks), "embedding_length": g.n_embd, "expert_count": g.n_expert,
            "expert_used_count": g.top_k, "moe_latent_size": g.latent, "attention.head_count": g.n_head,
            "attention.head_count_kv": [int("*" in b) for b in blocks],
            "expert_feed_forward_length": [g.ff_exp if "E" in b else 0 for b in blocks],
            "feed_forward_length": [g.ff if "-" in b else 0 for b in blocks],
            "ssm.group_count": g.gdp_heads, "ssm.conv_kernel": g.gdp_conv,
            "hyper_connection.count": 3, "router_bias_space": "score",
        }.items():
            if self.kv.get("nemochonk." + key) != expected:
                raise S.ConvertError(f"nemochonk.{key} disagrees with model geometry")

    def leave_out_drafter(self, blocks):
        """Some GGUFs carry the MTP layer as one more block. The pack takes that layer from the release, so it is left out."""
        extra = self.kv.get("nemochonk.nextn_predict_layers", 0)
        if type(extra) is not int or extra < 0:
            raise S.ConvertError("invalid nemochonk.nextn_predict_layers")
        if not extra or self.kv.get("nemochonk.block_count") != blocks + extra:
            return
        self.kv = {k: v[:blocks] if k.startswith("nemochonk.") and isinstance(v, list) and len(v) == blocks + extra else v
                   for k, v in self.kv.items()}
        self.kv["nemochonk.block_count"] = blocks
        self.kv["nemochonk.nextn_predict_layers"] = 0

        def drafter(name):
            m = re.match(r"blk\.([0-9]{1,10})\.", name)
            return m and blocks <= int(m[1]) < blocks + extra

        self.tensors = {k: v for k, v in self.tensors.items() if not drafter(k)}

    def need(self, name, shape):
        if name not in self.tensors:
            raise S.ConvertError(f"missing GGUF tensor {name}")
        path, off, t = self.tensors[name]
        # GGUF quantizers may retain trailing singleton axes.
        dims = t.shape + [1] * max(0, len(shape) - len(t.shape))
        if dims != list(reversed(shape)) + [1] * (len(dims) - len(shape)):
            raise S.ConvertError(f"{name}: GGUF shape {t.shape}, expected {list(reversed(shape))}")
        self.used.add(name)
        return path, off, t


class Plan(M.Plan):
    """Reuse the release plan for tensor order, shapes and output formats."""

    def __init__(self, ck, g, vision, source, mtp=None, projector=None):
        self.source = source
        self.mtp, self.projector = mtp, projector
        super().__init__(ck, g, vision, "BF16" if projector else "Q8_0")

    def split(self, name):
        if name.startswith("mtp."):
            return f"blk.{len(self.g.mixers)}.", name[4:]
        if not name.startswith("blk."):
            return "", name
        _, layer, key = name.split(".")
        return f"blk.{self.source.block[int(layer)]}.", key

    def f32(self, name, src, shape):
        if name.startswith("v.") and self.projector:
            key = {"v.ln_pre": "v.pre_ln", "v.pre_proj_norm": "mm.input_norm"}.get(
                name, name.replace(".attn_norm", ".ln1").replace(".ffn_norm", ".ln2"))
            path, off, t = self.projector.need(key + ".weight", shape)
            self.add(name, "F32", shape, lambda: M._pread(path, off, t.expected_bytes()), "gguf_f32")
            return
        if name.startswith("v.") or (name.startswith("mtp.") and not self.mtp):
            return super().f32(name, src, shape)
        prefix, key = self.split(name)
        suffix = {
            "gdp_a_log": "ssm_a.weight", "gdp_dt_bias": "ssm_dt.bias", "gdp_norm": "ssm_norm.weight",
            "moe_router_bias": "exp_probs_b.bias", "moe_norm": "ffn_pre_exp_norm.weight",
            "moe_lat_norm": "ffn_routed_norm.weight", "idx_q_norm": "indexer.q_norm.weight",
            "idx_q_norm_b": "indexer.q_norm.bias", "idx_k_norm": "indexer.k_norm.weight",
            "idx_k_norm_b": "indexer.k_norm.bias",
        }.get(key, key + ".weight")
        if name.startswith("mtp.") and key in ("enorm", "hnorm", "norm"):
            suffix = "nextn." + ("shared_head_norm" if key == "norm" else key) + ".weight"
        kind = "read" if key == "readout" else key.split("_")[-1]
        if kind in ("read", "write", "retain"):
            suffix = "hc_" + ("head_read" if key == "readout" else key.replace("retain", "mix")) + ".weight"
        source = self.mtp if name.startswith("mtp.") else self.source
        path, off, t = source.need(prefix + suffix, [3, 3] if kind == "retain" else shape)

        if t.type_name not in R.FLOAT_TYPES:
            raise S.ConvertError(f"{t.name}: expected floating point weights, got {t.type_name}")

        def produce():
            x = R.read_f32(path, off, t.expected_bytes(), t.type_name)
            if kind in ("read", "write", "retain"):
                x = residual_logits(x, kind, self.ck.params["residual"]["wide_residual"]["retention"]["max_forget"])
            if key == "gdp_a_log":
                if not np.all(x < 0):
                    raise S.ConvertError(f"{t.name}: expected negative decay")
                x = np.log(-x)
            return x.astype("<f4").tobytes()
        self.add(name, "F32", shape, produce, "gguf_f32")

    def conv(self, name, srcs, rows, k):
        prefix, _ = self.split(name)
        path, off, t = self.source.need(prefix + "ssm_conv1d.weight", [sum(rows), k])

        if t.type_name not in R.FLOAT_TYPES:
            raise S.ConvertError(f"{t.name}: expected floating point weights, got {t.type_name}")

        def produce():
            x = R.read_f32(path, off, t.expected_bytes(), t.type_name).reshape(-1, k)
            q, key, v = np.split(x, np.cumsum(rows[:-1]))
            return q.tobytes() + b"".join(head_major(a, self.g.gdp_heads, self.g.gdp_n).tobytes() for a in (key, v))
        self.add(name, "F32", [sum(rows), k], produce, "gguf_conv")

    def matrix(self, name, rows, cols, out, pad_to=0):
        prefix, key = self.split(name)
        suffixes = {
            "eh_proj": ("nextn.eh_proj",),
            "gdp_in": ("attn_q", "attn_k", "attn_v", "attn_gate"), "gdp_out": ("attn_output",),
            "gdp_ab": ("ssm_alpha", "ssm_beta"), "attn_qkv": ("attn_q", "attn_k", "attn_v"),
            "attn_out": ("attn_output",), "idx_q": ("indexer.attn_q_b",),
            "idx_kw": ("indexer.attn_k", "indexer.proj"), "moe_router": ("ffn_gate_inp",),
            "moe_lat_down": ("ffn_latent_down",), "moe_lat_up": ("ffn_latent_up",),
            "shexp_up": ("ffn_up_shexp",), "shexp_down": ("ffn_down_shexp",),
        }.get(key, (key,))
        jobs = []
        for suffix, n in zip(suffixes, rows, strict=True):
            source = self.mtp if name.startswith("mtp.") else self.source
            path, off, t = source.need(prefix + suffix + ".weight", [n, cols])
            if t.type_name not in R.FLOAT_TYPES and t.type_name not in R.DEQUANT_TYPES:
                raise S.ConvertError(f"{t.name}: unsupported dense type {t.type_name}")
            stride = R.row_bytes(t.type_name, cols)
            permute = key.startswith("gdp_") and suffix in ("attn_k", "attn_v", "ssm_beta")
            # A job holds complete heads of all updates or a contiguous slice of ordinary rows.
            chunk = n if permute else M.ROWS_PER_JOB
            for start in range(0, n, chunk):
                jobs.append((dense_job, (path, off + start * stride, t.type_name, cols, min(chunk, n - start),
                                         out, self.g.gdp_heads if permute else 0, self.g.gdp_n)))
        pad = -sum(rows) % pad_to if pad_to else 0
        if pad:
            jobs.append((bytes, pad * cols * 2))
        self.add(name, out, [sum(rows) + pad, cols], ("gguf", jobs), "gguf_" + out.lower())

    def mx_jobs(self, spec):
        if spec[0] == "gguf":
            yield from spec[1]
        else:
            yield from super().mx_jobs(spec)

    def mx(self, name, srcs, rows, cols, own=False):
        if name.startswith("mtp.") and not self.mtp:
            return super().mx(name, srcs, rows, cols, own)
        self.matrix(name, rows, cols, "MXFP8")

    def vision_rows(self, name, keys, rows, cols, shape):
        jobs = []
        for key, n in zip(keys, rows, strict=True):
            path, off, t = self.projector.need(key + ".weight", shape if len(keys) == 1 else [n, cols])
            if t.type_name == "BF16":
                jobs.append((M._pread, path, off, t.expected_bytes()))
            else:
                jobs.append((dense_job, (path, off, "F32", cols, n, "BF16", 0, 0)))
        self.add(name, "BF16", shape, ("gguf", jobs), "gguf_bf16")

    def bf16(self, name, src, shape):
        if self.projector and name == "v.patch_embd":
            return self.vision_rows(name, [name], [shape[0]], int(np.prod(shape[1:])), shape)
        if name.startswith("v.") or (name.startswith("mtp.") and not self.mtp):
            return super().bf16(name, src, shape)
        self.matrix(name, [shape[0]], shape[1], "BF16")

    def bf16_cat(self, name, srcs, rows, cols, pad_to=0):
        if self.projector and name.startswith("v."):
            prefix, _, key = name.rpartition(".")
            keys = {"merger": ["mm.patch_merger"], "adapter_in": ["mm.1"], "adapter_out": ["mm.2"],
                    "attn_qkv": [prefix + ".attn_" + x for x in "qkv"],
                    "ffn_gate_up": [prefix + ".ffn_gate", prefix + ".ffn_up"]}.get(key, [name])
            return self.vision_rows(name, keys, rows, cols, [sum(rows), cols])
        if name.startswith("v.") or (name.startswith("mtp.") and not self.mtp):
            return super().bf16_cat(name, srcs, rows, cols, pad_to)
        self.matrix(name, rows, cols, "BF16", pad_to)


class Experts(M.Experts):
    def __init__(self, ck, g, source, mtp=None):
        if mtp:
            self.ck, self.g, self.prefixes = ck, g, []
        else:
            super().__init__(ck, g, mtp_only=True)
        self.layers, self.stored = [], []
        offset = 0
        blocks = [(source, source.block[i]) for i in g.moe]
        if mtp:
            blocks.append((mtp, len(g.mixers)))
        for layer, (src, block) in enumerate(blocks):
            pair, types = [], []
            for role, rows, cols in (("up", g.ff_exp, g.latent), ("down", g.latent, g.ff_exp)):
                name = f"blk.{block}.ffn_{role}_exps.weight"
                path, start, t = src.need(name, [g.n_expert, rows, cols])
                if t.type_id not in EXPERT_TYPES:
                    raise S.ConvertError(f"{name}: unsupported expert type {t.type_name}")
                pair.extend((path, start, rows * R.row_bytes(t.type_name, cols)))
                types.append(t.type_id)
            self.stored.append(pair)
            size = pair[2] + pair[5]
            self.layers.append((layer, *types, offset, size))
            offset += size * g.n_expert
        if g.mtp and not mtp:
            self.layers.append((len(g.moe), M.MXFP4, M.MXFP4, offset, self.blob_bytes))
            offset += self.blob_bytes * g.n_expert
        self.total = offset

    def jobs(self):
        for pair in self.stored:
            for e in range(0, self.g.n_expert, M.EXPERTS_PER_JOB):
                yield R.expert_stored_job, (*pair, e, min(e + M.EXPERTS_PER_JOB, self.g.n_expert))
        yield from super().jobs()


def prepare(paths, directory, vision, name):
    components = [directory / "mtp.safetensors"]
    if vision:
        components.append(directory / "vision.safetensors")
    ck = M.Checkpoint(directory, components if components[0].is_file() else None)
    g = M.Geometry(ck.params)
    if not g.mtp or g.gdp_n != 3 or ck.params["squared_relu_tanh_clamp_scale"] != 16:
        raise S.ConvertError("expected Mistral 5 Nano Preview with three GDP updates and MTP")
    source = Source(paths, g)
    plan = Plan(ck, g, vision, source)
    experts = Experts(ck, g, source)
    name = name or re.sub(r"-00001-of-\d{5}$", "", paths[0].stem)
    kv = M.model_kv(ck, g, name, vision)
    if kv["tokenizer.ggml.tokens"] != source.kv.get("tokenizer.ggml.tokens"):
        raise S.ConvertError("GGUF vocabulary does not match tekken.json")
    kv["general.file_type"] = source.kv.get("general.file_type", experts.layers[0][1])
    ck.files.extend(paths)
    return ck, plan, experts, name, kv


# Nano Preview constants absent from GGUF (params.json and Tekken v15).
NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
TEKKEN_NUM3 = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

def require(kv, expected, prefix=""):
    for key, value in expected.items():
        actual = kv.get(prefix + key)
        if actual != value:
            raise S.ConvertError(f"{prefix}{key}: expected {value!r}, got {actual!r}")


def nano_params(main, mtp, vision):
    require(main.kv, {
        "vocab_size": 262144, "context_length": 1048576, "attention.key_length": 256,
        "attention.value_length": 256, "attention.layer_norm_rms_epsilon": float(np.float32(1e-5)),
        "attention.layer_norm_epsilon": float(np.float32(1e-6)), "attention.indexer.head_count": 4,
        "attention.indexer.key_length": 128, "attention.indexer.top_k": 2048, "expert_shared_count": 1,
        "expert_weights_scale": float(np.float32(3.16)), "expert_weights_norm": True, "expert_gating_func": 2,
        "ssm.state_size": 128, "ssm.inner_size": 1536, "ssm.time_step_rank": 24,
    }, "nemochonk.")
    if not isinstance(main.kv.get("general.file_type"), int):
        raise S.ConvertError("expected general.file_type for the main GGUF")
    if main.kv.get("nemochonk.nextn_predict_layers"):
        raise S.ConvertError("expected the base NemoChonk GGUF, not an MTP file")
    prm = dict(hybrid_layer_pattern=NANO_PATTERN, n_layers=len(NANO_PATTERN), dim=3072, hidden_dim=12288,
               layer_naming_convention="megatron", ffn_type="squared_relu", nope="nope", norm_eps=1e-5,
               n_heads=16, head_dim=256, n_kv_heads=1, vocab_size=262144, max_position_embeddings=1048576,
               squared_relu_tanh_clamp_scale=16,
               moe=dict(shortcut_moe_pos1=True, expert_latent_rms_norm=True, renorm_strategy="NORMALIZED_SIGMOID",
                        router_bias_space="score", num_experts=512, num_experts_per_tok=10, expert_hidden_dim=4096,
                        expert_latent_dim=768, num_shared_experts=1, routed_scale=3.16),
               gdp=dict(output_gate="mamba2", n_qk_heads=24, n_v_heads=24, decay=dict(activation="softplus"),
                        qk_head_dim=128, v_head_dim=64, num_householder=3, conv_kernel_size=4),
               dsa=dict(n_heads=4, head_dim=128, topk=2048, norm_eps=1e-6),
               residual=dict(wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.1))))
    if mtp:
        extra = {"nemochonk.attention.head_count_kv": 1, "nemochonk.expert_feed_forward_length": 4096,
                 "nemochonk.feed_forward_length": 0}
        for key, val in main.kv.items():
            if key.startswith(("nemochonk.", "tokenizer.ggml.")):
                if key in extra:
                    if not isinstance(val, list):
                        raise S.ConvertError(f"expected array for {key}")
                    val = val + [extra[key]]
                elif key == "nemochonk.block_count":
                    val += 1
                elif key == "nemochonk.nextn_predict_layers":
                    continue
                if mtp.kv.get(key) != val:
                    raise S.ConvertError(f"MTP {key} disagrees with main GGUF")
        require(mtp.kv, {"nemochonk.nextn_predict_layers": 1})
        prm["mtp"] = dict(n_layers=1, depth=3)
    if vision:
        require(vision.kv, {"vision.preproc_image_size": 1540, "vision.image_resize_algo": "bicubic_opencv",
                            "vision.image_mean": np.array([0.48145466, 0.4578275, 0.40821073], np.float32).tolist(),
                            "vision.image_std": np.array([0.26862954, 0.26130258, 0.27577711], np.float32).tolist(),
                            "has_vision_encoder": True, "projector_type": "pixtral", "vision.projection_dim": 3072,
                            "vision.image_size": 1540, "vision.patch_size": 14, "vision.embedding_length": 2048,
                            "vision.feed_forward_length": 6144, "vision.block_count": 30, "vision.attention.head_count": 16,
                            "vision.spatial_merge_size": 2, "rope.freq_base": 10000, "use_silu": True,
                            "vision.attention.layer_norm_epsilon": float(np.float32(1e-5))}, "clip.")
        prm["vision_encoder"] = dict(hidden_size=2048, intermediate_size=6144, num_attention_heads=16,
                                     num_hidden_layers=30, patch_size=14, max_image_size=1540, spatial_merge_size=2,
                                     rope_theta=10000, image_token_id=10, image_break_token_id=12, image_end_token_id=13)
    return prm


def nano_tokenizer(kv):
    prefix = "tokenizer.ggml."
    require(kv, dict(model="gpt2", pre="tekken-num3", bos_token_id=1, eos_token_id=2, unknown_token_id=0,
                     padding_token_id=11, add_bos_token=True, add_eos_token=False), prefix)
    # Pin the ordered release vocabulary and GGUF's expanded list of possible splits.
    for key, digest in {
        "tokens": "de3065dacf08207a87705b4aa54b3eca468fc6e2084c3ecb48f8dd492456c0da",
        "merges": "8f5b14c9b08815af9f32b6ecde0aa8d780fb50d71de323d605dc2becdf5446c0",
        "token_type": "06a8c074276767ecd99539c7576c12fce1212a267335b771b72d42339f43156f",
    }.items():
        raw = json.dumps(kv.get(prefix + key), separators=(",", ":")).encode()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise S.ConvertError(f"{prefix}{key}: expected Nano Preview Tekken v15")
    out = {k: v for k, v in kv.items() if k.startswith(prefix) and k != prefix + "scores"}
    out[prefix + "pre"] = M.ARCH
    out[M.ARCH + ".tokenizer.version"] = "v15"
    out[M.ARCH + ".tokenizer.pattern"] = TEKKEN_NUM3
    types = list(out[prefix + "token_type"])
    types[34:36] = [M.C.USER_DEFINED] * 2  # [THINK] and [/THINK]
    out[prefix + "token_type"] = types
    spelled = out[prefix + "tokens"][M.N_SPECIAL:]
    decode = {v: k for k, v in M._bytes_to_unicode().items()}
    _, merges = M.ranked_bpe([bytes(decode[c] for c in word) for word in spelled])
    out[prefix + "merges"] = [f"{spelled[a]} {spelled[b]}" for a, b in merges]
    return out


def check_sidecars(main, mtp, vision, g):
    if mtp:
        for name, (_, _, t) in mtp.tensors.items():
            expected = ("MXFP4" if name.endswith("_exps.weight") else
                        "F32" if len(t.shape) == 1 or name.endswith(("gate_inp.weight", "indexer.proj.weight"))
                        else "Q8_0")
            if t.type_name != expected:
                raise S.ConvertError(f"MTP {name}: expected {expected}, got {t.type_name}")
        # Basalt's MTP uses the target embedding and head. Check the redundant Q8 copies.
        for name in ("token_embd.weight", "output.weight"):
            a, b = [src.need(name, [g.vocab, g.n_embd]) for src in (main, mtp)]
            for row in (1, g.vocab // 2, g.vocab - 1):
                vectors = []
                for path, off, t in (a, b):
                    stride = R.row_bytes(t.type_name, g.n_embd)
                    vectors.append(R.read_f32(path, off + row * stride, stride, t.type_name))
                x, y = vectors
                if not np.dot(x, y) > .9 * np.linalg.norm(x) * np.linalg.norm(y):
                    raise S.ConvertError(f"MTP {name} row {row} does not match the target")
    if vision:
        for name, (_, _, t) in vision.tensors.items():
            expected = "F32" if len(t.shape) == 1 or name in ("mm.patch_merger.weight", "v.patch_embd.weight") else "BF16"
            if t.type_name != expected:
                raise S.ConvertError(f"mmproj {name}: expected {expected}, got {t.type_name}")
        path, off, t = vision.need("v.token_embd.img_break", [g.n_embd])
        brk = R.read_f32(path, off, t.expected_bytes(), t.type_name)
        path, off, t = main.need("token_embd.weight", [g.vocab, g.n_embd])
        stride = R.row_bytes(t.type_name, g.n_embd)
        if not np.array_equal(brk, R.read_f32(path, off + 12 * stride, stride, t.type_name)):
            raise S.ConvertError("mmproj image break embedding does not match main token 12")


def direct(paths, mmproj, drafter, name):
    main = Source(paths)
    vision = Source([Path(mmproj)], arch="clip") if mmproj else None
    mtp = Source([Path(drafter)]) if drafter else None
    files = list(paths) + [Path(p) for p in (mmproj, drafter) if p]
    ck = SimpleNamespace(params=nano_params(main, mtp, vision), files=files,
                         provenance=dict(gguf="NemoChonk Nano Preview", vision=bool(vision), mtp=bool(mtp)))
    g = M.Geometry(ck.params)
    main.validate(g)
    plan = Plan(ck, g, bool(vision), main, mtp, vision)
    experts = Experts(ck, g, main, mtp)
    check_sidecars(main, mtp, vision, g)
    for src in filter(None, (main, vision, mtp)):
        unused = src.tensors.keys() - src.used
        if unused:
            raise S.ConvertError(f"unexpected GGUF tensor {min(unused)}")
    name = name or paths[0].stem
    kv = M.model_kv(ck, g, name, bool(vision), nano_tokenizer(main.kv))
    kv["general.file_type"] = main.kv["general.file_type"]
    return ck, plan, experts, name, kv
