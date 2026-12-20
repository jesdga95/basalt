"""A hyv3 pack (Tencent Hy-MT3, `model_type: hy_v3`: grouped-query attention with per-head q/k norms, a dense first layer,
then mixture-of-experts layers with a sigmoid router and one shared expert) straight from its BF16 safetensors
checkpoint, for tools/convert/convert.py.

  experts             each routed expert of the MoE layers as [gate | up | down] in ggml Q8_0 rows (type 8), rounded once
                      from BF16; no padding and no tail (a Q8_0 blob is whole 34-byte blocks and a multiple of 16 bytes)
  experts.layout      one `layer 8 8 offset blob_bytes` line per MoE layer
  gguf                every other tensor under the GGUF names llama.cpp gives hy_v3: the projections rounded once to
                      Q8_0, the embedding BF16, the norms, the router and its correction bias as F32
  tokenizer/*, meta   from config.json, tokenizer.json, tokenizer_config.json, the chat template and README.md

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

import numpy as np

import checkpoint as C
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "hyv3"
GGUF_ARCH = "hy_v3"
Q8_0 = 8
TYPE_ID = {"F32": 0, "Q8_0": 8, "BF16": 30}
EXPERTS_PER_JOB = 4
ROWS_PER_JOB = 1 << 22
PRE_NAME = "hunyuan-dense"      # llama.cpp's pre-tokenizer name for this split


class Checkpoint:
    """The safetensors shards of a hy_v3 checkpoint and its config."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        cfg = self.dir / "config.json"
        if not cfg.is_file():
            raise S.ConvertError(f"{cfg} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config
        if self.config.get("model_type") != "hy_v3":
            raise S.ConvertError(f"config.json: model_type {self.config.get('model_type')!r}, expected 'hy_v3'")
        self.shards = sorted(self.dir.glob("*.safetensors"))
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no .safetensors shards")
        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        self.order: list[str] = []
        for p in self.shards:
            head, base = S.read_safetensors_header(p)
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
                a, b = v["data_offsets"]
                self.t[k] = (p, base + a, v["dtype"], list(v["shape"]), b - a)
                self.order.append(k)

    def entry(self, name: str):
        if name not in self.t:
            raise S.ConvertError(f"missing tensor {name}")
        return self.t[name]

    def raw(self, name: str) -> np.ndarray:
        p, off, _, _, n = self.entry(name)
        return np.fromfile(p, dtype=np.uint8, count=n, offset=off)

    def values(self, name: str) -> np.ndarray:
        """A BF16 or F32 tensor as float32."""
        _, _, dt, shape, _ = self.entry(name)
        raw = self.raw(name)
        if dt == "F32":
            return raw.view("<f4").reshape(shape).astype(np.float32)
        if dt == "BF16":
            return S._bf16_to_f32(raw.view("<u2")).reshape(shape)
        raise S.ConvertError(f"{name}: expected F32 or BF16, got {dt}")


def _req(d: dict, key: str):
    if not isinstance(d, dict) or d.get(key) is None:
        raise S.ConvertError(f"config: missing required key {key!r}")
    return d[key]


def kinds_of(tx: dict) -> str:
    """One letter a layer: D dense MLP, E mixture of experts."""
    n = int(_req(tx, "num_hidden_layers"))
    first = int(tx.get("first_k_dense_replace", 1))
    return "D" * min(first, n) + "E" * max(n - first, 0)


# checkpoint name after `model.layers.N.` -> (GGUF name after `blk.N.`, form)
LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "F32"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8_0"),
    "self_attn.k_proj.weight": ("attn_k.weight", "Q8_0"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8_0"),
    "self_attn.o_proj.weight": ("attn_output.weight", "Q8_0"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"),
    "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8_0"),
    "mlp.up_proj.weight": ("ffn_up.weight", "Q8_0"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8_0"),
    "mlp.router.gate.weight": ("ffn_gate_inp.weight", "F32"),
    "mlp.expert_bias": ("exp_probs_b.bias", "F32"),
    "mlp.shared_mlp.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8_0"),
    "mlp.shared_mlp.up_proj.weight": ("ffn_up_shexp.weight", "Q8_0"),
    "mlp.shared_mlp.down_proj.weight": ("ffn_down_shexp.weight", "Q8_0"),
}
GLOBAL = {
    "model.embed_tokens.weight": ("token_embd.weight", "BF16"),
    "model.norm.weight": ("output_norm.weight", "F32"),
    "lm_head.weight": ("output.weight", "Q8_0"),
}
EXPERT_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")


class Tensor:
    def __init__(self, name: str, type_name: str, ne: list[int], how: str, src):
        self.name, self.type_name, self.ne, self.how, self.src = name, type_name, ne, how, src
        self.type_id = TYPE_ID[type_name]

    def expected_bytes(self) -> int:
        n = int(np.prod(self.ne))
        return {"F32": 4 * n, "BF16": 2 * n, "Q8_0": n // 32 * 34}[self.type_name]


class Plan:
    """Every non-expert `gguf` tensor of the pack."""

    def __init__(self, ck: Checkpoint):
        self.ck = ck
        self.kinds = kinds_of(ck.text)
        self.tensors: dict[str, Tensor] = {}
        unknown = []
        for k in ck.order:
            if EXPERT_RE.match(k):
                continue
            if k in GLOBAL:
                self._add(GLOBAL[k][0], GLOBAL[k][1], k)
                continue
            m = re.match(r"model\.layers\.(\d+)\.(.+)$", k)
            if not m or m.group(2) not in LAYER:
                unknown.append(k)
                continue
            gname, form = LAYER[m.group(2)]
            self._add(f"blk.{m.group(1)}.{gname}", form, k)
        if unknown:
            raise S.ConvertError(f"{len(unknown)} tensors this converter does not know: " + ", ".join(unknown[:6]))
        self._check()

    def _add(self, name: str, form: str, src: str):
        _, _, dt, shape, _ = self.ck.entry(src)
        if form == "Q8_0":
            if dt != "BF16" or len(shape) != 2 or shape[1] % 32:
                raise S.ConvertError(f"{src}: {dt} {shape} is not BF16 rows of whole Q8_0 blocks")
            self.tensors[name] = Tensor(name, "Q8_0", [shape[1], shape[0]], "q8", src)
        elif form == "BF16":
            if dt != "BF16":
                raise S.ConvertError(f"{src}: expected BF16, got {dt}")
            self.tensors[name] = Tensor(name, "BF16", list(reversed(shape)), "bf16", src)
        else:
            self.tensors[name] = Tensor(name, "F32", list(reversed(shape)), "f32", src)

    def _check(self):
        need = ["token_embd.weight", "output_norm.weight", "output.weight"]
        for l, k in enumerate(self.kinds):
            need += [f"blk.{l}.{s}" for s in ("attn_norm.weight", "ffn_norm.weight", "attn_q.weight", "attn_k.weight",
                                              "attn_v.weight", "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight")]
            if k == "D":
                need += [f"blk.{l}.{s}" for s in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight")]
            else:
                need += [f"blk.{l}.{s}" for s in ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_shexp.weight",
                                                  "ffn_up_shexp.weight", "ffn_down_shexp.weight")]
        missing = [n for n in need if n not in self.tensors]
        if missing:
            raise S.ConvertError(f"the checkpoint lacks {len(missing)} tensors the pack needs: " + ", ".join(missing[:8]))

    def float_bytes(self, name: str) -> bytes:
        t = self.tensors[name]
        if t.how == "bf16":
            return self.ck.raw(t.src).tobytes()
        x = np.ascontiguousarray(self.ck.values(t.src).astype(np.float32).reshape(-1), dtype="<f4")
        if not np.isfinite(x).all():
            raise S.ConvertError(f"{name} has a non-finite value")
        return x.tobytes()

    def chunks(self, name: str, pool, depth: int = 16):
        t = self.tensors[name]
        p, off, _, (rows, cols), _ = self.ck.entry(t.src)
        step = max(32, ROWS_PER_JOB // cols)
        jobs = (("q8", str(p), off, cols, r0, min(step, rows - r0)) for r0 in range(0, rows, step))
        for b in S.bounded_imap(pool, _job, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b


# ------------------------------------------------------------------ experts
class Experts:
    """The `experts` section: per MoE layer, n_experts blobs [gate | up | down] in Q8_0 rows."""

    def __init__(self, ck: Checkpoint, kinds: str):
        tx = ck.text
        self.ck = ck
        self.n_expert = int(_req(tx, "num_experts"))
        self.ff = int(_req(tx, "moe_intermediate_size"))
        self.width = int(_req(tx, "hidden_size"))
        if self.width % 256 or self.ff % 32 or (self.ff * self.width) % 256:
            raise S.ConvertError(f"experts of {self.width} x {self.ff} are not whole blocks of the grouped kernels")
        self.blob = 3 * self.ff * (self.width // 32) * 34
        if self.blob % 16:
            raise S.ConvertError(f"an expert blob of {self.blob} bytes is not a multiple of 16")
        self.layers, offset = [], 0
        for l, k in enumerate(kinds):
            if k != "E":
                continue
            self.layers.append((l, offset))
            offset += self.blob * self.n_expert
        self.total = offset

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.n_expert}, total {self.total}); "
                f"a blob is [gate | up | down] in Q8_0 rows\n")
        return (head + "".join(f"{l} {Q8_0} {Q8_0} {off} {self.blob}\n" for l, off in self.layers)).encode()

    def _spec(self, l: int, e: int):
        out = []
        for role, rows, cols in (("gate", self.ff, self.width), ("up", self.ff, self.width), ("down", self.width, self.ff)):
            n = f"model.layers.{l}.mlp.experts.{e}.{role}_proj.weight"
            p, off, dt, shape, nb = self.ck.entry(n)
            if dt != "BF16" or shape != [rows, cols]:
                raise S.ConvertError(f"{n}: {dt} {shape}, expected BF16 {[rows, cols]}")
            out.append((str(p), off, nb, rows, cols))
        return out

    def chunks(self, pool, depth: int = 8):
        def jobs():
            for l, _ in self.layers:
                for e0 in range(0, self.n_expert, EXPERTS_PER_JOB):
                    yield ("experts", [(l, e, self._spec(l, e)) for e in range(e0, min(self.n_expert, e0 + EXPERTS_PER_JOB))])
        for b in S.bounded_imap(pool, _job, jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


def _job(args):
    kind = args[0]
    if kind == "q8":
        _, path, off, cols, r0, n = args
        u = np.fromfile(path, dtype="<u2", count=n * cols, offset=off + 2 * r0 * cols)
        v = S._bf16_to_f32(u).reshape(n, cols)
        if not np.isfinite(v).all():
            return f"rows {r0}..{r0 + n}: a non-finite value"
        return S.q8_0(v.reshape(-1))
    if kind == "experts":
        out = []
        for l, e, spec in args[1]:
            parts = []
            for path, off, nb, rows, cols in spec:
                x = S._bf16_to_f32(np.fromfile(path, dtype="<u2", count=nb // 2, offset=off)).reshape(rows, cols)
                if not np.isfinite(x).all():
                    return f"layer {l} expert {e}: a non-finite value"
                parts.append(S.q8_0(x.reshape(-1)))
            out.append(b"".join(parts))
        return b"".join(out)
    return f"unknown job {kind}"


# ------------------------------------------------------------------ metadata
def tokenizer_kv(ck: Checkpoint) -> dict:
    """The byte-level BPE vocabulary in GGUF keys, with llama.cpp's pre-tokenizer name for this split."""
    d = ck.dir
    tj = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    model = tj.get("model", {})
    if model.get("type") != "BPE":
        raise S.ConvertError(f"tokenizer.json: a {model.get('type')} model; expected BPE")
    n_vocab = int(_req(ck.text, "vocab_size"))
    rev = {int(i): t for t, i in model["vocab"].items()}
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    for i, a in added.items():
        rev[i] = a["content"]
    tokens, types = [], []
    for i in range(n_vocab):
        if i not in rev:
            tokens.append(f"[PAD{i}]")
            types.append(C.UNUSED)
            continue
        tokens.append(rev[i])
        types.append((C.CONTROL if added[i].get("special") else C.USER_DEFINED) if i in added else C.NORMAL)
    ids = {t: i for i, t in enumerate(tokens)}

    def tok(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return ids.get(v) if v else None

    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": PRE_NAME, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types,
          "tokenizer.ggml.merges": [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]}
    for k, v in (("bos", tok("bos_token")), ("eos", tok("eos_token")), ("padding", tok("pad_token"))):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tmpl = d / "chat_template.jinja"
    if tmpl.is_file():
        kv["tokenizer.chat_template"] = tmpl.read_text(encoding="utf-8")
    elif isinstance(tcfg.get("chat_template"), str):
        kv["tokenizer.chat_template"] = tcfg["chat_template"]
    return kv


def model_kv(ck: Checkpoint, name: str, kinds: str) -> dict:
    tx = ck.text
    P = GGUF_ARCH + "."
    d = ck.dir
    card = C.front_matter(d / "README.md")
    kv = {"general.architecture": GGUF_ARCH, "general.type": "model", "general.name": name}
    if card.get("license_name") or card.get("license"):
        kv["general.license.name"] = card.get("license_name") or card.get("license")
    head = int(_req(tx, "head_dim"))
    kv.update({
        P + "block_count": len(kinds),
        P + "context_length": int(_req(tx, "max_position_embeddings")),
        P + "embedding_length": int(_req(tx, "hidden_size")),
        P + "feed_forward_length": int(_req(tx, "intermediate_size")),
        P + "attention.head_count": int(_req(tx, "num_attention_heads")),
        P + "attention.head_count_kv": int(_req(tx, "num_key_value_heads")),
        P + "rope.freq_base": C.f32(_req(tx, "rope_theta")),
        P + "rope.dimension_count": head,
        P + "attention.layer_norm_rms_epsilon": C.f32(_req(tx, "rms_norm_eps")),
        P + "attention.key_length": head,
        P + "attention.value_length": head,
        P + "vocab_size": int(_req(tx, "vocab_size")),
        P + "leading_dense_block_count": kinds.count("D"),
        P + "expert_count": int(_req(tx, "num_experts")),
        P + "expert_used_count": int(_req(tx, "num_experts_per_tok")),
        P + "expert_shared_count": int(_req(tx, "num_shared_experts")),
        P + "expert_feed_forward_length": int(_req(tx, "moe_intermediate_size")),
        P + "expert_shared_feed_forward_length": int(_req(tx, "moe_intermediate_size")) * int(_req(tx, "num_shared_experts")),
        P + "expert_weights_norm": bool(tx.get("route_norm", True)),
        P + "expert_weights_scale": C.f32(_req(tx, "router_scaling_factor")),
        P + "expert_gating_func": 2 if tx.get("moe_router_use_sigmoid", True) else 1,
        "general.file_type": Q8_0,
        "general.quantization_version": 2,
    })
    kv.update(tokenizer_kv(ck))
    return kv


METHODS = {
    "q8": "BF16 -> float32 -> Q8_0 (ggml reference rounding)",
    "bf16": "BF16 as stored",
    "f32": "BF16 or F32 widened to F32",
}


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        plan = Plan(ck)
        kinds = plan.kinds
        experts = Experts(ck, kinds) if "E" in kinds else None
        name = a.name or ck.dir.name
        kv = model_kv(ck, name, kinds)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            if experts is not None:
                job.chunks("experts", experts.chunks(pool), experts.total)
                job.bytes("experts.layout", experts.layout_text())
            t0 = time.time()
            parts, names = [], []
            for n, info in plan.tensors.items():
                parts.append(Stream(info.expected_bytes(), plan.chunks(n, pool)) if info.type_name == "Q8_0" else plan.float_bytes(n))
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t0)
            tens = {n: {"type": plan.tensors[n].type_name, "type_id": plan.tensors[n].type_id,
                        "shape": [int(x) for x in plan.tensors[n].ne], "bytes": plan.tensors[n].expected_bytes(), "offset": off}
                    for n, off in zip(names, offs)}
            P = GGUF_ARCH + "."
            geometry = {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}
            geometry["layer_kinds"] = kinds
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv, "tensors": tens, "geometry": geometry,
                "license": {"name": kv.get("general.license.name", "see the model card")},
                "hf_config": ck.config,
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "experts": "BF16 gate / up / down rounded once to Q8_0 (type 8), a blob [gate | up | down]",
                    "transforms": {k: METHODS[k] for k in sorted({t.how for t in plan.tensors.values()})},
                },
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
