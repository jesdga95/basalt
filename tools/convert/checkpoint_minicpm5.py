"""MiniCPM5 compressed-tensors NVFP4 checkpoint to a native pack, preserving codes and scales."""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing
import pathlib
import tempfile
import time

import checkpoint as C
import model_sections as S
from checkpoint_file import nvfp4_scale_tiles, weight_scale
from model_file import Stream

ARCH = "minicpm5"
MODEL = "MiniCPM5-15B-A2.5B"
LAYERS, EXPERTS, HIDDEN, FF = 28, 160, 2048, 512
BLOB = 3 * HIDDEN * FF // 64 * 36 + 16
CONFIG = dict(model_type="minicpm5_moe", hidden_act="silu", hidden_size=HIDDEN, intermediate_size=8192,
              num_hidden_layers=LAYERS, num_attention_heads=32, num_key_value_heads=2, head_dim=128,
              rms_norm_eps=1e-6, rope_theta=5000000, max_position_embeddings=524288, vocab_size=130560,
              tie_word_embeddings=False, moe_intermediate_size=FF, n_routed_experts=EXPERTS, n_shared_experts=1,
              num_experts_per_tok=16, first_k_dense_replace=1, routed_scaling_factor=3.66, use_gated_attention=True)
ROUTING = dict(n_group=1, topk_group=1, norm_topk_prob=True, rope_scaling=None)
FP4 = dict(group_size=16, num_bits=4, strategy="tensor_group", symmetric=True, type="float")


def require(obj, fields, prefix=""):
    for k, v in fields.items():
        if k not in obj or obj[k] != v:
            raise S.ConvertError(f"{prefix}{k}: expected {v}, got {obj.get(k)}")


def validate_config(cfg):
    if cfg.get("architectures") not in (["MiniCPM5MoEForCausalLM"], ["MiniCPM5MoeForCausalLM"]):
        raise S.ConvertError("architectures: expected MiniCPM5MoEForCausalLM")
    require(cfg, CONFIG)
    require({**ROUTING, **cfg}, ROUTING)
    q = cfg.get("quantization_config") or {}
    require(q, dict(quant_method="compressed-tensors", format="nvfp4-pack-quantized"))
    groups = q.get("config_groups") or {}
    if len(groups) != 1:
        raise S.ConvertError("config_groups: expected one NVFP4 group")
    group = next(iter(groups.values()))
    if group.get("format", q["format"]) != q["format"] or group.get("output_activations") is not None:
        raise S.ConvertError("expected NVFP4 without output quantization")
    weights = group.get("weights") or {}
    require(weights, FP4, "weights.")
    if weights.get("dynamic") or weights.get("actorder") not in (None, "static"):
        raise S.ConvertError("expected static NVFP4 weights without a column permutation")
    acts = group.get("input_activations")
    if acts is not None:
        require(acts, dict(FP4, dynamic="local"), "input_activations.")
    return acts is not None


def check_index(ck):
    index = json.loads((ck.dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    owners = index.get("weight_map", {})
    for shard in sorted(set(owners.values())):
        if not (ck.dir / shard).is_file():
            raise S.ConvertError(f"missing checkpoint shard {shard}")
    for k, shard in owners.items():
        if k not in ck.t or ck.t[k][0].name != shard:
            raise S.ConvertError(f"{k}: expected in {shard}")
    ends = {}
    for k, (path, offset, _, _, size) in ck.t.items():
        if k not in owners:
            raise S.ConvertError(f"{k}: missing index entry")
        if offset < ends.get(path, 0):
            raise S.ConvertError(f"{k}: overlapping tensors in {path.name}")
        ends[path] = offset + size


class Plan:
    def __init__(self, ck):
        self.ck = ck
        self.local = validate_config(ck.config)
        check_index(ck)
        self.shared_packed = "model.layers.1.mlp.shared_experts.gate_proj.weight_packed" in ck.t
        if self.local != self.shared_packed:
            raise S.ConvertError("shared_experts: expected packed weights with local activations or BF16 without them")
        self.used = set()
        self.parts, self.tensors, self.experts = [], {}, []
        vocab = ck.config["vocab_size"]
        q = ck.config["num_attention_heads"] * ck.config["head_dim"]
        kv = ck.config["num_key_value_heads"] * ck.config["head_dim"]
        self.raw("model.embed_tokens.weight", "token_embd.weight", [vocab, HIDDEN])
        self.raw("lm_head.weight", "output.weight", [vocab, HIDDEN])
        self.raw("model.norm.weight", "output_norm.weight", [HIDDEN])
        for layer in range(LAYERS):
            src, dst = f"model.layers.{layer}.", f"blk.{layer}."
            self.raw(src + "input_layernorm.weight", dst + "attn_norm.weight", [HIDDEN])
            self.raw(src + "post_attention_layernorm.weight", dst + "ffn_norm.weight", [HIDDEN])
            for proj, shape in (("q", [2 * q, HIDDEN]), ("k", [kv, HIDDEN]), ("v", [kv, HIDDEN]),
                                ("o", [HIDDEN, q])):
                name = "output" if proj == "o" else proj
                self.raw(src + f"self_attn.{proj}_proj.weight", dst + f"attn_{name}.weight", shape)
            mlp = src + "mlp."
            if layer:
                self.raw(mlp + "gate.weight", dst + "ffn_gate_inp.weight", [EXPERTS, HIDDEN])
                self.raw(mlp + "gate.e_score_correction_bias", dst + "exp_probs_b.bias", [EXPERTS], "F32")
                for e in range(EXPERTS):
                    self.experts.append(self.expert(mlp + f"experts.{e}."))
                mlp += "shared_experts."
            for role, shape in projections(FF if layer else ck.config["intermediate_size"]):
                key = mlp + role + "_proj"
                name = dst + "ffn_" + role + ("_shexp" if layer else "")
                if layer and not self.shared_packed:
                    self.raw(key + ".weight", name + ".weight", shape)
                else:
                    _, _, scale = self.packed(key, shape)
                    size = math.prod(shape) * 9 // 16
                    self.add(name + ".weight", "NVFP4_PLANES", shape, size, Stream(size, planes(ck, key)))
                    self.add(name + ".scale", "F32", [1], 4, scale.tobytes())
        extra = ck.t.keys() - self.used
        if extra:
            raise S.ConvertError(f"unexpected tensor {min(extra)}")

    def need(self, key, dtype, shape):
        self.ck.need(key, dtype, shape)
        path, off, _, _, size = self.ck.t[key]
        if key in self.used:
            raise S.ConvertError(f"duplicate mapping for {key}")
        self.used.add(key)
        if size != math.prod(shape) * {"F32": 4, "BF16": 2, "U8": 1, "F8_E4M3": 1}[dtype]:
            raise S.ConvertError(f"{key}: invalid byte count {size}")
        return path, off, shape

    def add(self, name, dtype, shape, size, part):
        type_id = 45 if dtype == "NVFP4_PLANES" else C.TYPE_ID[dtype]
        self.tensors[name] = dict(type=dtype, type_id=type_id, shape=shape[::-1], bytes=size)
        self.parts.append(part)

    def raw(self, key, name, shape, dtype="BF16"):
        path, off, _ = self.need(key, dtype, shape)
        size = self.ck.t[key][-1]
        self.add(name, dtype, shape, size, (path, off, size))

    def packed(self, key, shape):
        rows, cols = shape
        codes = self.need(key + ".weight_packed", "U8", [rows, cols // 2])
        scales = self.need(key + ".weight_scale", "F8_E4M3", [rows, cols // 16])
        if self.local:
            self.need(key + ".input_global_scale", "F32", [1])
            weight_scale(self.ck, key + ".input_global_scale", reciprocal=False)
        self.need(key + ".weight_global_scale", "F32", [1])
        return codes, scales, weight_scale(self.ck, key + ".weight_global_scale", reciprocal=True)[0]

    def expert(self, prefix):
        return [self.packed(prefix + role + "_proj", shape) for role, shape in projections(FF)]

    def chunks(self, pool, workers):
        jobs = (([expert], 1) for expert in self.experts)
        for blob in C.bounded_imap(pool, C._expert_job, jobs, 2 * workers):
            if isinstance(blob, str):
                raise S.ConvertError(blob)
            if len(blob) != BLOB:
                raise S.ConvertError(f"expert blob has {len(blob)} bytes, expected {BLOB}")
            yield blob


def projections(width):
    return (("gate", [width, HIDDEN]), ("up", [width, HIDDEN]), ("down", [HIDDEN, width]))


def planes(ck, key):
    yield ck.raw(key + ".weight_packed").tobytes()
    src = key + ".weight_scale"
    scales = ck.raw(src).reshape(ck.t[src][3])
    if (scales >= 127).any():
        raise S.ConvertError(f"{src}: expected unsigned finite E4M3")
    yield nvfp4_scale_tiles(scales).tobytes()


def layout():
    rows = [(i, 40, 40, (i - 1) * EXPERTS * BLOB, BLOB) for i in range(1, LAYERS)]
    return S.nvfp4_layout_text(EXPERTS, len(rows) * EXPERTS * BLOB, rows)


def model_kv(ck, name):
    import tokenizer
    kv = C.tokenizer_kv(ck, ARCH, tokenizer.MINICPM5_PATTERNS)
    tokens = kv["tokenizer.ggml.tokens"]
    require(kv, {"tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1,
                 "tokenizer.ggml.padding_token_id": 1, "tokenizer.ggml.add_bos_token": False})
    if (tokens[:2] != ["<s>", "</s>"] or tokens[8:10] != ["<think>", "</think>"]
            or tokens[130072:130074] != ["<|im_start|>", "<|im_end|>"]
            or C.UNUSED in kv["tokenizer.ggml.token_type"] or len(kv["tokenizer.ggml.merges"]) != 129794
            or not kv.get("tokenizer.chat_template")):
        raise S.ConvertError("expected MiniCPM5 vocabulary, merges and chat template")
    kv.update({"general.architecture": ARCH, "general.name": name, "minicpm5.block_count": LAYERS,
               "minicpm5.embedding_length": HIDDEN, "minicpm5.expert_count": EXPERTS,
               "minicpm5.expert_used_count": 16, "minicpm5.expert_shared_count": 1,
               "minicpm5.expert_feed_forward_length": FF, "minicpm5.feed_forward_length": 8192,
               "minicpm5.leading_dense_block_count": 1, "minicpm5.expert_weights_scale": 3.66,
               "minicpm5.expert_weights_norm": True, "minicpm5.expert_gating_func": "sigmoid",
               "minicpm5.attention.head_count": 32, "minicpm5.attention.head_count_kv": 2,
               "minicpm5.attention.key_length": 128, "minicpm5.attention.q_gate_layout": "per_head",
               "minicpm5.attention.layer_norm_rms_epsilon": 1e-6, "minicpm5.rope.freq_base": 5000000,
               "minicpm5.context_length": 524288, "minicpm5.vocab_size": len(tokens)})
    return kv


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def add_dspark(plan, draft):
    require(draft.config, dict(architectures=["Qwen3DSparkModel"], hidden_size=HIDDEN, num_hidden_layers=5,
                               intermediate_size=8192, num_attention_heads=32, num_key_value_heads=2, head_dim=128,
                               block_size=7, mask_token_id=5, num_target_layers=LAYERS, target_layer_ids=[1, 7, 13, 19, 25],
                               markov_rank=256, markov_head_type="vanilla", vocab_size=130560, draft_vocab_size=130560,
                               rope_parameters=dict(rope_theta=5000000, rope_type="default"), rms_norm_eps=1e-6,
                               hidden_act="silu", attention_mode="gqa", confidence_head_with_markov=True), "DSpark.")
    shapes = {"fc.weight": [HIDDEN, 5 * HIDDEN], "hidden_norm.weight": [HIDDEN], "norm.weight": [HIDDEN],
              "confidence_head.proj.weight": [1, HIDDEN + 256], "confidence_head.proj.bias": [1],
              "markov_head.markov_w1.weight": [130560, 256], "markov_head.markov_w2.weight": [130560, 256]}
    for i in range(5):
        for key, shape in {
            "input_layernorm": [HIDDEN], "post_attention_layernorm": [HIDDEN],
            "self_attn.q_norm": [128], "self_attn.k_norm": [128],
            "self_attn.q_proj": [4096, HIDDEN], "self_attn.o_proj": [HIDDEN, 4096],
            "self_attn.k_proj": [256, HIDDEN], "self_attn.v_proj": [256, HIDDEN],
            "mlp.gate_proj": [8192, HIDDEN], "mlp.up_proj": [8192, HIDDEN], "mlp.down_proj": [HIDDEN, 8192],
        }.items():
            shapes[f"layers.{i}.{key}.weight"] = shape
    for key, shape in shapes.items():
        draft.need(key, "BF16", shape)
        path, off, _, _, size = draft.t[key]
        if size != math.prod(shape) * 2 or off + size > path.stat().st_size:
            raise S.ConvertError(f"invalid DSpark tensor range for {key}")
        plan.add("dspark." + key, "BF16", shape, size, (path, off, size))
    if draft.t.keys() != shapes.keys():
        raise S.ConvertError("unexpected DSpark tensors")


def build(a, Job, die):
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if a.workers < 1:
        die("--workers must be positive")
    try:
        ck = C.Checkpoint(a.checkpoint)
        plan = Plan(ck)
        name = a.name or MODEL + " NVFP4"
        kv = model_kv(ck, name)
        draft = C.Checkpoint(a.drafter, single=True) if a.drafter else None
        if draft:
            add_dspark(plan, draft)
            kv["minicpm5.dspark.block_size"] = 7
        partial, writer = S.stage_pack(out)
        try:
            job = Job(writer)
            with tempfile.TemporaryDirectory() as tmp:
                tokenizer.extract_metadata(kv, pathlib.Path(tmp))
                for p in sorted((pathlib.Path(tmp) / "tokenizer").iterdir()):
                    job.file("tokenizer/" + p.name, p)
            with multiprocessing.Pool(a.workers) as pool:
                job.chunks("experts", plan.chunks(pool, a.workers))
            job.bytes("experts.layout", layout())
            start = time.time()
            offsets = writer.add_parts("gguf", plan.parts)
            job._report("gguf", writer.entries[-1][2], time.time() - start)
            for t, off in zip(plan.tensors.values(), offsets):
                t["offset"] = off
            sources = []
            for p in ck.files + (draft.files if draft else []):
                source = dict(path=p.name, size=p.stat().st_size, sha256=sha256(p))
                metadata = p.parent / ".cache/huggingface/download" / (p.name + ".metadata")
                if metadata.is_file():
                    lines = metadata.read_text(encoding="utf-8").splitlines()
                    if len(lines) >= 2 and lines[1] == source["sha256"]:
                        source["revision"] = lines[0]
                sources.append(source)
            meta = dict(format="basalt", version=2, name=name, arch=ARCH, gguf_kv=kv, tensors=plan.tensors,
                        hf_config=ck.config, sources=sources, converter=dict(tool="tools/convert/convert.py"),
                        checkpoint=dict(config_sha256=sha256(ck.dir / "config.json"),
                                        template_sha256=hashlib.sha256(kv["tokenizer.chat_template"].encode()).hexdigest(),
                                        input_scales="local" if plan.local else "none"))
            card = C.front_matter(ck.dir / "README.md")
            if card.get("license"):
                meta["license"] = {"name": card["license"]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode())
            writer.close()
            S.publish_pack(partial, out, a.force)
        finally:
            writer.f.close()
            partial.unlink(missing_ok=True)
    except (S.ConvertError, OSError, ValueError) as e:
        die(str(e))
    print(f"done: {out}")
