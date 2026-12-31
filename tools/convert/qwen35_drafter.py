"""DFlash and UBTree drafter tensors for Qwen 3.5 checkpoints."""
from __future__ import annotations

import json
import pathlib
import re

import numpy as np

import checkpoint as C
import model_sections as S
from qwen35_tensor import ARCH, ROWS_PER_JOB, Tensor, bf16_round


DRAFTER_LAYER = {
    "input_layernorm.weight": ("attn_norm.weight", "F32"),
    "post_attention_layernorm.weight": ("post_attention_norm.weight", "F32"),
    "self_attn.q_proj.weight": ("attn_q.weight", "Q8"), "self_attn.k_proj.weight": ("attn_k.weight", "Q8"),
    "self_attn.v_proj.weight": ("attn_v.weight", "Q8"), "self_attn.o_proj.weight": ("attn_output.weight", "Q8"),
    "self_attn.q_norm.weight": ("attn_q_norm.weight", "F32"), "self_attn.k_norm.weight": ("attn_k_norm.weight", "F32"),
    "mlp.gate_proj.weight": ("ffn_gate.weight", "Q8"), "mlp.up_proj.weight": ("ffn_up.weight", "Q8"),
    "mlp.down_proj.weight": ("ffn_down.weight", "Q8"),
    "attention_conv.base_kernel": ("attn_conv.base", "F32"), "attention_conv.kernel_projection.weight": ("attn_conv.weight", "Q8"),
    "mlp_conv.base_kernel": ("ffn_conv.base", "F32"), "mlp_conv.kernel_projection.weight": ("ffn_conv.weight", "Q8"),
}
DRAFTER_GLOBAL = {
    "hidden_norm.weight": ("hidden_norm.weight", "F32"), "norm.weight": ("norm.weight", "F32"),
    "candidate_selector.hidden_projection.weight": ("selector.hidden.weight", "BF16"),
    "candidate_selector.predecessor_codebook": ("selector.pred", "BF16"),
    "candidate_selector.successor_codebook": ("selector.succ", "BF16"),
}


class DrafterPlan:
    """A DFlash 2 block drafter (z-lab's DFlash2DraftModel safetensors) as `dflash.*` tensors: projections Q8_0 from
    BF16, norms (plain RMS weights, no offset) and the convolutions' base kernels F32, the selector BF16."""

    def __init__(self, d, ck: C.Checkpoint, worker):
        self._worker = worker
        self.dir = pathlib.Path(d)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.ubtree = self.config.get("architectures") == ["Qwen3UBTreeModel"]
        self.generated = {}
        if not self.ubtree and self.config.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{self.dir}: not a DFlash2DraftModel or Qwen3UBTreeModel")
        dc = self.config["dflash_config"]
        if self.ubtree:
            uc = self.config["ubtree_config"]
            if (uc.get("token_factorizer") != "target_embedding_mlp" or uc.get("hidden_projection_type") != "shared"
                    or uc.get("architecture", "cp") != "cp" or not uc.get("adds_unary_logits", True)):
                raise S.ConvertError(f"{self.dir}: unsupported UBTree selector")
            dc.update(conv_kernel_size=0, conv_group_size=0, selector_rank=int(uc["rank"]), selector_top_k=int(uc["candidate_k"]))
            if not 1 <= dc["selector_top_k"] <= 64 or not 0 < dc["selector_rank"] <= 1024 or dc["selector_rank"] % 32:
                raise S.ConvertError(f"{self.dir}: unsupported UBTree candidate count or rank")
        if int(self.config["hidden_size"]) != int(ck.text["hidden_size"]) or int(self.config["vocab_size"]) != int(ck.text["vocab_size"]):
            raise S.ConvertError(f"{self.dir}: the drafter's width or vocabulary differs from the model's")
        if any(t < 0 or t >= int(ck.text["num_hidden_layers"]) for t in dc["target_layer_ids"]):
            raise S.ConvertError(f"{self.dir}: a target layer past the model's layers")
        if not self.ubtree and (self.config.get("is_causal") is not False or set(self.config.get("layer_types", [])) != {"sliding_attention"}):
            raise S.ConvertError(f"{self.dir}: only the non-causal sliding-window drafter is converted")
        if self.ubtree and set(self.config.get("layer_types", [])) != {"full_attention"}:
            raise S.ConvertError(f"{self.dir}: UBTree requires full-attention draft layers")
        self.files, self.t = sorted(self.dir.glob("*.safetensors")), {}
        for f in self.files:
            head, base = S.read_safetensors_header(f)
            for k, v in sorted(((k, v) for k, v in head.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0]):
                a_, b_ = v["data_offsets"]
                self.t[k] = (f, base + a_, v["dtype"], list(v["shape"]), b_ - a_)
        self.tensors, self.slices = {}, {}
        H = int(self.config["hidden_size"])
        if self.ubtree:
            self._ubtree_factors(ck)
        for k, (f, off, dt, shape, n) in self.t.items():
            if self.ubtree and (re.fullmatch(r"ubtree_selector\.tied_token_factorizer\.(predecessor|successor)_mlp\.(input|output)_projection\.weight", k)
                                or re.fullmatch(r"ubtree_selector\.depth_conditioner\.(unary|correction)_log_scale", k)):
                continue
            if k == "fc.weight":   # one [H][H] block per target layer, so the features project as each layer ends
                if shape != [H, H * len(dc["target_layer_ids"])]:
                    raise S.ConvertError(f"{self.dir}: fc.weight is {shape}")
                for j in range(len(dc["target_layer_ids"])):
                    name = f"dflash.fc.{j}.weight"
                    self.tensors[name] = Tensor(name, "Q8", k, "id", [H, H])
                    self.slices[name] = (j * H, shape[1])
                continue
            m = re.fullmatch(r"layers\.(\d+)\.(.+)", k)
            rule = DRAFTER_LAYER.get(m.group(2)) if m else DRAFTER_GLOBAL.get(k)
            if self.ubtree and k == "ubtree_selector.hidden_projection.weight":
                rule = ("selector.hidden.weight", "BF16")
            if rule is None:
                raise S.ConvertError(f"{self.dir}: drafter tensor {k} has no counterpart")
            if dt != "BF16":
                raise S.ConvertError(f"{k} is {dt}, expected BF16")
            name = "dflash." + (f"blk.{m.group(1)}.{rule[0]}" if m else rule[0])
            self.tensors[name] = Tensor(name, rule[1], k, "id", list(reversed(shape)))
        for name, (kind, dims, _) in self.generated.items():
            self.tensors[name] = Tensor(name, kind, name, "id", dims)

    def _ubtree_factors(self, ck):
        """Materialize the trained token MLPs against the target's BF16 embedding, in bounded row chunks."""
        def read(name):
            if name not in self.t:
                raise S.ConvertError(f"{self.dir}: missing UBTree tensor {name}")
            f, off, dt, shape, n = self.t[name]
            if dt != "BF16":
                raise S.ConvertError(f"{name} is {dt}, expected BF16")
            return S._bf16_to_f32(np.fromfile(f, dtype="<u2", count=n // 2, offset=off)).reshape(shape)

        dc = self.config["dflash_config"]
        H, V, R = int(self.config["hidden_size"]), int(self.config["vocab_size"]), int(dc["selector_rank"])
        if read("ubtree_selector.hidden_projection.weight").shape != (R, H):
            raise S.ConvertError(f"{self.dir}: invalid UBTree hidden projection shape")
        emb = "model.language_model.embed_tokens.weight"
        ck.need(emb, "BF16", [V, H])
        path, offset, _, _, _ = ck.t[emb]
        source = np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=(V, H))
        for role, short in (("predecessor", "pred"), ("successor", "succ")):
            prefix = f"ubtree_selector.tied_token_factorizer.{role}_mlp."
            wi, wo = read(prefix + "input_projection.weight"), read(prefix + "output_projection.weight")
            if wi.ndim != 2 or wi.shape[1] != H or wo.shape != (R, wi.shape[0]):
                raise S.ConvertError(f"{self.dir}: invalid UBTree {role} factorizer shape")
            factors = np.empty((V, R), dtype="<u2")
            for start in range(0, V, 1024):
                x = S._bf16_to_f32(np.asarray(source[start:start + 1024]))
                h = S._bf16_to_f32(bf16_round(x @ wi.T))
                h = S._bf16_to_f32(bf16_round(h / (1 + np.exp(-h))))
                factors[start:start + len(x)] = bf16_round(h @ wo.T)
            self.generated[f"dflash.selector.{short}"] = ("BF16", [R, V], factors.tobytes())
        for src, dst in (("unary", "unary"), ("correction", "corr")):
            x = read(f"ubtree_selector.depth_conditioner.{src}_log_scale")
            if x.shape != (int(dc["block_size"]) - 1,):
                raise S.ConvertError(f"{self.dir}: invalid UBTree depth scale shape")
            self.generated[f"dflash.selector.{dst}_scale"] = ("F32", [len(x)], np.exp(x).astype("<f4").tobytes())

    def kv(self) -> dict:
        c, dc = self.config, self.config["dflash_config"]
        A = ARCH + ".dflash."
        return {A + "block_count": int(c["num_hidden_layers"]), A + "block_size": int(dc["block_size"]),
                A + "mask_token_id": int(dc["mask_token_id"]), A + "target_layers": [int(x) for x in dc["target_layer_ids"]],
                A + "conv_kernel": int(dc["conv_kernel_size"]), A + "conv_group": int(dc["conv_group_size"]),
                A + "selector_rank": int(dc["selector_rank"]), A + "selector_top_k": int(dc["selector_top_k"]),
                A + "sliding_window": int(c["max_position_embeddings"] if self.ubtree else c["sliding_window"]), A + "attention.head_count": int(c["num_attention_heads"]),
                A + "attention.head_count_kv": int(c["num_key_value_heads"]), A + "attention.key_length": int(c["head_dim"]),
                A + "feed_forward_length": int(c["intermediate_size"]),
                A + "rope.freq_base": C.f32(c["rope_parameters"]["rope_theta"]), A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"])}

    def values(self, name) -> np.ndarray:
        f, off, dt, shape, n = self.t[self.tensors[name].src]
        u = np.fromfile(f, dtype="<u2", count=n // 2, offset=off)
        return S._bf16_to_f32(u).reshape(shape)

    def float_bytes(self, name) -> bytes:
        if name in self.generated:
            return self.generated[name][2]
        t = self.tensors[name]
        x = self.values(name)
        if t.type_name == "F32":
            return np.ascontiguousarray(x, dtype="<f4").tobytes()
        f, off, dt, shape, n = self.t[t.src]
        return np.fromfile(f, dtype=np.uint8, count=n, offset=off).tobytes()

    def chunks(self, name, pool, depth: int = 64):
        t = self.tensors[name]
        f, off, dt, shape, n = self.t[t.src]
        ne0, ne1 = t.ne
        step = max(1, ROWS_PER_JOB // ne0)
        if name in self.slices:
            c0, width = self.slices[name]
            jobs = (("slice", str(f), off, width, c0, ne0, r, min(step, ne1 - r)) for r in range(0, ne1, step))
        else:
            jobs = (("q8", str(f), off, "BF16", None, ne0, ne1, r, min(step, ne1 - r), None, 0, S.GDN_V_HEADS)
                    for r in range(0, ne1, step))
        for b in S.bounded_imap(pool, self._worker, jobs, depth):
            if isinstance(b, str):
                raise S.ConvertError(f"{name}: {b}")
            yield b
