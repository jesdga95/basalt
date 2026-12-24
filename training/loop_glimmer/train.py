"""Loop-adapter training driver: SFT CE + KL anchor, per-group AdamW, warm-up, checkpoints.

Sources of truth:
  plan 1.1-1.6        frozen NVFP4 base forward (BF16 activations A16), visit schedule, per-visit
                      activation checkpointing, bf16 autocast-style products, FP32 adapter rows
  plan 3.1-3.3        LR groups (gate 1e-4, entry/mixer 1e-4, gamma 1e-4/sqrt(n_mixers), slow gate
                      rows 0.4*lr, LoRA lora_lr), warm-up max(12, 0.15*steps) capped steps//2 then
                      cosine to 10 %, --freeze-lora-steps gate warm-up, grad clip 1.0, weight decay
                      0.01 on 2-D weights / 0 on 1-D, checkpoints every N steps
  src/models/museglimmer/kernels/*.cu   layer arithmetic (centered RMS norms, q/k weightless norm,
                      q_scale/sqrt(hd), sigmoid output gate, NeoX rotary positions on window layers,
                      SwiGLU, post norms eps 1e-8, head scale + 20*tanh softcap)
  docs/models/museglimmer.md §Architecture

CLI:
  python -m training.loop_glimmer.train --data SFT.jsonl --steps 900 --seq-len 4096 --out DIR \
      [--pack PACK] [--freeze-lora-steps 200] [--lam-kl 0.15] [--ckpt-every 100] [--grad-accum 4] \
      [--lr 1e-4] [--lora-lr 3e-5] [--gate-lr 1e-4] [--dry-run] [--resume CKPT_STEM]

`--dry-run` stops after one optimizer step.  The base weights are read through base.BasePack
(one tensor at a time); the adapter is mirror.LoopAdapter and checkpoints are written with
export.export_adapter (v3 gated_workspace .safetensors + .json sidecar).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoopConfig, TARGET_NAMES
from .dataset import (
    DEFAULT_CURRENT_DATE,
    DEFAULT_REASONING_EFFORT,
    PackTokenizer,
    batches,
    build_examples,
    load_jsonl,
    template_from_pack,
    tokenizer_from_pack,
)
from .export import ExportResult, adapter_tensors, checkpoint_json, export_adapter, load_export, validate_checkpoint
from .mirror import LoopAdapter, LoopState, Visit, apply_post_visit, apply_pre_visit, qgkv_slices, visit_list
from .modules import EPS

# museglimmer pack constants (meta.gguf_kv "museglimmer.*").
DEFAULT_WINDOW = 2048
DEFAULT_RMS_EPS = 1e-5
DEFAULT_POST_EPS = 1e-8
DEFAULT_Q_SCALE = 3.869999885559082
DEFAULT_ROPE_BASE = 500000.0
DEFAULT_OUT_MULT = 0.1961161345243454
DEFAULT_SOFTCAP = 20.0


# ---- frozen base weights ---------------------------------------------------


@dataclass
class Weight:
    """A frozen matrices-only weight: `values` [out, in] (bf16 from the pack) and its FP32 tensor scale."""

    values: torch.Tensor
    scale: float = 1.0

    def linear(self, x: torch.Tensor) -> torch.Tensor:
        """x @ W^T in the weight's dtype (A16 when values are bf16), accumulated/scaled in FP32."""
        w = self.values
        y = torch.matmul(x.to(w.dtype), w.t())
        return y.float() * float(self.scale)


@dataclass
class FrozenLayer:
    """One text layer's frozen weights (+ the four centered norms as stored: the engine applies 1 + w)."""

    attn_norm: torch.Tensor
    qgkv: Weight
    o: Weight
    post_attention_norm: torch.Tensor
    ffn_norm: torch.Tensor
    gate: Weight
    up: Weight
    down: Weight
    post_ffw_norm: torch.Tensor


@dataclass
class BaseModel:
    """The frozen base the forward reads: per-layer weights plus embedding, head and final norm."""

    layers: List[FrozenLayer]
    token_embd: Weight
    output: Weight
    output_norm: torch.Tensor

    @property
    def n_layers(self) -> int:
        return len(self.layers)

    def to(self, device) -> "BaseModel":
        def w(x: Weight) -> Weight:
            return Weight(x.values.to(device), x.scale)

        def v(t: torch.Tensor) -> torch.Tensor:
            return t.to(device)

        return BaseModel(
            layers=[FrozenLayer(v(l.attn_norm), w(l.qgkv), w(l.o), v(l.post_attention_norm),
                                v(l.ffn_norm), w(l.gate), w(l.up), w(l.down), v(l.post_ffw_norm))
                    for l in self.layers],
            token_embd=w(self.token_embd), output=w(self.output), output_norm=v(self.output_norm),
        )


def base_from_pack(pack) -> BaseModel:
    """Read the frozen text base of a base.BasePack (every layer, the embedding and the head)."""
    layers: List[FrozenLayer] = []
    for i in range(pack.n_layers):
        b = pack.layer(i)
        layers.append(FrozenLayer(
            attn_norm=b.attn_norm,
            qgkv=Weight(b.qgkv.values, b.qgkv.scale),
            o=Weight(b.o.values, b.o.scale),
            post_attention_norm=b.post_attention_norm,
            ffn_norm=b.ffn_norm,
            gate=Weight(b.gate.values, b.gate.scale),
            up=Weight(b.up.values, b.up.scale),
            down=Weight(b.down.values, b.down.scale),
            post_ffw_norm=b.post_ffw_norm,
        ))
    emb = pack.token_embd()
    head = pack.output()
    return BaseModel(layers=layers, token_embd=Weight(emb.values, emb.scale),
                     output=Weight(head.values, head.scale), output_norm=pack.output_norm())


# ---- model geometry --------------------------------------------------------


@dataclass
class ModelGeometry:
    """Scalars of the museglimmer forward (pack `meta.gguf_kv`; defaults from Amuse-Glummer 30B)."""

    n_layers: int
    n_embd: int
    n_head: int
    n_kv: int
    hd: int
    n_ff: int
    vocab: int
    window: int = DEFAULT_WINDOW
    rms_eps: float = DEFAULT_RMS_EPS
    post_eps: float = DEFAULT_POST_EPS
    q_scale: float = DEFAULT_Q_SCALE
    rope_base: float = DEFAULT_ROPE_BASE
    out_mult: float = DEFAULT_OUT_MULT
    softcap: float = DEFAULT_SOFTCAP
    swa: Optional[Tuple[bool, ...]] = None  # True: sliding-window layer (rotary + window); False: global

    def is_window(self, layer: int) -> bool:
        if self.swa is not None:
            return bool(self.swa[layer])
        return layer % 4 != 3

    @classmethod
    def from_config(cls, cfg: LoopConfig, vocab: int, **overrides) -> "ModelGeometry":
        g = cls(n_layers=cfg.n_layers, n_embd=cfg.n_embd, n_head=cfg.n_head, n_kv=cfg.n_kv,
                hd=cfg.hd, n_ff=cfg.n_ff, vocab=vocab, **overrides)
        return g

    @classmethod
    def from_pack(cls, pack, cfg: LoopConfig) -> "ModelGeometry":
        kv = pack.meta.get("gguf_kv", {})
        get = lambda k, d: kv.get("museglimmer." + k, d)
        swa = get("attention.sliding_window_pattern", None)
        return cls(
            n_layers=int(get("block_count", cfg.n_layers)),
            n_embd=int(get("embedding_length", cfg.n_embd)),
            n_head=int(get("attention.head_count", cfg.n_head)),
            n_kv=int(get("attention.head_count_kv", cfg.n_kv)),
            hd=int(get("attention.key_length", cfg.hd)),
            n_ff=int(get("feed_forward_length", cfg.n_ff)),
            vocab=int(get("vocab_size", 0)) or len(kv.get("tokenizer.ggml.tokens", [])),
            window=int(get("attention.sliding_window", DEFAULT_WINDOW)),
            rms_eps=float(get("attention.layer_norm_rms_epsilon", DEFAULT_RMS_EPS)),
            post_eps=float(get("attention.post_norm_epsilon", DEFAULT_POST_EPS)),
            q_scale=float(get("attention.q_scale", DEFAULT_Q_SCALE)),
            rope_base=float(get("rope.freq_base", DEFAULT_ROPE_BASE)),
            out_mult=float(get("output_multiplier", DEFAULT_OUT_MULT)),
            softcap=float(get("final_logit_softcapping", DEFAULT_SOFTCAP)),
            swa=tuple(bool(x) for x in swa) if swa else None,
        )


# ---- forward arithmetic (museglimmer kernels) ------------------------------


def _rms(x: torch.Tensor, eps: float, keepdim: bool = True) -> torch.Tensor:
    return (x.float().pow(2).mean(dim=-1, keepdim=keepdim) + eps).sqrt()


def rms_norm_centered(x: torch.Tensor, w_centered: torch.Tensor, eps: float) -> torch.Tensor:
    """Centered RMS norm: y = x / rms(x) * (1 + w) (rms_eps before attention/MLP)."""
    xf = x.float()
    return xf / _rms(xf, eps) * (1.0 + w_centered.float())


def add_norm_centered(x: torch.Tensor, y: torch.Tensor, w_centered: torch.Tensor,
                      eps_post: float) -> torch.Tensor:
    """add_norm / ffn_end: x += y / rms(y) * (1 + w) (post_attention_norm / post_ffw_norm, eps 1e-8)."""
    yf = y.float()
    return x.float() + yf / _rms(yf, eps_post) * (1.0 + w_centered.float())


def rms_norm_weighted(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The final norm before the head: y = x / rms(x) * w (not centered)."""
    xf = x.float()
    return xf / _rms(xf, eps) * w.float()


def rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf / _rms(xf, eps)


def rope_rotate(x: torch.Tensor, base: float, hd: int) -> torch.Tensor:
    """NeoX rotary positions on thehead rows `x` [B, H, T, hd], positions 0..T-1."""
    T = x.shape[-2]
    half = hd // 2
    inv = base ** (-2.0 * torch.arange(half, dtype=torch.float32, device=x.device) / hd)
    ang = torch.arange(T, dtype=torch.float32, device=x.device)[:, None] * inv[None, :]
    cos = ang.cos()[None, None, :, :]
    sin = ang.sin()[None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:2 * half]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    if 2 * half < hd:
        return torch.cat([y1, y2, x[..., 2 * half:]], dim=-1)
    return torch.cat([y1, y2], dim=-1)


def _attention_masks(T: int, geo: ModelGeometry, window: bool, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    allowed = j <= i
    if window:
        allowed = allowed & ((i - j) < geo.window)
    return allowed


def _attention(qgkv: torch.Tensor, gate: torch.Tensor, geo: ModelGeometry,
               window: bool, masks: Dict[Tuple[bool, int], torch.Tensor]) -> torch.Tensor:
    """Attention over one visit: q/k weightless norm, q scale, rotary on window layers, sigmoid gate."""
    B, T = qgkv.shape[0], qgkv.shape[1]
    n_head, n_kv, hd = geo.n_head, geo.n_kv, geo.hd
    qd, kd = n_head * hd, n_kv * hd
    q = qgkv[..., :qd].reshape(B, T, n_head, hd).transpose(1, 2)
    k = qgkv[..., 2 * qd:2 * qd + kd].reshape(B, T, n_kv, hd).transpose(1, 2)
    v = qgkv[..., 2 * qd + kd:2 * qd + 2 * kd].reshape(B, T, n_kv, hd).transpose(1, 2)
    q = rms_norm_weightless(q, geo.rms_eps) * (geo.q_scale / math.sqrt(hd))
    k = rms_norm_weightless(k, geo.rms_eps)
    if window:
        q = rope_rotate(q, geo.rope_base, hd)
        k = rope_rotate(k, geo.rope_base, hd)
    if n_head != n_kv:
        rep = n_head // n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q, k.transpose(-1, -2))
    key = (window, T)
    allowed = masks.get(key)
    if allowed is None:
        allowed = masks[key] = _attention_masks(T, geo, window, qgkv.device)
    scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, qd)
    return out * torch.sigmoid(gate.float())


def layer_forward(R: torch.Tensor, visit: Visit, adapter: Optional[LoopAdapter], base: BaseModel,
                  layer: FrozenLayer, cfg: LoopConfig, geo: ModelGeometry,
                  masks: Dict[Tuple[bool, int], torch.Tensor]) -> torch.Tensor:
    """One visit's layer: attention (with target-slice LoRAs) + SwiGLU MLP, centered post norms."""
    B, T, H = R.shape
    qd, kd = cfg.qd, cfg.kd
    window = geo.is_window(visit.layer)

    xn = rms_norm_centered(R, layer.attn_norm, geo.rms_eps)
    qgkv = layer.qgkv.linear(xn)

    if adapter is not None and visit.lora >= 0:
        # q/k/v (and the attention gate slice) deltas before attn_prep (plan 1.3 / loop_decode_slice)
        pieces = []
        cursor = 0
        for target, off, width in qgkv_slices(cfg):
            if off > cursor:
                pieces.append(qgkv[..., cursor:off])
            piece = qgkv[..., off:off + width]
            if target in adapter.targets:
                piece = piece + adapter.lora_delta(xn, visit, target)
            pieces.append(piece)
            cursor = off + width
        if cursor < qgkv.shape[-1]:
            pieces.append(qgkv[..., cursor:])
        qgkv = torch.cat(pieces, dim=-1)

    attn_gate = qgkv[..., qd:2 * qd]
    attn_out = _attention(qgkv, attn_gate, geo, window, masks)
    o = layer.o.linear(attn_out)
    if adapter is not None and visit.lora >= 0:
        o = o + adapter.lora_delta(attn_out, visit, "self_attn.o_proj")
    R = add_norm_centered(R, o, layer.post_attention_norm, geo.post_eps)

    hn = rms_norm_centered(R, layer.ffn_norm, geo.rms_eps)
    gate = layer.gate.linear(hn)
    up = layer.up.linear(hn)
    if adapter is not None and visit.lora >= 0:
        gate = gate + adapter.lora_delta(hn, visit, "mlp.gate_proj")
        up = up + adapter.lora_delta(hn, visit, "mlp.up_proj")
    h = F.silu(gate.float()) * up.float()
    down = layer.down.linear(h)
    if adapter is not None and visit.lora >= 0:
        down = down + adapter.lora_delta(h, visit, "mlp.down_proj")
    R = add_norm_centered(R, down, layer.post_ffw_norm, geo.post_eps)
    return R


def forward_hidden(input_ids: torch.Tensor, adapter: Optional[LoopAdapter], cfg: LoopConfig,
                   geo: ModelGeometry, base: BaseModel, *,
                   checkpoint: bool = False) -> torch.Tensor:
    """Final normed hidden states [B, T, H] for the visit list of `cfg` (T=1 = unlooped base path)."""
    B, T = input_ids.shape
    emb = base.token_embd
    rows = emb.values[input_ids].float() * float(emb.scale)
    R = rms_norm_weightless(rows, geo.rms_eps)

    masks: Dict[Tuple[bool, int], torch.Tensor] = {}
    state = LoopState(R=R)
    for v in visit_list(cfg):
        state = apply_pre_visit(state, v, adapter, cfg)
        Rv = state.R

        def body(x: torch.Tensor, _v=v) -> torch.Tensor:
            return layer_forward(x, _v, adapter, base, base.layers[_v.layer], cfg, geo, masks)

        if checkpoint and torch.is_grad_enabled():
            Rv = torch.utils.checkpoint.checkpoint(body, Rv, use_reentrant=False)
        else:
            Rv = body(Rv)
        state.R = Rv
        state = apply_post_visit(state, v)
    return rms_norm_weighted(state.R, base.output_norm, geo.rms_eps)


def head_logits(hidden: torch.Tensor, base: BaseModel, geo: ModelGeometry) -> torch.Tensor:
    """Head product with the fixed scale and 20*tanh(x/20) softcap (FP32 logits)."""
    raw = base.output.linear(hidden)
    return geo.softcap * torch.tanh(raw * (geo.out_mult / geo.softcap))


# ---- LR groups and schedule ------------------------------------------------


def lr_at(step: int, steps: int, peak: float, warmup: Optional[int] = None,
          min_ratio: float = 0.1) -> float:
    """Linear warm-up for max(12, 0.15*steps) (capped at steps//2), then cosine to min_ratio*peak."""
    if steps <= 0:
        return peak
    if warmup is None:
        warmup = max(12, int(0.15 * steps))
        warmup = min(warmup, steps // 2)
    s = min(max(int(step), 0), int(steps))
    if warmup > 0 and s < warmup:
        return peak * (s + 1) / float(warmup)
    if steps <= warmup:
        return peak
    t = (s - warmup) / float(steps - warmup)
    t = min(1.0, max(0.0, t))
    return peak * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t)))


def build_param_groups(adapter: LoopAdapter, lr: float, lora_lr: Optional[float] = None,
                       gate_lr: Optional[float] = None, weight_decay: float = 0.01) -> List[dict]:
    """AdamW groups per plan 3.1: gate base, entry/mixer base, gamma/sqrt(n_mixers), slow rows, LoRA."""
    lora_lr = lr if lora_lr is None else lora_lr
    gate_lr = lr if gate_lr is None else gate_lr
    n_mix = max(1, len(adapter.cfg.mixer_layers))
    lr_slow = 0.4 * lr
    lr_gamma = lr / math.sqrt(float(n_mix))

    buckets: Dict[Tuple[str, float, float], List[nn.Parameter]] = {}

    def role(name: str) -> Tuple[str, float]:
        if name == "entry.g_state_base":
            return "gate", gate_lr
        if name == "entry.g_mix_base":
            return "entry_gate", lr
        if name.startswith("entry.entry_a") or name.startswith("entry.entry_b"):
            return "entry", lr
        if name.startswith("entry."):
            return "entry_slow", lr_slow
        if ".mixer." in name or name.startswith("mixers."):
            leaf = name.rsplit(".", 1)[-1]
            if leaf == "gamma":
                return "gamma", lr_gamma
            if leaf in ("mix_a", "mix_b"):
                return "mixer_base", lr
            return "mixer_slow", lr_slow
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("lora_a", "lora_b"):
            return "lora", lora_lr
        if leaf in ("pass_delta", "rem_delta"):
            return "lora_gate", lr_slow
        raise ValueError(f"unclassified adapter parameter {name}")

    for name, p in adapter.named_parameters():
        tag, peak = role(name)
        wd = weight_decay if p.ndim >= 2 else 0.0
        buckets.setdefault((tag, peak, wd), []).append(p)

    groups = []
    for (tag, peak, wd), params in buckets.items():
        groups.append({
            "name": tag + ("_wd" if wd > 0 else ""),
            "params": params,
            "lr": peak,
            "peak_lr": peak,
            "weight_decay": wd,
        })
    return groups


def apply_lr(optimizer: torch.optim.Optimizer, step: int, steps: int,
             warmup: Optional[int] = None, min_ratio: float = 0.1) -> Dict[str, float]:
    """Set every group's lr from its peak through lr_at; returns name -> lr."""
    out: Dict[str, float] = {}
    for g in optimizer.param_groups:
        v = lr_at(step, steps, g["peak_lr"], warmup=warmup, min_ratio=min_ratio)
        g["lr"] = v
        out[g.get("name", "?")] = v
    return out


def set_lora_frozen(adapter: LoopAdapter, frozen: bool) -> None:
    """--freeze-lora-steps gate warm-up: freeze all core LoRA tables (A, B, pass/rem delta rows)."""
    for i in range(adapter.cfg.core_len):
        for mod in adapter.loras[str(i)].values():
            for p in mod.parameters():
                p.requires_grad_(not frozen)


def gate_diagnostics(adapter: LoopAdapter) -> Dict[str, float]:
    """Mean |tanh(gate)| of the entry state/mix gates and the mixer gamma/dkappa gates."""
    with torch.no_grad():
        e = adapter.entry
        pi, ri = adapter.cfg.slot(0), adapter.cfg.slot(adapter.cfg.num_passes - 1 - 1)
        gs = torch.tanh(e.g_state_base + e.g_state_pass[pi] + e.g_state_rem[ri]).abs().mean()
        gm = torch.tanh(e.g_mix_base + e.g_mix_pass[pi] + e.g_mix_rem[ri]).abs().mean()
        gammas, kappas = [], []
        for m in adapter.mixers.values():
            gammas.append(torch.tanh(m.gamma + m.gamma_pass[pi] + m.gamma_rem[ri]).abs().mean())
            kappas.append(torch.tanh(m.delta_kappa + m.dkappa_pass[pi] + m.dkappa_rem[ri]).abs().mean())
        return {
            "g_state": float(gs),
            "g_mix": float(gm),
            "gamma": float(torch.stack(gammas).mean()),
            "dkappa": float(torch.stack(kappas).mean()),
        }


# ---- checkpoint save / load ------------------------------------------------


def adapter_param_map(adapter: LoopAdapter) -> Dict[str, nn.Parameter]:
    """Export tensor name -> adapter parameter (the inverse of export.adapter_tensors)."""
    cfg = adapter.cfg
    out: Dict[str, nn.Parameter] = {}
    e = adapter.entry
    out["workspace_entry.norm_s.weight"] = e.norm_s
    out["workspace_entry.norm_a.weight"] = e.norm_a
    out["workspace_entry.entry_a"] = e.entry_a
    out["workspace_entry.entry_b"] = e.entry_b
    out["workspace_entry.g_state_base"] = e.g_state_base
    out["workspace_entry.g_mix_base"] = e.g_mix_base
    out["workspace_entry.g_state_pass"] = e.g_state_pass
    out["workspace_entry.g_state_rem"] = e.g_state_rem
    out["workspace_entry.g_mix_pass"] = e.g_mix_pass
    out["workspace_entry.g_mix_rem"] = e.g_mix_rem
    for layer in cfg.mixer_layers:
        m = adapter.mixers[str(layer)]
        p = f"core_steps.{layer - cfg.core_start}.mixer."
        out[p + "norm.weight"] = m.norm
        out[p + "mix_a"] = m.mix_a
        out[p + "mix_b"] = m.mix_b
        out[p + "gamma"] = m.gamma
        out[p + "delta_kappa"] = m.delta_kappa
        out[p + "gamma_pass"] = m.gamma_pass
        out[p + "gamma_rem"] = m.gamma_rem
        out[p + "dkappa_pass"] = m.dkappa_pass
        out[p + "dkappa_rem"] = m.dkappa_rem
    for i in range(cfg.core_len):
        for target in adapter.targets:
            mod = adapter.lora_module(i, target)
            p = f"core_steps.{i}.layer.{target}."
            out[p + "lora_a"] = mod.lora_a
            out[p + "lora_b"] = mod.lora_b
            out[p + "pass_delta"] = mod.pass_delta
            out[p + "rem_delta"] = mod.rem_delta
    return out


def load_adapter_tensors(adapter: LoopAdapter, tensors: Dict[str, torch.Tensor]) -> None:
    """Copy an export's tensors into the adapter parameters (names and shapes must match)."""
    params = adapter_param_map(adapter)
    missing = [n for n in params if n not in tensors]
    extra = [n for n in tensors if n not in params]
    if missing or extra:
        raise ValueError(f"checkpoint tensors do not match the adapter: missing {missing[:3]}, extra {extra[:3]}")
    with torch.no_grad():
        for name, p in params.items():
            t = tensors[name]
            if tuple(t.shape) != tuple(p.shape):
                raise ValueError(f"{name}: checkpoint shape {tuple(t.shape)} != adapter {tuple(p.shape)}")
            p.copy_(t.to(dtype=p.dtype, device=p.device))


def save_checkpoint(adapter: LoopAdapter, out_dir, step: int,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    extra: Optional[dict] = None) -> ExportResult:
    """Write ckpt_<step>.safetensors + .json (v3 export) and, with an optimizer, ckpt_<step>.state.pt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"ckpt_{step}"
    res = export_adapter(adapter, stem)
    if optimizer is not None:
        state = {"step": int(step), "optimizer": optimizer.state_dict()}
        if extra:
            state.update(extra)
        torch.save(state, out_dir / f"ckpt_{step}.state.pt")
    return res


# ---- trainer ----------------------------------------------------------------


class Trainer:
    """Holds the frozen base, the adapter, the optimizer and the loss computation."""

    def __init__(self, cfg: LoopConfig, base: BaseModel, geo: ModelGeometry, *,
                 adapter: Optional[LoopAdapter] = None, device: str = "cpu",
                 lr: float = 1e-4, lora_lr: Optional[float] = 3e-5, gate_lr: Optional[float] = None,
                 weight_decay: float = 0.01, grad_clip: float = 1.0, logit_chunk: int = 512,
                 checkpoint: bool = True, seed: int = 0, include_gate: bool = False):
        self.cfg = cfg
        self.geo = geo
        self.device = torch.device(device)
        self.base = base.to(self.device)
        torch.manual_seed(seed)
        self.adapter = (adapter or LoopAdapter(cfg, include_gate=include_gate)).to(self.device)
        self.lr = float(lr)
        self.lora_lr = float(lora_lr if lora_lr is not None else lr)
        self.gate_lr = float(gate_lr if gate_lr is not None else lr)
        self.grad_clip = float(grad_clip)
        self.logit_chunk = int(logit_chunk)
        self.checkpoint = bool(checkpoint)
        self.optimizer = torch.optim.AdamW(
            build_param_groups(self.adapter, self.lr, self.lora_lr, self.gate_lr, weight_decay),
            betas=(0.9, 0.999), eps=1e-8,
        )
        self.base_cfg = dataclasses.replace(cfg, num_passes=1)

    def trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.adapter.parameters() if p.requires_grad]

    def compute_loss(self, input_ids: torch.Tensor, mask: torch.Tensor, *,
                     lam_kl: float = 0.0, checkpoint: Optional[bool] = None,
                     reduction: str = "mean") -> Dict[str, torch.Tensor]:
        """CE on supervised tokens (+ lam_kl * KL(unlooped base || adapter)) on the shifted sequence.

        `input_ids` [B, T], `mask` [B, T] (True = supervised token).  Position t predicts token t+1;
        the last position is not a target.
        """
        ckpt = self.checkpoint if checkpoint is None else checkpoint
        inp = input_ids[:, :-1]
        targets_tok = input_ids[:, 1:]
        sup = mask[:, 1:].to(torch.bool)

        hid_s = forward_hidden(inp, self.adapter, self.cfg, self.geo, self.base, checkpoint=ckpt)
        hid_b = None
        if lam_kl > 0:
            with torch.no_grad():
                hid_b = forward_hidden(inp, None, self.base_cfg, self.geo, self.base, checkpoint=False)

        b_idx, t_idx = sup.nonzero(as_tuple=True)
        n_sup = int(b_idx.numel())
        if n_sup == 0:
            zero = hid_s.sum() * 0.0
            return {"loss": zero, "ce": zero.detach(), "kl": zero.detach(), "n_sup": 0}

        h_s = hid_s[b_idx, t_idx]
        h_b = hid_b[b_idx, t_idx] if hid_b is not None else None
        tgt = targets_tok[b_idx, t_idx]

        ce_sum = hid_s.sum() * 0.0
        kl_sum = hid_s.sum() * 0.0
        for start in range(0, n_sup, self.logit_chunk):
            end = min(n_sup, start + self.logit_chunk)
            z_s = head_logits(h_s[start:end], self.base, self.geo)
            ce_sum = ce_sum + F.cross_entropy(z_s, tgt[start:end], reduction="sum")
            if h_b is not None:
                z_b = head_logits(h_b[start:end], self.base, self.geo)
                # KL(base || student): sum_v p_base (log p_base - log p_student)
                kl_sum = kl_sum + F.kl_div(F.log_softmax(z_s, dim=-1),
                                           F.softmax(z_b, dim=-1), reduction="sum")
        ce = ce_sum / float(n_sup)
        kl = kl_sum / float(n_sup) if h_b is not None else kl_sum
        loss = ce + float(lam_kl) * kl
        if reduction == "sum":
            loss = loss * float(n_sup)
        return {"loss": loss, "ce": ce.detach(), "kl": kl.detach(), "n_sup": n_sup}

    def optimizer_step(self, step: int, steps: int, *, warmup: Optional[int] = None) -> Dict[str, float]:
        """Clip gradients (1.0 global norm) and step AdamW with the schedule's LR for `step`."""
        if self.grad_clip and self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.trainable_params(), self.grad_clip)
        lrs = apply_lr(self.optimizer, step, steps, warmup=warmup)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return lrs


# ---- CLI --------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    from .base import DEFAULT_PACK

    ap = argparse.ArgumentParser(prog="python -m training.loop_glimmer.train",
                                 description="Loop-adapter SFT driver (frozen NVFP4 base)")
    ap.add_argument("--data", required=True, help="SFT JSONL (prompt/answer[/reasoning] per line)")
    ap.add_argument("--pack", default=DEFAULT_PACK, help="the frozen NVFP4 .basalt pack")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--out", required=True, help="output directory for ckpt_<step>.* and the log")
    ap.add_argument("--batch-size", type=int, default=1, help="sequences per micro-batch")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-lr", type=float, default=3e-5)
    ap.add_argument("--gate-lr", type=float, default=None, help="g_state_base LR (default: --lr)")
    ap.add_argument("--lam-kl", type=float, default=0.15, help="KL anchor weight (plan 3.3 V3 value; 0 disables the base run)")
    ap.add_argument("--freeze-lora-steps", type=int, default=0, help="gate-only warm-up steps")
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--logit-chunk", type=int, default=512, help="positions per head/CE chunk")
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--current-date", default=DEFAULT_CURRENT_DATE)
    ap.add_argument("--drop-truncated", action="store_true", default=False,
                    help="drop items longer than --seq-len (default: truncate)")
    ap.add_argument("--no-checkpointing", action="store_true", help="disable per-visit activation checkpointing")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None, help="ckpt_<step> stem (or .safetensors/.json) to resume from")
    ap.add_argument("--dry-run", action="store_true", help="stop after one optimizer step")
    return ap.parse_args(argv)


def _next_example_batches(examples, batch_size: int, seed: int) -> Iterator[Dict[str, torch.Tensor]]:
    epoch = 0
    while True:
        yielded = False
        for b in batches(examples, batch_size, shuffle=True, seed=seed + epoch):
            yielded = True
            yield b
        if not yielded:
            raise ValueError("no SFT examples to train on")
        epoch += 1


def _log_line(f, obj: dict) -> None:
    f.write(json.dumps(obj) + "\n")
    f.flush()


def run_training(args: argparse.Namespace, *, examples=None, trainer: Optional[Trainer] = None,
                 log_file=None) -> Trainer:
    """The training loop (CLI entry; tests can pass `examples` and a prebuilt `trainer`)."""
    from .base import BasePack

    steps = 1 if args.dry_run else int(args.steps)
    if steps <= 0:
        raise ValueError("--steps must be positive")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if examples is None:
        pack = BasePack(args.pack)
        tok = tokenizer_from_pack(pack)
        template = template_from_pack(pack)
        items = load_jsonl(args.data)
        examples = build_examples(items, tok, template, seq_len=args.seq_len,
                                  reasoning_effort=args.reasoning_effort,
                                  current_date=args.current_date,
                                  drop_truncated=args.drop_truncated)
        if not examples:
            raise ValueError("no usable SFT examples after rendering/truncation")
    if trainer is None:
        pack = BasePack(args.pack)
        cfg = LoopConfig()
        geo = ModelGeometry.from_pack(pack, cfg)
        base = base_from_pack(pack)
        trainer = Trainer(cfg, base, geo, device=args.device, lr=args.lr, lora_lr=args.lora_lr,
                          gate_lr=args.gate_lr, grad_clip=args.grad_clip, logit_chunk=args.logit_chunk,
                          checkpoint=not args.no_checkpointing, seed=args.seed)

    start_step = 0
    if args.resume:
        meta, tensors = load_export(args.resume)
        validate_checkpoint(meta, tensors, trainer.cfg)
        load_adapter_tensors(trainer.adapter, tensors)
        state_path = Path(args.resume).with_suffix(".state.pt")
        if state_path.exists():
            state = torch.load(state_path, map_location=trainer.device, weights_only=False)
            trainer.optimizer.load_state_dict(state["optimizer"])
            start_step = int(state.get("step", 0))  # ckpt_<step> holds `step` completed steps

    log_owned = log_file is None
    log = log_file or open(out_dir / "train.log", "a", encoding="utf-8")
    grad_accum = max(1, int(args.grad_accum))
    batch_iter = _next_example_batches(examples, args.batch_size, args.seed)
    frozen_now: Optional[bool] = None

    for step in range(start_step, steps):
        frozen = step < int(args.freeze_lora_steps)
        if frozen != frozen_now:
            set_lora_frozen(trainer.adapter, frozen)
            frozen_now = frozen
        trainer.optimizer.zero_grad(set_to_none=True)
        ce_total = kl_total = 0.0
        n_sup_total = 0
        t0 = time.time()
        for _ in range(grad_accum):
            b = next(batch_iter)
            loss_info = trainer.compute_loss(
                b["input_ids"].to(trainer.device), b["mask"].to(trainer.device),
                lam_kl=args.lam_kl,
            )
            (loss_info["loss"] / grad_accum).backward()
            ce_total += float(loss_info["ce"])
            kl_total += float(loss_info["kl"])
            n_sup_total += int(loss_info["n_sup"])
        lrs = trainer.optimizer_step(step, steps)
        diag = gate_diagnostics(trainer.adapter)
        if step % max(1, args.log_every) == 0 or step + 1 == steps:
            _log_line(log, {
                "step": step + 1,
                "steps": steps,
                "loss": ce_total / grad_accum + args.lam_kl * (kl_total / grad_accum),
                "ce": ce_total / grad_accum,
                "kl": kl_total / grad_accum,
                "n_sup": n_sup_total,
                "lr": lrs,
                "lora_frozen": frozen,
                "gate_diagnostics": diag,
                "sec": round(time.time() - t0, 4),
            })
        if args.ckpt_every and ((step + 1) % int(args.ckpt_every) == 0 or step + 1 == steps):
            save_checkpoint(trainer.adapter, out_dir, step + 1, optimizer=trainer.optimizer,
                            extra={"steps": steps, "lr": args.lr, "lora_lr": args.lora_lr})
    if log_owned:
        log.close()
    return trainer


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
