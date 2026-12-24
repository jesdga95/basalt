"""The visit schedule and one-visit forward of the Basalt loop contract (plan 1.3-1.4).

Sources of truth:
  src/model/loop/schedule.cpp          schedule() visit order and flags
  src/models/museglimmer/loop/hooks.cpp loop_slot() per-visit KV slot, loop_decode_slice()
  include/basalt/model/loop/kernels.hpp LoopEntry / LoopMixer / LoopLora arithmetic
  docs/roadmaps/looped-glimmer-design.md §2.1, §3

Precision / rounding points (plan 1.4):
  - Base weights are frozen and never differentiated: no base-weight rounding op sits inside the
    gradient path in v1, so no STE is needed for them (the optional fake-quant shadow is off).
  - Entry, mixer and LoRA rows are computed in FP32 (kernel contract).  Residual rows are FP32.
  - Optional bf16 casts of LoRA factors / NVFP4 activation emulation go through
    modules.straight_through / modules.ste_bf16 (forward = rounded, backward = identity).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from .config import LoopConfig, TARGET_NAMES
from .modules import CrossPassMixer, LoRALinear, WorkspaceEntry


# ---- schedule -------------------------------------------------------------


@dataclass
class Visit:
    """One visit of a layer (mirrors LoopStep / model::loop::Visit).

    pass_no is Visit::pass (the field name `pass` is a Python keyword).  kv_slot is -1 where a
    layer has no slot (none in museglimmer; every visit of a base layer or of the core's extra
    pass owns a slot: layer for pass 0, n_layers + (p-1)*CL + (l - core_start) for pass p >= 1).
    """

    layer: int
    pass_no: int = 0
    core: int = -1
    final: bool = True
    save_anchor: bool = False
    entry: bool = False
    mixer: int = -1
    lora: int = -1
    save_mprev: bool = False
    materialize: bool = False
    kv_slot: int = -1


def visit_list(cfg: LoopConfig, lb: int = 0, le: Optional[int] = None) -> List[Visit]:
    """The visits of the schedule in order (schedule.cpp:schedule for Config(passes=T))."""
    if le is None:
        le = cfg.n_layers
    runs = cfg.num_passes >= 2 and lb <= cfg.core_start and cfg.core_end <= le
    visits: List[Visit] = []

    def coda_lora(s: Visit) -> None:
        if (cfg.num_passes >= 2 and s.layer >= cfg.core_end
                and s.layer < cfg.core_end + cfg.coda_lora_layers):
            s.lora = (cfg.num_passes - 1) * cfg.core_len + (s.layer - cfg.core_end)

    if not runs:
        for l in range(lb, le):
            s = Visit(layer=l, kv_slot=l)
            coda_lora(s)
            visits.append(s)
        return visits

    CL = cfg.core_len
    # prelude + core pass 0
    for l in range(lb, cfg.core_end):
        s = Visit(layer=l, kv_slot=l)
        if cfg.in_core(l):
            s.core = l - cfg.core_start
            s.final = False
        s.save_anchor = l == cfg.core_start
        s.save_mprev = l == cfg.core_end - 1
        s.materialize = s.save_mprev or (l + 1 == cfg.core_start)
        visits.append(s)

    # passes p >= 1 over the core
    for p in range(1, cfg.num_passes):
        for i in range(CL):
            l = cfg.core_start + i
            s = Visit(
                layer=l,
                pass_no=p,
                core=i,
                final=(p + 1 == cfg.num_passes),
                entry=(i == 0),
                lora=(p - 1) * CL + i,
                kv_slot=cfg.n_layers + (p - 1) * CL + i,
            )
            if cfg.has_mixer(l):
                s.mixer = s.lora
            s.save_mprev = i == CL - 1 and p + 1 < cfg.num_passes
            s.materialize = s.save_mprev or (i + 1 < CL and cfg.has_mixer(l + 1))
            visits.append(s)

    # coda
    for l in range(cfg.core_end, le):
        s = Visit(layer=l, kv_slot=l)
        coda_lora(s)
        visits.append(s)
    return visits


# ---- residual rows / entry / mixer ---------------------------------------


@dataclass
class LoopState:
    R: torch.Tensor
    anchor: Optional[torch.Tensor] = None
    mprev: Optional[torch.Tensor] = None


def _pass_slots(visit: Visit, cfg: LoopConfig):
    pi = cfg.slot(visit.pass_no - 1)
    ri = cfg.slot(cfg.num_passes - 1 - visit.pass_no)
    return pi, ri


def apply_pre_visit(state: LoopState, visit: Visit, adapter: "LoopAdapter",
                    cfg: LoopConfig) -> LoopState:
    """ANCHOR save, then workspace entry and cross-pass mixer on the FP32 residual rows."""
    if visit.save_anchor:
        state.anchor = state.R
    R = state.R
    if visit.pass_no >= 1:
        pi, ri = _pass_slots(visit, cfg)
        if visit.entry:
            if state.anchor is None or state.mprev is None:
                raise ValueError("workspace entry needs ANCHOR and M before pass >= 1")
            R = adapter.entry(state.anchor, state.mprev, pi, ri)
        if visit.mixer >= 0:
            if state.mprev is None:
                raise ValueError("cross-pass mixer needs M before pass >= 1")
            R = adapter.mixers[str(visit.layer)](R, state.mprev, pi, ri)
    state.R = R
    return state


def apply_post_visit(state: LoopState, visit: Visit) -> LoopState:
    if visit.save_mprev:
        state.mprev = state.R
    return state


def run_visit(state: LoopState, visit: Visit, layer_fn: Callable[[torch.Tensor, Visit], torch.Tensor],
              adapter: "LoopAdapter", cfg: LoopConfig) -> LoopState:
    """One visit: entry/mixer -> layer_fn (base + LoRA deltas) -> save M when flagged."""
    apply_pre_visit(state, visit, adapter, cfg)
    state.R = layer_fn(state.R, visit)
    apply_post_visit(state, visit)
    return state


# ---- adapter container ----------------------------------------------------


class LoopAdapter(nn.Module):
    """The trainable tables of plan 1.2: entry, 4 mixers, core LoRAs for 7+1 targets."""

    def __init__(self, cfg: LoopConfig, include_gate: bool = False):
        super().__init__()
        self.cfg = cfg
        self.include_gate = include_gate
        self.entry = WorkspaceEntry(
            cfg.n_embd, cfg.entry_rank, n_slots=cfg.n_slots, max_slot=cfg.max_slot,
            delta_rms_match=cfg.delta_rms_match,
        )
        self.mixers = nn.ModuleDict({
            str(l): CrossPassMixer(
                cfg.n_embd, cfg.mixer_rank, n_slots=cfg.n_slots, max_slot=cfg.max_slot,
                delta_rms_match=cfg.delta_rms_match,
            )
            for l in cfg.mixer_layers
        })
        targets = TARGET_NAMES if include_gate else TARGET_NAMES[:7]
        self.targets = targets
        dims = cfg.target_dims()
        self.loras = nn.ModuleDict({
            str(i): nn.ModuleDict({
                self.tkey(t): LoRALinear(
                    dims[t][0], dims[t][1], rank=cfg.lora_rank, alpha=cfg.lora_alpha,
                    n_slots=cfg.n_slots, max_slot=cfg.max_slot,
                )
                for t in targets
            })
            for i in range(cfg.core_len)
        })

    @staticmethod
    def tkey(target: str) -> str:
        """ModuleDict-safe key for a target name (PyTorch forbids dots in module names)."""
        return target.replace(".", "__")

    def lora_module(self, core: int, target: str) -> LoRALinear:
        return self.loras[str(core)][self.tkey(target)]

    @property
    def lora_scale(self) -> float:
        return self.cfg.lora_alpha / float(self.cfg.lora_rank)

    def lora_delta(self, x: torch.Tensor, visit: Visit, target: str) -> torch.Tensor:
        """The target's LoRA delta on a pass >= 1 core visit (visit.lora >= 0)."""
        if visit.lora < 0:
            return torch.zeros(x.shape[0], 0, dtype=torch.float32, device=x.device)
        core = visit.layer - self.cfg.core_start
        pi, ri = _pass_slots(visit, self.cfg)
        return self.lora_module(core, target)(x, pi, ri)


# ---- product slices (design §3 / loop_decode_slice) -----------------------


def qgkv_slices(cfg: LoopConfig):
    """Stacked qgkv product slices: ordered (target, offset, width) per loop_decode_slice."""
    qd, kd = cfg.qd, cfg.kd
    return [
        ("self_attn.q_proj", 0, qd),
        ("self_attn.gate", qd, qd),
        ("self_attn.k_proj", 2 * qd, kd),
        ("self_attn.v_proj", 2 * qd + kd, kd),
    ]


@dataclass
class LayerWeights:
    """Frozen base projections of one core layer (dequantized, FP32 mirrors)."""

    qgkv: torch.Tensor  # [2*qd + 2*kd, H]
    o: torch.Tensor     # [H, qd]
    gate: torch.Tensor  # [F, H]
    up: torch.Tensor    # [F, H]
    down: torch.Tensor  # [H, F]


def project_visit_layer(x: torch.Tensor, w: LayerWeights, visit: Visit, adapter: LoopAdapter,
                        cfg: LoopConfig) -> Dict[str, torch.Tensor]:
    """Base products + per-target LoRA deltas for one visit (q, k, v, gate, up).

    The qgkv delta lands on the slice of the FP32 stacked product before attention prep; gate/up
    are two products before SwiGLU, each with its own delta.  The o and down products take a
    different input (attention output, MLP intermediate) and are computed by project_o/project_down.
    """
    xf = x.float()
    qgkv = xf @ w.qgkv.float().t()
    if visit.lora >= 0:
        sl = qgkv_slices(cfg)
        pieces = []
        cursor = 0
        for target, off, width in sl:
            if off > cursor:
                pieces.append(qgkv[:, cursor:off])
            if target in adapter.targets:
                pieces.append(qgkv[:, off:off + width] + adapter.lora_delta(xf, visit, target))
            else:
                pieces.append(qgkv[:, off:off + width])
            cursor = off + width
        if cursor < qgkv.shape[-1]:
            pieces.append(qgkv[:, cursor:])
        qgkv = torch.cat(pieces, dim=-1)

    gate = xf @ w.gate.float().t()
    up = xf @ w.up.float().t()
    if visit.lora >= 0:
        gate = gate + adapter.lora_delta(xf, visit, "mlp.gate_proj")
        up = up + adapter.lora_delta(xf, visit, "mlp.up_proj")
    return {"qgkv": qgkv, "gate": gate, "up": up}


def project_o(attn_out: torch.Tensor, w: LayerWeights, visit: Visit,
              adapter: LoopAdapter) -> torch.Tensor:
    """The o product rows (before add_norm_pack) with the o_proj delta."""
    af = attn_out.float()
    y = af @ w.o.float().t()
    if visit.lora >= 0:
        y = y + adapter.lora_delta(af, visit, "self_attn.o_proj")
    return y


def project_down(h: torch.Tensor, w: LayerWeights, visit: Visit, adapter: LoopAdapter) -> torch.Tensor:
    """The down product (before ffn_end) with the down_proj delta on its output rows."""
    hf = h.float()
    y = hf @ w.down.float().t()
    if visit.lora >= 0:
        y = y + adapter.lora_delta(hf, visit, "mlp.down_proj")
    return y
