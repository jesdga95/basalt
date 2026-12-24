"""Adapter modules mirroring the Basalt loop kernels (FP32 rows, exact formulas).

Sources of truth:
  include/basalt/model/loop/kernels.hpp           (LoopEntry, LoopMixer, LoopLora comments)
  src/model/loop/kernels.cu                       (grms/entry/mixer kernels, kEps = 1e-6)
  src/model/loop/schedule.cpp                     (fold_lora_b, fold_gate)
  docs/roadmaps/looped-glimmer-design.md §3       (targets and slices)
  research plan 1.2-1.4, 4.2-4.3                 (init, shapes, unfolded parameters)

The mirror trains the *unfolded* parameters: base, pass row and rem row stay separate; the host
fold is applied only at export/load, never here.  Base weights are frozen (requires_grad=False).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .config import LoopConfig, TARGET_NAMES

EPS = 1e-6  # kEps in src/model/loop/kernels.cu


# ---- shared math helpers --------------------------------------------------


def grms(x: torch.Tensor, weight: Optional[torch.Tensor] = None, eps: float = EPS,
         return_rms: bool = False):
    """Grouped (weighted) RMSNorm: y = x * rsqrt(mean(x^2) + eps) * w (w null: 1); fp32 rows."""
    xf = x.float()
    ms = xf.pow(2).mean(dim=-1, keepdim=True) + eps
    rms = ms.sqrt()
    y = xf / rms
    if weight is not None:
        y = y * weight.float()
    if return_rms:
        return y, rms
    return y


def rms_of(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """sqrt(mean(x^2) + eps) over the last dimension, fp32 (the kernels' rms)."""
    return (x.float().pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()


def straight_through(x: torch.Tensor, fn) -> torch.Tensor:
    """Forward value fn(x); backward passes the gradient through unchanged (STE).

    Plan 1.4: used where a rounding op sits inside a differentiable path (optional NVFP4
    activation emulation, explicit bf16 casts of LoRA factors).
    """
    y = fn(x)
    return x + (y - x).detach()


def ste_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round to bf16 in the forward, identity in the backward."""
    return straight_through(x, lambda t: t.to(torch.bfloat16).to(t.dtype))


def _clamp_slot(idx: int, n_slots: int, max_slot: int) -> int:
    cap = n_slots - 1
    if max_slot >= 0:
        cap = min(cap, max_slot)
    return max(0, min(int(idx), cap))


# ---- LoRA -----------------------------------------------------------------


class LoRALinear(nn.Module):
    """Frozen base linear + per-pass rank-r LoRA (unfolded A, B, pass_delta, rem_delta).

    y = W x + [ B ( (1 + pass_delta[pi] + rem_delta[ri]) * (A x) ) ] * (alpha / rank)

    A ~ N(0, 1/in), B = 0 at init.  The delta is computed in FP32 (kernel contract: FP32 rows).
    With no base weight the module returns the delta alone (used for the qgkv slices).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 16,
        alpha: float = 32.0,
        n_slots: int = 1,
        max_slot: int = 0,
        base_weight: Optional[torch.Tensor] = None,
        gate: bool = True,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.n_slots = max(1, int(n_slots))
        self.max_slot = int(max_slot)
        self.has_pass_gates = bool(gate)

        self.lora_a = nn.Parameter(torch.randn(self.rank, self.in_features) / math.sqrt(self.in_features))
        self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank))
        if self.has_pass_gates:
            self.pass_delta = nn.Parameter(torch.zeros(self.n_slots, self.rank))
            self.rem_delta = nn.Parameter(torch.zeros(self.n_slots, self.rank))
        else:
            self.register_parameter("pass_delta", None)
            self.register_parameter("rem_delta", None)

        if base_weight is not None:
            w = base_weight.detach().clone()
            if tuple(w.shape) != (self.out_features, self.in_features):
                raise ValueError(
                    f"base_weight shape {tuple(w.shape)} != {(self.out_features, self.in_features)}"
                )
            self.register_buffer("base_weight", w)
        else:
            self.base_weight = None

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)

    def delta(self, x: torch.Tensor, p_idx: int = 0, r_idx: int = 0) -> torch.Tensor:
        """[B (gate * (A x))] * alpha/rank in FP32."""
        xf = x.float()
        h = xf @ self.lora_a.t()
        if self.has_pass_gates:
            pi = _clamp_slot(p_idx, self.n_slots, self.max_slot)
            ri = _clamp_slot(r_idx, self.n_slots, self.max_slot)
            gate = 1.0 + self.pass_delta[pi] + self.rem_delta[ri]
            h = h * gate
        d = h @ self.lora_b.t()
        return d * self.scale

    def forward(self, x: torch.Tensor, p_idx: int = 0, r_idx: int = 0) -> torch.Tensor:
        d = self.delta(x, p_idx, r_idx)
        if self.base_weight is not None:
            base = x.float() @ self.base_weight.float().t()
            return base + d
        return d


# ---- workspace entry ------------------------------------------------------


class WorkspaceEntry(nn.Module):
    """R = A + gs (match(GRMS(M), A) - A) + gm match(B_e (A_e [GRMS(M); GRMS(A)]), A).

    Exact kernel form (entry_kernel):
      ns = GRMS(M) with norm_s; na, a_rms = GRMS(A) with norm_a (a_rms includes eps)
      delta = B_e (A_e [ns; na])
      gs = tanh(g_state_base + g_state_pass[pi] + g_state_rem[ri])  (per channel)
      gm = tanh(g_mix_base   + g_mix_pass[pi]   + g_mix_rem[ri])
      R = A + gs (ns * a_rms/s_rms - A) + gm * (delta * a_rms/d_rms)
    At init all gates are 0 -> R == A exactly.
    """

    def __init__(self, hidden: int, rank: int = 32, n_slots: int = 1, max_slot: int = 0,
                 delta_rms_match: bool = True):
        super().__init__()
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.n_slots = max(1, int(n_slots))
        self.max_slot = int(max_slot)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm_s = nn.Parameter(torch.ones(self.hidden))
        self.norm_a = nn.Parameter(torch.ones(self.hidden))
        self.entry_a = nn.Parameter(
            torch.randn(self.rank, 2 * self.hidden) / math.sqrt(2 * self.hidden)
        )
        b_scale = 1.0 / math.sqrt(self.rank) if self.delta_rms_match else 1e-3
        self.entry_b = nn.Parameter(torch.randn(self.hidden, self.rank) * b_scale)

        self.g_state_base = nn.Parameter(torch.zeros(self.hidden))
        self.g_mix_base = nn.Parameter(torch.zeros(self.hidden))
        self.g_state_pass = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.g_state_rem = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.g_mix_pass = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.g_mix_rem = nn.Parameter(torch.zeros(self.n_slots, self.hidden))

    def forward(self, anchor: torch.Tensor, mprev: torch.Tensor, p_idx: int = 0,
                r_idx: int = 0) -> torch.Tensor:
        af = anchor.float()
        mf = mprev.float()
        ns = grms(mf, self.norm_s)
        na, rms_a = grms(af, self.norm_a, return_rms=True)
        cat = torch.cat([ns, na], dim=-1)
        delta = (cat @ self.entry_a.t()) @ self.entry_b.t()

        pi = _clamp_slot(p_idx, self.n_slots, self.max_slot)
        ri = _clamp_slot(r_idx, self.n_slots, self.max_slot)
        gs = torch.tanh(self.g_state_base + self.g_state_pass[pi] + self.g_state_rem[ri])
        gm = torch.tanh(self.g_mix_base + self.g_mix_pass[pi] + self.g_mix_rem[ri])

        s_rms = rms_of(ns)
        s_hat = ns * (rms_a / s_rms)
        if self.delta_rms_match:
            d_rms = rms_of(delta)
            d = delta * (rms_a / d_rms)
        else:
            d = delta
        return af + gs * (s_hat - af) + gm * d


# ---- cross-pass mixer -----------------------------------------------------


class CrossPassMixer(nn.Module):
    """R = R + dk * R + g * match(B_m (A_m GRMS(M)), R).

    Exact kernel form (mixer_kernel):
      u = GRMS(M) with norm; delta = B_m (A_m u)
      x_rms = rms(R), d_rms = rms(delta)
      g  = tanh(gamma + gamma_pass[pi] + gamma_rem[ri])
      dk = tanh(delta_kappa + dkappa_pass[pi] + dkappa_rem[ri])
      R' = R + dk * R + g * (delta * x_rms / d_rms)
    At init all gates are 0 -> R' == R exactly.
    """

    def __init__(self, hidden: int, rank: int = 32, n_slots: int = 1, max_slot: int = 0,
                 delta_rms_match: bool = True):
        super().__init__()
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.n_slots = max(1, int(n_slots))
        self.max_slot = int(max_slot)
        self.delta_rms_match = bool(delta_rms_match)

        self.norm = nn.Parameter(torch.ones(self.hidden))
        self.mix_a = nn.Parameter(torch.randn(self.rank, self.hidden) / math.sqrt(self.hidden))
        b_scale = 1.0 / math.sqrt(self.rank) if self.delta_rms_match else 1e-3
        self.mix_b = nn.Parameter(torch.randn(self.hidden, self.rank) * b_scale)

        self.gamma = nn.Parameter(torch.zeros(self.hidden))
        self.delta_kappa = nn.Parameter(torch.zeros(self.hidden))
        self.gamma_pass = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.gamma_rem = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.dkappa_pass = nn.Parameter(torch.zeros(self.n_slots, self.hidden))
        self.dkappa_rem = nn.Parameter(torch.zeros(self.n_slots, self.hidden))

    def forward(self, R: torch.Tensor, mprev: torch.Tensor, p_idx: int = 0,
                r_idx: int = 0) -> torch.Tensor:
        rf = R.float()
        u = grms(mprev.float(), self.norm)
        delta = (u @ self.mix_a.t()) @ self.mix_b.t()

        pi = _clamp_slot(p_idx, self.n_slots, self.max_slot)
        ri = _clamp_slot(r_idx, self.n_slots, self.max_slot)
        g = torch.tanh(self.gamma + self.gamma_pass[pi] + self.gamma_rem[ri])
        dk = torch.tanh(self.delta_kappa + self.dkappa_pass[pi] + self.dkappa_rem[ri])

        if self.delta_rms_match:
            x_rms = rms_of(rf)
            d_rms = rms_of(delta)
            d = delta * (x_rms / d_rms)
        else:
            d = delta
        return rf + dk * rf + g * d


# ---- shape helpers (plan 4.3) --------------------------------------------


def adapter_tensor_shapes(cfg: LoopConfig, include_gate: bool = False) -> Dict[str, Tuple[int, ...]]:
    """Tensor names and exact shapes of the v3 gated_workspace export for this config.

    10 entry tensors + 9 per mixer + 4 per (core step, target) LoRA table.
    At T=2: 10 + 4*9 + 16*7*4 = 494 tensors (558 with the optional 8th target).
    """
    H = cfg.n_embd
    er, mr, r = cfg.entry_rank, cfg.mixer_rank, cfg.lora_rank
    S = cfg.n_slots
    targets = TARGET_NAMES if include_gate else TARGET_NAMES[:7]
    dims = cfg.target_dims()

    shapes: Dict[str, Tuple[int, ...]] = {}
    # workspace entry
    shapes["workspace_entry.norm_s.weight"] = (H,)
    shapes["workspace_entry.norm_a.weight"] = (H,)
    shapes["workspace_entry.entry_a"] = (er, 2 * H)
    shapes["workspace_entry.entry_b"] = (H, er)
    shapes["workspace_entry.g_state_base"] = (H,)
    shapes["workspace_entry.g_mix_base"] = (H,)
    shapes["workspace_entry.g_state_pass"] = (S, H)
    shapes["workspace_entry.g_state_rem"] = (S, H)
    shapes["workspace_entry.g_mix_pass"] = (S, H)
    shapes["workspace_entry.g_mix_rem"] = (S, H)

    # mixers (core index i = layer - core_start)
    for layer in cfg.mixer_layers:
        i = layer - cfg.core_start
        p = f"core_steps.{i}.mixer."
        shapes[p + "norm.weight"] = (H,)
        shapes[p + "mix_a"] = (mr, H)
        shapes[p + "mix_b"] = (H, mr)
        shapes[p + "gamma"] = (H,)
        shapes[p + "delta_kappa"] = (H,)
        shapes[p + "gamma_pass"] = (S, H)
        shapes[p + "gamma_rem"] = (S, H)
        shapes[p + "dkappa_pass"] = (S, H)
        shapes[p + "dkappa_rem"] = (S, H)

    # core LoRAs: one table per (extra pass, core layer, target)
    n_tables = max(0, cfg.num_passes - 1) * cfg.core_len
    for i in range(n_tables):
        for t in targets:
            in_dim, out_dim = dims[t]
            p = f"core_steps.{i}.layer.{t}."
            shapes[p + "lora_a"] = (r, in_dim)
            shapes[p + "lora_b"] = (out_dim, r)
            shapes[p + "pass_delta"] = (S, r)
            shapes[p + "rem_delta"] = (S, r)
    return shapes
