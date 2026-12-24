"""LoopConfig: the museglimmer loop geometry and adapter layout.

Mirrors the loop configuration of the Basalt contract: core [18, 34), T=2 passes, the four mixer
layers [19, 23, 27, 31], the 7+1 LoRA targets (include/basalt/models/museglimmer/loop_hooks.hpp
kLoopTargetNames) and the loop_config fields read by the v3 gated_workspace checkpoint reader
(plan 4.2).  Widths default to Amuse-Glummer 30B (Muse Glimmer 1.5), but every dimension is a
parameter so the unit tests can run tiny shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

# kLoopTargetNames order (include/basalt/models/museglimmer/loop_hooks.hpp:32-35).
TARGET_NAMES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "self_attn.gate",
)
# kLoopRequiredTargets = kLoopAttnGate: the first seven are required, the eighth is optional.
REQUIRED_TARGETS: int = 7


@dataclass(frozen=True)
class LoopConfig:
    # Model geometry (Amuse-Glummer 30B / Muse Glimmer 1.5).
    n_layers: int = 52
    n_embd: int = 6656
    n_head: int = 32
    n_kv: int = 2
    hd: int = 128
    n_ff: int = 19968

    # Loop placement: prelude [0, core_start), core [core_start, core_end), coda [core_end, n_layers).
    core_start: int = 18
    core_end: int = 34
    coda_lora_layers: int = 0
    num_passes: int = 2  # T
    max_passes: int = 2
    max_trained_passes: int = 2
    mixer_layers: Tuple[int, ...] = (19, 23, 27, 31)

    # Adapter ranks / widths.
    lora_rank: int = 16
    lora_alpha: float = 32.0
    entry_rank: int = 32
    mixer_rank: int = 32

    # Contract fields.  LoopCD guidance is refused by the v3 reader whenever omega != 0.
    loop_cd_omega: float = 0.0
    delta_rms_match: bool = True  # mandatory true in v3
    mode: str = "gated_workspace"

    # ---- derived geometry -------------------------------------------------

    @property
    def qd(self) -> int:
        """Query / attention-gate width: n_head * hd (4096)."""
        return self.n_head * self.hd

    @property
    def kd(self) -> int:
        """Key / value width: n_kv * hd (256)."""
        return self.n_kv * self.hd

    @property
    def qgkv_out(self) -> int:
        """Stacked qgkv product rows: 2*qd + 2*kd (8704)."""
        return 2 * self.qd + 2 * self.kd

    @property
    def core_len(self) -> int:
        return self.core_end - self.core_start

    @property
    def n_slots(self) -> int:
        """Rows of every *_pass / *_rem table: max_passes - 1 (1 at max_passes=2)."""
        return self.max_passes - 1

    @property
    def max_slot(self) -> int:
        """Slot cap: max_trained_passes - 2 (0 at max_trained_passes=2)."""
        return self.max_trained_passes - 2

    def slot(self, idx: int) -> int:
        """clamp(idx, 0, min(n_slots - 1, max_slot)) as schedule.hpp Config::slot."""
        cap = self.n_slots - 1
        if self.max_slot >= 0:
            cap = min(cap, self.max_slot)
        return max(0, min(int(idx), cap))

    def in_core(self, layer: int) -> bool:
        return self.core_start <= layer < self.core_end

    def has_mixer(self, layer: int) -> bool:
        return layer in self.mixer_layers

    @property
    def fan_in_scale(self) -> float:
        """Residual fan-in scale 1/sqrt(T) (roadmap Phase 4).

        The Basalt visit math itself carries no 1/sqrt(T) factor (kernels.hpp / plan 1.3), so this
        is exposed for adapter initialization and experiments, not applied in the forward.
        """
        return 1.0 / math.sqrt(self.num_passes)

    @property
    def mixer_widths(self) -> Tuple[int, ...]:
        """The four mixers' per-position width (full residual width H each)."""
        return tuple(self.n_embd for _ in self.mixer_layers)

    # ---- LoRA targets ----------------------------------------------------

    def target_dims(self) -> Dict[str, Tuple[int, int]]:
        """(in, out) per target, as loop_model_spec's targets list (hooks.cpp:36-39)."""
        E, qd, kd, F = self.n_embd, self.qd, self.kd, self.n_ff
        dims = {
            "self_attn.q_proj": (E, qd),
            "self_attn.k_proj": (E, kd),
            "self_attn.v_proj": (E, kd),
            "self_attn.o_proj": (qd, E),
            "mlp.gate_proj": (E, F),
            "mlp.up_proj": (E, F),
            "mlp.down_proj": (F, E),
            "self_attn.gate": (E, qd),
        }
        return {name: dims[name] for name in TARGET_NAMES}

    def __post_init__(self) -> None:
        if self.n_layers <= 0 or self.n_embd <= 0 or self.hd <= 0:
            raise ValueError("geometry must be positive")
        if not (0 < self.core_start < self.core_end <= self.n_layers):
            raise ValueError("require 0 < core_start < core_end <= n_layers")
        if self.core_start < 4 or self.core_end > 48:
            raise ValueError("core must sit inside the model spec bounds [4, 48)")
        if self.num_passes < 1:
            raise ValueError("num_passes must be >= 1")
        if self.max_passes < 2:
            raise ValueError("max_passes must be >= 2")
        if self.num_passes > self.max_trained_passes:
            raise ValueError("num_passes exceeds max_trained_passes")
        if self.max_trained_passes > self.max_passes:
            raise ValueError("max_trained_passes exceeds max_passes")
        if list(self.mixer_layers) != sorted(set(self.mixer_layers)):
            raise ValueError("mixer_layers must be unique and increasing")
        for l in self.mixer_layers:
            if not self.in_core(l):
                raise ValueError(f"mixer layer {l} is outside the core")
        if self.coda_lora_layers < 0 or self.core_end + self.coda_lora_layers > self.n_layers:
            raise ValueError("coda_lora_layers out of range")
        if self.lora_rank <= 0 or self.entry_rank <= 0 or self.mixer_rank <= 0:
            raise ValueError("ranks must be positive")
        if self.lora_rank > 4096 or self.entry_rank > 4096 or self.mixer_rank > 4096:
            raise ValueError("ranks must fit the checkpoint reader (1..4096)")
        if self.loop_cd_omega != 0:
            raise ValueError("LoopCD guidance (loop_cd_omega != 0) is refused by the v3 reader")
        if not self.delta_rms_match:
            raise ValueError("delta_rms_match=false is refused by the v3 reader")
        if self.mode != "gated_workspace":
            raise ValueError(f"unsupported loop mode {self.mode!r}")
