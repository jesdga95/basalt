"""Pure-Python mirror of the Basalt looped-adapter (museglimmer) contract.

Mirrors include/basalt/model/loop/{schedule,kernels}.hpp + src/model/loop/{schedule,kernels}.cu and
include/basalt/models/museglimmer/loop_hooks.hpp for the Phase 4 training harness.
"""

from .config import LoopConfig, TARGET_NAMES, REQUIRED_TARGETS
from .modules import CrossPassMixer, LoRALinear, WorkspaceEntry, grms
from .mirror import (
    LoopAdapter,
    LoopState,
    Visit,
    apply_post_visit,
    apply_pre_visit,
    qgkv_slices,
    run_visit,
    visit_list,
)

__all__ = [
    "LoopConfig",
    "TARGET_NAMES",
    "REQUIRED_TARGETS",
    "LoRALinear",
    "WorkspaceEntry",
    "CrossPassMixer",
    "LoopAdapter",
    "LoopState",
    "Visit",
    "visit_list",
    "run_visit",
    "apply_pre_visit",
    "apply_post_visit",
    "grms",
    "qgkv_slices",
]
