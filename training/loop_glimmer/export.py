"""Export the loop adapter as a v3 `gated_workspace` checkpoint: .safetensors + .json sidecar.

Sources of truth:
  src/model/loop/checkpoint.cpp          find_files, Tensors::get, read_v3_gated_workspace, Checkpoint::summary
  src/model/loop/schedule.cpp            fold_gate / fold_lora_b (the reader folds; export writes raw parameters)
  tests/models/museglimmer/loop_ckpt_test.cpp   the names, shapes and folds the reader is tested against
  plan 4.1-4.5                           files and top-level JSON, loop_config, tensor names/shapes, refusals

Every tensor is written as F32 (the fp32 masters, no rounding).  The reader folds the gates and the LoRA B
from the per-pass/per-rank rows at load (plan 4.4): the export carries the unfolded parameters and never
pre-folds.  `validate_checkpoint(meta, tensors)` is the reader's acceptance check in Python, raising
`ExportRefusal` with a message naming the offending item before anything is written.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from safetensors.torch import load_file, save_file

from .config import LoopConfig, TARGET_NAMES
from .mirror import LoopAdapter

# The museglimmer model spec the reader checks against (src/models/museglimmer/loop/hooks.cpp loop_model_spec):
# n_layers 52, n_embd 6656, hc 1, min_core_lb 4, max_core_le 48.
MODEL = LoopConfig()
HC_COUNT = 1
MIN_CORE_LB = 4  # loop_model_spec min_core_lb
MAX_CORE_LE = 48  # loop_model_spec max_core_le
SCHEMA_VERSION = 3
SCHEMA_MODE = "gated_workspace"

# The 10 workspace_entry tensors and their shapes (H = hidden * hc; er = entry_rank; S = max_passes - 1).
ENTRY_SUFFIXES = (
    "norm_s.weight",
    "norm_a.weight",
    "entry_a",
    "entry_b",
    "g_state_base",
    "g_mix_base",
    "g_state_pass",
    "g_state_rem",
    "g_mix_pass",
    "g_mix_rem",
)
# The 9 mixer tensors per core mixer layer (mr = mixer_rank).
MIXER_SUFFIXES = (
    "norm.weight",
    "mix_a",
    "mix_b",
    "gamma",
    "delta_kappa",
    "gamma_pass",
    "gamma_rem",
    "dkappa_pass",
    "dkappa_rem",
)
# The 4 tensors per (core visit, target) LoRA table; a coda visit carries lora_a/lora_b only.
LORA_SUFFIXES = ("lora_a", "lora_b", "pass_delta", "rem_delta")
CODA_SUFFIXES = ("lora_a", "lora_b")


class ExportRefusal(ValueError):
    """A checkpoint the v3 reader would refuse; the message names the offending item (plan 4.5)."""


# ---- JSON ------------------------------------------------------------------


def _number(x: Union[int, float]) -> Union[int, float]:
    """Write an integral float as a JSON integer (0.0 -> 0, 32.0 -> 32); anything else stays a float."""
    xf = float(x)
    return int(xf) if xf == int(xf) else xf


def loop_config_json(cfg: LoopConfig) -> dict:
    """loop_config for the v1 adapter (plan 4.2): core [18, 34), coda 0, 4 mixers, T = 2."""
    return {
        "mode": cfg.mode,
        "core_start": int(cfg.core_start),
        "core_end": int(cfg.core_end),
        "coda_lora_layers": int(cfg.coda_lora_layers),
        "num_passes": int(cfg.num_passes),
        "max_passes": int(cfg.max_passes),
        "max_trained_passes": int(cfg.max_trained_passes),
        "hidden_size": int(cfg.n_embd),
        "hc_count": HC_COUNT,
        "entry_rank": int(cfg.entry_rank),
        "mixer_rank": int(cfg.mixer_rank),
        "lora_alpha": _number(cfg.lora_alpha),
        "per_pass_conditioning": True,
        "delta_rms_match": bool(cfg.delta_rms_match),
        "loop_cd_omega": _number(cfg.loop_cd_omega),
        "loop_cd_ref": "first",
        "loop_cd_rms_match": True,
        "loop_cd_rms_mode": "per_stream",
        "s_hat_mode": "rms_match",
        "mixer_source": "core_exit",
        "mixer_layers": [int(l) for l in cfg.mixer_layers],
    }


def checkpoint_json(cfg: LoopConfig) -> dict:
    """The top-level JSON: {"version": 3, "T_max": 2, "loop_config": {...}} (plan 4.1)."""
    return {
        "version": SCHEMA_VERSION,
        "T_max": int(cfg.max_trained_passes),
        "loop_config": loop_config_json(cfg),
    }


# ---- reading the JSON back, strictly as checkpoint.cpp does ---------------


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _req_num(lc: dict, key: str):
    v = lc.get(key)
    if not _is_number(v):
        raise ExportRefusal(f"loop adapter: loop_config.{key} is missing" if key not in lc
                            else f"loop adapter: loop_config.{key} must be a number")
    if not (-1e6 <= float(v) <= 1e6):
        raise ExportRefusal(f"loop adapter: loop_config.{key} is out of range")
    return float(v)


def _req_int(lc: dict, key: str) -> int:
    v = _req_num(lc, key)
    if v != math.trunc(v):
        raise ExportRefusal(f"loop adapter: loop_config.{key} must be an integer")
    return int(v)


def _opt_int(lc: dict, key: str, default: int) -> int:
    if key not in lc:
        return default
    return _req_int(lc, key)


def _req_bool(lc: dict, key: str) -> bool:
    v = lc.get(key)
    if not isinstance(v, bool):
        raise ExportRefusal(f"loop adapter: loop_config.{key} must be a boolean")
    return v


def _opt_bool(lc: dict, key: str, default: bool) -> bool:
    if key not in lc:
        return default
    return _req_bool(lc, key)


def _opt_text(lc: dict, key: str, value: str) -> None:
    if key in lc and lc[key] != value:
        raise ExportRefusal(f"loop adapter: loop_config.{key} must be {value}")


def read_fields(meta: dict, model: LoopConfig = MODEL) -> dict:
    """The loop_config fields the v3 reader reads, each checked as read_v3_gated_workspace checks it.

    Raises ExportRefusal naming the field.  `mixer_layers` is returned as the explicit list (when present)
    or None (absent: the reader derives it from the tensors that exist).
    """
    lc = meta.get("loop_config")
    if not isinstance(lc, dict):
        raise ExportRefusal("loop adapter: loop_config is missing")
    version = meta.get("version")
    mode = lc.get("mode")
    if not (isinstance(version, int) and not isinstance(version, bool) and version == SCHEMA_VERSION
            and mode == SCHEMA_MODE):
        v = version if isinstance(version, int) and not isinstance(version, bool) else -1
        m = mode if isinstance(mode, str) else ""
        raise ExportRefusal(f"loop adapter: schema version {v} mode '{m}' is not supported "
                            f"(supported: {SCHEMA_VERSION} {SCHEMA_MODE})")

    core_start = _req_int(lc, "core_start")
    core_end = _req_int(lc, "core_end")
    max_passes = _req_int(lc, "max_passes")
    coda = _req_int(lc, "coda_lora_layers")
    declared = _req_int(lc, "num_passes")
    entry_rank = _req_int(lc, "entry_rank")
    mixer_rank = _req_int(lc, "mixer_rank")
    alpha = _req_num(lc, "lora_alpha")
    omega = _req_num(lc, "loop_cd_omega")
    hidden = _opt_int(lc, "hidden_size", model.n_embd)
    hc = _opt_int(lc, "hc_count", HC_COUNT)
    trained = _opt_int(lc, "max_trained_passes", declared)

    if hidden != model.n_embd or hc != HC_COUNT:
        raise ExportRefusal(f"loop adapter: hidden_size {hidden} / hc_count {hc} do not match the model's "
                            f"{model.n_embd} / {HC_COUNT}")
    delta_match = _opt_bool(lc, "delta_rms_match", True)
    per_pass = _req_bool(lc, "per_pass_conditioning")
    cd_match = _req_bool(lc, "loop_cd_rms_match")
    _opt_text(lc, "s_hat_mode", "rms_match")
    _opt_text(lc, "mixer_source", "core_exit")
    _opt_text(lc, "loop_cd_rms_mode", "per_stream")
    if "loop_cd_ref" in lc:
        ref = lc["loop_cd_ref"]
        if not isinstance(ref, str):
            raise ExportRefusal("loop adapter: loop_config.loop_cd_ref must be a string")
        if ref not in ("first", "prev"):
            raise ExportRefusal(f"loop adapter: loop_config.loop_cd_ref must be \"first\" or \"prev\", got {ref}")
    if not delta_match:
        raise ExportRefusal("loop adapter: delta_rms_match=false is not supported by schema v3")
    if omega != 0:
        raise ExportRefusal("loop adapter: LoopCD guidance (loop_cd_omega != 0) is not supported")
    if not (1 <= entry_rank <= 4096) or not (1 <= mixer_rank <= 4096):
        raise ExportRefusal("loop adapter: entry_rank/mixer_rank out of range")
    if core_start < MIN_CORE_LB or core_end <= core_start or core_end > MAX_CORE_LE:
        raise ExportRefusal(f"loop adapter: the core [{core_start}, {core_end}) must lie in [{MIN_CORE_LB}, {MAX_CORE_LE})")
    if coda < 0 or core_end + coda > model.n_layers:
        raise ExportRefusal("loop adapter: coda_lora_layers runs past the model")
    if alpha <= 0:
        raise ExportRefusal("loop adapter: lora_alpha must be positive")
    if not (2 <= max_passes <= 64):
        raise ExportRefusal("loop adapter: max_passes must be 2..64")
    if "T_max" in meta:
        tm = meta["T_max"]
        if not _is_number(tm) or float(tm) != float(trained):
            raise ExportRefusal("loop adapter: T_max, num_passes and max_trained_passes are inconsistent")
    if not (1 <= trained <= max_passes) or not (1 <= declared <= trained):
        raise ExportRefusal("loop adapter: T_max, num_passes and max_trained_passes are inconsistent")

    mixers: Optional[List[int]] = None
    if "mixer_layers" in lc:
        ml = lc["mixer_layers"]
        if not isinstance(ml, list):
            raise ExportRefusal("loop adapter: loop_config.mixer_layers must be an array")
        mixers = []
        for layer in ml:
            if (not isinstance(layer, int) or isinstance(layer, bool) or layer < core_start or layer >= core_end
                    or (mixers and layer <= mixers[-1])):
                raise ExportRefusal("loop adapter: mixer_layers must be unique increasing physical layers inside the core")
            mixers.append(layer)

    return {
        "core_start": core_start,
        "core_end": core_end,
        "coda": coda,
        "num_passes": declared,
        "max_passes": max_passes,
        "max_trained": trained,
        "hidden": hidden,
        "hc": hc,
        "entry_rank": entry_rank,
        "mixer_rank": mixer_rank,
        "alpha": alpha,
        "omega": omega,
        "per_pass": per_pass,
        "delta_match": delta_match,
        "cd_match": cd_match,
        "mixer_layers": mixers,
    }


# ---- tensor names and shapes ---------------------------------------------


def _split_index(name: str, prefix: str) -> Optional[Tuple[int, str]]:
    """"<prefix><digits>.<rest>" -> (index, rest), or None: the digits canonical ("01" is not 1), as checkpoint.cpp."""
    if not name.startswith(prefix):
        return None
    rest = name[len(prefix):]
    dot = rest.find(".")
    if dot <= 0 or dot > 6 or not rest[:dot].isdigit():
        return None
    text = rest[:dot]
    idx = int(text)
    if str(idx) != text:
        return None
    return idx, rest[dot + 1:]


def _match_target(rest: str, targets: Dict[str, Tuple[int, int]]) -> Optional[Tuple[str, str]]:
    """rest "<target>.<suffix>" -> (target, suffix) when the target is a spec target name."""
    for target in targets:
        if rest.startswith(target + "."):
            return target, rest[len(target) + 1:]
    return None


def _dims(shape) -> str:
    return "[" + ", ".join(str(int(d)) for d in shape) + "]"


def _all_zero(t: torch.Tensor) -> bool:
    return bool(t.numel() > 0 and torch.all(t == 0).item())


def _classify(name: str, f: dict, targets: Dict[str, Tuple[int, int]]):
    """Map a tensor name to its group: ("entry", suffix) | ("mixer", core index, suffix) |
    ("layer", core index, target, suffix) | ("coda", coda index, target, suffix) | ("dflash",) | None."""
    prefix = "workspace_entry."
    if name.startswith(prefix):
        suffix = name[len(prefix):]
        if suffix in ENTRY_SUFFIXES:
            return ("entry", suffix)
        return None
    if name.startswith("dflash_bridges."):
        return ("dflash",)
    core = _split_index(name, "core_steps.")
    coda = None if core else _split_index(name, "coda.")
    cl = f["core_end"] - f["core_start"]
    if core:
        i, rest = core
        if not (0 <= i < cl):
            return None
        if rest.startswith("mixer."):
            suffix = rest[len("mixer."):]
            if suffix in MIXER_SUFFIXES:
                return ("mixer", i, suffix)
            return None
        if rest.startswith("layer."):
            m = _match_target(rest[len("layer."):], targets)
            if m and m[1] in LORA_SUFFIXES:
                return ("layer", i, m[0], m[1])
        return None
    if coda:
        i, rest = coda
        if not (0 <= i < f["coda"]):
            return None
        m = _match_target(rest, targets)
        if m and m[1] in CODA_SUFFIXES:
            return ("coda", i, m[0], m[1])
    return None


def _check_values(tensors: Dict[str, torch.Tensor], name: str, want: Tuple[int, ...]) -> torch.Tensor:
    """Tensors::get: dtype F32/BF16/F16, exact shape, every value finite."""
    t = tensors[name]
    if t.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ExportRefusal(f"loop adapter: {name} is {t.dtype}; F32, BF16 and F16 are supported")
    if tuple(int(d) for d in t.shape) != tuple(want):
        raise ExportRefusal(f"loop adapter: {name} must be {_dims(want)}, got {_dims(t.shape)}")
    if not bool(torch.isfinite(t.float()).all().item()):
        raise ExportRefusal(f"loop adapter: {name} contains non-finite values")
    return t


def _need(tensors: Dict[str, torch.Tensor], name: str, want: Tuple[int, ...]) -> torch.Tensor:
    if name not in tensors:
        raise ExportRefusal(f"loop adapter: {name} is missing")
    return _check_values(tensors, name, want)


def expected_shapes(meta: dict, model: LoopConfig = MODEL) -> Dict[str, Tuple[int, ...]]:
    """Exact shapes of every non-rank-dependent tensor (entry, mixers); LoRA shapes depend on the lora rank
    (dim0(lora_a), 1..4096) and are checked in validate_checkpoint."""
    f = read_fields(meta, model)
    return _fixed_shapes(f)


def _fixed_shapes(f: dict) -> Dict[str, Tuple[int, ...]]:
    H = f["hidden"] * f["hc"]
    S = f["max_passes"] - 1
    er, mr = f["entry_rank"], f["mixer_rank"]
    shapes: Dict[str, Tuple[int, ...]] = {}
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
    for layer in (f["mixers"] if "mixers" in f and f["mixers"] is not None else (f["mixer_layers"] or [])):
        p = f"core_steps.{layer - f['core_start']}.mixer."
        shapes[p + "norm.weight"] = (H,)
        shapes[p + "mix_a"] = (mr, H)
        shapes[p + "mix_b"] = (H, mr)
        shapes[p + "gamma"] = (H,)
        shapes[p + "delta_kappa"] = (H,)
        shapes[p + "gamma_pass"] = (S, H)
        shapes[p + "gamma_rem"] = (S, H)
        shapes[p + "dkappa_pass"] = (S, H)
        shapes[p + "dkappa_rem"] = (S, H)
    return shapes


def validate_checkpoint(meta: dict, tensors: Dict[str, torch.Tensor], model: LoopConfig = MODEL) -> dict:
    """The v3 reader's acceptance check (read_v3_gated_workspace), raising ExportRefusal naming the item.

    Returns the parsed fields (with `mixers` resolved from the tensors when loop_config omits mixer_layers).
    """
    f = read_fields(meta, model)
    targets = model.target_dims()  # the 8 spec targets (the 8th, self_attn.gate, is optional in the export)
    cl = f["core_end"] - f["core_start"]
    H = f["hidden"] * f["hc"]
    S = f["max_passes"] - 1

    # classify every name first: a misspelt tensor must not pass silently
    groups = {}
    for name in tensors:
        g = _classify(name, f, targets)
        if g is None:
            raise ExportRefusal(f"loop adapter: unexpected tensor {name}")
        if g[0] == "dflash":
            raise ExportRefusal(f"loop adapter: {name} is a dflash_bridges tensor: the export does not write "
                                f"them (the drafter is Phase 6)")
        groups[name] = g
    if f["mixer_layers"] is None:
        # the reader derives the list from the tensors when the key is absent
        mixers = sorted({f["core_start"] + g[1] for g in groups.values() if g[0] == "mixer" and g[-1] == "mix_a"})
    else:
        mixers = f["mixer_layers"]
    f["mixers"] = mixers
    # a mixer's tensors belong only to a core layer the config lists as a mixer (checkpoint.cpp:417: the name
    # check requires c.has_mixer(layer), so a mixer table on any other core layer is an unexpected tensor)
    for name, g in groups.items():
        if g[0] == "mixer" and (f["core_start"] + g[1]) not in mixers:
            raise ExportRefusal(f"loop adapter: unexpected tensor {name}")

    fixed = _fixed_shapes(f)
    # the ranks the reader reads from dim0 first (checkpoint.cpp:446, 463); a rank field that disagrees with
    # the tensor is refused by name before its shape is checked
    if "workspace_entry.entry_a" in tensors and tensors["workspace_entry.entry_a"].ndim >= 1 \
            and int(tensors["workspace_entry.entry_a"].shape[0]) != f["entry_rank"]:
        raise ExportRefusal("loop adapter: workspace_entry.entry_a rank does not match entry_rank")
    for layer in mixers:
        p = f"core_steps.{layer - f['core_start']}.mixer."
        if (p + "mix_a") in tensors and tensors[p + "mix_a"].ndim >= 1 \
                and int(tensors[p + "mix_a"].shape[0]) != f["mixer_rank"]:
            raise ExportRefusal(f"loop adapter: {p}mix_a rank does not match mixer_rank")
    # entry (all 10 required) and mixers: exact shapes
    for name, want in fixed.items():
        _need(tensors, name, want)

    # LoRAs: core visits 0..cl-1, coda visits 0..coda-1, every target
    for j in range(cl + f["coda"]):
        core = j < cl
        p = f"core_steps.{j}.layer." if core else f"coda.{j - cl}."
        for target, (t_in, t_out) in targets.items():
            tp = p + target + "."
            has_a, has_b = (tp + "lora_a") in tensors, (tp + "lora_b") in tensors
            has_pd, has_rd = (tp + "pass_delta") in tensors, (tp + "rem_delta") in tensors
            if not has_a and not has_b:
                if has_pd or has_rd:
                    raise ExportRefusal(f"loop adapter: {tp}*_delta without its LoRA")
                continue
            if core and has_pd != has_rd:
                raise ExportRefusal(f"loop adapter: {tp}pass_delta and rem_delta come together")
            if not has_a:
                raise ExportRefusal(f"loop adapter: {tp}lora_a is missing")
            a = tensors[tp + "lora_a"]
            if a.ndim < 1 or not (1 <= a.shape[0] <= 4096):
                raise ExportRefusal(f"loop adapter: {tp}lora_a has an invalid rank")
            r = int(a.shape[0])
            _need(tensors, tp + "lora_a", (r, t_in))
            _need(tensors, tp + "lora_b", (t_out, r))
            if core:
                for sfx in ("pass_delta", "rem_delta"):
                    if (tp + sfx) in tensors:
                        _need(tensors, tp + sfx, (S, r))
    return f


def checkpoint_summary(meta: dict, tensors: Dict[str, torch.Tensor], model: LoopConfig = MODEL) -> str:
    """Checkpoint::summary() (checkpoint.cpp:540-550) for an export at its own num_passes."""
    f = validate_checkpoint(meta, tensors, model)
    cl = f["core_end"] - f["core_start"]
    T = f["num_passes"]
    targets = model.target_dims()
    zero = 0
    loras = 0
    for j in range(cl + f["coda"]):
        core = j < cl
        p = f"core_steps.{j}.layer." if core else f"coda.{j - cl}."
        for target in targets:
            tp = p + target + "."
            if (tp + "lora_a") not in tensors and (tp + "lora_b") not in tensors:
                continue
            if _all_zero(tensors[tp + "lora_b"]):
                zero += 1
                continue
            loras += (T - 1) if core else 1
    if T < 2:
        return f"v3 {SCHEMA_MODE}, T=1: the base path; {zero} zero LoRA pairs validated"
    return (f"v3 {SCHEMA_MODE}, T={T} of {f['max_trained']} trained, core [{f['core_start']},{f['core_end']}), "
            f"coda {f['coda']}, {len(f['mixers'])} mixers, {loras} LoRA tables, {zero} zero")


# ---- the export itself ------------------------------------------------------


def adapter_tensors(adapter: LoopAdapter) -> Dict[str, torch.Tensor]:
    """The raw (unfolded) fp32 masters named as plan 4.3: 10 entry + 9 per mixer + 4 per core LoRA table."""
    cfg = adapter.cfg
    out: Dict[str, torch.Tensor] = {}

    def put(name: str, param: torch.Tensor) -> None:
        out[name] = param.detach().to("cpu", torch.float32).contiguous().clone()

    e = adapter.entry
    prefix = "workspace_entry."
    for suffix, param in (
        ("norm_s.weight", e.norm_s),
        ("norm_a.weight", e.norm_a),
        ("entry_a", e.entry_a),
        ("entry_b", e.entry_b),
        ("g_state_base", e.g_state_base),
        ("g_mix_base", e.g_mix_base),
        ("g_state_pass", e.g_state_pass),
        ("g_state_rem", e.g_state_rem),
        ("g_mix_pass", e.g_mix_pass),
        ("g_mix_rem", e.g_mix_rem),
    ):
        put(prefix + suffix, param)

    for layer in cfg.mixer_layers:
        m = adapter.mixers[str(layer)]
        p = f"core_steps.{layer - cfg.core_start}.mixer."
        for suffix, param in (
            ("norm.weight", m.norm),
            ("mix_a", m.mix_a),
            ("mix_b", m.mix_b),
            ("gamma", m.gamma),
            ("delta_kappa", m.delta_kappa),
            ("gamma_pass", m.gamma_pass),
            ("gamma_rem", m.gamma_rem),
            ("dkappa_pass", m.dkappa_pass),
            ("dkappa_rem", m.dkappa_rem),
        ):
            put(p + suffix, param)

    for i in range(cfg.core_len):
        for target in adapter.targets:
            mod = adapter.lora_module(i, target)
            p = f"core_steps.{i}.layer.{target}."
            put(p + "lora_a", mod.lora_a)
            put(p + "lora_b", mod.lora_b)
            put(p + "pass_delta", mod.pass_delta)
            put(p + "rem_delta", mod.rem_delta)
    return out


@dataclass
class ExportResult:
    safetensors: str
    json: str
    n_tensors: int
    summary: str


def export_adapter(adapter: LoopAdapter, stem: Union[str, Path]) -> ExportResult:
    """Write `<stem>.safetensors` + `<stem>.json` (the reader's container, plan 4.1) and return what was written.

    Validates before writing: a refusal leaves no files behind.
    """
    cfg = adapter.cfg
    for target in adapter.targets:
        if target not in TARGET_NAMES:
            raise ExportRefusal(f"loop adapter: adapter target {target} is not a museglimmer loop target")
    if list(adapter.targets) not in (list(TARGET_NAMES[:7]), list(TARGET_NAMES)):
        raise ExportRefusal(f"loop adapter: adapter targets {list(adapter.targets)} are not the 7 (+ optional gate) targets")
    meta = checkpoint_json(cfg)
    tensors = adapter_tensors(adapter)
    validate_checkpoint(meta, tensors, cfg)

    stem = Path(stem)
    if stem.suffix in (".safetensors", ".json"):
        stem = stem.with_suffix("")
    stem.parent.mkdir(parents=True, exist_ok=True)
    st = stem.with_suffix(".safetensors")
    js = stem.with_suffix(".json")
    save_file(tensors, str(st))
    js.write_text(json.dumps(meta, indent=2) + "\n")
    return ExportResult(str(st), str(js), len(tensors), checkpoint_summary(meta, tensors, cfg))


def load_export(path: Union[str, Path]) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Read an exported checkpoint back: (json sidecar, tensors), the same pair the C++ reader opens.

    `path` is the .safetensors file, its .json sidecar, or the stem of the pair.
    """
    path = Path(path)
    if path.suffix == ".json":
        js = path
        st = path.with_suffix(".safetensors")
    elif path.suffix == ".safetensors":
        st = path
        js = path.with_suffix(".json")
    else:
        st = path.with_suffix(".safetensors")
        js = path.with_suffix(".json")
    return json.loads(js.read_text()), load_file(str(st))
