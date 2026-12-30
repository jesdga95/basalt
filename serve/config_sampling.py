"""Sampling key rules, validation, and config defaults for serve.config."""
from __future__ import annotations

import argparse
import math

from serve.util.text import THINK_CLOSE_MAX, valid_think_close, valid_think_close_seq


def _num(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v)


def _whole(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        return True
    return isinstance(v, float) and math.isfinite(v) and v.is_integer()


# the engine's penalty window holds at most this many tokens (src/program/serve/state.hpp, kPenaltyWindowCap)
PENALTY_WINDOW_MAX = 4096
# sampling key -> (converter, test, what is expected); the model file, the launch options and every request share it
SAMPLING_KEYS = {
    "temperature": (float, lambda v: _num(v) and v >= 0, "a number >= 0 (0 = greedy)"),
    "top_p": (float, lambda v: _num(v) and 0 < v <= 1, "0 < top_p <= 1"),
    "min_p": (float, lambda v: _num(v) and 0 <= v <= 1, "0 <= min_p <= 1"),
    "top_k": (int, lambda v: _whole(v) and v >= -1, "an integer >= -1 (0 or -1 = off: every token)"),
    "presence_penalty": (float, _num, "a number"),
    "frequency_penalty": (float, _num, "a number"),
    "repetition_penalty": (float, lambda v: _num(v) and v > 0, "a number > 0 (1 = off)"),
    "penalty_last_n": (int, lambda v: _whole(v) and 0 <= v <= PENALTY_WINDOW_MAX,
                       f"an integer 0..{PENALTY_WINDOW_MAX} (the engine's penalty window)"),
    "seed": (int, lambda v: _whole(v) and -2 ** 63 <= v < 2 ** 64, "an integer"),
    # the horde/koboldcpp samplers (koboldcpp's semantics, on the engine's narrow path: top_k 1..64)
    "tfs": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 or 1 = off)"),
    "typical": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 or 1 = off)"),
    "top_a": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 = off)"),
    "xtc_threshold": (float, lambda v: _num(v) and 0 <= v <= 0.5, "a number 0..0.5"),
    "xtc_probability": (float, lambda v: _num(v) and 0 <= v <= 1, "a number 0..1 (0 = off)"),
    "dynatemp_min": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "dynatemp_max": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "dynatemp_exponent": (float, lambda v: _num(v) and v >= 0, "a number >= 0"),
    "smoothing_factor": (float, lambda v: _num(v) and v >= 0, "a number >= 0 (0 = off)"),
    "smoothing_curve": (float, _num, "a number"),
    # per-phase sampling: the thinking block's temperature, `temperature` from the closing tag on
    "thinking_temperature": (float, lambda v: _num(v) and v >= 0,
                            "a number >= 0 (the thinking block's temperature; temperature applies after </think>)"),
}
# the samplers --more-samplers on lets a request set (off: a request that switches one on is refused); the value
# that switches each one on
MORE_SAMPLERS = {
    "tfs": lambda v: _num(v) and 0 < v < 1,
    "typical": lambda v: _num(v) and 0 < v < 1,
    "top_a": lambda v: _num(v) and v > 0,
    "xtc_probability": lambda v: _num(v) and v > 0,
    "dynatemp_min": None,             # on when dynatemp_min differs from dynatemp_max (checked_sampling_more)
    "smoothing_factor": lambda v: _num(v) and v > 0,
}


def more_samplers_on(req: dict) -> list[str]:
    """The MORE_SAMPLERS names the request (or a defaults dict) switches on, in MORE_SAMPLERS order; [] when none."""
    on = [k for k, ok in MORE_SAMPLERS.items() if ok is not None and ok(req.get(k))]
    lo, hi = req.get("dynatemp_min"), req.get("dynatemp_max")
    if _num(lo) and _num(hi) and float(lo) != float(hi) and "dynatemp_min" not in on:
        on.insert(list(MORE_SAMPLERS).index("dynatemp_min"), "dynatemp_min")
    return on


def checked_sampling(req: dict) -> None:
    """A request's sampling fields against SAMPLING_KEYS (the model file's rules): ValueError naming the first one out
    of range, so the request gets a 400 before streaming; a field left out or null takes the defaults.  A value is
    never changed: what passes reaches the engine as sent."""
    for key, (_, ok, expected) in SAMPLING_KEYS.items():
        value = req.get(key)
        if value is not None and not ok(value):
            raise ValueError(f"{key}: expected {expected}, not {value!r}")
    tc = req.get("think_close")
    if tc is not None and not valid_think_close(tc):
        raise ValueError(f"think_close: expected an integer -1..{THINK_CLOSE_MAX}, not {tc!r}")
    tcs = req.get("think_close_seq")
    if tcs is not None and not valid_think_close_seq(tcs):
        raise ValueError(f"think_close_seq: expected 1 to 4 comma-separated token ids 0..{THINK_CLOSE_MAX}, not {tcs!r}")
    priority = req.get("priority")
    if priority is not None and not _whole(priority):
        raise ValueError(f"priority: expected an integer (a lower number runs first, 0 by default), not {priority!r}")
    rd = req.get("relaxed_drafting")
    if rd is not None and rd is not False and not (_num(rd) and 0 <= rd <= 1):
        raise ValueError(f"relaxed_drafting: expected false or a number 0..1, not {rd!r}")
    sf_mode = req.get("script_filter")
    if sf_mode is not None and sf_mode not in ("off", "auto", "ban-cjk", "ban-latin"):
        raise ValueError(f"script_filter: expected 'off', 'auto', 'ban-cjk' or 'ban-latin', not {sf_mode!r}")
    m = req.get("mirostat")
    if m is not None and _num(m) and m > 0:
        raise ValueError("mirostat: not supported (its state spans the reply, which the speculative windows "
                         "cannot follow); use top_k/top_p/min_p or the horde list filters")
    order = req.get("samplers_order")
    if order is not None:
        # koboldcpp's KCPP_SAMPLER_* enum (top_k=0, top_a=1, top_p=2, tfs=3, typ=4, temp=5, rep_pen=6) or names
        kcpp = ["top_k", "top_a", "top_p", "tfs", "typical", "temp", "rep_pen"]
        default = ["rep_pen", "top_k", "top_a", "tfs", "typical", "top_p", "temp"]
        names = None
        if isinstance(order, list) and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 6 for v in order):
            names = [kcpp[v] for v in order]
        elif isinstance(order, list) and all(isinstance(v, str) for v in order):
            names = order
        if names != default:
            raise ValueError("samplers_order: only the default order (koboldcpp's [6,0,1,3,4,2,5] = "
                             "rep_pen,top_k,top_a,tfs,typical,top_p,temp) is supported; the engine's chain is fixed")
    if _num(req.get("rep_pen_slope")) and float(req["rep_pen_slope"]) not in (0.0, 1.0):
        print("[server] warning: rep_pen_slope is ignored (the engine's repetition penalty has no slope)",
              flush=True)


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The model file's sampling defaults (its GGUF metadata's general.sampling.* keys, serve/engine/modelfile.py):
    defaults for fields a request omits (temperature, top_p, top_k, min_p,
    presence/repetition/frequency penalties, penalty_last_n, seed). Request fields win; a bad value refuses to
    start; unknown keys are named and ignored."""
    out = {}
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None or (key == "top_k" and value == 0):   # 0: no top-k cut
            continue
        if key in SAMPLING_KEYS:
            convert, ok, expected = SAMPLING_KEYS[key]
            if not ok(value):
                raise SystemExit(f"[server] error: sampling.{key}={value!r}: expected {expected}")
            out[key] = convert(value)
        else:
            print(f"[server] warning: sampling.{key} is not a known key, ignored", flush=True)
    return out


def sampling_option(key: str):
    """argparse type for the launch option of one sampling key: the model file's check on the typed value."""
    convert, ok, expected = SAMPLING_KEYS[key]

    def parse(text: str):
        try:
            value = int(text) if convert is int else float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expected {expected}, not {text!r}") from None
        if not ok(value):
            raise argparse.ArgumentTypeError(f"expected {expected}, not {text!r}")
        return convert(value)
    return parse


SAMPLING_NAMES = {"temperature": "temp", "presence_penalty": "pres", "frequency_penalty": "freq",
                  "repetition_penalty": "rep", "thinking_temperature": "think_temp"}   # the console's short names
SAMPLING_OFF = {"min_p": 0, "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "top_k": -1}


def unfiltered_penalty(defaults: dict) -> bool:
    return (defaults.get("repetition_penalty", 1) > 1 and defaults.get("penalty_last_n", 64) > 0
            and defaults.get("temperature", 1) > 0 and defaults.get("top_k", 0) <= 0
            and defaults.get("top_p", 1) == 1 and defaults.get("min_p", 0) == 0)


def sampling_items(effective: dict) -> list[str]:
    """The effective sampling defaults as items, leaving out those that change nothing."""
    return [f"{SAMPLING_NAMES.get(k, k)}={v}" for k, v in effective.items()
            if not (k in SAMPLING_OFF and v == SAMPLING_OFF[k]) and not (k == "top_k" and v == 0)]
