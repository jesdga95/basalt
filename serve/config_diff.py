"""Configuration snapshot, three-way change classification, and replica/live helpers for live config reload.

Changes between two parsed --config snapshots fall in three kinds:
1. Live: server settings copied onto each Service (idle timers, sampling defaults, reasoning budget/effort/wrap-up,
   answer room, thinking-loop limits, grammar, pricing, fit-max-tokens, video-max-tokens, min-free-vram-mib,
   vision-cache-mib) and adapted views' live settings.
2. Engine restart: settings passed to the engine process or its vision encoder (gpu, kv, max-context, max-running,
   reserves, spec, adapters, vision mode, more-samplers, ...).
3. Server restart: server-wide network, security, router and logging options, or adding/removing/renaming models,
   adapter views, or changing pool replica counts.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any

from serve.adapted import SETTINGS as ADAPTED_SETTINGS
from serve.config import grammar_words
from serve.engine.process import QUIT_DISK_S, QUIT_S, conversation_config, flag_int, flag_value
from serve.engine.vision import (
    VIDEO_MAX_TOKENS, EngineVision, Vision, child_env, engine_args, gpu_text, gpus_in_play, vision_card, vision_env,
)
from serve.util.console import tagged

# Server-wide options that require a full server restart when changed: (Namespace attr, config key).
SERVER_RESTART_FIELDS: tuple[tuple[str, str], ...] = (
    ("host", "host"), ("port", "port"), ("listen_fd", "listen-fd"), ("web_host", "web-host"), ("web_port", "web-port"),
    ("api_key", "api-key"), ("api_key_file", "api-key-file"), ("allowed_host", "allowed-host"),
    ("cors_origin", "cors-origin"), ("image_url_host", "image-url-host"), ("image_dir", "image-dir"),
    ("image_remote_only", "image-remote-only"), ("max_loaded_models", "max-loaded-models"),
    ("model_cache_mib", "model-cache-mib"), ("max_queue", "max-queue"), ("queue_timeout", "queue-timeout"),
    ("pool_spread", "pool-spread"), ("session_headers", "session-headers"), ("max_payload_mib", "max-payload-mib"),
    ("health_loading", "health-loading"), ("totals_file", "totals-file"), ("totals_reset", "totals-reset"),
    ("config_reload", "config-reload"), ("lazy", "lazy"), ("open", "open"), ("debug", "debug"),
    ("request_lines", "request-lines"), ("log_colors", "log-colors"), ("mock_engine", "mock-engine"),
    ("tokenizer", "tokenizer"), ("script", "script"),
)

# Live Service attributes and their user-facing config names.
LIVE_ATTR_NAMES: tuple[tuple[str, str], ...] = (
    ("idle_unload_s", "idle-unload"), ("idle_sleep_s", "idle-sleep"), ("min_free_vram_mib", "min-free-vram-mib"),
    ("sampling_defaults", "sampling"), ("max_output_tokens", "max-output-tokens"), ("fit_max_tokens", "fit-max-tokens"),
    ("grammar", "grammar"), ("gbnf_grammar", "gbnf-grammar"), ("reasoning_budget_tokens", "reasoning-budget-tokens"),
    ("reasoning_wrap_up_mode", "reasoning-wrap-up"), ("answer_room", "answer-room"),
    ("reasoning_effort", "reasoning-effort"), ("terse", "terse"), ("thinking_loop_tokens", "thinking-loop-tokens"),
    ("thinking_max_codeblocks", "thinking-max-codeblocks"), ("force_call_on_reopen", "force-call-on-reopen"),
    ("video_max_tokens", "video-max-tokens"), ("vision_cache_mib", "vision-cache-mib"),
    ("cost_input_per_million", "cost-in"), ("cost_output_per_million", "cost-out"),
    ("cost_cache_write_per_million", "cost-cache-write"), ("cost_cache_hit_per_million", "cost-cache-hit"),
)


@dataclass
class LiveSettings:
    """Kind-1 settings copied onto a Service (and its adapted views)."""
    idle_unload_s: float
    idle_sleep_s: float
    min_free_vram_mib: int
    sampling_defaults: dict
    max_output_tokens: int
    fit_max_tokens: bool
    grammar: bool
    gbnf_grammar: bool
    reasoning_budget_tokens: int
    reasoning_wrap_up_mode: str
    answer_room: str | int
    reasoning_effort: str | None
    terse: bool
    thinking_loop_tokens: int
    thinking_max_codeblocks: int
    force_call_on_reopen: bool
    video_max_tokens: int
    vision_cache_mib: int
    cost_input_per_million: float
    cost_output_per_million: float
    cost_cache_write_per_million: float | None
    cost_cache_hit_per_million: float | None
    adapted: dict[str, dict] = field(default_factory=dict)


@dataclass
class ReplicaSpec:
    """Resolved engine and vision launch specification for one Service replica."""
    spawn_args: tuple[str, ...]
    spawn_env: dict[str, str] | None
    vision_cfg: dict | None
    vision_env: dict[str, str] | None
    vision_cache_mib: int
    more_samplers: bool
    gpu_indices: list[int]
    vision_card: int | None
    kv_formats: list[str] | None
    card: dict
    log: str | None
    has_disk_cache: bool
    engine_key: tuple


@dataclass
class ModelSnapshot:
    """Resolved effective configuration of one registered model."""
    name: str
    model_path: str
    adapter_aliases: tuple[str, ...]
    replica_count: int
    live: LiveSettings
    engine_fingerprint: tuple
    replicas: list[ReplicaSpec] | None = None


@dataclass
class ConfigSnapshot:
    """Effective configuration of the whole server."""
    server: dict[str, object]
    models: list[ModelSnapshot]


@dataclass
class ClassifiedChanges:
    """Three-way classification between the running snapshot and a parsed file."""
    restart_fields: list[str] = field(default_factory=list)
    live_models: dict[str, tuple[ModelSnapshot, dict[str, Any], dict[str, dict[str, Any]]]] = field(default_factory=dict)
    engine_models: dict[str, ModelSnapshot] = field(default_factory=dict)

    def any(self) -> bool:
        return bool(self.restart_fields or self.live_models or self.engine_models)


def norm_path(path: str | None) -> str:
    return os.path.normcase(os.path.abspath(path)) if path else ""


def server_restart_dict(a) -> dict[str, object]:
    return {label: tuple(v) if isinstance((v := getattr(a, attr, None)), list) else v
            for attr, label in SERVER_RESTART_FIELDS}


def engine_fingerprint(a, file_engine: list[str], cli_engine: list[str]) -> tuple:
    """Settings that require restarting the engine process or its vision encoder."""
    return (tuple(file_engine), tuple(cli_engine), a.max_running, tuple(a.max_running_cards or ()), a.kv_pool,
            a.more_samplers == "on", a.vision, a.vision_exe, bool(a.media_cache),
            gpu_text(a.gpu), gpu_text(a.gpu_mode), gpu_text(a.gpu_share))


def live_settings(a, svc, pack_sampling: dict) -> LiveSettings:
    """Build the Kind-1 settings snapshot for `svc` from parsed options `a`."""
    sampling = {**pack_sampling, **a.sampling_launch}
    adapted = {
        entry.alias: {
            "sampling_defaults": {**pack_sampling, **own.sampling_launch},
            "max_output_tokens": own.max_output_tokens or 0,
            "fit_max_tokens": own.fit_max_tokens,
            "reasoning_budget_tokens": own.reasoning_budget_tokens or 0,
            "reasoning_wrap_up_mode": own.reasoning_wrap_up,
            "answer_room": own.answer_room,
            "reasoning_effort": own.reasoning_effort,
            "thinking_loop_tokens": own.thinking_loop_tokens,
            "thinking_max_codeblocks": own.thinking_max_codeblocks,
        }
        for entry, own in getattr(a, "adapters", ())
    }
    return LiveSettings(
        idle_unload_s=a.idle_unload or 0, idle_sleep_s=a.idle_sleep or 0, min_free_vram_mib=a.min_free_vram_mib or 0,
        sampling_defaults=sampling, max_output_tokens=a.max_output_tokens or 0, fit_max_tokens=bool(a.fit_max_tokens),
        grammar=bool(a.grammar),
        gbnf_grammar=bool(a.gbnf_grammar == "on" and svc.grammar_engine),
        reasoning_budget_tokens=a.reasoning_budget_tokens or 0, reasoning_wrap_up_mode=a.reasoning_wrap_up,
        answer_room=a.answer_room, reasoning_effort=a.reasoning_effort, terse=bool(a.terse),
        thinking_loop_tokens=a.thinking_loop_tokens, thinking_max_codeblocks=a.thinking_max_codeblocks,
        force_call_on_reopen=bool(a.force_call_on_reopen),
        video_max_tokens=a.video_max_tokens or svc.dialect.video_max_tokens or VIDEO_MAX_TOKENS,
        vision_cache_mib=a.vision_cache_mib, cost_input_per_million=float(a.cost_in),
        cost_output_per_million=float(a.cost_out),
        cost_cache_write_per_million=None if a.cost_cache_write is None else float(a.cost_cache_write),
        cost_cache_hit_per_million=None if a.cost_cache_hit is None else float(a.cost_cache_hit),
        adapted=adapted,
    )


def diff_live(old: LiveSettings, new: LiveSettings) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Return ({attr: new_value}, {adapter_alias: {attr: new_value}}) for changed Kind-1 fields only."""
    changed: dict[str, Any] = {attr: nval for attr, _ in LIVE_ATTR_NAMES if getattr(old, attr) != (nval := getattr(new, attr))}
    adapted_changed: dict[str, dict[str, Any]] = {
        alias: diff
        for alias, nvals in new.adapted.items()
        if (diff := {k: v for k, v in nvals.items() if old.adapted.get(alias, {}).get(k) != v})
    }
    return changed, adapted_changed


def merge_live(cur: LiveSettings, changed: dict[str, Any], adapted_changed: dict[str, dict[str, Any]]) -> LiveSettings:
    """Return a copy of `cur` with only the applied Kind-1 `changed` and `adapted_changed` fields updated."""
    updates = {k: dict(v) if k == "sampling_defaults" else v for k, v in changed.items()}
    adapted = {alias: {k: dict(v) if k == "sampling_defaults" else v for k, v in vals.items()}
               for alias, vals in cur.adapted.items()}
    for alias, diff in adapted_changed.items():
        adapted[alias] = {**adapted.get(alias, {}), **{k: dict(v) if k == "sampling_defaults" else v for k, v in diff.items()}}
    return replace(cur, **updates, adapted=adapted)


def live_field_labels(changed: dict[str, Any], adapted_changed: dict[str, dict[str, Any]]) -> list[str]:
    names = dict(LIVE_ATTR_NAMES)
    return [names[k] for k in changed if k in names] + [f"{alias} (adapter)" for alias in adapted_changed]


def _controlled_env_key(env: dict[str, str] | None) -> tuple:
    return tuple((k, env.get(k)) for k in ("CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES")) if env else ()


def _vision_cfg_key(vcfg: dict | None, venv: dict[str, str] | None) -> tuple:
    if not vcfg:
        return ()
    return (vcfg.get("mode"), vcfg.get("vision_bin"), vcfg.get("model"), vcfg.get("gpu"),
            bool(vcfg.get("media_cache", False)), _controlled_env_key(venv))


def build_replica_spec(a, cfg: dict, svc, known, multi: bool, engine_fp: tuple) -> ReplicaSpec:
    """Compute the ReplicaSpec for one checked replica config."""
    from serve.server import debug_gap_words, debug_trace_words, drop_sidecar_vision

    cfg = dict(cfg)
    more_samplers = a.more_samplers == "on"
    if a.mock_engine:
        args = ["--max-running", str(a.max_running)] if a.max_running else []
        card = {k: v for k, v in {"gpus": 1, "gpu_ids": [0], "slots": a.max_running or None}.items() if v}
        return ReplicaSpec(
            spawn_args=tuple(args), spawn_env=None, vision_cfg=None, vision_env=None,
            vision_cache_mib=a.vision_cache_mib, more_samplers=more_samplers,
            gpu_indices=[0], vision_card=None, kv_formats=None, card=card, log=None,
            has_disk_cache=False, engine_key=engine_fp,
        )
    if a.lazy and not multi:
        drop_sidecar_vision(cfg)
    env = child_env(cfg)
    vcfg = dict(cfg["vision"]) if cfg.get("vision") else None
    venv, vcard = None, None
    if vcfg is not None:
        mode = vcfg.get("mode")
        if mode == "dynamic":
            vcfg = {**vcfg, "media_cache": a.media_cache}
        else:
            venv, vcard = vision_env(env, mode), vision_card(mode)
    gwords = grammar_words(known)
    if more_samplers and (known is None or "--more-samplers" not in known):
        more_samplers = False
    if more_samplers:
        gwords += ["--more-samplers", "on"]
    margs = engine_args(cfg)
    gwarn = debug_gap_words(a.debug, known, margs) + debug_trace_words(a.debug, known, margs)
    full_args = tuple(margs + gwords + gwarn)
    gpu_indices = gpus_in_play(cfg, margs)
    cmib = flag_value(margs, "--conversation-cache-disk-mib") or "0"
    has_disk = bool(flag_value(margs, "--conversation-cache-dir") and cmib != "0")
    card = {k: v for k, v in {
        "gpus": len(gpu_indices), "gpu_ids": list(gpu_indices), "kv": flag_value(margs, "--kv"),
        "slots": sum(cfg["max_running_cards"]) if isinstance(cfg.get("max_running_cards"), list)
        else (a.max_running or None),
        "video": vcfg is not None and bool(svc.dialect.video_pad),
    }.items() if v}
    ekey = (full_args, _controlled_env_key(env), _vision_cfg_key(vcfg, venv), more_samplers, tuple(gpu_indices), vcard)
    return ReplicaSpec(
        spawn_args=full_args, spawn_env=env, vision_cfg=vcfg, vision_env=venv, vision_cache_mib=a.vision_cache_mib,
        more_samplers=more_samplers, gpu_indices=gpu_indices, vision_card=vcard,
        kv_formats=cfg.get("kv"), card=card, log=cfg.get("log"), has_disk_cache=has_disk, engine_key=ekey,
    )


def classify_changes(current: ConfigSnapshot, candidate: ConfigSnapshot) -> ClassifiedChanges:
    """Classify every difference between `current` and `candidate` into kinds 1, 2 and 3."""
    out = ClassifiedChanges()
    for label, old_val in current.server.items():
        if candidate.server.get(label) != old_val:
            out.restart_fields.append(label)
    cur_by_name = {m.name: m for m in current.models}
    cand_by_name = {m.name: m for m in candidate.models}
    if len(current.models) != len(candidate.models) or set(cur_by_name) != set(cand_by_name):
        out.restart_fields.append("models")
    else:
        for name, cur in cur_by_name.items():
            cand = cand_by_name[name]
            if (cur.model_path != cand.model_path or cur.adapter_aliases != cand.adapter_aliases
                    or cur.replica_count != cand.replica_count):
                if "models" not in out.restart_fields:
                    out.restart_fields.append("models")
    for name, cur in cur_by_name.items():
        cand = cand_by_name.get(name)
        if cand is None or cur.model_path != cand.model_path or cur.replica_count != cand.replica_count:
            continue
        # the router's adapted names change only at a server restart, so the engine keeps its adapters until then
        engine_changed = (cur.adapter_aliases == cand.adapter_aliases
                          and cur.engine_fingerprint != cand.engine_fingerprint)
        if engine_changed and cur.replicas is not None and cand.replicas is not None:
            engine_changed = [r.engine_key for r in cur.replicas] != [r.engine_key for r in cand.replicas]
        if engine_changed:
            out.engine_models[name] = cand
        changed_live, changed_adapted = diff_live(cur.live, cand.live)
        changed_adapted = {k: v for k, v in changed_adapted.items() if k in cur.adapter_aliases}
        if changed_live or changed_adapted:
            out.live_models[name] = (cand, changed_live, changed_adapted)
    return out


def make_vision(spec: ReplicaSpec, engine):
    if spec.vision_cfg is None:
        return None
    if spec.vision_cfg.get("mode") == "dynamic":
        v = EngineVision(spec.vision_cfg)
        v.attach(engine)
    else:
        v = Vision(spec.vision_cfg, log=spec.log, env=spec.vision_env, start=False)
    v.cache_limit = spec.vision_cache_mib << 20
    return v


def apply_replica_spec(replica, spec: ReplicaSpec, *, new_vision) -> None:
    """Install `spec` and `new_vision` onto a stopped `replica` (caller holds replica.fifo)."""
    eng = replica.engine
    if hasattr(eng, "spawn"):
        engine_bin, _, cwd, log, _ = eng.spawn
        new_args = list(spec.spawn_args)
        eng.spawn = (engine_bin, new_args, cwd, spec.log if spec.log is not None else log, spec.spawn_env)
        if hasattr(eng, "quit_s"):
            eng.quit_s = QUIT_DISK_S if (flag_value(new_args, "--conversation-cache-disk-mib") or "0") != "0" else QUIT_S
        if hasattr(eng, "configured_ctx"):
            eng.configured_ctx = flag_int(new_args, "--max-context") or 0
        if hasattr(eng, "conv_cfg"):
            eng.conv_cfg = conversation_config(new_args)
        if hasattr(eng, "ran_slots"):
            eng.ran_slots = 0
    elif hasattr(eng, "batch"):
        eng.batch = flag_int(list(spec.spawn_args), "--max-running") or 0
    replica.vision = new_vision
    replica.more_samplers = spec.more_samplers
    replica.gpu_indices = list(spec.gpu_indices)
    replica.gpu_index = spec.gpu_indices[0] if spec.gpu_indices else 0
    replica.vision_card = spec.vision_card
    replica.kv_formats = spec.kv_formats
    replica.card = dict(spec.card)


def apply_live_to_service(router, svc, changed: dict[str, Any], adapted_changed: dict[str, dict[str, Any]]) -> None:
    """Apply changed Kind-1 settings to `svc`, all its pool replicas, and its adapted views."""
    for replica in router.replicas_for(svc):
        for attr, val in changed.items():
            if attr == "idle_unload_s":
                replica.update_idle_timers(unload_s=val)
            elif attr == "idle_sleep_s":
                replica.update_idle_timers(sleep_s=val)
            elif attr == "vision_cache_mib":
                if replica.vision is not None:
                    replica.vision.cache_limit = int(val) << 20
            elif attr == "sampling_defaults":
                replica.sampling_defaults = dict(val)
            else:
                setattr(replica, attr, val)
    if adapted_changed:
        views = {v.model: v for v in router.adapted if getattr(v, "base", None) is svc}
        for alias, diff in adapted_changed.items():
            view = views.get(alias)
            if view is None:
                continue
            for key, val in diff.items():
                if key in ADAPTED_SETTINGS:
                    setattr(view, key, dict(val) if key == "sampling_defaults" else val)


def close_vision_safe(vision) -> None:
    if vision is not None and hasattr(vision, "close"):
        try:
            vision.close()
        except Exception as e:
            print(tagged("warning", f"closing replaced vision encoder failed ({e})"), flush=True)
