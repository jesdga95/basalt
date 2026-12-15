"""Plan model placement and validate model and replica settings before starting engines."""
from __future__ import annotations

import json
import os
import secrets
import sys
from pathlib import Path

from serve.config import check_engine_flags, start_items, with_spec
from serve.engine.flags import flag_int, flag_value
from serve.engine.vision import gpu_card_name, gpu_text, model_plan, vision_card
from serve.service import Service
from serve.start_checks import check_settings, model_file_problems, pack_model
from serve.util.console import tagged


class ModelError(Exception):
    """One model's checks failed: the server goes on without it, and says why."""


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def pool_plans(engine_bin, model, gpu, words) -> list[dict]:
    """Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation."""
    requested = gpu_text(gpu)
    if requested == "all":
        first = model_plan(engine_bin, model, "0", words)
        count = first.get("visible_count", 0)
        if count < 2:
            raise ValueError("gpu-mode pool: gpu all needs two or more visible GPUs")
        plans = [first] + [model_plan(engine_bin, model, str(i), words) for i in range(1, count)]
    else:
        plans = [model_plan(engine_bin, model, card.strip(), words) for card in requested.split(",")]
    cards = [plan["cards"][0] for plan in plans]
    identities = [card["smi"] if card["smi"] >= 0 else card["token"] for card in cards]
    if len(set(identities)) != len(cards):
        raise ValueError("gpu-mode pool: GPU selections must refer to distinct physical GPUs")
    return plans


def replica_configs(cfg: dict) -> list[dict]:
    """Give each replica its own CUDA view, engine log and disk conversation cache."""
    if "pool_plans" not in cfg:
        return [cfg]
    share = f"pool-{os.getpid()}-{secrets.token_hex(6)}"
    replicas = []
    cards = cfg.get("max_running_cards")                # per-card slot counts, checked in check_model
    for i, plan in enumerate(cfg["pool_plans"]):
        card = plan["cards"][0]
        suffix = f"gpu-{card['smi'] if card['smi'] >= 0 else card['visible']}"
        log = Path(cfg["log"])
        args = cfg["args"] + ["--gpu", "0"]
        if cards:
            # this card's own slot count in place of the shared (largest) one
            args = list(args)
            if "--max-running" in args:
                args[args.index("--max-running") + 1] = str(cards[i])
            else:
                args += ["--max-running", str(cards[i])]
        where = flag_value(args, "--conversation-cache-dir")
        if where:
            args += ["--conversation-cache-dir", str(Path(where) / suffix)]
        replicas.append({**cfg, "gpu": plan["devices"], "gpu_smi": [card["smi"]], "args": args,
                         "ram_table_share": share,
                         "log": str(log.with_stem(f"{log.stem}-{suffix}")),
                         "start_lines": plan.get("notes") or [],
                         "items": [*cfg["items"], f"pool replica {suffix}"]})
    return replicas


def plan_of(a, file_engine: list[str], cli_engine: list[str]):
    """The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to
    ask. It runs the engine, so the models' plans are asked for at once."""
    if not pack_model(a) or a.mock_engine:
        return None
    try:
        if gpu_text(a.gpu_mode) == "pool":
            return pool_plans(a.engine_bin, a.model, a.gpu, file_engine + cli_engine)
        return model_plan(a.engine_bin, a.model, a.gpu, file_engine + cli_engine, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        return e


def print_gpu_plan(settings) -> int:
    """Print the native engine's plan for an explicit one-model serving command before opening the API listener."""
    a, _, file_engine, cli_engine = settings[0]
    if a.config or a.mock_engine or not a.model or gpu_text(a.gpu_mode) == "pool":
        fail("--gpu-plan needs one explicit --model, without --config, --mock-engine or --gpu-mode pool")
    if a.max_running_cards:
        fail("--gpu-plan takes one --max-running count for this model")
    problems = model_file_problems(settings)
    if problems:
        fail(problems[0])
    words = [word for word in cli_engine if word != "--gpu-plan"]
    try:
        check_settings(a, file_engine, words)
    except ValueError as e:
        fail(str(e))
    words = ["--serve", *words]
    if a.vision != "off":
        words.append("--vision" if a.vision == "dynamic" else "--vision-external")
    try:
        answer = model_plan(a.engine_bin, a.model, a.gpu, words, a.gpu_mode, a.gpu_share)
    except ValueError as e:
        fail(str(e))
    print(json.dumps(answer))
    return 0


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known, plan) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything: its
    `plan` (plan_of) is the engine's answer. ModelError for what keeps the model from starting."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    pack = pack_model(a)
    if pack:
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            raise ModelError(str(e)) from None
        mode = a.vision
        spec = modelfile.ModelSpec(a.model, alias=a.alias, gpu=a.gpu,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine),
                                   vision_exe=a.vision_exe)
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            raise ModelError(f"{a.model}: {e}") from None
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only these cards,
            # main first
            if isinstance(plan, ValueError):
                from serve.config import engine_groups
                groups = engine_groups(file_engine + cli_engine)
                kv = next((v for k, *v in reversed(groups) if k == "--kv"), [])
                hint = f" (requested --kv {kv[0]})" if kv else ""
                raise ModelError(f"{a.model}: {plan}{hint}")
            if isinstance(plan, list):
                cfg["pool_plans"], plan = plan, plan[0]
            # a per-card slot list ("max-running": "16,8") is a pool setting: one count per replica, in gpu order
            cards = getattr(a, "max_running_cards", None)
            if isinstance(cards, list) and cards:
                if "pool_plans" not in cfg:
                    raise ModelError(f"{a.model}: max-running {','.join(map(str, cards))}: one count per card needs "
                                     "gpu-mode pool; other modes take one number")
                if len(cards) != len(cfg["pool_plans"]):
                    raise ModelError(f"{a.model}: max-running names {len(cards)} counts for "
                                     f"{len(cfg['pool_plans'])} pool cards: give one per card, in the order of gpu")
                cfg["max_running_cards"] = list(cards)
            # routing weights ("pool-weights": "6,6,2"): same shape rules; they only steer the router's fill order
            weights = getattr(a, "pool_weights_cards", None)
            if isinstance(weights, list) and weights:
                if "pool_plans" not in cfg:
                    raise ModelError(f"{a.model}: pool-weights {','.join(map(str, weights))}: weights per card need "
                                     "gpu-mode pool")
                if len(weights) != len(cfg["pool_plans"]):
                    raise ModelError(f"{a.model}: pool-weights names {len(weights)} counts for "
                                     f"{len(cfg['pool_plans'])} pool cards: give one per card, in the order of gpu")
                cfg["pool_weights"] = list(weights)
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    raise ModelError(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            for note in plan.get("notes") or []:
                lines.append(f"[server] {note}")
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            cfg["kv"] = plan.get("kv")                          # the model's --kv formats, if it takes the flag
            cfg["gpu_smi"] = [c.get("smi", -1) for c in plan.get("cards") or []]
            if "pool_plans" not in cfg:
                cfg["args"] += ["--gpu", ",".join(str(i) for i in range(len(plan.get("cards") or [])))]
                for flag, value in (("--gpu-mode", gpu_text(a.gpu_mode)), ("--gpu-share", gpu_text(a.gpu_share))):
                    if value:
                        cfg["args"] += [flag, value]
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


def warn_without_conversation_cache(replicas: list[Service]) -> None:
    """Warn once for a model whose engines run more than one conversation at a time with the RAM cache off."""
    args_list = [sp[1] for r in replicas if (sp := getattr(r.engine, "spawn", None)) is not None]
    slots = sum(flag_int(args, "--max-running") or 1 for args in args_list)
    if slots > 1 and all((flag_int(args, "--conversation-cache-mib") or 0) == 0 for args in args_list):
        print(tagged("warning", "conversation cache is off and more than one conversation runs at a time: "
                     "displaced conversations may have to be read again; --conversation-cache-mib parks them"),
              flush=True)


def check_models(services: list[Service], pools: dict[Service, list[Service]] | None = None) -> None:
    """Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget. The model file's name is a request route too (docs/configuration/models.md), not an identity:
    several profiles of one file each have their own alias, so only the alias is checked here. ModelError names the
    last of the models given, the one that clashes with those before it."""
    pools = pools or {}
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        if seen.setdefault(svc.model, svc) is not svc:
            raise ModelError(f"--config: {svc.model!r} names two models: give each its own alias")
        for replica in pools.get(svc, [svc]):
            args = getattr(replica.engine, "spawn", (None, []))[1]
            where = flag_value(args, "--conversation-cache-dir")
            if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                    folders.setdefault(where, svc.model) != svc.model:
                raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


def co_resident_refusal(max_loaded: int, cards: dict[str, frozenset]) -> str | None:
    """Why `max-loaded-models` above 1 cannot work with these models (name -> the cards it uses), or None. Two loaded
    models never share a card: no engine setting caps what an engine takes of a card's VRAM, so a second engine on it
    would take what the first needs. With no two models on separate cards, a second one could never load beside the first."""
    if max_loaded < 2:
        return None
    names = list(cards)
    if any(not cards[x] & cards[y] for i, x in enumerate(names) for y in names[i + 1:]):
        return None
    used = ",".join(str(c) for c in sorted(set().union(*cards.values())))
    return (f"--max-loaded-models {max_loaded}: no two models run on separate cards (GPU {used}), and two loaded models "
            f"never share a card, as no engine setting caps a model's VRAM; give the models separate cards (\"gpu\") "
            f"or leave the setting at 1")


def co_resident_conflicts(max_loaded: int, cards: dict[str, frozenset]) -> str | None:
    """Startup note naming configured model pairs that share a GPU and can never load together when
    `max-loaded-models` > 1, or None when every pair uses separate cards."""
    if max_loaded < 2 or len(cards) < 2:
        return None
    names = list(cards)
    pairs = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            shared = sorted(cards[x] & cards[y])
            if shared:
                gpu = ",".join(str(c) for c in shared)
                pairs.append(f"{x} / {y} (GPU {gpu})")
    if not pairs:
        return None
    limit = 8
    shown = ", ".join(pairs[:limit])
    if len(pairs) > limit:
        shown += f", and {len(pairs) - limit} more"
    return f"cannot load together (shared GPU): {shown}"
