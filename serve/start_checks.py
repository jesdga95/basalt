"""What the settings alone say about a start: the checks the server makes before it listens, with no engine and no model
file opened for its contents. A ValueError names what stops the start."""
from __future__ import annotations

import math
import os
from pathlib import Path

from serve.config import check_engine_flags
from serve.engine import suspend
from serve.engine.vision import check_gpu, gpu_text


def model_file_problems(settings) -> list[str]:
    """One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the
    engine is given: relative ones are already resolved against the config file)."""
    out = []
    for i, (m, *_rest) in enumerate(settings):
        if not m.model or not m.engine_bin or (m.mock_engine and m.config):
            continue
        out += [f"adapter of {alias!r}: file not found: {file}"
                for alias, files in ((m.alias or Path(m.model).name, m.adapter_files), *((e.alias, e.files) for e, _ in m.adapters))
                for file in files if not os.path.exists(file)]
        if m.config:
            who = f"model '{m.alias}'" if m.alias else f"models[{i}]"
            where = f' (the "model" key in {Path(m.config).name})'
        else:
            who, where = "model", " (--model)"
        if os.path.isdir(m.model):
            why = f"{m.model} is a directory, not a model file"
        elif not os.path.exists(m.model):
            why = f"file not found: {m.model}"
        else:
            try:
                with open(m.model, "rb"):
                    continue
            except OSError as e:
                why = f"can't read {m.model}: {e.strerror or e}"
        out.append(f"{who}: {why}{where}")
    return out


def pack_model(a) -> bool:
    """Whether the model is a pack the engine loads (the scripted engine of a config file reads no model files)."""
    return bool(a.model) and not (a.mock_engine and a.config)


def check_settings(a, file_engine: list[str], cli_engine: list[str]) -> None:
    """What one configured model's settings alone say, with no engine and no file read; ValueError for what stops the start."""
    check_gpu(a.gpu, a.gpu_mode, a.gpu_share)
    pool = gpu_text(a.gpu_mode) == "pool"
    if pool and a.mock_engine:
        raise ValueError("gpu-mode pool needs the engine, not --mock-engine")
    if not a.mock_engine and not (a.model and a.engine_bin):
        raise ValueError("the server needs --model and the engine binary: run it as basalt serve --config FILE (or --mock-engine)")
    if (file_engine or cli_engine) and not a.model:
        raise ValueError("engine flags need --model")
    if "--gpu-plan" in file_engine:
        raise ValueError(f"--config {a.config}: --gpu-plan is a command-line dry run for one explicit model")
    if pack_model(a):
        if not a.engine_bin:
            raise ValueError("--model needs --engine-bin BINARY")
        check_engine_flags(file_engine, None, f"--config {a.config}")    # no engine to ask yet: the words that are never
        check_engine_flags(cli_engine, None, "command line")             # engine flags


def check_model_cache(a, models: int) -> None:
    """The model cache's setting against the options and the number of models; ValueError for one that cannot work."""
    if a.model_cache_mib < 0:
        raise ValueError(f"--model-cache-mib {a.model_cache_mib} must be 0 (off) or more")
    if not a.model_cache_mib:
        return
    if models < 2:
        raise ValueError("--model-cache-mib parks a model when the router switches to another: it needs two or more models "
                         "in --config")
    if a.mock_engine:
        raise ValueError("--model-cache-mib needs the engine, not --mock-engine")
    if not suspend.available():
        raise ValueError("--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an "
                         "engine asleep in RAM (idle-sleep uses the same)")


def check_router_limits(a) -> None:
    """The router's own settings, before the server listens; ValueError for one out of range."""
    if a.max_loaded_models < 1:
        raise ValueError(f"--max-loaded-models {a.max_loaded_models} must be at least 1")
    if a.max_queue < 0:
        raise ValueError(f"--max-queue {a.max_queue} must be 0 (no limit) or more")
    if not (a.queue_timeout >= 0 and math.isfinite(a.queue_timeout)):
        raise ValueError(f"--queue-timeout {a.queue_timeout} must be 0 (no limit) or more seconds")


def check_start(settings: list[tuple]) -> None:
    """Every check above over the models of one start, as model_settings() gives them."""
    for m, _, file_engine, cli_engine in settings:
        check_settings(m, file_engine, cli_engine)
    aliases = [m[0].alias for m in settings if m[0].alias]
    aliases.extend(e.alias for m, *_ in settings for e, _ in m.adapters)
    contexts = [name for m, *_ in settings for name, _ in m.context_alias]
    files = {Path(m.model).name for m, *_ in settings if m.model}
    for name in contexts:
        if name in files:
            raise ValueError(f"--config: context-alias {name!r} also names a model file")
    aliases.extend(contexts)
    for alias in aliases:
        if aliases.count(alias) > 1:
            raise ValueError(f"--config: {alias!r} names two models: give each its own alias")
    check_model_cache(settings[0][0], len(settings))
    check_router_limits(settings[0][0])
