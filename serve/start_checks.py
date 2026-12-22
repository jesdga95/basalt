"""What the settings alone say about a start: the checks the server makes before it listens, with no engine and no model
file read. A ValueError names what stops the start."""
from __future__ import annotations

import math

from serve.config import check_engine_flags
from serve.engine import suspend
from serve.engine.vision import check_gpu, gpu_text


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
    for alias in aliases:
        if aliases.count(alias) > 1:
            raise ValueError(f"--config: {alias!r} names two models: give each its own alias")
    check_model_cache(settings[0][0], len(settings))
    check_router_limits(settings[0][0])
