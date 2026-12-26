"""An adapter entry's service: the base model's own, under another name and with its own sampling and thinking settings."""
from __future__ import annotations

from pathlib import Path

from serve.config import more_samplers_on, sampling_defaults_from_config
from serve.prompt import ADAPTER_KEY
from serve.service import Service
from serve.util.console import tagged

SETTINGS = ("sampling_defaults", "no_think_sampling", "fit_max_tokens", "reasoning_budget_tokens", "reasoning_wrap_up_mode", "answer_room", "reasoning_effort",
            "thinking_loop_tokens", "thinking_max_codeblocks")


class AdaptedService(Service):
    """Every attribute but its own is the base service's, read and written there: one engine, one queue, one set of figures.
    A method runs on this object, so it sees this entry's name and settings."""
    OWN = frozenset({"base", "model", "adapter", "_effort_probe", *SETTINGS})

    def __init__(self, base: Service, model: str, adapter: str, settings: dict):
        object.__setattr__(self, "base", base)
        for key, value in {"model": model, "adapter": adapter, "_effort_probe": None,
                           **{k: settings.get(k, getattr(base, k)) for k in SETTINGS}}.items():
            object.__setattr__(self, key, value)

    def __getattribute__(self, name):
        own = object.__getattribute__(self, "__dict__")
        if name in own:
            return own[name]
        if name != "__dict__" and "base" in own and name in own["base"].__dict__:
            return own["base"].__dict__[name]
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        if name in AdaptedService.OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.base, name, value)

    def on(self, replica: Service) -> Service:
        """The same entry on another replica of the base's pool."""
        return self if replica is self.base else AdaptedService(replica, self.model, self.adapter, {k: getattr(self, k) for k in SETTINGS})

    def served_names(self) -> list[str]:
        return [self.model]

    def model_entry(self) -> dict:
        return {**super().model_entry(), "parent": self.base.model}

    def with_defaults(self, sampling, thinking=True):
        return {**(super().with_defaults(sampling, thinking) or {}), ADAPTER_KEY: self.adapter}


def base_of(svc):
    """The service whose engine runs `svc`'s requests."""
    return svc.base if isinstance(svc, AdaptedService) else svc


def on_replica(svc, replica):
    """`svc` as the router granted it: on that replica."""
    return svc.on(replica) if isinstance(svc, AdaptedService) else replica


def adapted_services(svc: Service, a, cfg: dict) -> list:
    """The services of the adapter entries on `svc`'s model; ValueError for settings the server refuses."""
    out = []
    for entry, own in a.adapters:
        sampling = {**({} if a.mock_engine else sampling_defaults_from_config(cfg)), **own.sampling_launch}
        if not svc.more_samplers and more_samplers_on(sampling):
            raise ValueError(f"{entry.alias}: a default that sets {', '.join(more_samplers_on(sampling))} needs --more-samplers on")
        out.append(AdaptedService(svc, entry.alias, entry.name, {
            "sampling_defaults": sampling, "no_think_sampling": own.no_think_sampling or {}, "fit_max_tokens": own.fit_max_tokens,
            "reasoning_budget_tokens": own.reasoning_budget_tokens or 0, "reasoning_wrap_up_mode": own.reasoning_wrap_up,
            "answer_room": own.answer_room, "reasoning_effort": own.reasoning_effort,
            "thinking_loop_tokens": own.thinking_loop_tokens, "thinking_max_codeblocks": own.thinking_max_codeblocks}))
        print(tagged("adapter", f"{entry.alias}, on {svc.model}: {' + '.join(Path(f).name for f in entry.files)}"), flush=True)
    return out
