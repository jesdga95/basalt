"""An adapter entry's service: the base model's own, under another name and with its own sampling and thinking settings."""
from __future__ import annotations

import re
from pathlib import Path

from serve.config import more_samplers_on, sampling_defaults_from_config
from serve.frontend import LateSystemMessage, TextParts
from serve.prompt import ADAPTER_KEY
from serve.service import Service
from serve.util.console import tagged

SETTINGS = ("sampling_defaults", "no_think_sampling", "max_output_tokens", "fit_max_tokens", "reasoning_budget_tokens", "reasoning_wrap_up_mode",
            "answer_room", "reasoning_effort", "thinking_loop_tokens", "thinking_max_codeblocks")


class AdaptedService(Service):
    """Every attribute but its own is the base service's, read and written there: one engine, one queue, one set of figures.
    A method runs on this object, so it sees this entry's name and settings."""
    OWN = frozenset({"base", "model", "adapter", "auto_route", "_effort_probe", *SETTINGS})

    def __init__(self, base: Service, model: str, adapter: str | None, settings: dict, *, auto_route: bool = False):
        object.__setattr__(self, "base", base)
        object.__setattr__(self, "auto_route", auto_route)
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
        return self if replica is self.base else self._view(replica, self.adapter)

    def _view(self, replica: Service, adapter: str | None) -> Service:
        return AdaptedService(replica, self.model, adapter, {k: getattr(self, k) for k in SETTINGS}, auto_route=self.auto_route)

    def served_names(self) -> list[str]:
        return [self.model]

    def model_entry(self) -> dict:
        return {**super().model_entry(), "parent": self.base.model}

    def with_defaults(self, sampling, thinking=True):
        defaults = super().with_defaults(sampling, thinking)
        return {**(defaults or {}), ADAPTER_KEY: self.adapter} if self.adapter else defaults


def base_of(svc):
    """The service whose engine runs `svc`'s requests."""
    return svc.base if isinstance(svc, AdaptedService) else svc


def on_replica(svc, replica):
    """`svc` as the router granted it: on that replica."""
    return svc.on(replica) if isinstance(svc, AdaptedService) else replica


def adapted_services(svc: Service, a, cfg: dict) -> list:
    """The services of the adapter entries on `svc`'s model; ValueError for settings the server refuses."""
    svc.adapter_routes = a.adapter_routes
    out = []
    for entry, own in a.adapters:
        sampling = {**({} if a.mock_engine else sampling_defaults_from_config(cfg)), **own.sampling_launch}
        if not svc.more_samplers and more_samplers_on(sampling):
            raise ValueError(f"{entry.alias}: a default that sets {', '.join(more_samplers_on(sampling))} needs --more-samplers on")
        out.append(AdaptedService(svc, entry.alias, entry.name, {
            "sampling_defaults": sampling, "no_think_sampling": own.no_think_sampling or {},
            "fit_max_tokens": own.fit_max_tokens, "max_output_tokens": own.max_output_tokens,
            "reasoning_budget_tokens": own.reasoning_budget_tokens or 0, "reasoning_wrap_up_mode": own.reasoning_wrap_up,
            "answer_room": own.answer_room, "reasoning_effort": own.reasoning_effort,
            "thinking_loop_tokens": own.thinking_loop_tokens, "thinking_max_codeblocks": own.thinking_max_codeblocks},
            auto_route=entry.auto_route))
        print(tagged("adapter", f"{entry.alias}, on {svc.model}: {' + '.join(Path(f).name for f in entry.files)}"), flush=True)
    return out


_MARKER = re.compile(r"\s*\[([A-Z][A-Z0-9_]{0,31})\](?=\s|$)\s*")


def _task_text(text, markers):
    """Match only at the start of user text, past client reminders. Keep reminders in the prompt."""
    start = 0
    while True:
        pos = re.compile(r"\s*").match(text, start).end()
        if not text.startswith("<system-reminder>", pos):
            break
        end = text.find("</system-reminder>", pos)
        if end < 0:
            return "", None, text
        start = end + len("</system-reminder>")
    match = _MARKER.match(text, start) if markers else None
    marker = match[1] if match and match[1] in markers else None
    cleaned = text
    if marker:
        if isinstance(text, TextParts):
            parts, offset = [], 0
            for part in text.parts:
                kept = part[:max(0, start - offset)] + part[max(0, match.end() - offset):]
                if kept:
                    parts.append(kept)
                offset += len(part)
            cleaned = TextParts(parts)
        else:
            cleaned = text[:start] + text[match.end():]
    body = cleaned[start:]
    if "<system-reminder>" in body:
        head, *blocks = body.split("<system-reminder>")
        body = " ".join([head, *(block.partition("</system-reminder>")[2] for block in blocks)])
    return body.strip(), marker, cleaned


def route_chat(svc, messages):
    """Strip configured markers throughout history for a stable prefix. Only the latest user task selects weights."""
    if (isinstance(svc, AdaptedService) and not svc.auto_route) or not svc.adapter_routes:
        return svc
    markers = {tag: name for _, name, tag in svc.adapter_routes if tag}
    if markers:
        markers["BASE"] = None
    latest = None
    for message in reversed(messages):
        if message.get("role") != "user" or isinstance(message, LateSystemMessage):
            continue
        content = message.get("content")
        fields = [(p, "text") for p in content if p.get("type") == "text"] if isinstance(content, list) else [(message, "content")]
        texts, marker = [], None
        for part, key in fields:
            text = part.get(key)
            if not isinstance(text, str):
                continue
            body, tag, cleaned = _task_text(text, markers if not texts and not marker else {})
            if tag:
                marker = tag
                part[key] = cleaned
            if body:
                texts.append(body)
        if latest is None and (texts or marker):
            latest = (" ".join(" ".join(texts).split()), marker)
            if not markers:
                break
    if latest is None:
        return svc
    text, marker = latest
    if marker:
        adapter = markers[marker]
    else:
        adapter = next((name for pattern, name, _ in svc.adapter_routes if pattern.search(text)), None)
        if adapter is None:
            return svc
    if isinstance(svc, AdaptedService):
        # A marker can request the base weights. Never stack two views or change the registered service.
        return svc._view(svc.base, adapter) if adapter != svc.adapter else svc
    return AdaptedService(svc, svc.model, adapter, {}) if adapter else svc
