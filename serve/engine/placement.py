"""Where the loaded model lives, for GET /v1/status: each card's, host memory's and the file's routed experts and the
rest of the weights, from the figures the engine already reports.

    gpus     one entry a card the engine runs on, main card first; its ordinal is nvidia-smi's number
    memory   host RAM
    disk     the model file

Each tier holds {experts, copies, bytes, weights_bytes}:

    experts        routed (layer, expert) pairs whose fastest home is this tier, each pair counted once
    copies         pairs this tier holds that a faster one holds too
    bytes          the routed experts' bytes in this tier, copies included
    weights_bytes  every other weight's bytes the start placed in this tier (attention, shared experts, embeddings, a
                   dense model's layers); no KV cache, workspace or CUDA context

Sources: a card's experts and bytes are its slots and expert MiB on the INFO cards line (every slot holds a pair no
slower tier serves first); the file's are spill_experts and spill_bytes (pairs only the file holds); host memory has the
pairs left over from spill_total, and the RAM tier's bytes (ram_experts_mib). The weights are the start's placement
(`basalt load: share <target>`) less the expert bytes each card held when it first reported: the share counts the
expert cache the start filled. Copies are 0: the engine reports how much a tier holds, not which of its pairs another
tier holds as well, so the RAM tier's copies of cached experts are in memory's bytes but not counted.
"""
from __future__ import annotations

from serve.engine.console import norm_bus, parse_cards


def _int(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _tier(experts=0, copies=0, bytes_=0, weights=0) -> dict:
    return {"experts": experts, "copies": copies, "bytes": bytes_, "weights_bytes": weights}


def placement(info: dict, shares: dict | None = None, first_cards: str | None = None, smi: list[int] | None = None,
              bus_index: dict[str, int] | None = None) -> dict | None:
    """The placement of the model the engine `info` (its INFO facts) describes; None before the engine has said
    where anything is. `shares` is {target: bytes} of the start's placement (cuda<N> by the engine's own ordinal,
    `ram` and the parts the plan names, all held in host memory), `first_cards` the first INFO cards value of this
    start, `smi` the engine's CUDA ordinals as nvidia-smi numbers them (its CUDA_VISIBLE_DEVICES) and `bus_index`
    {PCI bus: nvidia-smi number} from the sampler. Reads only; never raises on a missing or odd fact."""
    info, shares, smi, bus_index = info or {}, shares or {}, list(smi or []), bus_index or {}
    total = info.get("spill_total")
    if not isinstance(total, int) and not shares and "gpu_weight_bytes" not in info:
        return None
    cards = parse_cards(info.get("cards"))
    first = parse_cards(first_cards) if first_cards else cards
    buses = [b for b in (norm_bus(x) for x in str(info.get("gpus") or "").split(",")) if b]
    buses += [b for b in cards if b not in buses]
    if not buses and (shares or "gpu_weight_bytes" in info):
        buses = [""]                                    # the bus is not known: the main card alone
    gpus = []
    for at, bus in enumerate(buses):
        c = cards.get(bus) or {}
        experts, held = c.get("expert_slots") or 0, c.get("experts") or 0
        if not cards and at == 0:                       # a model whose tier lists no card: its slots are the main card's
            experts, held = _int(info.get("expert_slots")), _int(info.get("expert_cache_mib")) << 20
        share = shares.get(f"cuda{at}")
        if isinstance(share, int):
            weights = max(0, share - ((first.get(bus) or {}).get("experts") or 0))
        else:
            weights = _int(info.get("gpu_weight_bytes")) if at == 0 else 0
        ordinal = bus_index.get(bus, smi[at] if at < len(smi) else at)
        gpus.append({"ordinal": ordinal, **_tier(experts, 0, held, weights)})
    on_cards = sum(g["experts"] for g in gpus)
    spilled = _int(info.get("spill_experts"))
    in_ram = max(0, _int(total) - on_cards - spilled)
    host = [v for k, v in shares.items() if not k.startswith("cuda") and isinstance(v, int)]
    host_weights = sum(host) if host else _int(info.get("host_weight_bytes")) + _int(info.get("host_embedding_bytes"))
    return {"gpus": gpus,
            "memory": _tier(in_ram, 0, _int(info.get("ram_experts_mib")) << 20, host_weights),
            "disk": _tier(spilled, 0, _int(info.get("spill_bytes")), 0)}
