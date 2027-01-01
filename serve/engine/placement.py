"""Where the loaded model lives, for GET /v1/status: each card's, host memory's and the file's routed experts and the
rest of the weights, from the figures the engine already reports.

    gpus     one entry a card the engine runs on, main card first; its ordinal is nvidia-smi's number
    memory   host RAM
    disk     the model file

Each tier holds {experts, copies, bytes, weights_bytes}; a figure the engine's words cannot settle is None, never a guess:

    experts        routed (layer, expert) pairs whose fastest home is this tier, each pair counted once
    copies         pairs this tier holds that a faster one holds too
    bytes          the routed experts' bytes in this tier, copies included
    weights_bytes  every other weight's bytes the start placed in this tier (attention, shared experts, embeddings, a
                   dense model's layers); no KV cache, workspace or CUDA context

Sources, and what each can settle:

    cards      INFO cards: a card's open expert slots and the MiB behind them. A slot with an expert's home is always
               full. A slot for a copy can be empty for a moment: after a long prompt borrowed it, until decode refills it.
    file       spill_experts and spill_bytes: the pairs only the file holds.
    memory     the pairs left over from spill_total; its bytes are ram_experts_mib, copies and spare places included.
    homes      the start's `expert homes of N per layer` line: how many of a card's slots are homes. The rest are copies
               of experts in RAM, filled after the load.
    shares     the start's `load: share <target>` totals. A card's counts the experts with a home there and not the
               copies, so its other weights are the share less its homes' bytes. `ram` counts the RAM tier's experts
               with the other weights: the split is the share less ram_experts_mib where the start gave
               every expert its home there (the RAM tier then has no spare place), and None for any other tier in RAM.
"""
from __future__ import annotations

from serve.engine.console import norm_bus, parse_cards

FIELDS = ("experts", "copies", "bytes", "weights_bytes")
# A part of the start's plan that passes through host memory on its way to the cards.
STAGED = frozenset({"tp2 k-split weights"})


def _int(v) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def _mib(info: dict, key: str) -> int | None:
    return _int(info[key]) << 20 if key in info else None


def _tier(experts=0, copies=0, bytes_=0, weights=0) -> dict:
    return dict(zip(FIELDS, (experts, copies, bytes_, weights)))


def _less(share: int, part: int | None) -> int | None:
    """What a share holds beside `part` of it; None when the part is not known or cannot be inside it."""
    return share - part if part is not None and part <= share else None


def _loaded_experts(at: int, slots: int, held: int | None, total: int, homes: list[dict]) -> int | None:
    """The expert bytes the start's plan put on card `at`, which reported `slots` slots of `held` bytes first."""
    if not slots or not homes:                          # a model with its own tier fills its slots in the plan
        return held if slots else 0
    if at > 0 and any(h["peer"] for h in homes):        # a second card's slots are all homes
        return held if len(homes) == 1 else None
    if all(not h["main"] for h in homes):               # every slot is a copy, made after the load
        return 0
    if len(homes) > 1 or at > 0:                        # the line does not say how many layers each tier has
        return None
    in_homes = homes[0]["main"] * (total // homes[0]["of"])
    if slots == in_homes:
        return held
    base = homes[0].get("vram_gib")                     # copies beside the homes: the log gives the homes' GiB
    return int(base * (1 << 30)) if base is not None and slots > in_homes else None


def _cards(info: dict, buses: list[str]) -> dict[str, dict]:
    """{bus: {expert_slots, experts}} from the engine's cards line, or from its other words until the first one."""
    cards = parse_cards(info.get("cards"))
    if cards or not buses:
        return cards
    slots, held = _int(info.get("expert_slots")), _mib(info, "expert_cache_mib")
    if len(buses) > 1:                                  # these words add the cards up: only the main card's own are known
        slots, held = _int(info.get("expert_slots_primary")), _mib(info, "expert_cache_primary_mib")
    if _int(info.get("spill_total")) and "expert_slots" not in info:
        slots = held = None
    return {buses[0]: {"expert_slots": slots, "experts": 0 if slots == 0 else held}}


def _memory(info: dict, experts: int | None, slots: int | None, total: int, shares: dict, homes: list[dict]) -> dict:
    held = _int(info.get("ram_experts_mib")) << 20
    copies = 0 if not held or slots == 0 else None
    if copies is None and experts is not None and slots is not None and homes and not any(h["peer"] for h in homes):
        if all(not h["main"] for h in homes):
            copies = slots
        elif len(homes) == 1:
            copies = max(0, slots - homes[0]["main"] * (total // homes[0]["of"]))
    if shares:
        rest = sum(v for k, v in shares.items() if k != "ram" and not k.startswith("cuda") and k not in STAGED)
        ram = shares.get("ram", 0)
        if held and ram:                                # the share has the RAM tier's experts in it
            all_there = homes and all(h["ram"] == h["of"] for h in homes)
            ram = _less(ram, held) if all_there else None
        weights = None if ram is None else ram + rest
    elif not held and ("host_weight_bytes" in info or "host_embedding_bytes" in info):
        weights = _int(info.get("host_weight_bytes")) + _int(info.get("host_embedding_bytes"))
    else:
        weights = None
    return _tier(experts, copies, held, weights)


def placement(info: dict, shares: dict | None = None, first_cards: str | None = None, smi: list[int] | None = None,
              bus_index: dict[str, int] | None = None, homes: list[dict] | None = None) -> dict | None:
    """The placement of the model the engine `info` (its INFO facts) describes; None before the engine has said
    where anything is. `shares` is {target: bytes} of the start's placement (cuda<N> by the engine's own ordinal,
    `ram` and the parts the plan names, all held in host memory), `first_cards` the first INFO cards value of this
    start, `smi` the engine's CUDA ordinals as nvidia-smi numbers them (its CUDA_VISIBLE_DEVICES), `bus_index`
    {PCI bus: nvidia-smi number} from the sampler and `homes` the start's expert homes, one entry a tier
    (progress.load_homes). Reads only; never raises on a missing or odd fact."""
    info, smi, bus_index = info or {}, list(smi or []), bus_index or {}
    shares = {k: v for k, v in (shares or {}).items() if isinstance(v, int)}
    homes = [h for h in homes or [] if h.get("of")]
    if not isinstance(info.get("spill_total"), int) and not shares and "gpu_weight_bytes" not in info:
        return None
    total, spilled = _int(info.get("spill_total")), _int(info.get("spill_experts"))
    buses = [b for b in (norm_bus(x) for x in str(info.get("gpus") or "").split(",")) if b]
    buses += [b for b in parse_cards(info.get("cards")) if b not in buses]
    if not buses and (shares or "gpu_weight_bytes" in info):
        buses = [""]                                    # the bus is not known: the main card alone
    listed = bool(parse_cards(info.get("cards")))
    cards = _cards(info, buses)
    first = parse_cards(first_cards) or cards
    gpus = []
    for at, bus in enumerate(buses):
        c = cards.get(bus) or {}
        slots, held = c.get("expert_slots", 0), c.get("experts", 0)
        if not listed and at > 0 and (_int(info.get("expert_slots")) or (total and "expert_slots" not in info)):
            slots = held = None                         # until the cards line, a second card's part is not known
        if shares:
            share, was = shares.get(f"cuda{at}", 0), first.get(bus) or {}
            loaded = None if slots is None else _loaded_experts(at, was.get("expert_slots", 0), was.get("experts", 0), total, homes)
            weights = None if STAGED & shares.keys() else _less(share, loaded)
        else:                                           # the INFO word adds the cards up
            alone = "gpu_weight_bytes" in info and len(buses) == 1 and slots == 0
            weights = _int(info["gpu_weight_bytes"]) if alone else None
        gpus.append({"ordinal": bus_index.get(bus, smi[at] if at < len(smi) else at), **_tier(slots, 0, held, weights)})
    if listed or not gpus:
        on_cards = sum(g["experts"] for g in gpus)
    else:                                               # the word adds the cards up
        on_cards = None if gpus[0]["experts"] is None else _int(info.get("expert_slots"))
    in_ram = None if on_cards is None else total - on_cards - spilled
    if in_ram is not None and in_ram < 0:               # more copy slots than RAM has experts: some are empty, or hold
        in_ram = None                                   # an expert whose RAM place went to one read from the file
    return {"gpus": gpus,
            "memory": _memory(info, in_ram, on_cards, total, shares, homes),
            "disk": _tier(spilled, 0, _int(info.get("spill_bytes")), 0)}


def pool_placement(parts: list[dict | None]) -> dict | None:
    """One placement for a pool's replicas: every loaded one's cards, and the sums of their memory and file tiers.
    A sum with an unknown part is unknown. None while no replica is loaded."""
    parts = [p for p in parts if p]
    if len(parts) < 2:
        return parts[0] if parts else None

    def total(tier):
        columns = ([p[tier][f] for p in parts] for f in FIELDS)
        return _tier(*(None if None in c else sum(c) for c in columns))

    return {"gpus": [g for p in parts for g in p["gpus"]], "memory": total("memory"), "disk": total("disk")}
