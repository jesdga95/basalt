# GPU memory planning

Back to [GPUs](../gpus.md).

## What fits: the plan's memory section

`--gpu-plan` also dry-runs the start's memory on the chosen cards: it opens a context on each card to read its free memory, reads
the pack's header, metadata and small sections (`dense.index`, `experts.layout`, the tokenizer), and lays out what the start
would place there with the same sizes the start uses. No weight is read, so the plan works on a pack that holds only those
ranges. Pass the flags you would start with (`--max-context`, `--kv`, `--gpu`, `--gpu-mode`, `--ple-io`, `--vram-reserve-mib`,
`--expert-cache`); the plan answers for them, and for every `--kv` value gives the largest context that starts and the largest that
keeps all routed experts on the cards with the whole context in use.

To plan the dynamic image reader, add the bare engine switch `--vision`. The server launcher spells it `--vision dynamic`.

```
basalt --model pack.basalt --serve --kv int8 --max-context 262144 --gpu 1 --gpu-plan
```

The memory section of that answer on a 16 GB card, two of its five `largest_context` entries kept (bytes throughout):

```json
"memory": {
  "kv": "int8", "context": 262144, "verdict": "ram", "why": "",
  "experts": {"total": 10240, "bytes": 18119557120},
  "cards": [{
    "device": 0, "visible": 1, "role": "main", "free": 16516710400, "total": 16660430848,
    "reserve": 570425344, "weights": 2732589056,
    "kv": {"bytes": 123153408, "per_token": 12100, "full": 3245534208},
    "workspace": 235979936, "runtime": 494385984, "vision": 0,
    "experts": {"count": 6984, "full": 5219, "bytes": 12359780352, "share": 0.682},
    "used": 15945888736
  }],
  "host": {"experts": 5021, "expert_bytes": 18119557120, "ple_mode": "direct", "ple": 0,
           "pinned": 1264386048, "total": 19383943168, "available": 122246189056},
  "largest_context": {"fp16": {"starts": 537600, "fits": 0}, "int8": {"starts": 977920, "fits": 0}}
}
```

| Field | Meaning |
| --- | --- |
| `kv`, `context` | The `--kv` value and context planned: the flags', or the model's defaults. |
| `verdict` | `fits`: it starts with all routed experts on the cards, and they stay there with the whole context in use. The amounts listed under `host`, including an in-RAM n-gram table, can still take RAM. `ram`: it starts, with routed experts in RAM (at start, or once the context's KV has taken their room). `no`: the start refuses. |
| `why` | For `no`, what is short, in the start's own words. |
| `experts` | The model's routed experts and their bytes (0 for a dense model). |
| `cards[]` | Each card in the start's order: `device` (the start's CUDA number, 0 the main card), `visible` (its place in the plan's `cards` list), `role` (`main`, `peer` for a card that holds experts beside it, `split` for a card that runs later layers). |
| `free`, `total` | The card's memory as read before the start, `free` with `reclaimed`. |
| `reclaimed` | What `--plan-reclaim-mib` counted free on the card on top of the driver's figure (0 without it). |
| `reserve` | What the start keeps free on it: the VRAM reserve, and for a KV pool the spare it leaves beside it. |
| `weights` | Dense weights and the copies the start makes of them: int8 and FP8 forms, the head, the drafter, the decode windows' copies. |
| `kv.bytes`, `kv.per_token`, `kv.full` | The KV and recurrent state the start backs, what one more position adds, and the whole context's. A KV pool backs nothing at start and grows as a conversation does; an elastic KV backs its first cells and takes the rest from the expert cache's last slots. With `--kv-pool full` or a count of tokens (and `--max-running` slots) the start holds the floor up front, so `kv.bytes` is that floor on each card, laid out as the start lays it out: `full` is every slot at the whole context (`kv.full` for one slot), a count is whole conversations of the context and the rest in one. The experts, the verdict and `largest_context` are counted after it, and a floor the card cannot hold is verdict `no` with the start's own refusal and the count of tokens that does fit. |
| `workspace` | The prompt and decode-window buffers held beside the caches. With Muse Glimmer and `--kv-resident host`, each of the two alternating decode buffers on a single GPU holds one window per slot. If they do not fit, one buffer holds one window and excess segments read host memory directly. |
| `runtime` | What the start allocates after it sizes the expert cache: graphs, the CUDA runtime's own memory, the mapping of page-locked RAM, what the first requests add. |
| `vision` | The image encoder on the card. |
| `experts.count`, `experts.full`, `experts.share` | Routed experts on the card at start, once the whole context is in use, and the share of all of them. |
| `used` | The card's memory the start takes: `weights`, `kv.bytes`, `workspace`, `runtime`, `vision` and the experts. |
| `host.experts` | Routed experts no card holds once the whole context is in use. The CPU can read these from RAM or the mapped file. |
| `host.expert_bytes` | RAM for expert weights at startup. For `qwen4exp` this is an upper bound. A plain file mapping takes no copy. A resident copy is capped by `--resident-budget-gib` or, without a cap, by the expert set. A single integrated GPU that holds every expert skips the automatic copy. Without mapping, all experts must fit in RAM. |
| `host.ple_mode`, `host.ple` | For a model with an n-gram table: `--ple-io` (`direct` reads rows from the drive, `ram` holds the table in RAM) and the RAM it takes. |
| `host.pinned`, `host.total`, `host.available`, `host.reclaimed` | Other page-locked buffers (the token embedding, codebooks, the checkpoint pool), the sum, the RAM available before the start (with `reclaimed`), and what `--plan-reclaim-mib host:MIB` counted free (0 without it). |
| `largest_context` | For each `--kv` value the model takes: the largest context (in steps of 1024) that starts, and the largest that is `fits`. 0: none. |

A model whose start sizes its memory as it allocates, without a dry run, answers `"memory": null` with `"memory_reason"` beside it.
The dry run covers:

- Qwen4 and Flash-Next (`qwen4exp`): one card; peer with any number of peers, the experts the main card's cache leaves out and copies
  of its coldest dealt over the peers by their free memory, as the start deals them; split over any number of cards, at the cut the
  start picks, each card's layers, weights, KV and expert cache of its own layers. On one card or in peer mode, the plan
  sizes the main card's expert cache in profile order, using each expert's padded size from `experts.layout`.
  With `--expert-cache N`, the plan stops at N or the end of the ranking, whichever comes first. If those
  experts exceed the estimated room, the verdict is `no`. The plan sizes peer slots in the order the peers load them,
  starting with the ranked experts left off the main card, then any copies from its coldest slots.
  The full-context check counts the packed experts that fit beside the KV cache, even when fewer
  slots of the largest size would fit.
- Qwen3.5/3.6/3.8 (`qwen35`, `qwen35moe`): one card, and split over any number of cards at the start's cut, each card's layers,
  weights and cells.
- Gemma 4: one card. On paged drivers, when the runtime budget is below physical free memory, the dry run stays conservative because it still subtracts the full reserve from the capped reading.
- Muse Glimmer 1.5: one card, and split over any number of cards at the start's cut (the main card filled first), each card's
  layers, weights and cells.
- Mistral 5 Nano: one card, and peer with up to five cards (experts; with two or more peers each holds a share of every layer);
  split is refused. A decode or batch window's pairs for the second cards go from card to card, with no host step, when there are
  at most two second cards and each can reach the main card in both directions; otherwise they go through the host. Prompt chunks
  and the drafter always use the host.
- Inkling 2: one card (the experts that leave for RAM, as the start picks them); peer, those experts dealt to the second card;
  split at the start's cut, each card with every expert of its layers.
- DeepSeek V4.1 Flash, Hy4-flash and ERNIE 5.5 Flash: one card, and peer with any number of peers. The expert tier's placement as
  the start sizes it: the homes each card holds through a prompt at the whole context, the copies beside a short prompt at start,
  the second cards' blocks of layers, and what the RAM tier and the file hold.

The other modes and models answer `null` with the reason, Qwen3.8-27B's peer mode (prompt layers on the second card) among them.
The plan of a split is the start's cut: a card's `kv` is the cells the cut makes room for, which the start backs as conversations
use them.

### A start that replaces a running server

A server already running on the cards holds VRAM and host RAM that its own restart frees. To plan the start that replaces it, pass that
memory per card (by `--gpu` number) and optionally `host:MIB` for host RAM with `--plan-reclaim-mib`, in MiB; the plan counts it as free
everywhere it reads free VRAM or RAM (capped at physical totals and cgroup limits) and reports it as `reclaimed`. The card memory a server's
processes hold is in `nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory`.

```
basalt --model pack.basalt --serve --kv int8 --gpu 0,1 --gpu-mode peer --plan-reclaim-mib 0:21504,1:3100,host:32768 --gpu-plan
```

A card the plan does not use is left out; the flag is refused without `--gpu-plan`.
