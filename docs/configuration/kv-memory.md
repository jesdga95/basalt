# Where the KV cache lives

Qwen4-35B-A3B and Qwen3.8-Flash-Next can keep a conversation's K/V in three places. They differ in which memory the slots
([concurrent requests](../running.md#concurrent-requests)) share and in what is reserved before anyone uses it.

| Mode | Settings | Where the cells are | Reserved at the start |
| --- | --- | --- | --- |
| **Shared VRAM** (default) | `max-context` above 4,096 | VRAM, taken from the expert cache as conversations grow | 4,096 cells of the first slot |
| **RAM per slot** | `kv-resident` N | N cells a slot in VRAM, every cell in pinned RAM | each slot's whole `max-context` in RAM |
| **Shared RAM** | `kv-resident` N and `kv-ram-pool-mib` M | N cells a slot in VRAM, the cells in use in pinned RAM | 4,096 cells of the first slot; M MiB are kept from every other use, not pinned |

## Which to use

| Situation | Mode | Why |
| --- | --- | --- |
| One conversation at a time that fits in VRAM | shared VRAM, one slot | nothing to share, no second slot's buffers |
| A few agents with short contexts | shared VRAM | no streaming buffers, so more experts stay on the card |
| One long agent and small helpers | shared RAM | the long one takes most of the pool; a fixed copy for each helper would stay mostly empty |
| Agents whose lengths change or are not known | shared RAM | room goes to whoever grows |
| More context in total than VRAM holds | shared RAM | the K/V stops competing with the experts for VRAM |
| RAM needed by other programs now and then | shared RAM | M caps the live cells, pinned only while a conversation holds them; parked and paused copies come on top |
| Every agent near `max-context` at the same time | RAM per slot | each slot's room is certain: nobody waits or is paused |
| A slow PCIe link | shared VRAM | streamed cells are read over the bus |

Slots in VRAM that start with the same prompt hold its cells once; in both RAM modes each slot has its own copy. For agents on
one long system prompt, count that prompt once for each slot when sizing M.

Shared RAM does not create room: when the slots together need more than M, some of them wait. Size M for the conversations
that are live at once, not for `max-running` times `max-context`. With M below one whole `max-context`, a conversation ends
where M ends: the start log and `context.elastic_kv_ceiling` in `/v1/status` give the tokens that fit.

## Sizes

`int8` K/V takes 10,560 bytes a token on Qwen4-35B-A3B (10.3 GiB per 1,048,576 tokens); `fp16` takes about twice that. Both RAM
modes also keep N cells and the indexer's keys in VRAM for every slot, and the keys grow with `max-context`: at
`kv-resident` 20480 a slot takes 0.89 GiB of VRAM at 524,288 and 1.52 GiB at 1,048,576. Set `max-context` no higher than the
longest conversation needs.

| Wanted | RAM per slot | Shared RAM |
| --- | --- | --- |
| 2 slots up to 512K, 600K in use | 10.3 GiB | 7 GiB |
| 2 slots up to 1M, 800K and 200K in use | 20.6 GiB | 11 GiB |
| 4 slots up to 1M, one at 800K and three at 50K | 41.3 GiB | 10 GiB |

The pool's RAM is set aside before the experts' RAM copy and the conversation cache are sized, so a start never plans it
twice. A start that cannot pin M beside the RAM reserve is refused. With the MTP drafter and `max-context` above
`mtp-window`, both RAM modes also pin one copy of the draft K/V, which M does not include.

## Speed

Qwen4-35B-A3B NVFP4 with `int8` K/V and `max-context` 524288 on an RTX 5080 16 GB (396 W) with 64 GB of RAM: the time until
every agent is done, for 4 turns of 400 tokens each. Measured before 0.7.3, with
`vram-reserve-mib` 500.

| Mode | One 30K agent | Two 30K agents | 300K and 30K agents | Experts in VRAM | RAM free after the start |
| --- | --- | --- | --- | --- | --- |
| Shared VRAM, 1 slot | 7.4-7.8 s | 16.0-16.2 s | 19.7 s | 6,194 | 32.5 GiB |
| Shared VRAM, 2 slots | 7.4-8.0 s | 13.2-14.0 s | 13.2-13.4 s | 6,162 | 32 GiB |
| RAM per slot, 2 slots | 8.7-8.8 s | 15.1-16.2 s | 12.5-12.8 s | 4,975 | 23 GiB |
| Shared RAM (10 GiB), 2 slots | 8.8-9.0 s | 15.2-15.9 s | 12.7-13.1 s | 4,986 | 33.6 GiB |

The two RAM modes run at the same speed: the pool changes how the RAM is reserved, not how cells are read. Against shared
VRAM they cost about 15% on short contexts, where the slots' buffers take expert slots, and nothing once one
conversation is long enough to push experts out of VRAM itself.

## When the shared RAM is full

1. Idle conversations leave for the [conversation cache](../running.md#parked-conversations-hold-their-ram), the longest
   idle first, and come back when their next turn arrives. One that neither RAM nor the disk cache
   (`conversation-cache-disk-mib`, off by default) can take is dropped, and its next turn reads the whole prompt again.
2. A new prompt waits until its cells fit. One longer than every running conversation pauses running slots instead.
3. When two running slots cannot both grow, the newer one is paused: its cells are copied to RAM outside the pool, and it
   goes on where it stopped once they fit again. Without RAM for the copy it runs on, and the older one waits.
4. When nothing can move, the newest request ends with an error, as does one larger than the whole pool.

Leave RAM free for a copy of the conversations that may have to move: M near all the free RAM turns pauses into waits.

## Limits

One GPU, `serve` only, `kv-resident` below `max-context`, and `kv` `int8`, `fp16` or `nvfp4`. Streamed
`fp16` slots take turns; the other formats' slots run in shared windows. The driver has to map
pinned host memory in pieces; a start on one that cannot is refused.

```json
{ "model": "Qwen4-35B-A3B-NVFP4.basalt", "kv": "int8", "max-context": 524288, "max-running": 2,
  "kv-resident": 20480, "kv-ram-pool-mib": 10240 }
```
