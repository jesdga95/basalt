# Checkpoints and parked conversations

## Checkpoints and parking

Each slot normally keeps up to three checkpoints (end of the system prompt, last two turns), so requests that share a long system prompt read it once,
and a turn that follows a client's side request in the same slot (a guess at the next message, sent with the chat so far) resumes
from the turn before it. The slots share a pool of page-locked RAM. One block is set aside for a save. If the remaining
blocks hold at most one checkpoint per slot, the server warns at startup. The pool normally evicts roots last.
If that would discard a turn as soon as it is saved, the pool drops the oldest lone root of an idle slot
instead, if one is available. Returning to that idle conversation may then require a longer read.
Use fewer slots, or raise `--checkpoint-pool-mib` if the pool limit is binding and host RAM permits.

On one card, `--prompt-cache-every N` (off by default) keeps up to four checkpoints inside a long message at multiples of N.
If a client shortens an earlier tool result or changes a question after a long document, the next read can resume at the last
checkpoint before the edit. These checkpoints use spare space in the pool, are evicted first and require `--prompt-cache` above zero.
Muse Glimmer accepts multiples of 2048, such as `--prompt-cache-every 4096`, so each checkpoint falls between prompt chunks.
Qwen4-exp packs (Flash-Next, Qwen4-35B-A3B) require an expert cache that holds every expert. Cutting a Qwen4-exp read into parts
can change rounding and the reply when two tokens are nearly tied.

With one slot and no conversation cache (`--conversation-cache-mib 0`, the default), a request on another prefix
moves the conversation it displaces to RAM, one at a time, if free RAM stays above the larger of `--conversation-cache-min-free-mib`
(default 2560) and `--ram-reserve-mib`. The conversation's
next turn resumes from it.

A park the RAM tier has no room for sheds parked conversations first, the ones the eviction policy picks, until its own physical-RAM
check passes; it is refused only when even an empty tier leaves too little free. The same shed serves an idle slot's conversation
leaving VRAM. A conversation written to the disk tier is preferred over shedding a park in RAM.

With neither conversation tier enabled, Qwen4 can feed full host K/V allocations from the old park into its replacement
and prepare missing allocations during decode or idle time. The spare storage is bounded by the live image's
need and the park's free-RAM floor. Idle without a live image drops the spare storage; the RAM guard can also
release it without losing a conversation. The engine signals the worker to stop before prompt reads and parks,
without waiting. Park admission accounts for the worker's in-flight segment.

With the RAM conversation cache enabled, continuing the latest turn does not
park the same conversation again. On displacement the RAM cache can reuse an image that covers the outgoing tokens,
images and checkpoints. It becomes the newest park; restoring it uses the older capture's running state, which need
not be bitwise identical to the outgoing state.

The engine tokenizes every prompt and matches it against what each slot holds, its checkpoints and the parked conversations. A reply
the client sends back unchanged continues them even when the model wrote it in other pieces than the tokenizer cuts.

## Parked conversations hold their RAM

The tier `--conversation-cache-mib` parks conversations in is ordinary host memory, and left alone the OS compresses it to swap the
moment the machine needs room: the resident expert copy is page-locked through the driver and the checkpoint pool is page-locked for
its device copies, so parked K/V was the one large host region here that reclaim was free to take. On a 59 GiB box serving one
220k-token chat beside a 24 GiB resident expert copy, 8.63 of the engine's own 10.64 GiB in swap were parked K/V, and each conversation
switch came back as 0.45-0.81 GiB/s of major faults for a few seconds (peak 212k pages/s), with memory pressure `full` at up to 33 %
and the audio daemons faulting beside it. By default, parked K/V is page-locked for as long as it stays parked, up to the tier's own size less
whatever the RAM budget will not spare, and the lock goes back the moment that conversation is restored, evicted or cleared, so the
locked total follows the parked set. A range the OS refuses (`RLIMIT_MEMLOCK`, or RAM already committed elsewhere) simply stays
pageable: the conversation parks identically, only slower to bring back, and the park line names the tier's page-locked
total beside the bytes it parked. The cost is explicit: reclaim goes to the model's page cache instead, so a cold prefill waits on the disk a little
more. Use `--conversation-cache-page-lock off` to leave parked K/V pageable without disabling the RAM cache.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. All checkpoints in each saved conversation stay on disk until eviction. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.
A model that goes to sleep writes its conversations first.

The disk budget and the write queue have separate limits. `--conversation-cache-disk-queue-mib` (default 4096)
caps the RAM held by all queued snapshots, including the one being written. A whole snapshot must fit in the
queue and in free RAM above the guard. The writer releases that RAM after the write. For example, a million
Qwen4-35B-A3B tokens with int8 KV take about 12 GiB. A queue of 16384 MiB can hold one such snapshot if enough
RAM and disk space are available. The limit reserves no memory.

Zero disables queueing; a supported session still writes directly over the queue cap unless `image` mode is forced ([configuration](../configuration/index.md#conversation-cache)).
To disable disk caching, set `--conversation-cache-disk-mib 0`. Check the log for the limit that prevented a save.

Qwen3.8-Flash-Next writes a conversation whose whole image free RAM does not admit, or whose image is more than the RAM tier's whole
budget could ever hold, to the disk tier from the session a few MiB at a time, and reads one that does not fit whole in free RAM with
its K/V going from the files straight into the session: neither needs RAM for the whole conversation, only for the write buffer or the
running states (a layer split copies whole images as before). The default `--conversation-cache-park-mode auto` streams in those
two cases. On an integrated GPU it also tries to stream idle slots first because their RAM images would occupy the same memory
pool. If the disk tier cannot start the stream, the idle slot can still use RAM. `stream` prefers streaming every park the disk
tier will accept. `image` keeps the whole-image route. A streamed write
holds no image in the writer's queue, so the queue's cap above does not apply to it; the budget does. Batch slots decode between the
pieces of such a write made for a request (its park, or an idle conversation that leaves VRAM for its room), unless a layer of it is
read where their windows write (the draft layer's K/V of a server without batch drafting); every slot waits for one made for a slot's
window or between requests, and for the room made before a write. A conversation whose image RAM admits is captured, and the disk
tier's writer thread writes it. When even the write buffer or the running states are not free above the RAM guard's floor, room is made
first: the K/V kept for the next park is dropped, the queued images are written, and conversations parked in RAM leave it, the longest
parked first, until there is room. Of those, one at most is written to disk for the step; the others leave only when the disk tier holds
them already. A step that still finds no room is refused.

## Emptying the conversation cache: `POST /v1/cache/clear`

The [conversation cache](../configuration/index.md#conversation-cache) keeps parked conversations in RAM (`--conversation-cache-mib`)
and, with `--conversation-cache-dir`, on disk (`--conversation-cache-disk-mib`), so a returning chat does not read its prompt
again. `POST /v1/cache/clear` with a JSON body (`{}`, `Content-Type: application/json`) empties both tiers of every loaded model
without stopping the engine, and answers the totals and each model's figures:

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/cache/clear
# {"status": "ok", "conversations": 3, "ram_mib": 120, "disk_conversations": 2, "disk_mib": 900, "models": [...]}
```

Nothing is written to disk on the way. The engine empties the cache between requests, so a request in flight is not touched and
runs to its end first (between two batch windows when slots decode): the call waits for it. A conversation that left the cache is
read again by the turn that would have resumed it. What the cache does not hold stays: a slot's own conversation, kept in VRAM for its
next turn, and the checkpoints of the live conversation. Files of other settings in the same `--conversation-cache-dir` stay too.
Servers of one model may share the folder: each resumes what the others stored there.
`409` says the model is not loaded or asleep, or has no cache; `503` that the engine cannot be asked and `504` that it did not answer in
time. A clear already sent still runs. A retry waits for the earlier reply before sending another clear. If that
wait uses the timeout, the server returns `504` without sending the retry.
