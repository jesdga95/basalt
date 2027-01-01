# Conversation storage and memory management

Back to [Running the server](../running.md).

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

A parked conversation destroyed to make room is logged with its size and what ran short: the tier's conversation count
(`--conversation-cache-slots`, or the slots' own limit for an idle slot's), its byte budget (`--conversation-cache-mib`) or the host's free RAM. With no tier
on, the one kept is logged when a newer one replaces it. Its next turn may read the whole prompt again. One handed to the disk tier prints no such line.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. All checkpoints in each saved conversation stay on disk until eviction. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first by default,
or by reuse value under `--conversation-cache-eviction value`), and a write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.
A model that goes to sleep writes its conversations first.

The disk budget and the write queue have separate limits. `--conversation-cache-disk-queue-mib` (default 4096)
caps the RAM held by all queued snapshots, including the one being written. A whole snapshot must fit in the
queue. The part it does not share with the session must also fit in free RAM above the guard. The writer releases that
RAM after the write. For example, a million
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

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay (a dense model has no cache to give back first: the driver moves all its GPU state, both cards' on two cards). The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead. With several models loaded at once, each sleeps or
unloads after its own idle time.

If a wake reports `CUresult 100`, the driver could not see a device during restore. Basalt ends
that engine and starts a fresh process. If the new starts still see zero GPUs, requests to that engine
fail promptly for 15 seconds. The next request after that interval can trigger another start.
Compare GPU access inside the container with the host. If only the container has lost access,
[NVIDIA's troubleshooting guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html)
describes why recreating it may be necessary. To avoid checkpoint restore while still releasing
VRAM, set `--idle-sleep 0` and use `--idle-unload`. The next request pays the cold load time.

For a desktop that must release VRAM even when RAM is full, set both timers.
For example, `--idle-sleep 300 --idle-unload 600` tries to sleep at five minutes
and unloads at ten minutes of uninterrupted inactivity, even if sleep succeeded.
A RAM refusal leaves the unload timer running. After unload, the next request
reloads the pack from storage. In-memory conversations can be lost.

With several models, [`--model-cache-mib`](../configuration/models.md#parking-models-in-ram) keeps a model the router switches away from asleep in RAM in the same way, so its next turn wakes it instead of loading it.

### External GPU ownership: `POST /sleep` and `POST /wake`

Send an empty JSON object (`{}`) to hold every loaded model (a model name sleeps one instead, below), with `Content-Type: application/json` and the configured API key. These controls use
same-origin/trusted-origin checks as `/load`. `/sleep` checkpoints the current model through the same Linux driver
suspend path as idle sleep and stops its vision sidecar. `200 {"status": "asleep"}` confirms that both have released
their VRAM. Its process, RAM and conversations remain. Repeated sleep/wake calls are idempotent.

By default `/sleep` returns `409 busy` as soon as it finds work in progress. To let running and queued requests
finish first, send `{"wait_s": 30}`. The server refuses new inference and load requests with `503` while it waits.
If the wait expires, `/sleep` returns `409 busy` and drops that hold without a `/wake`. The limit (0 to 3600 seconds,
fractions allowed) covers the wait for work to finish, excluding the checkpoint itself. Only `/sleep` of all models
takes `wait_s`.

A refused control keeps its status and code (`409 busy`, `501 unsupported`, `503 no ram` or `503 not loaded`) and adds a `reason`. `no ram` also returns `ram_free_mib` (free host RAM), `state_mib` (the GPU state to hold) and `keep_mib` (the RAM to keep free). `/wake` gives a reason only when the router is busy; `not loaded` has none.

After explicit sleep, inference, automatic model swaps and `/load` return `503` until `/wake` succeeds. Idle sleep alone
continues to wake on the next request. An external GPU owner must wait for sleep's `200` before taking the cards and
release the cards before waking. `/wake` restores the model, its expert cache and its sidecar before replying
`200 {"status": "awake"}`. It can reload if the process ended; a failed wake retains the external ownership hold.
With several configured models the hold covers the router, and wake returns to the model that was explicitly slept. With
[several models loaded](../configuration/models.md#several-models-loaded-at-once), `/sleep` and `/wake` cover every loaded model.

### One model: `POST /sleep` and `POST /wake` with `{"model": NAME}`

Naming a model sleeps or wakes that model alone, as `--idle-sleep` does it: its VRAM is freed, its process, RAM and
conversations stay, and its next request wakes it. An adapter entry shares its base model's engine: sleeping either sleeps
both. There is no hold: the other models keep serving, and inference,
swaps and `/load` go on as usual. Every replica of a pooled model sleeps or wakes. The router runs it between that
model's requests, never during a swap, an unload, a load or another sleep. The answers are those above: `200` with
`asleep` or `awake`, `409 busy` while the model has a request running or queued (or another model is swapping or
unloading), `501 unsupported` when its engine cannot sleep, `503 not loaded` for a model that is not loaded (a wake does
not load it; a model parked in RAM wakes through `/v1/load` or its next request), and `404` for a name no model answers
to. The Console's model menu sends these.

`409 {"status": "busy"}` means a request or transition is in progress; retry after it finishes. `501` means suspend
is unsupported; `503` means insufficient RAM, an unloaded model, or an engine operation failure. Neither confirms
release. A lost HTTP response leaves ownership uncertain: retry the same control before using the cards. `/v1/status` reports `external_sleep` and disables `auto_load` while held. Unload, idle unload and
shutdown discard an externally suspended process without restoring its GPU state; after unload only an explicit
wake permits loading it again. These routes run no external commands.

## Lending VRAM: `POST /v1/vram`

On [Mistral 5](../models/mistral5.md#lending-vram) or with `--vram-elastic`, post `{"reserve_mib": N}` to keep N MiB free or `{"reserve_mib": null}` to restore the startup reserve.
A resize needs a gap between requests. Idle, it applies at once and answers `200` with the new figures. While a request runs it is
queued and answered `202 {"status": "pending"}`: it applies when the running requests have finished, and requests that arrive meanwhile
wait for it, so steady traffic cannot hold it off. A later POST replaces a queued one (`"replaced": true`). A malformed body is a
`400`. While the model sleeps, the reserve is kept and applied at the wake (`200 {"status": "asleep"}`), as when it is not loaded.
`GET /v1/status` shows `vram.pending` (the queued reserve, or `null`), `vram.applied` and `vram.error` (the engine refused
the queued one). With [several models loaded](../configuration/models.md#several-models-loaded-at-once), every loaded model applies
the reserve and the answer lists each one's in `models`.

## Flight recorder: `POST /v1/trace`

With `--trace-ring`, the engine keeps its last seconds of trace events in RAM. `POST /v1/trace` with a JSON body (`{}`;
like the other control routes it needs `Content-Type: application/json`, else `415`) asks for a dump and answers
`200 {"path": FILE}`: the JSON file opens in [ui.perfetto.dev](https://ui.perfetto.dev).

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/trace
```

The dump works also while a request decodes; it needs no gap between requests. A refusal answers `409` with the reason
(the recorder is off without `--trace-ring`, or a dump is still being written), `503` when the engine cannot be asked
and `504` when it did not answer in time. `basalt serve --debug` turns the recorder on for every model; `--trace-dir`
says where the dumps go, and `--trace-gap-ms` lets a long decode gap dump it on its own
([diagnostics](../configuration/diagnostics.md)).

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

## Memory floors

Basalt refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below 256 is raised to 256 on Windows and WSL2 (128 on Linux), and the start log says so: less free VRAM makes the driver page GPU memory.
- Free RAM is what the system can hand out: on Linux `MemAvailable`, plus what the ZFS cache (ARC) can evict at once.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. On Linux the full reserve applies
  to host RAM and shared ancestor cgroups. Only the process's own visible cgroup caps its reserve at 2048 MiB.
  The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). Flash-Next's copy leaves 2 GiB beside the reserve
  for the host memory the engine takes after it reads the free RAM (CUDA graphs, the first request), so the free RAM settles
  above the guard, not on it. On Windows, where a top-up past the pin allowance is locked as ordinary memory and copied
  through CUDA staging, the top-up leaves that allowance too, plus the load-check watchdog's 1 GiB floor and the reserve
  again; other platforms keep the plan's reserve alone. When some experts stay in the file, the
  tiers also leave the OS file cache they are read through a floor: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB, and never more than the RAM the experts are short of. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return; when it stays low through a whole wait, the next requests start without waiting until it is back above
  the reserve. A running request stops with an error only when RAM is critical (under 1 GiB free, or half the reserve when smaller,
  or below the reserve under memory pressure: on Linux, tasks stalling on memory per `/proc/pressure/memory`; on Windows,
  which keeps no such reading, below the reserve for 10 s straight). The stop names what grew since the engine was ready:
  other programs, or the engine's own RAM (then lower `--resident-budget-gib`). `--ram-reserve-mib 0` turns the guard off.
- While loading, a served start stops when less than 1 GiB of RAM is free, or less than a smaller `--ram-reserve-mib`; `0` turns
  this check off too, and a load that runs out of RAM can then swap the machine or fail at an allocation. On Windows the
  same check and the guard watch the commit charge ([platforms](../platforms.md#windows-limitations)).
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page adds an SSD tier and turns its Experts heading amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` is an upper limit, capped at the free RAM above the floor; when that cap leaves off-card experts on the SSD (or trims Qwen4's pinned prompt-lend arena), the start log warns with the requested budget and available room.
- With an explicit `--resident-budget-gib`, the shared expert tier on Linux reads the experts it brings back from the file
  through the OS file cache, which other programs can reclaim, when the RAM free at start above the reserve holds every
  expert left on the SSD. Otherwise, and in an automatically sized tier, it reads them around the cache.
- The automatic RAM copy leaves the adaptive swaps' free places room beside the experts, so they need no setting of
  their own. An explicit `--resident-budget-gib` within the places' own size of the RAM room gives back the coldest
  experts for them: an evicted expert with nowhere to go is not evicted at all, and the tier moves nothing.
- On Windows and WSL2, a page-locked RAM copy plans against what the machine will pin, not only the free RAM: the automatic
  copy (no `--resident-budget-gib`) also caps its whole arena (the experts, the adaptive swaps' free places and the prompt
  path's lend region) at 45% of the machine's total RAM. When the cap holds the whole expert set and the places, the
  lend region stays in what the cap leaves, on a single card only (with `--gpu-mode peer` or another card's experts the
  complement and the places are pinned alone under the cap, no lend region); otherwise the hottest experts are kept up to the cap, the rest are read
  from the mapped files and there is no lend region. The start log names the bound (`page-locked complement bounded
  to ... GiB`). An explicit `--resident-budget-gib` is not lowered by that roof; it is still bounded by the free RAM
  above the reserve.
