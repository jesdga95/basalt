# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. The engine version and the commit it was built from: `bin/basalt --version`. Several models: [models and the router](configuration/models.md).

## Start-up

The page is up at once and the model loads behind it. The model has finished loading when its outline in the top bar turns green. The top bar reads the model name and its state in one line (`· Ready`, `· 42%` while it loads, `· Offline`); choosing a model in the picker loads it, and each model's row there has a power icon to load or unload it and a sleep icon to sleep or wake it; a refused load or unload shows its error in the bar. `/health` and `/metrics`
show the load: `load.percent` and `load.gib`, the GiB placed so far in one figure over every byte the model loads (a card, a second card, RAM, an n-gram table kept in RAM with `ple-io ram`). With [`--health-loading 503`](configuration/index.md), `/health` answers 503 with `progress`, `message` and `Retry-After` while a load runs, for a proxy in front that takes any 200 as ready. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails.

A start refused for its settings (a KV floor, the context or the slots do not fit) exits with code 78. The same applies
when a required Qwen4-exp native projection is incompatible with the pack's weight index. The server skips retries in
these cases. Any other failed start of a later load (a load from the picker, a swap, a
restart after the engine died) is retried after 15 s: once with several models configured, twice with one.

## External GPU ownership through unloading

On Windows or Linux send `POST /pause` with `{"unload":true}`. New inference and load requests receive 503.
Check `unload` even on HTTP 200. A `busy` value means previously admitted work may still use GPU resources.
Wait for outstanding requests to drain and retry until `unloaded` or `not loaded`. Remain paused throughout
external GPU use. Send `POST /wake` with `{}` to resume admission. Weights reload on demand.
Unloading discards live engine state.

## Concurrent requests

A model of several slots runs one request at a time unless `--max-running N` (config `"max-running"`) asks for more, up to its most
slots (64): vLLM's `max_num_seqs`. `--max-running 1` is the same as leaving it out. It makes the N slots from its KV pool while the pool still holds one conversation of the whole
`--max-context`, on one card or several alike, and admits a request when the pool backs its prompt; further requests wait in arrival
order. A start pays for the N it is given: the batch windows and the slots' shared buffers are sized for N slots' rows, so 8 slots
reserve less than 64 and one slot reserves least (the start log's expert cache or KV pool line is larger by what that leaves). One long agent session can hold most of the pool while short requests run beside it, and a
lone request reaches the whole context as a single slot does; the start log's `KV pool` line states the pool's size and the positions
it holds. When the pool runs short, idle conversations move to the conversation cache first (the longest idle first), then a new request
waits for a running one to end, and a running slot that cannot grow is preempted (its cells go to RAM and come back as they were).
`--kv-pool` (config `"kv-pool"`) sets how much of the pool is held from start. `on` (the default) grows and shrinks the pool with its
conversations. `--kv-pool N` (a count of tokens: `300000`, `300k` or `1M`; k is x1000, M is x1000000) allocates the KV of N tokens at start
and holds it until exit, a floor: above N the pool grows and shrinks as with `on`, never below N. `--kv-pool full` holds everything the
pool could need, `--max-running` x `--max-context`, all allocated at start and never trimmed: no slot waits for room or parks, at N times the
KV, and the process's VRAM stays flat. `--max-context` still caps every conversation, whatever N is. A start whose floor does not fit is
refused with the numbers and the largest N that does (with that N the start runs). A floor held from start is VRAM the expert tier does not get:
a small one fits the room the tier leaves for prompts and caches and changes nothing else, a larger one makes the tier smaller (the
start log says by how much). Qwen4 and Qwen3.8-Flash-Next hold the floor at the end of the start, once the expert cache is placed: a floor
that fits the VRAM left free beside the cache changes nothing else, a larger one takes the cache's last slots, as the conversations it
stands for would (the start log says how many), and one that does not fit is refused there.

A request's tokens are the same alone and batched (greedy) when every routed expert is computed on one side: all on the GPU
(Qwen4-35B-A3B resident) or all on the CPU. With experts split between VRAM and RAM (an expert cache, the CPU pool, the PCIe
share) a token's bits can depend on where its experts ran, which depends on the cache's history, so outputs can differ in the
last bits between runs and between alone and batched ([batching](architecture/batching.md#lossless-identity)).

GLM and ERNIE run one slot and take no slot flag. Every slot can reach the whole `--max-context`; a request longer than that is refused
with a 400 that names the length.

Slots resume from checkpoints, and a displaced conversation is parked. `--checkpoint-pool-mib` sizes the checkpoint pool and `--prompt-cache-every N` adds checkpoints inside a long message: [checkpoints and parking](running/conversations.md#checkpoints-and-parking).

### Session affinity

With several slots, a request that names its session goes to the slot that session's conversation sits in, so the next turn continues
the K/V already there. A text turn that omits the previous reply's thinking still prefers its session's slot when it
keeps the latest turn checkpoint. Sharing only the system prompt does not suffice.
The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`, `x-grok-conv-id`, `x-grok-session-id`. A request with none picks a
slot by the longest shared prefix, then the least recently used; a conversation more than twice as long as that prefix keeps its slot while another one the request may take, the session's own included, is empty, or holds next to nothing beyond the prefix and taking it costs far less. A session may hold several slots: a client may send one session id for a
session and its parallel subagents (Claude Code's `x-claude-code-session-id`, OpenCode's `X-Session-Id` and `x-session-affinity`, which
name the parent session), and each conversation keeps the slot its K/V is in. A request that continues none of the session's own slots
takes an unowned one first (but see the rule for a much longer conversation above), then an empty idle slot before displacing one of its own conversations.
A request without a session that takes an owned slot clears its previous session binding.
If a parallel agent shares only a short prefix with a long conversation, it can take a shorter slot from an older session that is entirely idle and has another slot left.
When all slots are idle and owned, a new session may take an older session's slot if its shared start covers less than half of both its prompt and the matching conversation. The older slot may hold up to the length of the shared start more tokens than the matching conversation.
With `--max-running` above 1, agents cycling through more conversations than slots may have to read most of a displaced conversation again.
If RAM permits, give displaced conversations a [RAM budget](configuration/index.md#conversation-cache) with `--conversation-cache-mib` (default 0, off).

### Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.
When the card has free memory for the read's buffers, the read keeps them outside the expert cache, which leaves the
decoding slots' experts where they are, so it does not change their replies. On a card without that room the read
borrows the cache's last slots, and a reply decoding beside it can then differ by near-ties.

## The console log

What each line and value means, the request timing fields and where the engine log is: [console log](running/console-log.md).

## The stats page

The server's address serves a page. Its figures arrive as one combined snapshot over `/api/state/stream`, once per
second and on observed request, queue or model state changes (checked every 100 ms); a shared publisher serves all
clients without per-client snapshot queues, and reconnecting clients receive its latest snapshot. This is a combined
view, not a transaction across all engine and router state; `/metrics`, `/slots` and `/api/logs` remain JSON endpoints
for external clients. Each SSE endpoint permits up to eight concurrent clients. The Logs tab receives live console
lines from `/api/logs/stream`, reconnects from its last cursor, and reports server restarts or lines lost from the
bounded buffer. Both log endpoints require the API key when one is configured; the page sends it in the Authorization
header. The chat, Salty, the Benchmark, the Share card and the Requests page are on [the web console](console.md). The top of
the page always shows:


- Decode and prefill: the live rate with a 60 s chart; when idle, the last request's decode and the last prompt read of at least 512
  new tokens (a cached follow-up has no meaningful read rate). While generating, the decode figure is the tokens of the last 2 s
  summed over every generating request, and the header labels it with the window and the scope; the log's `live` line differs by
  design: its per-slot rates are means since each request's first token. The decode number's tooltip has the best decode and the
  conversation cache; the prefill number's has the last prompt, its prefix cache hit and the best prefill (the fastest read listed
  when the server has none yet).
- Experts: where the last request's expert lookups were served (VRAM, a peer card, CPU and RAM, the SSD), as a legend that adds up to 100% (the SSD is the share of the request's routed lookups
  whose expert had to be read from the file, counted once per read; a later lookup of that RAM copy counts as CPU and RAM), and a map
  of 640 experts sampled evenly from every layer (`experts_map`): its colour is where the expert lives now, its brightness how often
  decode looked it up lately, an ember edge a lookup off the GPUs in the last second. A dense model shows its weights by bytes.
  Experts on the SSD turn the heading amber.
- With no model loaded, a slow field of basalt columns on its own (8 frames a second, paused while the tab is hidden, one still
  frame under reduced motion).

Under it, the tabs (the number keys in order, `L` for the logs, or `#tab=req|stats|slots|hw|logs` in the address):

- Requests: the queue (each waiting request's API, prompt tokens and wait) and the recent requests, one row each: time, id,
  the model (several loaded) and slot (several slots), endpoint, duration, prompt tokens, the share from cache, prefill rate,
  time to first token, output tokens and rate, and with a drafter or routed experts, drafting and where the experts were served.
- Stats: tokens per request, the last request, the best since the server started, the conversation cache (`conversation`:
  `parked`, `bytes`, `evictions`, `refused`, `restored`, `restored_ms`) and the totals (`totals`), including when counting began. Saved totals can span previous runs.
- Slots: a card per slot with its current request, or for an idle slot its last one, its context and its drafting; past four
  slots, compact rows. In `gpu-mode pool` a row per replica above them gives its GPU, live state, slots busy and decode rate.
  With no model loaded the cards stay, empty.
- Hardware: each card's load, power, temperature, VRAM and PCIe traffic, and the CPU, RAM, disk reads, experts in VRAM, driver and
  uptime.
- Logs: the console lines, all or warnings only. The engine's long cache lines are shown short (`cache: restored 187k tokens in
  912 ms`); the log and `/api/logs` keep the raw line. The footer always shows the newest line and the request and token totals.

The engine's own figures, which the server asks for with `STATS` once the engine is ready:

- `/metrics` `experts_map`: `total` experts, and for each sampled one `tier` (0 VRAM, 1 peer card, 2 RAM, 3 file),
  `routed` (decode lookups a second, 0 once nothing runs) and `recent` (its lookups, fading by 0.85 a second).
- `/slots` per slot: `started` (epoch seconds), `path` (the endpoint) and `prompt_ms` (the read time) of the running request;
  for its current or last request `accept_pos` (drafts accepted over offered by draft position) and `accept_hist` (tokens per
  decode window, a sample a second over 60 s); for a model with routed experts `hit`: its windows' lookups split `vram`, `peer`
  (experts a second card holds), `bus` (experts copied over a bus into a card) and `cpu`, with `lookups_s`, `peer_s`, `bus_s` and
  `ram_s` a second. `/metrics` counts the same split as `basalt_expert_lookups_total{tier=}` (`vram`, `peer`, `bus`, `ram`, `ssd`). A batch window several slots share
  counts its lookups for each of them; a model whose slots run through the stages of `gpu-mode split` counts none per slot.
- `/metrics` `history.gpus[]`: per card, the series `util`, `power`, `temp`, `mem_used`, `pcie_rx_mb` and `pcie_tx_mb`, 60 samples at 1 s each.
- `/metrics` `engine`: `commit` (the build's), and `expert_slots`, the experts every card holds now (fewer while asleep).
- `/metrics` `hardware`: each card's `sm_clock` and `mem_clock` (MHz), `throttle` (what holds the clocks down, empty for nothing),
  `expert_slots` and `h2d_gbps` (the host-to-device link as the start measured it; Flash-Next measures it, the other models
  leave it out); `cpu_ccd` (the load of each group of cores that share an L3 cache), `ram_parts` (Linux only) and `disk_hist`
  (the read rate's last 60 s). In `ram_parts`, `experts` (the expert weights held in RAM) and `other` add up to `ram_used`.
  The separate `page_cache` reading can include memory the OS counts as available.
- A Flash-Next peer card's `hardware.gpus[].peer_slots` reports allocated, mapped, in-flight and loaned expert slots at the
  last request boundary. An eviction can still be mapped, and a refill can own a slot before its mapping is published.
  `unaccounted` subtracts the union of mapped and transferring slots and the loaned slots from the allocation. The cumulative
  `skipped_refills` counts cover refusals during primary-to-peer reassignment and reset with the engine.
- **Prometheus:** `GET /metrics` returns Prometheus text exposition format (`text/plain; version=0.0.4`) when `Accept` asks for `text/plain` or `application/openmetrics-text`, or with `?format=prometheus` (JSON otherwise, so the stats page is unchanged). Every metric is named `basalt_*` (requests, tokens, latency histograms, draft acceptance overall and per position, expert lookups by tier, conversation cache, engine state, GPU/VRAM parts and RAM parts); a dashboard made for another engine's names can use Prometheus relabeling. [Metrics for sizing a server](metrics.md) lists the queue time, KV refusal, preemption, KV fill and high-water-mark metrics, with ready queries for sizing context against concurrency.

The header word reads `Thinking`, `Answering` or `Tool call` (`live.phase`) while exactly one request runs. The conversation cache
figures come from the engine's `conversation cache:` lines and clear when the engine unloads, sleeps or restarts; a model that prints
no line when it parks (DeepSeek) shows them after its first restore, without evictions.

## The page on its own port: `--web-port`

`--web-port N` puts the page on a listener of its own (`--web-host`, default `127.0.0.1`), so the APIs
can be published (a tunnel, `--host 0.0.0.0`) while the page stays on this PC. The page's port serves the page, `/web/*`,
the fonts, `/api-monitor`, `/status`, the page's data (`/api/state/stream`, `/api/logs`, `/api/monitor`, the chat's routes) and
the model controls (`/load`, `/unload`, `/sleep`, `/wake`, `/v1/load`, `/v1/unload`, `/models/load`, `/models/unload`,
`/v1/vram`, `/v1/trace`, `/v1/cache/clear`, `/api/pricing`, `/api/totals-reset`). `--port` serves everything else: `/v1/*`, the Anthropic
paths, Kobold, the tokenizer routes, `/metrics`, `/props`, `/slots`. Each answers 404 for the other's routes;
`/health` and `/api/health` answer on both. `--api-key` guards both as on one port: the page loads without it, its data
needs it. The chat, Salty and the Benchmark call `--port` at the host the browser opened the page by (or at `--host` when
that is one address other than `--web-host`), and the API port lets the page in through CORS without a `--cors-origin`.
`--open` opens the page's port. A port in use stops the start, naming its flag, and so do `--web-port` equal to `--port`
and `--web-host` without `--web-port`.

## Parked conversations hold their RAM

Parked K/V is page-locked by default; `--conversation-cache-page-lock off` leaves it pageable: [parked conversations](running/conversations.md#parked-conversations-hold-their-ram).

A parked conversation destroyed to make room is logged with its size and what ran short: the tier's conversation count
(`--conversation-cache-slots`, or the slots' own limit for an idle slot's), its byte budget (`--conversation-cache-mib`) or the host's free RAM. With no tier
on, the one kept is logged when a newer one replaces it. Its next turn may read the whole prompt again. One handed to the disk tier prints no such line.

## Conversations on disk: `--conversation-cache-disk-mib`

`--conversation-cache-disk-mib N` keeps parked conversations on disk across restarts (0, the default, is off): [the budget, the queue and the routes](running/conversations.md#conversations-on-disk---conversation-cache-disk-mib).

## Sleep: `--idle-sleep`

`--idle-sleep SECONDS` frees the VRAM of an idle model and keeps its process and RAM (Linux only); `--idle-unload SECONDS` ends the process. Both, and `POST /sleep` and `POST /wake`: [sleep](running/sleep.md).

## Lending VRAM: `POST /v1/vram`

On [Mistral 5](models/mistral5.md#lending-vram) or with `--vram-elastic`, post `{"reserve_mib": N}` to keep N MiB free or `{"reserve_mib": null}` to restore the startup reserve.
A resize needs a gap between requests. Idle, it applies at once and answers `200` with the new figures. While a request runs it is
queued and answered `202 {"status": "pending"}`: it applies when the running requests have finished, and requests that arrive meanwhile
wait for it, so steady traffic cannot hold it off. A later POST replaces a queued one (`"replaced": true`). A malformed body is a
`400`. While the model sleeps, the reserve is kept and applied at the wake (`200 {"status": "asleep"}`), as when it is not loaded.
`GET /v1/status` shows `vram.pending` (the queued reserve, or `null`), `vram.applied` and `vram.error` (the engine refused
the queued one). With [several models loaded](configuration/models.md#several-models-loaded-at-once), every loaded model applies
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
([diagnostics](configuration/diagnostics.md)).

## Emptying the conversation cache: `POST /v1/cache/clear`

`POST /v1/cache/clear` with `{}` empties the RAM and disk tiers of every loaded model: [the call and its answers](running/conversations.md#emptying-the-conversation-cache-post-v1cacheclear).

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
  same check and the guard watch the commit charge ([platforms](platforms.md#windows-limitations)).
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page adds an SSD tier and turns its Experts heading amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` is an upper limit. Qwen4-35B-A3B caps the page-locked copy at the room above the floor.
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

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` turns on image input: [the modes and each model's support](running/media.md#vision---vision).

## Video

With `--vision` on, some models read video (with FFmpeg on the machine), and the Gemma 4 E4B reads audio: [video](running/media.md#video), [Gemma 4](models/gemma4.md#video-and-audio).
