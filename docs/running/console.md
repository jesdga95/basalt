# Console logs and monitoring

Back to [Running the server](../running.md).

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s:
each slot's `t/s` is its mean rate since its first token, and `total` is the slots' rates summed.
The `kv` line gives the session state (KV cache and recurrent state) each card backs. A model whose slots hold their whole
context from the start prints its size and tokens. A model whose KV grows with the conversations prints `elastic`:

```
[server] kv       0.1/10.6GiB cuda0 elastic slots=16 ceiling=936960
```

- `0.1/10.6GiB`: what is backed now, over the ceiling: the most the card backs for all slots together before a request is
  refused. The engine states it once everything is loaded, from what the card can really give: the free VRAM above the
  reserve and what it takes from the expert cache down to its floor. It is never the slots' whole contexts added up.
- `ceiling`: the tokens all slots hold together at that ceiling, the value `/v1/status` gives as
  `context.elastic_kv_ceiling` and keeps current as other allocations take or free VRAM. A slot's first conversation also
  backs the slot's own state, so conversations spread over many slots hold somewhat fewer tokens than one long one.
- With `--kv-pool` the line reads `held 4.0/4.0GiB` instead of `backed/ceiling`: the first figure is the floor the card
  holds from the start, the second its ceiling, and `elastic` appears only when the ceiling is above the held floor.
- DeepSeek's line states the caches of one whole conversation.

The configured `--max-context` limits one conversation. It does not reserve that many tokens. If the elastic KV
ceiling is lower, even one conversation can run out of room before that limit. Qwen4 and ERNIE warn at startup
when the estimate falls short. Allow room for generated tokens and other active slots. Reduce the context limit
or free VRAM. A larger `--kv-pool` floor reserves space up front at the cost of expert cache capacity.

Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
  On an error without engine timings, `input` gives the request length and `pp=?/?c` means the server cannot
  confirm how many tokens the engine processed or reused.
- `acc` divides `timings.draft_n_accepted` by `timings.draft_n`. Both counts cover every completed pass, including thinking and answering. A reported zero counts. If any pass omits either count, the pair is unavailable. `dl` gives tokens per window across solo and batch runs. With several slots a window serves every busy slot in a fixed number of rows, so `dl` falls toward 1.0 as the slots fill. The log shows both rates only when drafts were offered.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit` gives the expert cache hit rate and `pcie` the share of routed experts read over PCIe. The log and request history compute each rate from the totals across passes and omit it if a required count is missing.

### Request timing fields

The API's `timings` object and the matching `done`-line values are request-level wall-clock totals, not single-window CUDA timings. `prompt_ms` covers prompt reading; `decode_ms` covers decoding after prompt setup, including host time and gaps between decode windows or engine passes that belong to the request. A request that moves between solo and batch execution accumulates the applicable parts, so compare these fields with other request-level measurements. Use the engine log or `basalt-bench` window metrics when you need a per-window or kernel-oriented rate.

When the engine reports decode windows, `timings.decode_windows` counts them and `timings.decode_window_tokens` counts output tokens from those passes. Dividing the latter by the former gives the server log's `dl` before rounding. The counts include prompt-lookup windows and are independent of draft acceptance.

When the engine reports its net read time, `timings.read_ms` is the prompt read from the engine's RESUME to the read's end, the conversation restore's time left out, summed over the request's engine runs, and `timings.read_per_second` counts the newly read tokens per second of it. An engine that reports no read time leaves both out.

The engine's own `basalt ...` lines go to `~/.cache/basalt/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it at start. A log of 10 MiB or more moves to `engine.log.1` at the
next start. Each line starts with the local time the server received it, `MM-DD HH:MM:SS`. When RAM admission closes, the engine says so once
at warn level with the free RAM, the amount it needed and which tier closed, and again when it opens, with the count of refusals; the
stats page and `/metrics` (`basalt_conversation_parking_refused_total`) carry the count since startup, and
`basalt_conversation_parking_decisions_total{decision=...}` names which gate turned each park away, in the words the
engine's own `CONV` line prints. `/metrics` also carries the page-lock: `basalt_conversation_cache_locked_bytes` what
the tier holds locked now, and `basalt_conversation_cache_lock_skipped_bytes_total` what the cap or the OS left
unlocked since startup - a park whose lock was refused still parked, only slower to bring back. An engine that dies of a fault or an unhandled exception writes a `basalt crash: error: ...` line (the fault, the stage
it was in) and the server's warning quotes it with the exit status. The folder also holds the conversation
cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and `basalt-vision`
read the vision projector inside it.

## The stats page

The server's address serves a page. Its figures arrive as one combined snapshot over `/api/state/stream`, once per
second and on observed request, queue or model state changes (checked every 100 ms); a shared publisher serves all
clients without per-client snapshot queues, and reconnecting clients receive its latest snapshot. This is a combined
view, not a transaction across all engine and router state; `/metrics`, `/slots` and `/api/logs` remain JSON endpoints
for external clients. Each SSE endpoint permits up to eight concurrent clients. The Logs tab receives live console
lines from `/api/logs/stream`, reconnects from its last cursor, and reports server restarts or lines lost from the
bounded buffer. Both log endpoints require the API key when one is configured; the page sends it in the Authorization
header. The chat, Salty, the Benchmark, the Share card and the Requests page are on [the web console](../console.md). The top of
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
- **Prometheus:** `GET /metrics` returns Prometheus text exposition format (`text/plain; version=0.0.4`) when `Accept` asks for `text/plain` or `application/openmetrics-text`, or with `?format=prometheus` (JSON otherwise, so the stats page is unchanged). Every metric is named `basalt_*` (requests, tokens, latency histograms, draft acceptance overall and per position, expert lookups by tier, conversation cache, engine state, GPU/VRAM parts and RAM parts); a dashboard made for another engine's names can use Prometheus relabeling. [Metrics for sizing a server](../metrics.md) lists the queue time, KV refusal, preemption, KV fill and high-water-mark metrics, with ready queries for sizing context against concurrency.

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
