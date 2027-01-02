# Metrics for sizing a server

`GET /metrics?format=prometheus` (or an `Accept: text/plain` scrape) answers the server's figures in Prometheus text
format ([the stats page](running.md#the-stats-page)). This page lists the figures that size a shared server: how many requests run at
once, how long they wait, whether the KV cache has room, and how much GPU memory that takes;
[the console's figures](#the-console-figures) below list what the server also renders of the console's own panes. A per-model
metric carries `model_name`, and a pool of replicas of one model reports one series, its replicas' figures summed; the
host's figures carry no `model_name`, as they describe the machine, not a model.
For decode windows, the pool sums tokens, busy seconds and gap counts by cause across the replicas that have reported.
It reports the largest gap across them and numbers each slot's last gap as in `/slots`.

## The metrics

Requests and slots:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_requests_running` | gauge | Requests running now (preempted ones included). |
| `basalt_requests_waiting` | gauge | Requests waiting for a slot or for their model's turn. Like `live.slots.queue_depth` in JSON, this includes requests waiting for a prompt handle or for another request to complete a shared-prefix read. |
| `basalt_request_slots` | gauge | Requests the model can run at once (its batch slots, 1 without batching). |
| `basalt_request_queue_time_seconds` | histogram | Time from a request's arrival to the start of its prompt read. Buckets from 10 ms to 10 min. A request sent back to wait for KV room keeps waiting until it is read; a request that never started (cancelled while it waited) has no sample. Same meaning as vLLM's `request_queue_time_seconds`. |
| `basalt_queue_refused_total{reason}` | counter | Requests the queue limits answered: `full` (429, `--max-queue`) or `timeout` (503, `--queue-timeout`). |

KV cache:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_kv_refused_total{reason}` | counter | Requests answered with an error because the KV pool had no room. `admit`: the prompt could not be backed while nothing running could give room back (a 400, worded as a prompt over the context; a streamed request has already sent its 200, so it gets an error event in the stream). `grow`: a running request could not grow while every running request waited for room (an error; the conversation is kept, so asking again continues it). |
| `basalt_kv_cache_used_tokens` | gauge | Tokens of context the running requests hold on the GPUs: each one's prompt and answer so far. A preempted request's cells are in RAM and an idle slot's cached conversation gives way, so neither counts. |
| `basalt_kv_cache_capacity_tokens` | gauge | Tokens all requests together can hold before one is refused, for a model with an elastic KV (Qwen4-35B-A3B, Flash-Next, ERNIE). It moves as the expert cache grows or gives room. Not reported by other models. |
| `basalt_gpu_memory_part_bytes{part="kv"}` | gauge | The KV bytes each card holds now, as the engine reports them. An elastic KV grows with its conversations, so this rises and falls. |
| `basalt_requests_preempted` | gauge | Running requests preempted now: their KV cells wait in RAM until the pool has room. Batching engines with a KV pool. |
| `basalt_preemptions_total` | counter | Times a running request was preempted, since the engine started. |
| `basalt_preemption_seconds_total` | counter | Time requests spent preempted, summed over requests, since the engine started. Its rate is the average number of requests preempted. |

`length` in `basalt_requests_finished_total{finished_reason}` is never a KV refusal: it is the request's `max_tokens` or
its context running out. A KV refusal ends a request with `error` and counts in `basalt_kv_refused_total`.

GPU memory: `basalt_gpu_memory_used_bytes{gpu,name}` and `basalt_gpu_memory_total_bytes{gpu,name}` per card,
sampled once a second while at least one model on that card is loaded and awake. When the last model on a card
unloads or sleeps, the sampler drops its readings and history. CPU, RAM and disk sampling continues even when
no model is loaded.

Expert RAM:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_resident_budget_requested_bytes` | gauge | Expert RAM budget requested at startup in bytes. Reported only when `--resident-budget-gib` was set explicitly. |
| `basalt_ram_experts_bytes` | gauge | Observed expert RAM in bytes rounded down to whole MiB. Includes pageable memory when present. Reported when the engine supplies a value, including zero. |

In a replica pool, both gauges sum the values reported by the replicas. Pageable bytes can overlap across replicas.

## High-water marks

These gauges hold the most each figure has been since the server started. They read without any Prometheus history, so
a single `curl` after a day of traffic answers "how busy did it get". They never go down; restart the server to start over.
An engine that restarts, unloads or sleeps keeps them.

| Metric | The most of |
| --- | --- |
| `basalt_requests_running_peak` | `basalt_requests_running` |
| `basalt_requests_waiting_peak` | `basalt_requests_waiting` |
| `basalt_kv_cache_used_tokens_peak` | `basalt_kv_cache_used_tokens` |
| `basalt_gpu_memory_used_bytes_peak{gpu,name}` | `basalt_gpu_memory_used_bytes` |

The marks are sampled once a second and at every scrape, so a burst shorter than a second can fall between samples.

## The console's figures

`/metrics` carries most of the console's own figures too: the per-request token sizes, the session's bests and cost, the
weights by where they live, every slot's live and last-request figures, and the hardware the cards and the host report.
Not everything the console shows is a metric — the console composes some figures in the browser from the requests
history — but everything below is rendered by the server itself. These gauges read like the console at the scrape's
instant; the counters and histograms accumulate since the server started, but the token counters
(`basalt_prompt_tokens_total`, `basalt_generation_tokens_total`, `basalt_prefix_cache_hit_tokens_total` and
`basalt_prefix_cache_query_tokens_total`), `basalt_cost_usd_total` and `basalt_uptime_seconds` follow the totals
window instead. A figure the engine never reported stays out of the output
rather than reading as a zero of its own; which families appear depends on the model and the hardware, as each row
says. The hardware block is emitted once per scrape, from the first model entry the scrape processes.

Per-request token sizes, by finished request:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_api_requests_total{endpoint}` | counter | Finished requests by API path, e.g. `/v1/chat/completions`. |
| `basalt_request_prompt_tokens` | histogram | Prompt tokens per finished request. Buckets from 16 to 1M. A request whose prompt was never counted has no sample. |
| `basalt_request_output_tokens` | histogram | Output tokens per finished request. Buckets from 1 to 64K. A request that generated nothing has no sample. |

Session figures, the console's top bar and Stats pane:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_uptime_seconds` | gauge | Seconds since the totals window opened. Resets with the totals. |
| `basalt_best_decode_tokens_per_second` | gauge | The fastest whole request's decode rate since the server started, in tokens per second. An engine restart starts a new best. |
| `basalt_best_prefill_tokens_per_second` | gauge | The fastest whole request's prefill rate, same rules. |
| `basalt_model_load_progress` | gauge | Weight-load progress, a 0 to 1 ratio. Only while the weights load. |
| `basalt_requests_waiting_prompt_tokens` | gauge | Prompt tokens of the requests waiting, for a slot or their model's turn. Zero with an empty queue. |
| `basalt_requests_waiting_longest_seconds` | gauge | How long the longest-waiting request has waited, in seconds. Zero with an empty queue. |
| `basalt_cost_usd_total` | counter | The cost of the work in the current totals window at the configured prices, in US dollars. Zero when no prices are configured. Window-scoped: the value can step down when totals are reset — Reset totals, the `/api/totals-reset` API or the `totals-reset` start setting — or when a start has no persisted totals to pick up. |
| `basalt_model_weight_bytes{location}` | gauge | The model's weight bytes by where they live: `gpu`, `host`, `host_embedding`, `host_vision`, or `ssd` for the spilled experts. A location appears when the engine reports it. |

Slots, the console's Slots pane. Every slot carries `model_name` and `slot`; a pool numbers its slots across its
replicas, as the console numbers them. The live figures are the slot's now; the last-request ones are its newest
finished request's, kept after the request ends, so an idle slot keeps its last request's figures.

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_slot_state{state}` | gauge | The slot's state, 1 for the active one of `idle`, `prefill`, `decoding`, `preempted`. |
| `basalt_slot_decode_tokens_per_second` | gauge | The slot's live decode rate in tokens per second. Zero while idle. |
| `basalt_slot_context_tokens` | gauge | Context tokens the slot holds: its running request's, or what an idle slot keeps for the next turn. |
| `basalt_slot_context_max_tokens` | gauge | The slot's maximum context in tokens. |
| `basalt_slot_generated_tokens` | gauge | Tokens the slot's current request generated. An idle slot reports zero here; its last request's output is in the last-request figures below. |
| `basalt_slot_max_output_tokens` | gauge | The running request's output cap in tokens. Only while a request runs. |
| `basalt_slot_ttft_seconds` | gauge | The current request's time to first token in seconds. Only once it has produced its first token. |
| `basalt_slot_draft_tokens_offered` | gauge | Draft tokens offered by the slot's running request, or by its last finished one when idle. |
| `basalt_slot_draft_tokens_accepted` | gauge | Draft tokens accepted, same rules. |
| `basalt_slot_expert_lookups_per_second{tier}` | gauge | The slot's routed expert lookups a second over its recent windows, by `tier`: `total`, `peer` (off the card) and `ram` (not a VRAM hit). Only for a MoE model with windows to rate. |

The slot's last finished request, as the console's LAST REQUEST reads it — a request the server placed in no slot ran
in slot 0. A field the engine never reported stays out:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_slot_last_request_prompt_tokens` | gauge | Prompt tokens of the slot's last finished request. |
| `basalt_slot_last_request_prompt_duration_seconds` | gauge | Time that request spent reading its prompt, in seconds. |
| `basalt_slot_last_request_prefix_cache_hit_ratio` | gauge | Share of its prompt tokens the prefix cache served, 0 to 1. A cache that served nothing reads 0; an engine that reported no reuse leaves it out. |
| `basalt_slot_last_request_prefill_tokens_per_second` | gauge | Its prefill rate in tokens per second: the tokens the prefix cache did not serve (its prompt tokens minus `reused`) over the prompt read time (`prompt_ms`), the console's per-request figure. No sample below 512 newly read tokens, without the fields, or with a zero or negative read time — never a zero of its own. `prompt_ms` includes the cache lookup and restore time, as the engine measures the read phase. |
| `basalt_slot_last_request_decode_tokens_per_second` | gauge | Its mean decode rate in tokens per second. A request that generated nothing has none. |

Hardware, the console's Hardware pane. The GPU rows carry `gpu` and `name` (the card's model); the host rows carry neither.

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_gpu_power_limit_watts` | gauge | The card's enforced power limit in Watts. |
| `basalt_gpu_sm_clock_megahertz` | gauge | The card's SM clock in MHz. |
| `basalt_gpu_memory_clock_megahertz` | gauge | The card's memory clock in MHz. |
| `basalt_gpu_pcie_receive_bytes_per_second` | gauge | PCIe receive rate in bytes per second. |
| `basalt_gpu_pcie_transmit_bytes_per_second` | gauge | PCIe transmit rate in bytes per second. |
| `basalt_gpu_pcie_generation` | gauge | The PCIe link generation, the maximum when the engine knows it. |
| `basalt_gpu_pcie_width` | gauge | The PCIe link width in lanes. |
| `basalt_gpu_host_to_device_gigabytes_per_second` | gauge | Host-to-device bandwidth as the start measured it, in GB/s. |
| `basalt_gpu_clocks_throttled{reason}` | gauge | A clocks-throttling reason, 1 when it holds the clocks down: `power_cap`, `hardware_slowdown`, `sync_boost`, `thermal`, `hardware_thermal`, `power_brake`. |
| `basalt_cpu_utilization_ratio` | gauge | Host CPU utilization, a 0 to 1 ratio. |
| `basalt_cpu_ccd_utilization_ratio{ccd}` | gauge | One CCD's (a group of cores sharing an L3 cache) utilization, a 0 to 1 ratio. |
| `basalt_disk_read_bytes_per_second` | gauge | Host disk read rate in bytes per second. |
| `basalt_build_info` | gauge | Build and platform info, always 1, labelled `version`, `commit`, `driver`, `cuda` and `cpu_model`. |

## Sizing context against concurrency

A longer `--max-context` lets one request hold more, and leaves less room for others. With Prometheus scraping the server
(every 15 s is enough), these queries answer whether the setting fits the traffic. `[1d]` is a day; change it to the span
you want.

Peak concurrency over a day, and how close it came to the slots:

```promql
max_over_time(basalt_requests_running[1d])
max_over_time(basalt_requests_running[1d]) / basalt_request_slots
```

Queue wait, p95 and p99 over the last day:

```promql
histogram_quantile(0.95, sum by (le, model_name) (increase(basalt_request_queue_time_seconds_bucket[1d])))
histogram_quantile(0.99, sum by (le, model_name) (increase(basalt_request_queue_time_seconds_bucket[1d])))
```

KV refusals per second, and their share of all requests over a day:

```promql
sum by (model_name, reason) (rate(basalt_kv_refused_total[5m]))
sum(increase(basalt_kv_refused_total[1d])) / sum(increase(basalt_requests_finished_total[1d]))
```

GPU memory per card over a day: mean, p95, p99 and max:

```promql
avg_over_time(basalt_gpu_memory_used_bytes[1d])
quantile_over_time(0.95, basalt_gpu_memory_used_bytes[1d])
quantile_over_time(0.99, basalt_gpu_memory_used_bytes[1d])
max_over_time(basalt_gpu_memory_used_bytes[1d])
```

KV fill, p99 over a day (the share of the KV ceiling the running requests hold), and the KV bytes per card:

```promql
quantile_over_time(0.99, (basalt_kv_cache_used_tokens / basalt_kv_cache_capacity_tokens)[1d:30s])
quantile_over_time(0.99, basalt_gpu_memory_part_bytes{part="kv"}[1d])
```

Requests preempted on average, and preemptions per minute:

```promql
rate(basalt_preemption_seconds_total[5m])
rate(basalt_preemptions_total[5m]) * 60
```

How to read them:

- Peak running at the slots, queue p95 growing, no KV refusals: the slots are the limit. More slots
  (`--max-running`) serve more at once if the KV fill leaves room.
- KV refusals, preemptions or a KV fill near 1 at the peaks: the KV cache is the limit. A shorter context, fewer slots or
  more VRAM for the KV (fewer experts on the card) moves it.
- Neither: the server has headroom; a longer context or more slots fit the same traffic.
