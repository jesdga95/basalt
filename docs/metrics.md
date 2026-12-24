# Metrics for sizing a server

`GET /metrics?format=prometheus` (or an `Accept: text/plain` scrape) answers the server's figures in Prometheus text
format ([the stats page](running.md#the-stats-page)). This page lists the figures that size a shared server: how many requests run at
once, how long they wait, whether the KV cache has room, and how much GPU memory that takes. Every per-model metric
carries `model_name`; a pool of replicas of one model reports one series, its replicas' figures summed.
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

## Energy

Two figures, both in joules, and they answer different questions:

| Metric | Type | What it is |
| --- | --- | --- |
| `basalt_energy_joule_total{model_name}` | counter | The GPU energy of this model's finished requests. Each second of measured draw of the card the request's replica runs on is split across the requests running there (one card answers several at once when the batch is full), so a request is charged for the seconds it ran and never for the time it waited for a slot. A second with nothing running on a card belongs to no request: an idle model, or the idle replica of a pool, charges nothing to itself or to anyone else. Idle seconds are excluded, so this is the energy of the work, not of the machine. |
| `basalt_gpu_energy_joule_total{gpu,name}` | counter | What that card drew since the server started, its NVML draw integrated over the sampler's seconds (idle included). It is at or above what the requests that ran on that card were charged for. A card whose draw NVML will not say (an integrated GPU) reports no per-card figure, and nothing is ever attributed to it, which leaves `basalt_energy_joule_total` at zero on a host of only those. |

Neither is the wall socket: each figure is NVML's reported draw of the card (`nvmlDeviceGetPowerUsage`), which covers the GPU and its associated circuitry, memory included, and excludes the rest of the host - the CPU, RAM, drives, fans - and the power supply's losses. Divide by 3600 for Wh and by 3.6e6 for kWh; the console shows a request in Wh and the lifetime total in kWh. Each request's own figure is the `energy_j` of its row in `GET /metrics`' `requests`, and the attributed total is `totals.energy_j`, which the totals file keeps across restarts. The per-request figure is a snapshot estimate: the meter splits each second's joules across the requests running when it sampled, so a request that finished entirely between two samples is charged nothing, and a share whose request settled (or whose status the model handed to the next request) between the sample and the credit is dropped rather than charged to the wrong request.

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
