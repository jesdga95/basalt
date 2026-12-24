# The console log and request timings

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
