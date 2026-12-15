# Choosing a thinking budget

Keep `answer-room` at `auto` when experimenting with a thinking limit. An output cap includes both thinking and the
answer. A context window also has to hold the input, so increasing the context alone does not increase an explicit
output cap supplied by the client.

For a bounded coding task, start with `reasoning_budget_tokens` set to `4096`. Check the returned code against
independent tests. Increase the thinking budget in steps of `2048` when the answer fails those checks, and repeat a
passing setting before adopting it. A budget is a limit, so a model can finish its thinking earlier.

```json
{
  "max_tokens": 65536,
  "reasoning_budget_tokens": 4096,
  "reasoning_effort": "high"
}
```

These are request fields alongside `model` and `messages`. A launch default for requests that omit a thinking budget
can be set with `--reasoning-budget-tokens 4096`. The corresponding `reasoning-budget-tokens` setting belongs in a
model entry in a config file. Keep a higher explicit budget available for tasks that need it.

## Local evaluation

The initial evaluation used interval merging, a TTL/LRU cache, and a snapshot-isolation MVCC store. Correctness checks
included randomized interval and cache cases, transaction conflicts, snapshot reads, deletion and garbage collection.
Inkling 2 Mini and Hy4-flash each passed all three tasks twice with a 4096-token thinking budget and a 65536-token
output cap. Requests used greedy sampling and high reasoning effort. Increasing the thinking budget was unnecessary
for those tasks.

Both models also passed the cache and MVCC tasks twice with the same thinking budget at a 200000-token output cap
and a 262144-token context. Across these two phases, all 20 generated implementations passed the independent checks.

Without a thinking budget or answer reserve, Inkling's MVCC task exhausted output caps of 16384, 65536 and 200000
tokens with no answer. Automatic reservation produced a passing answer at 16384, but still returned no answer at
65536 and 200000 after the server attempted to close the thinking. Reducing the reserve to 20000 at a 200000-token
cap also returned no answer. Hy4 returned no answer for the cache and MVCC tasks at a 16384-token cap without a reserve.

These are task-specific observations, not a general quality benchmark. Three task types and repeated greedy requests
do not establish a universal thinking default. The 4096-token setting is a starting point for checking a workload,
and automatic reservation does not guarantee a complete answer. The server's default thinking budget remains unset.
