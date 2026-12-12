# A fixed KV pool: `--kv-pool-tokens N`

Qwen4 MoE, `--serve`.

By default the KV pool is elastic. Its ceiling is the free VRAM at start plus what the expert cache lends, and it
grows and shrinks while serving. `--kv-pool-tokens N` makes it fixed, like vLLM's `gpu_memory_utilization`.

- At start, the K/V of N tokens is created once and held until exit. Every slot shares it.
- A slot's cells map from the pool and go back to it, so **the process's VRAM does not move while serving**, whatever else
  uses the card.
- The expert cache is sized from what is left and never lends to the K/V. If it can't hold every expert, the start goes
  on, the rest stream from RAM, and the log names the `--kv-pool-tokens` that keeps them all on the card.
- A request that finds the pool full waits, or parks an idle conversation, as with a short elastic pool.

```
basalt serve MODEL --max-running S --max-context C --kv-pool-tokens N
```

N is shared: S slots of N/S tokens each, or fewer slots each reaching C.

N must be at least `--max-context`. It needs one GPU with virtual memory management, and is refused with
`--kv-pool off`, `--kv-resident`, `--vram-elastic` and a layer or peer split. The start log's `fixed KV pool:` line
gives the tokens, bytes per token and GiB held. The slots' first cells, mapped before the pool, count toward N.
