# Expert ownership and capacity diagnostics

`basalt plan-experts --model FILE.basalt --resources FILE.json` is a metadata-only diagnostic for distributed
expert placement. It prints a JSON report to standard output, without loading weights, allocating CUDA memory,
or starting inference. Supported packs include GLM-5.3-Flash and DeepSeek V4.1 Flash with uniform expert formats within each layer.

The model adapter supplies a catalog of `(expert set, layer, expert ID, blob bytes)`. Main and next-n draft
experts have separate identities. The diagnostic places main experts only and reports excluded draft counts
and bytes. The GLM inventory checks native format support and sizes, complete layer coverage, section bounds
and non-overlapping byte regions. A catalog is metadata, not verification of every weight payload's hash.

The resource snapshot has schema 1 and exact integer byte counts:

```json
{
  "schema": 1,
  "hosts": [
    {
      "host": 0,
      "ram": {"available": 42949672960, "reserved": 12884901888},
      "gpus": [
        {"gpu": 0, "memory": {"available": 16106127360, "reserved": 16106127360}},
        {"gpu": 1, "memory": {"available": 16106127360, "reserved": 2147483648}}
      ]
    }
  ]
}
```

Host IDs are unsigned 32-bit integers; GPU ordinals are nonnegative signed 32-bit integers local to their host.
One RAM budget belongs to each host, regardless of its GPU count. `available` is current free memory, with
existing allocations already removed. `reserved` covers additional non-expert weights, KV, scratch, modules,
transport staging, startup peaks and headroom. Setting it equal to `available` excludes a pool from expert
placement. Reserves must be measured for the intended worker and context before actual runtime admission;
the diagnostic cannot establish them. Snapshots are limited to 1 MiB, 64 hosts and 64 GPUs per host.

The deterministic policy visits expert ranks across layers and chooses the least-used fitting GPU, then the
least-used fitting host RAM pool. Ties use host ID and GPU ordinal. Input list order does not affect results.
This is a capacity-first greedy policy; failure means that the policy cannot place an expert in the remaining
budgets, not that every possible packing is infeasible. It makes no throughput or quality guarantee.

Every expert gets exactly one authoritative location. `gpu: -1` denotes host RAM; other values denote that
host's GPU. No location is a remote pointer or a file fallback. Weight allocations are charged separately from
reserves, aligned to 64 bytes in RAM and 256 bytes in VRAM. The core validator also accepts explicit replicas:
each additional physical location costs another allocation, even on the owner's host. A repeated location for
the same expert is refused. The initial policy creates no replicas.

The schema-1 output includes `owners`, `replicas`, and per-pool available, reserved, capacity, expert, remaining
bytes and copy counts. `runtime_ready` is false: a plan does not start distributed execution, verify a worker's
identity, reserve memory or pin model pages. Workers must recheck resources and identities when admitted.
Exit status is 0 for a plan, 1 for placement or budget refusal, and 2 for invalid command input or model metadata.
Diagnostics on failure go through the engine logger; a successful report is the only output on stdout.
