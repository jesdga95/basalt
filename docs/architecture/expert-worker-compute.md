# Bounded worker expert computation

An admitted [expert worker](expert-worker-control.md) accepts Execute (kind 10) and replies with Result
(kind 11). There is one operation per connection at a time. Every frame uses the bound session and a
strictly increasing ticket. Requests before Load, pipelined input during an operation, malformed data,
unowned experts and failed computation terminate the session and release its allocations.

The model adapter creates the executor before loading weights, so its fixed workspaces and CPU pool are
already present when live weight admission runs. The store publishes only admitted expert pointers and
their physical CPU/GPU locations. Model-specific format handling stays in the adapter's model directory.

Execute contains five little-endian uint32 values (layer, activation width, tokens, router picks, routed
row count), followed by `(expert ID, global row ID)` uint32 pairs and token-major IEEE FP32 activations.
There are at most eight tokens, eight picks per token and 64 routed rows. Only a worker's selected rows
are sent; global row `t * picks + k` identifies the original token/pick slot, including for sparse subsets.
Repeated rows or an expert selected twice by one token are refused. Activations must be finite. The
activation width is bounded by 16,384 and the expected result must fit the 2 MiB frame limit; the executor
also requires the model's actual width, routed-layer range, pick limit, expert IDs and admitted ownership.

Result starts with width/count (uint32), four uint64 host timings (total, prepare, submit, drain in µs),
and CPU/GPU row counts (uint32), a 48-byte prefix. Global row IDs and unweighted FP32 rows follow, in
request order. The receiver validates exact dimensions, count, row coverage/order and finite values before
publishing a result. The wire encodes fields explicitly; it sends neither native structs nor device pointers.

GLM uses its existing native CPU quantization/pool and grouped GPU kernels. CPU work overlaps GPU
submissions; each participating GPU has its own bounded workspace and copy stream. Results are published
after all CPU writers and GPU streams have drained. A failure on one GPU does not skip another GPU's
drain. Router weights and the final ordered reduction remain the coordinator's responsibility.

The control driver uses nonblocking socket peeks to notice disconnect or pipelined input and a condition
variable to wake immediately when computation ends. Execute has a fixed 30-second operation budget.
Cancellation is cooperative; an already launched kernel finishes before its buffers or weights are released.
There is no reconnection, replay or partial result publication. Error code 5 identifies execution failure;
its detailed local error is not sent as an untrusted network string.

Diagnostic `worker-check --execute` loads assigned weights, selects owned experts from available CPU/GPU
pools in early/middle/late routed layers, and checks 1/2/4/8-token windows with identical input at every
position. Each row must match its one-token output bitwise. JSON records input/output hashes, row counts,
round-trip time and the executor's host stages. These timings are functional observations, not engine
throughput or separate CPU/GPU kernel timings. It closes and releases weights after the checks.

The [coordinator](expert-coordinator.md) connects this execution path to the existing serving loop.
Worker diagnostics retain `runtime_ready: false`; workers alone admit no full-model inference.
Real-model quality, full-length context acceptance and distributed throughput require their own evidence.
