# Expert worker bootstrap control

`basalt worker --listen IPv4:PORT --model PACK --resources JSON --host ID` accepts one coordinator at a time.
`basalt worker-check --connect IPv4:PORT --model PACK --resources JSON --host ID` checks that connection and
closes it. Endpoints are numeric IPv4; a listener can use port zero and reports the assigned port as JSON.
The host ID selects the worker's intended share of the deterministic main-expert placement. The resource
snapshot is the same schema used by [expert placement](expert-placement.md).

The default check loads no weights. Diagnostic `worker-check --load` asks the worker to load its assigned
main experts, verify copies, report admission and release them on Close. Both emit `runtime_ready: false`;
neither accepts inference requests. After a disconnect or Close, the worker releases the session and its weights
and waits for another coordinator. Use `--once` for a single connection with a 30-second accept timeout.
The listener warns that traffic has no authentication or encryption. Use a trusted private network and pass
`--allow-remote` to bind outside IPv4 loopback. Each coordinator and worker must use the same Basalt build.

Every frame starts with 40 bytes. Integers are unsigned little-endian; no compiler struct is sent directly.

| Byte offset | Size | Field |
| --- | ---: | --- |
| 0 | 8 | ASCII `BASALTX1` |
| 8 | 2 | Protocol version, 2 |
| 10 | 2 | Kind: Hello 1, Welcome 2, Ping 3, Pong 4, Close 5, Closed 6, Error 7, Load 8, Loaded 9, Execute 10, Result 11, Telemetry 12 |
| 12 | 4 | Payload byte count, at most 2 MiB |
| 16 | 16 | Nonzero connection session identity |
| 32 | 8 | Execution ticket, at most 2^61 − 1 |

Hello and Welcome require ticket zero and a 180-byte identity payload. Ping/Pong require nonzero tickets;
Close/Closed/Load require nonzero tickets and an empty payload. Error has a four-byte error code and can identify
the handshake's zero ticket. Unknown kinds, versions, invalid lengths and zero sessions are rejected before
payload allocation. A failed receive publishes no partial frame. Callers abandon the connection after any
frame or I/O error; a partial stream is never resynchronized.

The identity payload is four SHA-256 digests, a four-byte host ID, an eight-byte owned expert count and an
eight-byte raw owned expert byte count, followed by the SHA-256 digest of `basalt --version` without
the trailing newline. The first four digests cover the following inputs.

- The actual 64 KiB pack header.
- The actual metadata section, including geometry and clamp metadata.
- The adapter's actual layout identity followed by the canonical expert catalog. GLM hashes length-prefixed
  main and next-n layouts; the catalog hashes sorted set/layer/expert keys and blob sizes.
- The canonical sorted main-expert owner map, including destination host and GPU ordinal (`0xffffffff` is RAM).

The canonical catalog prefixes its entry count with uint64 and encodes each entry as three uint32 values
(set, layer, expert) and one uint64 size. Its first 32 bytes are the adapter's layout digest. The owner map
prefixes a uint64 entry count and encodes each entry as five uint32 values (set, layer, expert, host, GPU).
Thus paths and input list order do not affect identity. Actual metadata/layout changes are detected even if
the container header was not refreshed. This is not a full weight-payload hash verification or actual memory
admission; converted payload verification and the Load exchange are separate checks.

The client generates a fresh session, sends Hello and requires the same identity in Welcome. Subsequent
requests must have that session and strictly increasing tickets. The worker echoes Ping bytes as Pong and
acknowledges Close as Closed. Errors identify identity (1), session (2), sequence (3) or message (4) rejection.
No untrusted error string is logged from the network. A stale/foreign response or changed payload fails the
client. Neither endpoint reconnects or silently retries a rejected request.

The platform socket seam uses nonblocking I/O, readiness polling and absolute deadlines. A receive shares
one deadline across header and body; partial progress cannot extend it. Bootstrap operations have a fixed
30-second budget; Load has a fixed 15-minute budget. `shutdown()` can interrupt pending I/O; its driver must join before close, move or buffer
reuse. Sockets are not inherited by children. Small messages use TCP_NODELAY. Linux writes suppress SIGPIPE
per call, and nonblocking connect checks SO_ERROR after readiness. The implementation includes Linux and
Winsock bodies; platform details remain outside the engine.

The native check exchanges 0, 1, 128 KiB, 1 MiB and 2 MiB payloads, recording complete round-trip times.
These are functional control checks, not inference or transport throughput benchmarks.

Load is allowed once per connection. The worker rechecks metadata/layout/header/ownership identity before
and after loading. It streams only local owner ranges through the shared bounded loader, excluding draft
experts and non-expert weights. Host pools are strictly CUDA page-locked RAM; GPU pools are device allocations.
There is no pageable or file-backed weight fallback. Allocation sizes include per-expert alignment and final
pool pages (4 KiB RAM, 2 MiB GPU). Snapshot overflow and live shortfalls refuse loading without replanning.
Live admission runs after CUDA contexts/copy streams and keeps each configured reserve, plus 512 MiB RAM
for the loader's bounded staging, metadata and verification. The worker samples RSS and free memory every
50 ms during copying, verifies each small blob fully or first/middle/last 64 KiB of each large blob, then
checks reserves again. This is sampled startup evidence, not a full payload hash or a process-wide peak.

Loaded contains a uint32 status (1 loaded, 2 refused, 3 cancelled, 4 failed), uint32 pool count, and four uint64
values: copied source bytes, verified samples, sampled peak RSS bytes and elapsed milliseconds. Each pool
adds 56 bytes: int32 GPU (-1 RAM), uint32 expert count and six uint64 values (allocation bytes, source bytes,
reserve, free before, free after, minimum free). At most 65 pools are accepted. An empty RAM pool may report
the host reserve even when all experts are on GPUs. The coordinator checks totals against the bound identity.
Close unloads before its acknowledgement; any failed load, send or session also unloads. Disconnect or
pipelined input during loading cancels cooperatively between bounded read/copy chunks and drains all threads
and CUDA streams before releasing storage. A blocked filesystem read must return before cancellation completes.
The [bounded expert computation](expert-worker-compute.md) extension uses admitted weights; the
[coordinator](expert-coordinator.md) connects them to model inference after its own admission.

Telemetry frames carry a bounded hardware sample and the current request session/ticket. The worker may
send them before the final reply, including while Load or Execute is running. The client retains the
original operation deadline, validates host identity and strictly increasing sample sequence, and bounds
the number of intermediate frames. Older protocol versions are refused before resident loading.
See [cluster metrics](cluster-metrics.md) for the payload and serving contract.
