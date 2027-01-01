# Cluster metrics

Expert workers sample machine CPU/RAM and every physical NVML GPU once per second. Sampling uses no
CUDA context, device synchronization, SSH subprocess or browser connection. Unavailable sensor readings
are null. The same NVML reader supplies benchmark hardware facts. CPU counters live behind the platform
boundary with native implementations for both supported systems.

Wire protocol version 2 adds Telemetry (kind 12). Samples travel outward on the existing connection with
the active request's session and ticket, including during loading and slow computation. Clients send no
pipelined metric requests. Telemetry cannot extend an operation's original deadline or beat the inference
watchdog. Foreign hosts/tickets, repeated sequences, malformed samples and excessive intermediate frames
make the connection terminal, like any other protocol violation. Sensor failure alone leaves missing data.

The little-endian payload is at most 16 KiB:

| Field | Type |
| --- | --- |
| Payload schema (1), host | uint32 each |
| Sample sequence | uint64 |
| Sample age in milliseconds, CPU threads, CPU utilization in basis points | uint32 each |
| Total and available RAM | uint64 each |
| GPU count (0 to 64) | uint32 |
| Per GPU: physical NVML index, utilization percent, power and limit in mW, temperature in °C, SM and memory MHz | uint32 each |
| Per GPU: used and total VRAM | uint64 each |
| Per GPU: name and UUID | uint32 byte length then printable ASCII, each at most 96 bytes |

Maximum unsigned values mean unavailable readings. Physical GPU indices and nonempty UUIDs must be unique
within a sample. Each connection binds its host and increasing sequence independently.

The coordinator caches samples, load allocations/reserves, completed CPU/GPU expert rows, worker compute
time and control-channel bytes. A single serving publisher emits `XCLUSTER` JSON once per second from that
cache (bounded to 4 MiB of JSON), even before READY or during a long prompt. It never waits for a worker. Cluster configuration schema
2 requires `coordinator_host`, identifying the worker on the primary GPU's machine.

The Python process adapter consumes these lines separately from request replies and preserves the last
cluster across engine exit/restart. The existing authenticated JSON metrics endpoint and cached UI stream
include a `cluster` object. No collector is created per UI client. Histories retain 60 samples per physical
GPU, keyed by host and index. GPU UUID changes require a new engine session; temporarily missing sensors
retain known GPU identity/capacity while their live readings become unknown. A new engine epoch resets histories and rate counters.

Repeated cached publications cannot refresh a worker's sample age. Aging uses receipt time on monotonic
clocks, never differences between machine wall clocks. Samples older than 3.5 seconds are stale. A failed,
stopped or exited engine leaves offline nodes and their last known identities/capacity visible. Live CPU,
GPU utilization, used memory, power, temperature and work rates become null when missing or stale.

The Hardware pane groups cards by node. The coordinator card is already in its worker's physical NVML
inventory, so local sampler cards are not appended to the cluster inventory. Hosts may both have GPU 0.
The local-only display is used when no native cluster exists.

Cluster power and used VRAM include fresh samples only; total VRAM retains known capacity. Coverage counts
and partial state accompany aggregates. CPU utilization is weighted by logical thread count. Expert rows
are worker operations, separate from model output tokens and token rates. Mean worker compute excludes
transport and coordinator reduction time. RPC traffic counts application frames on each coordinator-worker
connection, including headers and control frames; it is not NIC throughput or link capacity. Loopback
traffic remains explicitly associated with the coordinator worker. Do not add peer receive bytes to an
already-counted transmit figure when estimating unique traffic.

Prometheus adds `basalt_cluster_*` gauges/counters with bounded model, host and physical GPU index labels.
UUIDs, process IDs, sessions and request IDs are not labels. Existing local hardware series retain their
local meaning; use cluster series for the remote inventory.

Tests cover wire bounds, unsupported sensors, intermediate samples during resident loading, stale or
foreign telemetry, sequence/flood refusal, inference watchdog independence, duplicate GPU ordinals across
hosts, engine restart, offline retention, partial coverage, bounded histories, multiple readers, escaped
UI labels and unique SVG identifiers. Physical collection and serving overhead need separate run evidence.
