# Expert coordinator

GLM can execute its main routed experts through persistent native workers using
`--expert-cluster FILE --gpu N --spec 0`. Attention, routing, dense/shared weights, KV and the existing
ordered FP32 weighted sum stay on the coordinator GPU. The coordinator opens no main expert tier and
holds no duplicate main expert weights. The normal serving loop and local startup remain shared.

[Distributed DeepSeek](../models/deepseek41.md#distributed-serving) uses the same worker setup. Its
prefill, image input and two-slot configuration are covered in the model guide.

The configuration names a [resource snapshot](expert-placement.md) and exactly one numeric IPv4 endpoint
per resource host. `coordinator_host` identifies the worker on the coordinator machine, so its physical
GPUs appear once in the cluster view. Paths are UTF-8; the resources path is relative to the process working directory.

```json
{
  "schema": 2,
  "coordinator_host": 0,
  "resources": "resources.json",
  "workers": [
    {"host": 0, "endpoint": "127.0.0.1:9100"},
    {"host": 1, "endpoint": "127.0.0.1:9101"}
  ]
}
```

Start [basalt worker](expert-worker-control.md) on each host with the same build, model and resource snapshot.
Remote listeners require `--allow-remote`. Only use trusted private links because the protocol has no authentication or encryption.
Reserve memory for coordinator weights, KV and scratch before assigning expert capacity on that GPU. Workers check live capacity at admission.
The coordinator retains packed token embeddings in host RAM after the workers load, with live checks
that preserve its configured RAM reserve. Rows use the same host dequantization as the local file path.
An admitted distributed request reads no model weights from storage; storage is needed during startup.
The coordinator allocates its requested context's caches, constructs the forward pass and reserves a
bounded window before startup succeeds. Wider prompts also pass the existing live window admission.
The shared serving loop reserves eight slots within the configured context; its usable prompt/output
budget is the configured count minus eight.

The coordinator binds pack, metadata, catalog and ownership identities before loading workers concurrently.
Each worker has one connection and I/O thread. A complete block of at most eight tokens/eight picks is
split by authoritative host and dispatched concurrently. Replies retain global token/pick row IDs and must
match each request exactly. A complete output matrix is published only after every participating worker
has succeeded; unselected workers receive no Execute. GLM uploads the returned native rows and uses its
unchanged sum and shared-expert addition. Both prompt and decode use this bounded native path.

Idle drivers send Ping every second, including while another worker loads or the coordinator starts.
This retains the worker's 30-second idle budget. Compute has a 30-second budget and loading 15 minutes.
Any I/O, identity or computation failure permanently fails the cluster and shuts down all connections.
Workers cancel cooperatively and drain writers before unloading. No result replay, reconnect or fallback is
performed. Normal teardown closes every session and workers acknowledge after releasing their weights.

This protocol assumes a trusted network. Identity checks bind configuration; they are not authentication
or transport encryption. The bounded implementation refuses speculative drafting and multiple coordinator
GPUs. It uses existing native CPU/GPU expert arithmetic; comparisons must hold the CPU/GPU assignment
fixed because those existing paths can round differently. Worker diagnostics continue to report their
own `runtime_ready: false`; only the coordinator's successful model startup admits inference.

Tests cover concurrent hosts, exact scatter, invalid inputs, identity/load/compute cancellation, terminal
failure, clean release and a peer load longer than the idle budget. Complete-model CPU and GPU fixtures
compare logits and greedy tokens with the local engine at fixed placement. Real-model quality, full-length
context acceptance and serving throughput require separate run evidence.
The residency fixture truncates only a private tiny model after READY and requires successful CPU/GPU
serving with unchanged greedy tokens. Direct-driver fixtures separately compare all logits bitwise.

The [cluster metrics](cluster-metrics.md) stream reports worker hardware and execution counters during
loading, prefill, decode and idle. Completed distributed reductions beat the request watchdog; telemetry
and control traffic never count as inference progress.
