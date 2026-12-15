# GPU pools

A model started with `gpu-mode pool` runs one single-GPU engine per selected card; the server calls them one model's
replicas. The pool routes are control surfaces for those replicas: read a pool's state, take a card out of service, put
one back, and move a freshly built pack onto every card. They answer on the page's listener and the client APIs alike,
behind `api-key` like the other model controls.

A replica has a state: `active` (serving), `draining` (no new requests, completing its in-flight requests), `detached` (off
the pool), `loading` (starting up), `staged` (warm, not yet serving) and `failed` (its last attempt ended in an error). The
logical model — the name clients route to, the accounting and history owner — stays the pool's primary across every
replica change; replacing a replica never renames the model.

## GET /v1/pool

`GET /v1/pool` reports every pool; `GET /v1/pool?model=NAME` reports one. Each pool lists its replicas with their GPU,
state, in-flight count, whether the engine is loaded and asleep, its pack, generation, slot table and last error. An
unknown model, or one that is not a pool, is a 404; with no pools configured, a bare `GET /v1/pool` is a 404.

## POST /v1/pool/detach

`{"gpu": N, "model": NAME?, "sleep": bool?, "wait": bool?, "timeout_s": number?, "force": bool?}`

Drains the replica on GPU `N` out of the pool. `wait` true (the default) holds until its in-flight requests complete, up
to `timeout_s` seconds (default 60), then reverts and answers a 504; `wait` false answers 202 at once and drains in the
background. `sleep` true parks the engine in RAM instead of ending it, so the next attach wakes it. `force` true detaches
the pool's last active replica too; without it, detaching the only active replica is a 409. A draining or loading
replica, or one a swap holds, is a 409. A 202 answers while the drain runs; a 200 once it is detached. `timeout_s` is a
positive number of seconds up to 86400 (default 60) on all three pool routes; out of range is a 400.

## POST /v1/pool/attach

`{"gpu": N, "model": NAME?, "pack": PATH?, "stage": bool?, "promote": bool?, "roll": bool?, "timeout_s": number?}`

Puts a detached or failed replica on GPU `N` back on the pool. Without `pack` it re-loads (or wakes) what the pool
already runs. With `pack` it builds a fresh single-GPU engine from that pack: the pack must be the model's own file, or
allowed by `allow-dynamic-models` or `dynamic-model-dir`, else a 403. `stage` true leaves it warm but not serving
(`staged`); `promote` true then promotes it immediately. `roll` true (the default) rebuilds the pool's other active
replicas onto the same pack as the promoted one, so a whole pool can move to a new pack in one call; a replica that fails
to roll is marked `failed` and named in the answer's `failed` map. A 200 answers once the replica is attached.

## POST /v1/pool/promote

`{"gpu": N, "model": NAME?, "roll": bool?, "timeout_s": number?}`

Promotes a `staged` replica on GPU `N` to `active`: new requests route to it at once, the pool's other active replicas
drain, and with `roll` true (the default) each is rebuilt onto the promoted pack. A replica that is not `staged` is a
409. A replica whose drain times out or whose roll fails is marked `failed` and named in the answer's `failed` map; the
promote still answers 200. The answer names the generation, the GPUs rolled and any that failed. A 200 answers
once the promote is done. Completed `detach`, `attach` and `promote` answers also carry `elapsed_s`: the operation's
total wall-clock seconds.

## Attaching another pack

`--allow-dynamic-models` lets `POST /v1/pool/attach` take a pack other than the model's own `model` file.
`--dynamic-model-dir DIR` (repeatable) names a directory packs may come from; a pack under it is allowed without
`--allow-dynamic-models`. A pack that is neither the model's own nor allowed is refused with a 403. Both are server
options; see the [configuration reference](index.md).
