# Sleeping and waking

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay (a dense model has no cache to give back first: the driver moves all its GPU state, both cards' on two cards). The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead. With several models loaded at once, each sleeps or
unloads after its own idle time.

For a desktop that must release VRAM even when RAM is full, set both timers.
For example, `--idle-sleep 300 --idle-unload 600` tries to sleep at five minutes
and unloads at ten minutes of uninterrupted inactivity, even if sleep succeeded.
A RAM refusal leaves the unload timer running. After unload, the next request
reloads the pack from storage. In-memory conversations can be lost.

With several models, [`--model-cache-mib`](../configuration/models.md#parking-models-in-ram) keeps a model the router switches away from asleep in RAM in the same way, so its next turn wakes it instead of loading it.

### External GPU ownership: `POST /sleep` and `POST /wake`

Send an empty JSON object (`{}`) to hold every loaded model (a model name sleeps one instead, below), with `Content-Type: application/json` and the configured API key. These controls use
same-origin/trusted-origin checks as `/load`. `/sleep` checkpoints the current model through the same Linux driver
suspend path as idle sleep and stops its vision sidecar. `200 {"status": "asleep"}` confirms that both have released
their VRAM. Its process, RAM and conversations remain. Repeated sleep/wake calls are idempotent.

A refused control keeps its status and code (`409 busy`, `501 unsupported`, `503 no ram` or `503 not loaded`) and adds a `reason`. `no ram` also returns `ram_free_mib` (free host RAM), `state_mib` (the GPU state to hold) and `keep_mib` (the RAM to keep free). `/wake` gives a reason only when the router is busy; `not loaded` has none.

After explicit sleep, inference, automatic model swaps and `/load` return `503` until `/wake` succeeds. Idle sleep alone
continues to wake on the next request. An external GPU owner must wait for sleep's `200` before taking the cards and
release the cards before waking. `/wake` restores the model, its expert cache and its sidecar before replying
`200 {"status": "awake"}`. It can reload if the process ended; a failed wake retains the external ownership hold.
With several configured models the hold covers the router, and wake returns to the model that was explicitly slept. With
[several models loaded](../configuration/models.md#several-models-loaded-at-once), `/sleep` and `/wake` cover every loaded model.

### One model: `POST /sleep` and `POST /wake` with `{"model": NAME}`

Naming a model sleeps or wakes that model alone, as `--idle-sleep` does it: its VRAM is freed, its process, RAM and
conversations stay, and its next request wakes it. An adapter entry shares its base model's engine: sleeping either sleeps
both. There is no hold: the other models keep serving, and inference,
swaps and `/load` go on as usual. Every replica of a pooled model sleeps or wakes. The router runs it between that
model's requests, never during a swap, an unload, a load or another sleep. The answers are those above: `200` with
`asleep` or `awake`, `409 busy` while the model has a request running or queued (or another model is swapping or
unloading), `501 unsupported` when its engine cannot sleep, `503 not loaded` for a model that is not loaded (a wake does
not load it; a model parked in RAM wakes through `/v1/load` or its next request), and `404` for a name no model answers
to. The Console's model menu sends these.

`409 {"status": "busy"}` means a request or transition is in progress; retry after it finishes. `501` means suspend
is unsupported; `503` means insufficient RAM, an unloaded model, or an engine operation failure. Neither confirms
release. A lost HTTP response leaves ownership uncertain: retry the same control before using the cards. `/v1/status` reports `external_sleep` and disables `auto_load` while held. Unload, idle unload and
shutdown discard an externally suspended process without restoring its GPU state; after unload only an explicit
wake permits loading it again. These routes run no external commands.
