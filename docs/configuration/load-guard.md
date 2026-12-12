# Load guard: `--before-load`

`--before-load COMMAND` runs a shell command before Basalt loads an unloaded model or wakes a sleeping one, before the free-VRAM check and before any GPU allocation. Use it to keep a model out of VRAM while another job owns the card:

```json
{
  "version": 2,
  "server": { "lazy": true },
  "models": [{
    "model": "model.basalt",
    "before-load": "/usr/local/bin/gpu-available",
    "min-free-vram-mib": 20480
  }]
}
```

The command inherits the server's environment and standard input is closed. It has 120 seconds to finish; a timeout kills its process group. Exit zero permits the load. A non-zero exit, timeout, or failure to start returns HTTP 503 with the command's exit status and up to 500 characters of its output. The model stays unloaded or asleep, and the next request runs the guard again. With `--lazy`, a rejected load does not stop the API server; with a start-up load it ends that start like any other failed load.

The guard does not run for a loaded model's requests or for a vision-sidecar restart. It runs once per load or wake attempt, not once per queued request. A command that starts a background process must return without leaving work attached to the load.

Only configure commands you trust: the command runs with the server's permissions. Keep tokens and other secrets out of the command line. Relative paths in a config file are not rewritten; use absolute paths for scripts.

[`--min-free-vram-mib`](index.md) is the built-in, GPU-specific memory check. It runs after the command succeeds and is the simpler option when only free VRAM matters.
