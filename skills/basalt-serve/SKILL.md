---
name: basalt-serve
description: >-
  Configure and run basalt serve, download .basalt packs, and call the OpenAI-
  and Anthropic-compatible HTTP API. Use when starting the server, writing
  basalt_config.json, or debugging /v1 routes, health, or metrics.
---

# Serve Basalt

Settings live in [docs/configuration/index.md](../../docs/configuration/index.md). Behaviour and ops: [docs/running.md](../../docs/running.md). Model packs and router: [docs/configuration/models.md](../../docs/configuration/models.md). Examples: [docs/configuration/examples.md](../../docs/configuration/examples.md).

## Download a pack

Packs are single `.basalt` files (weights, tokenizer, chat template, drafter, vision projector). Hugging Face locations are listed in the [README models table](../../README.md#models) and [docs/models/index.md](../../docs/models/index.md).

Example from the README:

```sh
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

## Config and start

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

Or without a config file:

```sh
bin/basalt serve MODEL.basalt
```

- Default listen address is `127.0.0.1`, port `8080`.
- Precedence: command line, then config file, then defaults.
- `--model` / `--alias` do not combine with `--config` (the file names the models).
- `api-key` is command-line only (never put it in the config file). Use `--api-key` or `--api-key-file`.
- Keys in JSON are flag names without dashes; switches are `true`. Model paths are relative to the config file.
- Multi-GPU needs `gpu` with two or more cards and a `gpu-mode` (`peer`, `split`, `tensor`, or server-only `pool`). See [gpus](../../docs/configuration/gpus.md).

Diagnostic and measurement flags: `bin/basalt --help` and [diagnostics](../../docs/configuration/diagnostics.md). Engine version: `bin/basalt --version`. Flag list without touching CUDA: `bin/basalt --list-flags`.

## HTTP API

The Python server speaks OpenAI- and Anthropic-compatible routes on the same port as the web UI.

Common endpoints documented in-tree:

| Route | Role |
| --- | --- |
| `GET /health` | Load progress and readiness |
| `GET /metrics` | JSON by default; Prometheus text when `Accept` asks for it or `?format=prometheus` |
| `GET /v1/models`, `GET /v1/models/{id}` | Configured models and status |
| `GET /v1/status` | Runtime status (KV, VRAM, sleep, and related fields) |
| `POST /v1/chat/completions` | OpenAI chat |
| `POST /v1/messages` | Anthropic messages |
| `POST /v1/responses` | OpenAI Responses API |
| `POST /v1/completions` | Raw text completions (no chat template) |

Auth when `--api-key` is set: `Authorization: Bearer …` or `x-api-key`.

Minimal chat check:

```sh
curl -s 127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

## Ops notes agents hit often

- `/health` and `/metrics` report load (`load.percent`, `load.gib`) while the model starts; the UI is up before the engine finishes loading.
- Engine lines go to `~/.cache/basalt/<id>/engine.log` (path printed at start).
- Vision / video need `--vision` (and FFmpeg for video); which models support which modalities is in the README and model guides.
- Do not invent sampler fields or control routes. Prefer [sampling](../../docs/configuration/sampling.md) and [running](../../docs/running.md).
