# Example configurations

Start with `bin/basalt serve --config basalt_config.json`. Model paths are relative to the file. Settings: [configuration](index.md).

## One GPU (32 GB) and RAM

```json
{
  "version": 2,
  "models": [{ "model": "model.basalt", "gpu": "0", "max-context": 262144, "kv": "int8" }],
  "engine": { "resident-experts": true, "vram-reserve-mib": 700 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A GPU and a smaller second card (peer expert tier)

Like the first, with `"gpu": "0,1"`, `"gpu-mode": "peer"` and `"vision": 1`, which runs the image encoder on the second card too.

## Inkling 2 Mini on one card

The whole model sits on the card; the context takes what the weights leave ([guide](../models/inkling2.md#memory)).

```json
{
  "version": 2,
  "models": [{ "model": "Inkling-2-Mini-NVFP4-MX8.basalt", "gpu": "0", "max-context": 262144, "vision": "dynamic" }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

## A low-VRAM card

Like the first, with `"max-context": 65536`, `"kv": "q4_0"` and `"vram-reserve-mib": 1024`.

## 1M context or 6 parallel agents on 16 GB VRAM + 32 GB RAM (`--kv-ssd`)

For `Qwen4-35B-A3B` (`qwen4exp`), `--kv-ssd` enables a lossless `int8` 3-tier KV cache (`VRAM -> shared pinned RAM L2 -> NVMe SSD`, ~10.3 KiB/token, ~0.99× write amplification with Lazy Spill-Over; temporary files are auto-deleted on exit).

Single-slot 1M context (`~1.5 GiB` VRAM for KV):

```json
{
  "version": 2,
  "models": [
    {
      "model": "Qwen4-35B-A3B-NVFP4.basalt",
      "gpu": "0",
      "kv": "int8",
      "kv-resident": 20480,
      "kv-ssd": true,
      "kv-ram-mib": 1024,
      "max-context": 1048576,
      "rope-scaling": "yarn",
      "rope-scale": 4,
      "max-running": 1
    }
  ],
  "engine": { "resident-experts": true, "resident-budget-gib": 9 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Six parallel coding agents × 160K context (`~983K` parallel context, `~2.8 GiB` VRAM total for all 6 slots):

```json
{
  "version": 2,
  "models": [
    {
      "model": "Qwen4-35B-A3B-NVFP4.basalt",
      "gpu": "0",
      "kv": "int8",
      "kv-resident": 16384,
      "kv-ssd": true,
      "kv-ram-mib": 1024,
      "max-context": 163840,
      "max-running": 6
    }
  ],
  "engine": { "resident-experts": true, "resident-budget-gib": 9.5 },
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Several models: [models and the router](models.md). `"relaxed-drafting": 0.5` in an entry trades exactness under sampling for speed
([precision](../precision/qwen38-flash-next.md#relaxed-drafting)).
