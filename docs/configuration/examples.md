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

## Glimmer on one 16 GB card (Windows)

With the release archive installed as in the [install guide](../install.md), use the 3.00 bpw STQ pack from the
[model guide](../models/museglimmer.md#stq-packs), not the larger NVFP4 pack. It includes the DFlash 2 drafter
and vision encoder. From the extracted release folder in PowerShell:

```powershell
uv tool run --from huggingface-hub hf download florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --local-dir models
```

Save this as `basalt_glimmer.json` beside `pyproject.toml` (tested with the 0.12.0 release and 32 GB of system RAM):

```json
{
  "version": 2,
  "models": [{
    "model": "models/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt",
    "alias": "muse-glimmer-1.5-30b",
    "gpu": "0",
    "max-context": 131072,
    "kv": "int8",
    "kv-resident": "auto",
    "vision": "dynamic",
    "spec": 16,
    "max-running": 1,
    "ram-reserve-mib": 6144,
    "checkpoint-pool-mib": 1024,
    "vram-reserve-mib": 300
  }],
  "server": { "host": "127.0.0.1", "port": 8080, "max-loaded-models": 1 }
}
```

Leave the GPU idle before loading. The 300 MiB VRAM reserve is a starting value for this pack, not a fit guarantee:
Windows desktop applications may use the remaining memory. If the server cannot load, first close GPU-heavy applications,
then reduce context or choose a smaller pack. Keep one running slot for this memory budget.

Keep a generated API key in a private file outside the repository. Replace the path placeholder below with that file
(the first line holds the key). The key stays out of the server's command line and JSON configuration:

```powershell
.\bin\basalt.exe config check basalt_glimmer.json
.\bin\basalt.exe serve --config basalt_glimmer.json --api-key-file "<private-key-file>"
```

In a second PowerShell terminal, set the key for the client process and check the alias the server advertises:

```powershell
$env:BASALT_LOCAL_API_KEY = (Get-Content -LiteralPath "<private-key-file>" -TotalCount 1)
(Invoke-RestMethod -Uri "http://127.0.0.1:8080/v1/models" -Headers @{Authorization="Bearer $env:BASALT_LOCAL_API_KEY"}).data | Select-Object id, context_length
```

For an agent such as [Hermes Agent](https://github.com/NousResearch/hermes-agent/blob/main/apps/docs/content/en/integrations/providers.md), merge a named custom provider into its existing `config.yaml`:

```yaml
providers:
  local-basalt:
    name: Local Basalt
    base_url: http://127.0.0.1:8080/v1
    key_env: BASALT_LOCAL_API_KEY
    transport: chat_completions
    default_model: muse-glimmer-1.5-30b
    context_length: 131072
    models:
      muse-glimmer-1.5-30b:
        context_length: 131072
```

From the terminal with the key set, use `hermes model` to select Local Basalt and the advertised model alias.
Keep the agent's total context length equal to the server's configured (or lower effective) limit, including output
and tool messages; do not set it to the model's theoretical maximum. Do not commit the key or expose the local server
on a public interface. Use the [community preset](../community.md) to share comparable throughput numbers rather than
quoting tokens per second from a short chat.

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

Like the first, with `"max-context": 65536`, `"kv": "nvfp4"` and `"vram-reserve-mib": 1024`.

Several models: [models and the router](models.md). `"relaxed-drafting": 0.5` in an entry trades exactness under sampling for speed
([precision](../precision/qwen38-flash-next.md#relaxed-drafting)).
