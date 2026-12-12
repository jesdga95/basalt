# Nanbeige4.3-33B

BOSS Zhipin's **Nanbeige4.3-33B** ([Hugging Face](https://huggingface.co/Nanbeige/Nanbeige4.3-33B), Apache-2.0): a dense
`LlamaForCausalLM` in the plain-llama family — Chinese/English, a ChatML template with a `<think>` block and XML or JSON
tool calls. The pack Basalt runs is the Heretic abliteration of it, quantized to NVFP4
([sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4](https://huggingface.co/sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4)).
Runs with the same command as any model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

`Nanbeige4.3-33B-Heretic-NVFP4.basalt` (`19.47 GiB`), built from the checkpoint directory with the same converter as the
other NVFP4 models:

```sh
hf download sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4 --local-dir ./Nanbeige4.3-33B-Heretic-NVFP4
python3 tools/convert/convert.py \
  --checkpoint ./Nanbeige4.3-33B-Heretic-NVFP4 \
  --out models/Nanbeige4.3-33B-Heretic-NVFP4.basalt \
  --workers 16
```

What the conversion moves (836 tensors, verified against the checkpoint):

- Attention and MLP projections: the checkpoint's NVFP4 codes and their per-group scales, moved bit for bit as
  `NVFP4_PLANES` (`type 45`) with each matrix's fp32 tensor scale (`1 / weight_global_scale`).
- Output head: the checkpoint's BF16 `lm_head` as FP8 rows (`F8_E4M3`, `type 44`) with an fp32 scale per row (`output.scale`).
- Token embedding: BF16, kept in page-locked RAM (`2.23 GiB`); everything else sits on the main card (`~17.2 GiB`).
- Norms: `F32` exactly as the checkpoint stores them. A plain llama's `LlamaRMSNorm` multiplies by its weight, so the
  qwen35 family's `1 + w` offset fold does not apply and is not applied. The checkpoint carries no q/k norm tensors
  and the adapter reads none: the attention kernel takes its null-norm path rather than normalizing q and k.
- Tokenizer: the checkpoint's Metaspace vocabulary (`▁` space mark, byte fallback), pre-tokenizer `llama`,
  `166912` entries (ids `166110`-`166911` are unused `[PADn]` padding).

## Architecture

The `llama` architecture (code in `src/models/llama/`): 52 layers, every one a standard grouped-query attention layer
(56 query heads to 8 key/value heads, `128`-wide, no gate half) with a dense SwiGLU FFN (`22016`), full rotary on all
`128` dimensions (RoPE theta `1.2e8`), `7168` wide, `166912` vocabulary, native context `524288`. It runs on Basalt's
shared dense stack (`src/dense`), the same stack Qwen3.8-27B runs, with the Qwen3.5 family's gated heads, GDN layers and
M-RoPE turned off. Plain llama has no q/k norm, no attention gate, no routed experts, no vision tower and no MTP layer.

**Chat, tools and thinking:** the pack's ChatML template (`<|im_start|>`/`<|im_end|>`, a `<think>` reasoning block, XML
`<tool_call>` tool calls with a JSON variant, `<tool_response>` results) is the Qwen family's at the text level; the
adapter takes the Qwen forms for tokens and tool calls and the `<think>`/`</think>` reply form.

## Memory

- **Context (`--max-context`):** default `8,192`, up to the model's `524,288`; past it with `--rope-scaling yarn
  --rope-scale F` ([configuration](../configuration/index.md#context-and-kv-cache)).
- **KV cache per position (`--kv`):** `52` attention layers × `8` key/value heads × `128` × K and V: `fp16` (the default)
  `208 KiB`, `int8` `104 KiB` per position. The whole `524,288` context is therefore `~104 GiB` in `fp16` and `~52 GiB`
  in `int8`; on a `32 GB` card the start refuses a context whose cache plus the `~17.2 GiB` of weights does not fit and
  names the free memory (`--kv int8` fits roughly `100K` positions, `--kv fp16` roughly half that).
- **K/V streaming:** `--kv-resident N` keeps each attention layer's first `N` positions on the card and the rest in
  page-locked RAM, so a context that does not fit still starts; every decoded token then reads the positions in RAM over
  the bus.
- **Slots:** one request runs at a time unless `--max-running N` asks for more; served slots back their cells from the
  model's KV pool while it holds a conversation.

Example `basalt_config.json` for one `32 GB` Blackwell card:

```json
{
  "version": 2,
  "models": [{ "model": "Nanbeige4.3-33B-Heretic-NVFP4.basalt", "gpu": "0", "max-context": 65536, "kv": "int8" }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

Start it with `bin/basalt serve --config basalt_config.json`.

## Limits

- **`--kv` is `fp16` or `int8` only.** The `nvfp4` and `k8v5` caches need `256`-wide heads (the gate kernels read
  `256`); plain llama's heads are `128`, and the start refuses either with that reason.
- **One card.** A second card has nothing to take: `gpu-mode peer` and `split` are refused (the model runs the dense
  stack's single-card path).
- **No drafter yet.** The published pack carries no MTP or DFlash layers, so `--spec` is off by default; the adapter's
  drafter detection is in place, and a pack converted with them drafts as soon as Basalt reads its weights.
  `--suffix-draft N` (prompt lookup) needs no pack support.
- **Text only:** no vision encoder, so `--vision` has nothing to run.

## References

- The model: [Nanbeige/Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B); the Heretic abliteration and
  NVFP4 quantization: [sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4](https://huggingface.co/sakamakismile/Nanbeige4.3-33B-Heretic-NVFP4).
- The pack's chat template ships beside the checkpoint (`chat_template.jinja`); the conversion reproduces it in the pack
  (`tokenizer/chat_template.jinja`).
- Quality against BF16 (KLD, top-1) and speed: [precision](../precision/llama.md), once measured.