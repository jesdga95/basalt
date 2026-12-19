# Muse-Glimmer-1.5-30B

A dense model with interleaved sliding-window and global NoPE attention layers. Runs with `basalt serve PACK`.

## Architecture

The `muse_glimmer` architecture has 52 layers (39 sliding-window attention layers with a 2,048-position window and interleaved RoPE at theta 500,000, and 13 global NoPE layers), 32 query heads, 2 KV heads, head width 128, separate attention gates, sandwich post-norms (`1e-8` epsilon), weightless embedding normalization, and final logit scaling (`0.1961161345`) with softcapping (`20.0`). It runs on Basalt's shared dense stack (`src/dense`).

## Pack

Built from a Muse-Glimmer-1.5-30B NVFP4 GGUF and optional DFlash 2 block drafter GGUF with `tools/convert/convert.py`:

- Attention, gate and FFN projections: NVFP4 blocks converted to `NVFP4_PLANES` bit for bit with their tensor scales.
- Output head: `NVFP4_PLANES`, rows padded to a 128-row multiple.
- Token embedding: BF16, kept in page-locked RAM.
- Norms: F32.
- Optional DFlash 2 block drafter (block size 16): `dflash.*` tensors in `NVFP4_PLANES`, BF16 dynamic-conv projections and selector codebooks, and F32 norms.

## Memory and KV cache

- `--max-context`: up to 262,144 positions.
- `--kv fp16` or `--kv int8`: sliding-window layers keep fixed rings per slot, and the 13 global layers draw from the elastic KV pool (`6.7 KiB` per position in `int8`, `13 KiB` in `fp16`).
- `--max-running`: up to 64 concurrent slots on one GPU.

## Drafting

When a DFlash 2 block drafter is embedded in the pack, `--spec` defaults to `16` (`0` disables drafting).

## Dialect

Muse-Glimmer uses recipient-routed message blocks (`<|start|>assistant to=self|commentary|user|<tool><|message|>...<|eom|>` / `<|eot|>`) and ATEM tool-call tags (`<atem:function_calls>`), handled by `serve/models/muse_glimmer.py`.
