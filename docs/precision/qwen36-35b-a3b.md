# Qwen3.6-35B-A3B precision

What the `qwen35moe` stack computes in, where it rounds, and what that costs against the BF16 model.
Method: the [quality suite](quality-suite.md).

## Weights

The pack (`Qwen3.6-35B-A3B-NVFP4.basalt`, [model file](../model-file/qwen36-35b-a3b.md)):

| Tensors | Stored as | Notes |
| --- | --- | --- |
| Routed experts (gate, up, down) | NVFP4 (E2M1, UE4M3 per 16, FP32 per tensor) | Rounded from BF16 on the GPU by the converter; resident in VRAM |
| Attention, GDN, shared-expert projections | Q8_0 / NVFP4 | Dense projections stored in fast decode layout |
| Output head | F8_E4M3 rows | Rounded once from BF16 |
| Norms, router gates, GDN conv | F32 / BF16 | Kept in float |
| Token embedding | BF16 | Page-locked RAM |
| MTP drafter | Q8_0 / NVFP4 | Drafting only: cannot change output |

## Where each stage rounds

- **Routed experts:** Activations are quantized to INT8 per row for the NVFP4 routed-expert FFN kernels (`gate_up` and `down`) in both decode and prefill; accumulation is FP32. Kernel parity (`moe_ffn_parity`) against a double-precision CPU reference matches within `4.3e-5` max abs error on `gate_up` and `down`.
- **GDN and attention:** Shared with [Qwen3.8-27B](qwen38-27b.md#where-each-stage-rounds). Supports `--kv fp16` (default), `--kv int8`, and `--kv nvfp4`.
- **Drafting:** Greedy output with `--spec` enabled is bitwise identical to plain decoding.

