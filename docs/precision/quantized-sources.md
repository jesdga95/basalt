# Packs from quantized checkpoints

`convert.py --source` reads a GPTQ, AWQ or MLX checkpoint back to BF16 before converting it ([model file](../model-file.md#any-source-recognised-by-itself)).

- **What is read:** each matrix exactly as the format defines it: `(q - zero) * scale` for GPTQ and AWQ, `q * scale + bias` for MLX,
  in float32, then rounded once to BF16. The other tensors are kept; FP16 ones are rounded to BF16, since the checkpoint path reads
  BF16 and F32.
- **What it costs:** the pack quantizes those values a second time into its own formats (NVFP4, Q6_K, Q8_0). The error is the
  source quantizer's plus the pack's; it is never below the source's. No KLD is quoted here: it depends on the source checkpoint.
- **Checked:** the readers against packers written the way AutoGPTQ, AutoAWQ and mlx pack (bit for bit), and a whole conversion: a
  GPTQ copy of the tiny qwen35 checkpoint whose values are exact in 8 bits gives a pack identical to the BF16 checkpoint's
  (`tools/convert/test_source_formats.py`).
