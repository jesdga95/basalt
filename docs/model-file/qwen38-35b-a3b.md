# Qwen3.8-35B-A3B pack

`Qwen3.8-35B-A3B-Distill-NVFP4.basalt` (~21.1 GiB) is built directly from a `qwen3_5_moe` BF16 safetensors checkpoint:

```sh
python3 tools/convert/convert.py --checkpoint CHECKPOINT_DIR --out Qwen3.8-35B-A3B-Distill-NVFP4.basalt
```

`convert.py` detects `model_type == "qwen3_5_moe"` and runs `tools/convert/checkpoint_qwen35moe.py`, which rounds the 256 routed experts per layer to 4-bit NVFP4 on the GPU and packs the dense projections, MTP drafter, tokenizer, chat template, and vision tower into one v2 `.basalt` file.
