# Qwen3.6-35B-A3B pack

`Qwen3.6-35B-A3B-NVFP4.basalt` (21.1 GiB) is built directly from the official BF16 safetensors checkpoint ([Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), revision `345d467b`):

```sh
hf download Qwen/Qwen3.6-35B-A3B --revision 345d467b --local-dir qwen36
python3 tools/convert/convert.py --checkpoint qwen36 --out Qwen3.6-35B-A3B-NVFP4.basalt --name "Qwen3.6-35B-A3B NVFP4"
```

`convert.py` detects `model_type == "qwen3_5_moe"` and runs `tools/convert/checkpoint_qwen35moe.py`, which rounds the 256 routed experts per layer to 4-bit NVFP4 on the GPU and packs the dense projections, MTP drafter, tokenizer, chat template, and vision tower into one v2 `.basalt` file.
