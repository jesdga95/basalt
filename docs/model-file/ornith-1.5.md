# Ornith-1.5 pack

`Ornith-1.5-35B-A3B-NVFP4.basalt` (20.7 GiB) is built from Ornith's NVFP4 checkpoint ([ornith-ai/Ornith-1.5-35B-A3B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4), MIT, revision `94e431d9`):

```sh
hf download ornith-ai/Ornith-1.5-35B-A3B-NVFP4 --revision 94e431d9 --local-dir ornith-35b
python3 tools/convert/convert.py --checkpoint ornith-35b --out Ornith-1.5-35B-A3B-NVFP4.basalt
```

The model is the `qwen35moe` architecture at Qwen3.6-35B-A3B's geometry, but its checkpoint stores the routed experts one by one
instead of fused. `convert.py` sees `model_type == "qwen3_5_moe"` with per-expert tensors in the model's layers and runs
`tools/convert/checkpoint_ornith.py`:

- the routed experts keep the checkpoint's NVFP4 codes and scales, with each matrix's tensor scale in the blob's tail;
- the next-token block's BF16 experts are rounded to NVFP4 on the GPU, as the Qwen3.6-35B-A3B pack's are;
- the layers' FP8 projections, the shared expert's and the output head's NVFP4 stay as the checkpoint stores them; the
  next-token block's BF16 projections are rounded to Q8_0; the tokenizer, the chat template and the vision tower go in as
  for the Qwen3.6-35B-A3B pack;
- the pack's `general.name` is the model card's title, `Ornith-1.5-35B-A3B` (`--name` overrides it); the model registry
  identifies a pack by its shape, so a community row records it as Qwen3.6-35B-A3B.

It runs as any `qwen35moe` pack: `basalt serve Ornith-1.5-35B-A3B-NVFP4.basalt` ([guide](../models/ornith-1.5-35b-a3b.md)).
