# Ornith-1.5 packs

`Ornith-1.5-122B-NVFP4.basalt` (69.0 GiB) and `Ornith-1.5-35B-A3B-NVFP4.basalt` (20.7 GiB) are built from Ornith's NVFP4
checkpoints ([122B](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4),
[35B-A3B](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4), MIT) with the same command:

```sh
hf download ornith-ai/Ornith-1.5-122B-NVFP4 --local-dir ornith-122b
python3 tools/convert/convert.py --checkpoint ornith-122b --out Ornith-1.5-122B-NVFP4.basalt
```

The architecture is `qwen35moe` and the sections are the [Qwen3.6-35B-A3B pack](qwen36-35b-a3b.md)'s, but the checkpoint
stores its routed experts one by one and already in NVFP4. `convert.py` sees that in the shard index and reads it with
`tools/convert/checkpoint_ornith.py`:

- the routed experts keep the checkpoint's NVFP4 codes and scales, with each matrix's tensor scale in the blob's tail;
- the next-token block's BF16 experts are rounded once to NVFP4;
- the FP8 projections and the output head's NVFP4 stay as stored, and the next-token block's BF16 projections become Q8_0;
- the GDN's value heads (64 for the 122B, 32 for the 35B-A3B) come from the config;
- the pack is named by the model card's title (`--name` overrides it).

Running it: [Ornith-1.5-122B](../models/ornith-1.5-122b.md).
