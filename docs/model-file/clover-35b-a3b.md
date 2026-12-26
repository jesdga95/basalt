# Clover-35B-A3B-Preview pack

Built from the BF16 safetensors checkpoint ([Diffuspace/Clover-35B-A3B-Preview](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview)):

```sh
hf download Diffuspace/Clover-35B-A3B-Preview --local-dir clover
python3 tools/convert/convert.py --checkpoint clover --out Clover-35B-A3B-Preview-NVFP4.basalt --name "Clover-35B-A3B-Preview NVFP4"
```

`convert.py` detects `model_type == "clover_moe"` and runs `tools/convert/checkpoint_clovermoe.py`: the `qwen35moe` pack of [Qwen3.6-35B-A3B](qwen36-35b-a3b.md), without a vision tower or an MTP layer.

The draft pass's tensors come from the checkpoint's two `bd_gdn_*.safetensors` files. Without those files the pack is still built, and decodes plainly.

| Tensor (`blk.N.`, gated delta-net layers) | Type, shape | Use |
| --- | --- | --- |
| `ssm_bd_conv_right.weight` | F32 [8192][3] | the convolution over the three rows to the right |
| `ssm_bd_logit_scale` | F32 [32] | per value head, the scale of the block's key scores |
| `ssm_bd_history_bias`, `ssm_bd_history_c` | F32 [32] | the committed state's score: bias + c log(rows / 32) |

Value heads are in the pack's order (value head h meets key head h mod 16). Two metadata keys go with them: `qwen35.block_draft.mask_token_id`, and `qwen35.block_draft.coreset_top_p` (0: the block's experts are not reduced).

The checkpoint's `generation_config.json` turns sampling off, so the pack's default temperature is 0. Its presence penalty (0.9) and repetition penalty (1.05) are not in the pack: a request sets them.
