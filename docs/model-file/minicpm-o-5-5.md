# MiniCPM-o 5.5 experimental text conversion

The converter reads the language model from the [OpenBMB MiniCPM-o 5.5 BF16 checkpoint](https://huggingface.co/openbmb/MiniCPM-o-5_5/tree/22e33b1e4e59ae15bf1ea925605e6c79917dfd32).
The checkpoint directory must contain the sharded safetensors, config, tokenizer files and chat template. The converter checks the start, stop and padding IDs against the model config.
Use `--no-vision` to explicitly omit **all** media components, including audio input and speech output.

```sh
python3 tools/convert/convert.py --checkpoint MINICPMO55_BF16_DIR --no-vision --out MiniCPM-o-5.5-text.basalt
```

This path targets the `qwen35moe` pack layout. It maps the `llm.` tensors to the existing hybrid attention and MoE layers, rounds the fused experts to NVFP4 and stores the output head as FP8 rows. The configuration declares a next-token prediction layer, but the [published index](https://huggingface.co/openbmb/MiniCPM-o-5_5/blob/22e33b1e4e59ae15bf1ea925605e6c79917dfd32/model.safetensors.index.json) has no drafter weights. The converter records zero prediction layers and rejects unexpected tensors, including a new or partial drafter.

The engine needs [a build](../building.md#building-only-some-models) with `-DBASALT_MODELS=qwen35moe`. The default build omits that adapter.

## Limits and validation

- The input must be BF16. GGUF, AWQ, GPTQ and INT4 releases need separate readers.
- Synthetic tests cover conversion and pack integrity. Generation quality, chat formatting and tool calls still need validation with an official Basalt pack.
- The current runtime places all routed experts on one GPU. The 40 layers with 256 experts each require about 16.88 GiB for those weights alone, before the dense weights, cache and workspace.
- Vision requires the MiniCPM vision encoder and resampler. Audio input, speech output and duplex streaming require separate runtime support. See [the feature request](https://github.com/jesdga95/basalt/issues/5354).

Run the model-free checks with `python3 -m pytest tools/convert/test_checkpoint_minicpmo.py`.
