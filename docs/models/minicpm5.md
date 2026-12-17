# MiniCPM5-15B-A2.5B

The native adapter runs text inference on one Blackwell GPU with one session and an FP16 KV cache. It uses Basalt's expert tier to share work between GPU and CPU. Prefill processes up to 64 tokens at a time and groups rows by routed expert. Decode processes one token at a time. Start with an 8192-token context on an 8 GiB card.

## Convert a compressed-tensors NVFP4 checkpoint

Use a complete checkpoint directory with its safetensors index, all shards, config, tokenizer files and chat template.

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-NVFP4 --out MiniCPM5.basalt
```

Layer 0 has a dense SwiGLU. Layers 1 through 27 each have 160 routed experts and one shared expert. The pack preserves the per-head query and gate order. Routed experts retain their FP4 codes and group scales, with a reciprocal FP32 multiplier per projection. Input activation scales are validated and excluded from the weights.

## Run text chat

From the repository root, with a build that includes `minicpm5`, run the local server.

```sh
python3 -m serve.server --model MiniCPM5.basalt --engine-bin bin/basalt \
    --alias minicpm5 --host 127.0.0.1 --port 18957 --max-context 8192
```

Send a request to the OpenAI-compatible endpoint.

```sh
curl -sS http://127.0.0.1:18957/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"minicpm5","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"enable_thinking":false,"max_tokens":32}'
```

Set `enable_thinking` to `true` and allow more output tokens for reasoning. The server uses the chat template in the pack. Tool calling, vision and speculative decoding are unsupported.

## Check session replay

With testing enabled, build the `minicpm5_checkpoint_round_trip` target and supply the pack to CTest. Replace `build` with your CMake build directory.

```sh
BASALT_MINICPM5_PACK="$PWD/MiniCPM5.basalt" ctest --test-dir build -R '^minicpm5_checkpoint_round_trip$' --output-on-failure
```

The test freezes expert placement and checks exact logit equality across split prompts and KV save, overwrite and restore. It also checks greedy selection, log probabilities, token masks, logit bias and invalid positions. It skips without a pack or GPU. Replay checks consistency within Basalt. Independent reference comparisons and quality benchmarks are still pending.
