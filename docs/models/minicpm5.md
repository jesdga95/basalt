# MiniCPM5-15B-A2.5B

The native adapter runs text inference on one Blackwell GPU with one session and an FP16 KV cache by default. It uses Basalt's expert tier to share work between GPU and CPU. Prefill processes up to 64 tokens at a time and groups rows by routed expert. Decode defaults to one token per pass. Start with an 8192-token context on an 8 GiB card.

Use [`--gpu-plan`](../configuration/gpus.md#what-fits-the-plans-memory-section) to estimate the largest context for FP16 and INT8 KV.
The loader reserves the full requested context, including five additional KV layers when DSpark is active.
The GPU holds as many routed experts as fit beside that context. RAM holds the remaining experts when space permits. A shorter context can therefore reduce RAM use while GPU memory stays nearly full. The server reports weight placement and KV separately. Neither line measures process memory.
The plan assumes the host can pin the lookup tables. If pinning fails, the loader checks the context again with those tables in VRAM.

## Convert a compressed-tensors NVFP4 checkpoint

Use a complete checkpoint directory with its safetensors index, all shards, config, tokenizer files and chat template.

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-NVFP4 --out MiniCPM5.basalt
```

Layer 0 has a dense SwiGLU. Layers 1 through 27 each have 160 routed experts and one shared expert. The pack preserves the per-head query and gate order. Routed experts retain their FP4 codes and group scales, with a reciprocal FP32 multiplier per projection. Input activation scales are validated and excluded from the weights.

## Optional DSpark drafter

To include the OpenBMB MiniCPM5-15B-A2.5B-DSpark checkpoint, point `--drafter` at the directory containing its `config.json` and BF16 `model.safetensors`.

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-NVFP4 --drafter MiniCPM5-DSpark --out MiniCPM5-DSpark.basalt
```

Use the resulting pack and pass `--spec 8` to the engine or server. DSpark shares the target embeddings and output head and proposes up to seven tokens. The target verifies those tokens in one causal pass. The server chooses how many proposals to verify from the predicted acceptance probabilities. Set `--suffix-draft 0` to disable prompt lookup for a drafter-only measurement.

The server stops the Markov chain once its window policy rules out the next proposal. Direct CLI generation uses a fixed window and computes all proposals. With DSpark active, the embedding and Markov input tables use about 574 MiB of page-locked host memory to leave VRAM for experts.

With `--spec 0` or `--spec 1` the engine skips the drafter weights and its five KV layers. A pack without DSpark can still verify prompt lookup proposals with `--spec 2` through `--spec 8`.

### Benchmark fixtures

`basalt-bench` selects `data/bench/minicpm5` automatically. Omit `--fixtures` to use the standard prompts.
Each prompt includes one BOS token and the assistant header with thinking disabled. The 40,000-character prefill
document encodes to 15,459 tokens at the default prefill depth.

### Decode and memory measurement

The measurements below used a separate local fixture without the initial BOS token. Use fresh measurements
with the standard fixtures for comparisons.

On 2026-12-17, an RTX 5060 Laptop (8 GiB, 50 W limit) ran the NVFP4 DSpark pack with an 8192-token FP16 context, 13 CPU workers, automatic expert placement, and prompt lookup disabled. The `conv` fixture was run in ABBA order (`--spec 0`, `8`, `8`, `0`) for each seed. These are single-request server-path decode results, in tokens/s:

| Seed | `--spec 0` | `--spec 8` |
| --- | --- | --- |
| 42 | 77.8, 77.1 | 82.4, 89.0 |
| 43 | 76.3, 76.4 | 97.7, 83.8 |
| 44 | 75.6, 75.4 | 89.9, 87.2 |

The arithmetic means are 76.4 and 88.3 tokens/s, a 15.6% gain for this fixture. The range with DSpark was 82.4–97.7 tokens/s; acceptance and generated lengths varied, and adaptive placement can change sampled output even with the same seed. These measurements do not establish a gain across other prompts. Automatic placement allocated 2800 expert slots without DSpark and 2604 with it.

Before the change to GPU expert homes, separate runs of the same fixture and settings, sampled approximately every 0.5 seconds, recorded the following maximum process memory values. RSS was read from `ps` and GPU process memory from `nvidia-smi`. These are sampled maxima across startup and generation, not guaranteed instantaneous peaks; RSS can include resident file-backed pages and is not total system RAM use. They are not from the twelve speed runs above.

| Mode | Process RSS | Process VRAM |
| --- | ---: | ---: |
| `--spec 0` | 7641 MiB (7.46 GiB) | 7442 MiB (7.27 GiB) |
| `--spec 8` | 8215 MiB (8.02 GiB) | 7416 MiB (7.24 GiB) |

The engine reported 7335 MiB for its RAM expert allocation; this is a component, not additional to process RSS. The VRAM totals reflect automatic placement, so their difference is not the drafter's isolated memory cost.

The speed runs used the local optimized engine from revision `0c5543c066a61fa8f1d63fb5ce89c9f92bfc6161` (the engine identifies its build as `3daf98dacc-dirty`). Engine SHA-256: `32406e3a0d9e384d54de3e817c7c2dde4b4ef9103b90bfcf2c8fefaa696dcb00`; pack SHA-256: `70bf53f364ce3df25ccedb462f5446ab0d9745ee659bbc2890a1f1f08e19d354`; fixture SHA-256: `428a3d845ad9c1ca737039b4aac3e84a92318d41866072e06028fc0f168a64e7`. Local raw JSON, logs, and memory samples are in `build/cpm5-speed/auto-precision/`.

```sh
bin/basalt-bench --engine build/cpm5-speed/chain/opt --model build/cpm5-dspark.basalt \
    --fixtures build/cpm5-speed/fixtures --seed SEED -t conv -o json --no-windows \
    -- --max-context 8192 --spec SPEC --suffix-draft 0 --pool-workers 13
```

### INT8 at 128K

Set `--max-context` in tokens (up to 524288, subject to VRAM) and choose `--kv fp16` or experimental `--kv int8`. The engine allocates the entire cache at startup. The console shows its size on the GPU alongside expert placement and draft acceptance. See [cache precision](../precision/minicpm5.md).

With the full expert set in RAM, one cold run on the same RTX 5060 Laptop (50 W reported by basalt-bench) used the same pack and fixture with automatic placement. The 131072-token limit reserved 2178 MiB of KV, leaving 1428 expert slots. The short prompt did not fill the context.

```sh
bin/basalt-bench --engine bin/basalt --model build/cpm5-dspark.basalt \
    --fixtures build/cpm5-speed/fixtures --seed 42 -t conv -o json --no-windows \
    -- --kv int8 --max-context 131072 --spec 8 --suffix-draft 0 --pool-workers 13
```

Decode produced 1200 tokens in 16.467 s (72.9 tokens/s). The target accepted 638 of 953 drafts (66.9%), giving 562 passes (34.1 passes/s, 29.3 ms/pass). Sampled process maxima at roughly 0.5 s intervals were 8215 MiB RSS and 7420 MiB VRAM. The change in expert placement precludes a precision-only speed comparison. Local output is in `build/cpm5-speed/int8-128k-dspark/` (engine `0c5543c066-dirty`, SHA-256 `b2e81cb9faf672a8afc06649139689c876bfd056a1c3dbe6591a16bb50dec7b7`).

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

Set `enable_thinking` to `true` and allow more output tokens for reasoning. The server uses the chat template in the pack. Tool calls use the template’s XML format. Streamed replies emit each call once its arguments are complete. String arguments preserve literal `]]>` by splitting the value across adjacent CDATA sections. Vision is unsupported.

## Check session replay

A seed fixes the sampler draws. Adaptive expert placement can still change which experts run on the CPU or GPU, where rounding differs. For identity checks, pin the same expert counts and freeze placement across runs.

With testing enabled, build the `minicpm5_checkpoint_round_trip` target and supply the pack to CTest. Replace `build` with your CMake build directory.

```sh
BASALT_MINICPM5_PACK="$PWD/MiniCPM5.basalt" ctest --test-dir build -R '^minicpm5_checkpoint_round_trip$' --output-on-failure
```

The test runs FP16 and INT8, freezes expert placement and checks exact logit equality across split prompts and KV save, overwrite and restore. It also checks greedy selection, log probabilities, token masks, logit bias and invalid positions. It compares every row of an eight-token window with individual decode calls. With a DSpark pack it also checks early stopping against the full proposal and repeats the proposal after a cache restore. It skips without a pack or GPU. Replay checks consistency within Basalt.

## Compare against the original NVFP4 checkpoint

Use PyTorch with CUDA, NumPy and safetensors. Supply the checkpoint used to create the pack. The diagnostic reads the original tensors independently of the converter and saves raw FP32 logits and engine logs in the output directory.

```sh
python3 tests/models/minicpm5/forward_parity.py --pack MiniCPM5.basalt \
    --nvfp4 MiniCPM5-NVFP4 --out build/minicpm5-parity --tiers 100 50 16
```

Omit `--tiers` for automatic sizing. Each run freezes placement and feeds the same 50 tokens from a two-turn conversation. The report compares all rows and separately reports the seven rows that predict answer tokens and turn endings. PPL uses the 49 known next tokens, including chat markup.

- `direct` divides by the original weight scale in FP64 and runs projections in FP32.
- `reciprocal` uses an FP32 reciprocal to isolate scale rounding.
- `rounded` also rounds residuals and dense inputs to BF16, and KV and routed expert inputs to FP16. It approximates GPU arithmetic and leaves out CPU Q8 activation quantization.

The diagnostic reports numerical differences without a pass threshold. The full quality suite is a separate evaluation.
