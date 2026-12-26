# MiniCPM5-15B-A2.5B

The native adapter runs text inference on one Blackwell GPU with one session and an FP16 KV cache by default. It uses Basalt's expert tier to share work between GPU and CPU. Prefill processes up to 64 tokens at a time and groups rows by routed expert. Decode defaults to one token per pass. Start with an 8192-token context on an 8 GiB card.

## Pack

Download the [combined NVFP4 target and DSpark pack](https://huggingface.co/ai-inspire/MiniCPM5-15B-A2.5B-Basalt/resolve/main/MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt) from [Hugging Face](https://huggingface.co/ai-inspire/MiniCPM5-15B-A2.5B-Basalt/tree/main):

```sh
hf download ai-inspire/MiniCPM5-15B-A2.5B-Basalt MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt --local-dir .
```

The file is 11,156,270,288 bytes (10.39 GiB). SHA256: `70bf53f364ce3df25ccedb462f5446ab0d9745ee659bbc2890a1f1f08e19d354`. MiniCPM5 support is experimental until [PR #3129](https://github.com/jesdga95/basalt/pull/3129) is merged.

To build a target-only pack locally, use a complete checkpoint directory with its safetensors index, all shards, config, tokenizer files and chat template.

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-NVFP4 --out MiniCPM5.basalt
```

## Architecture

Layer 0 has a dense SwiGLU. Layers 1 through 27 each have 160 routed experts and one shared expert. The pack preserves the per-head query and gate order. Routed experts retain their FP4 codes and group scales, with a reciprocal FP32 multiplier per projection. Input activation scales are validated and excluded from the weights.

## Memory

Use [`--gpu-plan`](../configuration/gpus.md#what-fits-the-plans-memory-section) to estimate the largest context for FP16 and INT8 KV.
The loader reserves the full requested context, including five additional KV layers when DSpark is active.
The GPU holds as many routed experts as fit beside that context, with a minimum of one per routed layer. An explicit `--expert-cache` is divided across the 27 routed layers. RAM holds the remaining experts when space permits. A shorter context can therefore reduce RAM use while GPU memory stays nearly full. The server reports weight placement and KV separately. Neither line measures process memory.
The plan assumes the host can pin the lookup tables. If pinning fails, the loader checks the context again with those tables in VRAM.

Set `--max-context` in tokens (up to 524288, subject to VRAM) and choose `--kv fp16` or experimental `--kv int8`. The engine allocates the entire cache at startup. See [cache precision](../precision/minicpm5.md).

## Drafting

The downloaded pack already includes DSpark. To build it locally with the OpenBMB MiniCPM5-15B-A2.5B-DSpark checkpoint, point `--drafter` at the directory containing its `config.json` and BF16 `model.safetensors`.

```sh
python3 tools/convert/convert.py --checkpoint MiniCPM5-NVFP4 --drafter MiniCPM5-DSpark --out MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt
```

To enable drafting, pass `--spec 8` to the engine or server. DSpark shares the target embeddings and output head and proposes up to seven tokens. The target verifies those tokens in one causal pass. The server chooses how many proposals to verify from the predicted acceptance probabilities. Set `--suffix-draft 0` to disable prompt lookup for a drafter-only measurement.

The server stops the Markov chain once its window policy rules out the next proposal. Direct CLI generation uses a fixed window and computes all proposals. With DSpark active, the embedding and Markov input tables use about 574 MiB of page-locked host memory to leave VRAM for experts.

With `--spec 0` or `--spec 1` the engine skips the drafter weights and its five KV layers. A pack without DSpark can still verify prompt lookup proposals with `--spec 2` through `--spec 8`.

## Chat

From the repository root, with a build that includes `minicpm5`, run the local server.

```sh
python3 -m serve.server --model MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt --engine-bin bin/basalt \
    --alias minicpm5 --host 127.0.0.1 --port 18957 --max-context 8192
```

Send a request to the OpenAI-compatible endpoint.

```sh
curl -sS http://127.0.0.1:18957/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"minicpm5","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"enable_thinking":false,"max_tokens":32}'
```

Set `enable_thinking` to `true` and allow more output tokens for reasoning. The server uses the chat template in the pack. Tool calls use the template’s XML format. Streamed replies emit each call once its arguments are complete. For nullable strings, bare `null` denotes JSON null and `<![CDATA[null]]>` denotes the string `"null"`. String arguments preserve literal `]]>` by splitting the value across adjacent CDATA sections. Vision is unsupported.

## Speed

`basalt-bench` selects `data/bench/minicpm5` automatically. Omit `--fixtures` to use the standard prompts.
Each prompt includes one BOS token and the assistant header with thinking disabled. The 40,000-character prefill
document encodes to 15,459 tokens at the default prefill depth.

### Decode and host memory

One RTX 5060 (8 GB, 145 W) and a Xeon E5-2690 v4, Linux, CUDA 13.1, revision `19552b69c4`, with the combined
NVFP4 pack above. Each row gives the mean of four cold engine starts with `basalt-bench -t conv,prose --spec 8`,
INT8 KV and automatic expert placement. The engine used five CPU workers. Neither context needed experts on disk.

| Allocated context | GPU / RAM experts per layer at load | Peak RSS | Fixture | tok/s | ms/window | passes/s |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 32,768 | 87 / 73 | 4.28 GiB | Conversation | 100.7 | 20.18 | 49.58 |
| 32,768 | 87 / 73 | 4.28 GiB | Prose | 102.1 | 18.02 | 55.55 |
| 131,072 | 51 / 109 | 5.88 GiB | Conversation | 73.1 | 24.60 | 40.72 |
| 131,072 | 51 / 109 | 5.88 GiB | Prose | 78.0 | 20.86 | 47.95 |

The short prompts leave most of the allocated context empty. Peak RSS is the largest process resident set across
the four runs of both fixtures at that context. The host allowed swap and the engine reported zero swapped bytes
in every sample. These measurements do not establish a minimum system RAM requirement.

### KV formats at fixed placement

On the same RTX 5060 at 145 W, each series used four cold starts in FP16, INT8, INT8, FP16 order on the same build.
The engine held 64 experts per layer on the GPU and 96 in RAM with six CPU workers. Freezing placement prevents
promotions of frequently used experts, so these rates apply only to the fixed split.

```sh
basalt-bench --model MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt -t conv,prose -p 16384 --spec 0 -- \
    --max-context 32768 --kv fp16 --diag-tier-vram 64 --diag-tier-ram 160 --diag-tier-frozen --pool-workers 6
```

Rates in tok/s, in run order. The prompt read measured 15,488 tokens including the chat template, with no reuse.

| Drafter | Conversation | Prose | Prompt read |
| --- | --- | --- | --- |
| Off (`--spec 0`) | 44.7, 44.6, 45.2, 46.4 | 45.4, 45.4, 45.5, 46.1 | 139, 136, 136, 140 |
| DSpark (`--spec 8`) | 49.7, 51.3, 52.2, 48.1 | 49.3, 46.7, 49.1, 49.2 | 140, 136, 137, 139 |

Draft length varied even within one KV format. On the two FP16 conversation runs with DSpark, the engine
averaged 1.89 and 1.47 tokens per pass. See [KV precision](../precision/minicpm5.md) for the quality comparison.

## Parity

A seed fixes the sampler draws. Adaptive expert placement can still change which experts run on the CPU or GPU, where rounding differs. For identity checks, pin the same expert counts and freeze placement across runs.

With testing enabled, build the `minicpm5_checkpoint_round_trip` target and supply the pack to CTest. Replace `build` with your CMake build directory.

```sh
BASALT_MINICPM5_PACK="$PWD/MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt" ctest --test-dir build -R '^minicpm5_checkpoint_round_trip$' --output-on-failure
```

The test runs FP16 and INT8, freezes expert placement and checks exact logit equality across split prompts and KV save, overwrite and restore. It also checks greedy selection, log probabilities, token masks, logit bias and invalid positions. It compares every row of an eight-token window with individual decode calls. With a DSpark pack it also checks early stopping against the full proposal and repeats the proposal after a cache restore. It skips without a pack or GPU. Replay checks consistency within Basalt.

### Compare against the original NVFP4 checkpoint

Use PyTorch with CUDA, NumPy and safetensors. Supply the checkpoint used to create the pack. The diagnostic reads the original tensors independently of the converter and saves raw FP32 logits and engine logs in the output directory.

```sh
python3 tests/models/minicpm5/forward_parity.py --pack MiniCPM5-15B-A2.5B-NVFP4-DSpark.basalt \
    --nvfp4 MiniCPM5-NVFP4 --out build/minicpm5-parity --tiers 100 50 16
```

Omit `--tiers` for automatic sizing. Each run freezes placement and feeds the same 50 tokens from a two-turn conversation. The report compares all rows and separately reports the seven rows that predict answer tokens and turn endings. PPL uses the 49 known next tokens, including chat markup.

- `direct` divides by the original weight scale in FP64 and runs projections in FP32.
- `reciprocal` uses an FP32 reciprocal to isolate scale rounding.
- `rounded` also rounds residuals and dense inputs to BF16, and KV and routed expert inputs to FP16. It approximates GPU arithmetic and leaves out CPU Q8 activation quantization.

The diagnostic reports numerical differences without a pass threshold. The full quality suite is a separate evaluation.
