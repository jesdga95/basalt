# Hy4.1-flash

[Convert Tencent's BF16 weights](hy4-flash.md#hy41-flash-from-bf16) to
`Hy4.1-flash-Q6_K.basalt`. The pack includes the DFly2.1 drafter. See the
[precision comparison](../precision/hy4-flash.md#hy41-flash) for the KV cache choices.

## Chat

The released Hy4.1 template supports `high` (the default) and `none`. Requests for
`low` and `medium` render as `high`. The template rejects `max`, including the
`xhigh` alias. Read the supported tiers from `/v1/models` when switching between
Hy4 releases. The original Hy4-flash template also supports `max`.

## Standard benchmark

Run the [community preset](../community.md) on two cards with the larger card first.
Replace `NAME` with your submitter name.

```sh
bin/basalt-bench --community --submitter NAME --model models/Hy4.1-flash-Q6_K.basalt \
    --gpu 0,1 --gpu-mode peer
```

The registry identifies Hy4.1-flash from the logit correction rank of 128 in the embedded
Hugging Face configuration. The pack filename does not select the model. Hy4-flash and
Hy4.1-flash share the `hy4flash` fixtures. Their community rows use separate directories.

The preset selects INT8 KV and leaves DFly2.1 on. For a separate comparison with the
default FP16 cache, run all three decode fixtures together in their standard order.
Draft state carries over between requests. The [two-fixture tuning runs](hy4-flash.md#dfly21-verification-time)
omit structured output, so their prose scores can differ.

```sh
bin/basalt-bench --model models/Hy4.1-flash-Q6_K.basalt --gpu 0,1 --gpu-mode peer \
    -t conv,struct,prose -p 16k,64k --spec 8 --seed 1 --logs hy41-fp16 -o json -- \
    --suffix-draft 0 --pool-workers 15 --peer-reserve-mib 768 --vram-reserve-mib 768 --kv fp16
```

## Port checks

The [community run](../community/runs/hy4.1-flash/241fa01bc866.json) used build
`86b32e230f`, an RTX 5090 at 475 W and an RTX 5060 Ti at 180 W. The checks below used
that engine with FP16 KV, 15 CPU workers, 3,444 primary expert copies and promotions
disabled. The GPU checks use the same Hy4.1 Q6_K pack on both sides.

```bash
pack=models/Hy4.1-flash-Q6_K.basalt
placement=(--kv fp16 --pool-workers 15 --expert-cache 3444 --diag-tier-frozen)
bin/basalt --model "$pack" --gpu 0 --max-running 4 --tokens-file data/bench/hy4flash/conv.ids \
    --max-new 64 --diag-batch-check "${placement[@]}"
python3 tools/batch_identity.py bin/basalt --model "$pack" --fixtures data/bench/hy4flash \
    --tokens 64 --slots 2,4 -- --gpu 0 "${placement[@]}"
python3 tools/gpu_identity.py bin/basalt --model "$pack" --fixtures data/bench/hy4flash \
    --tokens 64 --mode-flags "--gpu 0,1 --gpu-mode peer" -- "${placement[@]}"
```

All 896 windows in the four-slot batch check matched. The six session copies matched
on all 384 rows for greedy picks, logits and native logprobs. The two-slot and
four-slot serving runs reproduced all 128 and 256 tokens respectively.

**Changing card count can change greedy output.** The serving comparison matched on
conversation, structured output and long prefill. Prose first differed at step 48.
To separate that difference from run-to-run variation, record and replay the same
picks with the [GPU conformance check](../architecture/multi-gpu.md).

```bash
check=(--model "$pack" "${placement[@]}" --tokens-file data/bench/hy4flash/prose.ids --max-new 64 --diag-gpu-check)
bin/basalt "${check[@]}" --gpu 0,1 --gpu-mode peer --diag-gpu-trace prose.bin
bin/basalt "${check[@]}" --gpu 0,1 --gpu-mode peer --diag-gpu-ref prose.bin
bin/basalt "${check[@]}" --gpu 0 --diag-gpu-ref prose.bin
```

The frozen peer replay matched all 64 steps bit for bit. One card matched 63 greedy
picks, with mean KLD 0.00379 against the peer trace and maximum step KLD 0.0476.
The last command reports a difference and exits with status 1. The peer handled 6.8%
of expert lookups in this trace. Removing it raised the CPU share from 51.7% to 58.4%.
These trace comparisons measure agreement between placements, separate from
[quality against BF16](../precision/hy4-flash.md#hy41-flash).

### Long prompts and images

With the pack under `models/Hy4.1-flash-Q6_K.basalt`, run
`ctest --test-dir build -R '^hy41flash_prompt_steps_test$' -V`. The test reads
4,500 tokens as one chunk and again in chunks of 1,024. Both picked token 220
on the last row. KL divergence from the smaller chunks to one chunk was
0.005040, below the test limit of 0.01. This checks prompt chunking only.
It does not establish exact logprob agreement during long speculative decoding.

The CPU image test compares the full normalized RGB patch stream of the repository
logo with Transformers 5.27.1 `HYV4VLImageProcessorPil` and the checkpoint's processor
configuration. Use Pillow 12.3.0 to reproduce its bicubic resize. Pillow 13.0.0 gave
different pixels. The 16 × 58 patch grid is reordered into 2 × 2 groups for the encoder.
The test checks each value within 1e-7 of its normalized byte and hashes all 712,704 bytes.

With the Q6_K pack loaded on the main GPU, the engine's `ENC` request for
`assets/basalt-lockup-light.png` reported a 928 × 256 canvas. The output held
240 finite, nonempty rows of width 3,072, including one newline per group of
29 merged patches. This checks the encoder path and shape. It does not compare
the real projector's output against a BF16 reference.

### Draft cache gather

Run `ctest --test-dir build -R '^hy4flash_dfly_parity$' -V` for the row checks and
timings. The test repeats a permutation of 8,192 rows 100 times on a warm cache.
Each row contributes its source stride, a four-byte cell index and 1,152 bytes of
FP16 output. These logical rates can exceed the card's physical memory bandwidth
because the same buffers stay hot. The timings below used an RTX 5090 at 475 W
with the test from `49959fc1a`.

| Source | µs per call | Logical GB/s |
| --- | ---: | ---: |
| FP16 | 10.33 | 1,830.9 |
| FP32 | 10.51 | 2,696.9 |
| FP8 | 10.58 | 1,403.1 |
| INT8 | 10.80 | 1,410.9 |
| NVFP4 | 11.28 | 1,141.5 |

Compiling the changed CUDA files individually in Release mode with CUDA 13.4
gave these sums of `nvcc --time` phases on a Core Ultra 9 285K. The drafter
(`dfly_kernels.cu`, SM 120) took 1.98 s, the indexer (`indexer.cu`, SM 120a)
1.30 s and attention (`mla.cu`, SM 120a) 7.60 s.
