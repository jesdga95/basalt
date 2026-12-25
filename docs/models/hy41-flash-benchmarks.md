# Hy4.1-flash benchmarks and checks

How to benchmark Hy4.1-flash, what the tuning runs measured and which port checks passed. Guide: [Hy4.1-flash](hy41-flash.md).

## Standard benchmark

Run the [community preset](../community.md) on two cards with the larger card first.
Replace `NAME` with your submitter name.

```sh
bin/basalt-bench --community --submitter NAME --model models/Hy4.1-flash-Q6_K-Q5_K.basalt \
    --gpu 0,1 --gpu-mode peer
```

The registry identifies Hy4.1-flash from the logit correction rank of 128 in the embedded
Hugging Face configuration. The pack filename does not select the model. Hy4-flash and
Hy4.1-flash share the `hy4flash` fixtures. Their community rows use separate directories.

The preset selects INT8 KV and leaves DFly2.1 on. For a separate comparison with the
default FP16 cache, run all three decode fixtures together in their standard order.
Draft state carries over between requests. The [two-fixture tuning runs](#dfly21-verification-time)
omit structured output, so their prose scores can differ.

```sh
bin/basalt-bench --model models/Hy4.1-flash-Q6_K-Q5_K.basalt --gpu 0,1 --gpu-mode peer \
    -t conv,struct,prose -p 16k,64k --spec 8 --seed 1 --logs hy41-fp16 -o json -- \
    --suffix-draft 0 --pool-workers 15 --peer-reserve-mib 768 --vram-reserve-mib 768 --kv fp16
```

## Benchmarking DFly2.1

To benchmark DFly2.1 alone, disable prompt lookup. Use the same fixtures and placement for plain decode.
The drafter takes about 0.56 GiB of GPU memory. Check the expert counts in both logs and set `--expert-cache`
to the smaller total in both runs. Freezing promotions alone leaves the initial capacities different.

```sh
for t in 0 8 8 0; do
    bin/basalt-bench --model Hy4.1-flash-Q6_K.basalt -t conv,struct,prose --spec "$t" -- \
        --suffix-draft 0 --expert-cache "$COPIES" --diag-tier-frozen
done
```

For two GPUs in peer mode, count only the main card's copies in `COPIES`. Sum the entries in
`VRAM expert tier copies by layer` and check that the vector matches across runs. Check the peer
count separately. In particular, leaving the main cache on auto gives plain decode room for more
experts when the drafter is absent. Keep the peer reserve and CPU worker count fixed too.

```sh
for run in a1 b1 b2 a2; do
    case "$run" in a*) t=0 ;; b*) t=8 ;; esac
    bin/basalt-bench --model Hy4.1-flash-Q6_K.basalt --gpu 0,1 --gpu-mode peer \
        -t conv,prose --spec "$t" --seed 1 --logs "$run" -o json -- \
        --suffix-draft 0 --pool-workers "$WORKERS" --peer-reserve-mib "$PEER_MIB" \
        --expert-cache "$COPIES" --diag-tier-frozen > "$run.json" || exit 1
done
```

Check `ms_per_window` and `window_share_by_t` in the JSON. The `mix_verify_ms` estimate
weights the median verification time at each window length by its share of non-suffix windows.
Use the raw window log for elapsed totals. A high window cap does not imply that the
target verified that many rows. For serving throughput, measure again with promotions enabled.

## Comparing expert offload

Hy4.1-flash and Hy4-flash share the expert tier. Their standard packs give it different amounts
of work. Each routed expert has three 1,536 × 1,536 matrices.

| Expert format | Bytes per expert | All 41 × 512 experts |
| --- | ---: | ---: |
| Hy4.1-flash Q6_K | 5,806,080 | 113.5 GiB |
| Hy4.1-flash Q5_K (`--experts-q5k 1-41`) | 4,866,048 | 95.1 GiB |
| Hy4.1-flash standard (17 layers Q6_K, 24 Q5_K) | both | 102.8 GiB |
| Hy4-flash NVFP4 | 3,981,328 | 77.8 GiB |

Q6_K uses 210 bytes per 256 weights. NVFP4 uses 36 per 64 plus 16 bytes of scales per expert.
At the same cache budget, fewer Q6_K experts fit and each miss that requires a full transfer moves
about 46% more data. The actual CPU share depends on which experts the router selects.
See [the Hy4.1 precision comparison](../precision/hy41-flash.md#against-the-bf16-reference) before changing formats.

To compare worker counts, keep both GPU reserves fixed and check the starting placement in each
engine log. With promotions enabled, compare the `TIER final` shares for the main card, second card,
bus copies and CPU. The CPU pool's GB/s measures its own expert batches. Check the generated
tokens per second too, since the CPU and GPUs work concurrently. The [original Hy4-flash speed
figures](hy4-flash.md#speed) use a warmed server, so use the same benchmark and warm-up for both packs.

### Q5_K experts

Smaller experts leave more of them in GPU memory and cost less RAM bandwidth per miss. These runs at `b39626760` used an
RTX 5090 (475 W), an 8 GB RTX 5060 Ti (180 W, PCIe 4.0 x4) and a Core Ultra 9 285K. The command is the two-fixture
one below (`-t conv,prose --spec 8 --seed 1`, FP16 KV, 15 workers, 768 MiB reserved on each GPU) with automatic cache sizes
and promotions enabled. The drafter was still BF16; [Q4_0 and Q8_0](#drafter-precision) is faster. Window time covers both fixtures.

| Routed experts | Expert slots | Conversation tok/s (runs 1, 2) | Prose tok/s (runs 1, 2) | ms/window |
| --- | ---: | ---: | ---: | ---: |
| 41 Q6_K (`--experts-q5k none`) | 4,592 | 48.7, 50.2 | 56.3, 56.7 | 31.9, 31.6 |
| 17 Q6_K (17–33), 24 Q5_K (standard) | 5,084 | 58.5, 57.1 | 63.7, 63.7 | 27.8, 27.1 |
| 41 Q5_K | 5,494 | 62.8, 63.8 | 70.0, 71.2 | 25.0, 25.0 |

Q6_K and Q5_K ran as Q6_K, Q5_K, Q5_K, Q6_K. The mix ran later between two Q5_K runs. The first of those began as the
185 GB pack finished writing and gave 55.3 and 62.5 tok/s; the second gave 63.0 and 71.7. With Q5_K, INT8 KV averaged
63.2 and 70.5 tok/s against 64.5 and 70.2 for FP16 (two runs each, FP16 first and last). Quality is on the
[precision page](../precision/hy41-flash.md#against-the-bf16-reference).

### Drafter precision

The engine rounds the BF16 drafter as it loads. These runs compare three roundings on the standard pack with the hardware and
settings above and `-t conv,struct,prose`. Q4_0 covers the attention's gate and output and the MLP, with Q8_0 for the other
projections. Each set has eight fresh processes in the order A B B A A B B A. Values are means of four runs with their
standard deviation.

| Set | Drafter | GPU memory | Expert slots | Conversation tok/s | Structured tok/s | Prose tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 A | BF16 | 1.59 GiB | 5,084 | 57.6 ± 0.9 | 90.6 ± 0.3 | 63.2 ± 0.7 |
| 1 B | Q8_0 | 0.88 GiB | 5,207 | 61.0 ± 1.4 | 94.4 ± 0.2 | 65.9 ± 1.1 |
| 2 A | Q8_0 | 0.88 GiB | 5,207 | 59.6 ± 0.5 | 94.3 ± 0.4 | 65.7 ± 0.6 |
| 2 B | **Q4_0 and Q8_0** | 0.56 GiB | 5,289 | **60.8 ± 1.2** | **96.7 ± 0.2** | **67.5 ± 0.8** |

Mean acceptance for conversation, structured output and prose was 70.2, 99.4 and 64.8% with BF16, 72.0, 99.4 and 64.0% with
Q8_0 in set 2, and 72.3, 99.5 and 64.3% with Q4_0 and Q8_0. Conversation text differs between runs, so its tok/s also moves
with the text. BF16 and Q4_0 were not run in the same set. On synthetic inputs BF16 matches the reference drafter's picks
most closely, which did not show up as better acceptance here.

### Q6_K CPU scheduling with DFly2.1

On a Core Ultra 9 285K the shared CPU expert kernels use AVX-VNNI for a single Q6_K token.
For multiple tokens on the same expert, CPUs with AVX-VNNI-INT8 can reuse centered weights
across signed dot products. Hybrid CPUs with AVX2 and no AVX-512 split Q6_K batches into smaller
pieces so faster cores can take more work. The pack and its activation format stay the same.

In `kq_cpu_rows_test --bench` (one thread, 1,024 × 5,120 weights, median of five),
two tokens took 158.2 µs at 27.19 GB/s with AVX-VNNI and 148.0 µs at 29.05 GB/s
with signed dots. One token took 95.4 and 99.7 µs respectively. This is why the
dispatcher keeps the single-token specialization. Both kernels matched ggml bit for bit.

The table compares `c7d05afe2` (A) and `6fea3910d` (B) in run order. Use the two-GPU
command above with `--spec 8`, `--kv fp16`, 15 workers, 768 MiB reserved on **each** GPU
(`--vram-reserve-mib 768 --peer-reserve-mib 768`), 3,731 main copies and promotions enabled
(omit `--diag-tier-frozen`). Each run started with 861 peer experts. The RTX 5090 and RTX 5060 Ti
had power limits of 475 W and 180 W. Each workload column gives tok/s, ms/window and passes/s.

| Run | Conversation | Prose | CPU pool MB | Batch ms | GB/s |
| --- | --- | --- | ---: | ---: | ---: |
| A1 | 50.54 / 38.24 / 26.15 | 54.98 / 26.85 / 37.25 | 1,516,896 | 27,606.3 | 54.9 |
| B1 | 49.70 / 35.65 / 28.05 | 55.62 / 26.51 / 37.73 | 1,649,176 | 29,351.1 | 56.2 |
| B2 | 50.27 / 35.52 / 28.15 | 55.50 / 26.30 / 38.02 | 1,643,591 | 29,106.8 | 56.5 |
| A2 | 50.13 / 38.23 / 26.16 | 54.60 / 27.51 / 36.35 | 1,605,004 | 29,323.6 | 54.7 |

The effective rate includes dispatch and host synchronization. It rose 2.8%, though the CPU
also handled more expert bytes. Conversation acceptance fell from 1,099/1,467 to 1,049/1,478.
Mean conversation throughput fell 0.7% and prose rose 1.4%. With only two runs per build
and different token sequences, these small changes may reflect sampling variation.
In a separate greedy check with frozen placement, all 128 output IDs matched on a
512-token WikiText prompt.

### Q5_K CPU scheduling with DFly2.1

The same CPUs split Q5_K batches as finely as Q6_K ones, 16 tasks per thread instead of 8. In the
standard pack this covers the 24 Q5_K layers. The table compares 8 (A, `3cb5bd4e9`) with 16 (B, the same commit plus the split)
on the PC above (Core Ultra 9 285K, RTX 5090 and RTX 5060 Ti) with the Q4_0 and Q8_0 drafter, 15 workers and 768 MiB
reserved on each GPU. There were four runs per build in the order ABBABAAB, given as mean ± standard deviation in tok/s.

| Build | Conversation | Structured output | Prose | CPU pool (GB/s) |
| --- | ---: | ---: | ---: | ---: |
| A | 60.7 ± 0.7 | 96.4 ± 0.4 | 66.6 ± 0.7 | 55.4, 56.0, 55.8, 55.6 |
| B | 61.1 ± 1.4 | 96.7 ± 0.3 | 67.0 ± 0.4 | 56.4, 56.3, 56.4, 56.0 |

The pool's rate rose about 1%. The tok/s means rose 0.3 to 0.6%, which is within the variation between runs. The split
does not change any output: `pool_native_test` compares Q5_K experts with a single thread bit for bit.

### DFly2.1 verification time

Two fresh processes used the same settings as B above with the peer wait counter from
`1bd5637ec` (built from `63631a358` with the reporting patch). The table uses emitted
tokens from the benchmark and sums field six of the `W` lines per request in `draft.log`.
The last column divides emitted tokens by verification time alone, keeping the observed
windows and acceptance fixed and assuming all other decode work takes zero time.

| Run | Workload | Tokens | Windows | Measured tok/s | Verification (s) | Verification alone (tok/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Conversation | 1,176 | 610 | 51.13 | 22.042 | 53.35 |
| 1 | Prose | 1,200 | 829 | 54.52 | 20.750 | 57.83 |
| 2 | Conversation | 1,116 | 593 | 51.85 | 20.598 | 54.18 |
| 2 | Prose | 1,200 | 800 | 55.60 | 20.359 | 58.94 |

At unchanged acceptance and other costs, reaching 60 tok/s requires cutting mean verification
time by 4.93–5.58 ms per conversation window and 1.98–2.43 ms per prose window.
Different accepted drafts can change both the number of windows and the work in each one.

Across both workloads in each process, CPU expert batches took 29.04 and 27.90 seconds
(55.7 and 56.0 GB/s). The host spent 0.642 seconds in each run waiting directly on the
peer stream. These process totals can overlap. The peer counter excludes work hidden
behind CPU execution and waits elsewhere in the pipeline. Removing this direct wait alone
would save less than the time needed even for prose.

### Q6_K expert cache and VRAM reserves

With the same build and workload, lowering the main and peer reserves from 768 MiB each
to 384 and 512 MiB allowed 123 more GPU experts. The larger cache used
`--expert-cache 3813 --vram-reserve-mib 384 --peer-reserve-mib 512`. Each row is a
fresh process in run order. CPU share covers expert lookups across both workloads.

| Main / peer experts | Conversation tokens | Conversation tok/s | Prose tok/s | CPU share | CPU GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,813 / 902 | 879 | 50.87 | 56.24 | 18.3% | 56.5 |
| 3,731 / 861 | 1,044 | 49.50 | 55.89 | 18.7% | 55.8 |
| 3,731 / 861 | 1,200 | 47.74 | 56.33 | 18.4% | 53.2 |
| 3,813 / 902 | 1,200 | 53.14 | 56.43 | 18.9% | 56.2 |

The larger cache averaged 52.00 versus 48.62 tok/s for conversation and 56.34 versus
56.11 for prose. CPU share barely changed. Conversation lengths varied and the slowest
run also had the lowest CPU batch rate, so the timing difference cannot be attributed
to cache size alone. The first larger-cache run left only 676 MiB free on the main GPU
after loading, compared with 1,130 MiB in the smaller-cache runs.

### NVFP4 and Q6_K on one card

These runs came from engine `c7d05afe2` merged with `main`, before the Q5_K mix: the Q6_K pack held every expert at Q6_K
(`--experts-q5k none`), so they do not measure the standard pack. RTX 5090 at 400 W, the second card idle or, in the peer rows,
an RTX 5060 Ti. 121 GiB of RAM with nothing else running and 116 GiB available at the start.
`basalt-bench -t conv,struct,prose --seed 1` and `-p 2048,16384,65536,120000` with
`--kv fp16 --max-context 131072 --suffix-draft 0`. Decode is two readings in the order drafting on, off, off, on (ABBA); the
first three columns are drafting on (the default), the last is `--spec 0`. Tokens/s:

| Pack, cards | Conversation | Structured | Prose | Structured, `--spec 0` |
| --- | ---: | ---: | ---: | ---: |
| Q6_K, one card | 32 / 33 | 45 / 46 | 34 / 35 | 36 / 36 |
| Q6_K, peer | 44 / 38 | 81 / 78 | 43 / 41 | 55 / 56 |
| NVFP4, one card | 58 / 51 | 95 / 95 | 64 / 62 | 64 / 65 |
| NVFP4, peer | 89 / 87 | 169 / 169 | 87 / 88 | 92 / 93 |

| Prompt read, tokens/s | 2K | 16K | 64K | 120K |
| --- | ---: | ---: | ---: | ---: |
| Q6_K, one card | 485 | 1,505 | 988 | 552 |
| Q6_K, peer | 810 | 1,915 | 1,435 | 909 |
| NVFP4, one card | 636 | 3,679 | 5,106 | 4,691 |
| NVFP4, peer | 979 | 3,903 | 4,353 | 4,199 |

Experts per layer, of 512: Q6_K on one card 77 on the card and 435 in RAM (96.8 GiB, beside the engine's 6.7 GiB RAM floor);
Q6_K in peer mode 77, 66 on the second card and 369 in RAM; NVFP4 on one card 512 in RAM (78.2 GiB) with 130 copies on the card;
NVFP4 in peer mode 96 on the second card, 416 in RAM and 130 copies on the main card. None came from the drive. With 84 GiB of
RAM available instead, 101 of 512 Q6_K experts per layer (4,141 in all) stayed on the drive, one card gave 22 to 39 tokens/s on
conversation and structured text and read 469 tokens/s at 120K. The least RAM Q6_K needs to keep every expert off the drive was
not measured. The Q6_K start line reported `cannot open the expert ring (5.9 GB): the prompt stages its experts per layer`,
which fits its prompt reads slowing above 16K; the NVFP4 ring (4.1 GB) opened. That link was not tested separately.

## Port checks

The checks below used build `86b32e230f`, an RTX 5090 at 475 W and an RTX 5060 Ti at 180 W, with FP16 KV,
15 CPU workers, 3,444 primary expert copies and promotions disabled. The GPU checks use the same
Hy4.1 Q6_K pack on both sides.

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
[quality against BF16](../precision/hy41-flash.md#against-the-bf16-reference).

### Long prompts and images

With the pack under `models/Hy4.1-flash-Q6_K-Q5_K.basalt`, run
`ctest --test-dir build -R '^hy41flash_prompt_steps_test$' -V`. The test reads
4,500 tokens as one chunk and again in chunks of 1,024. With the all-Q6_K pack, both
picked token 220 on the last row. KL divergence from the smaller chunks to one chunk was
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

Served with `--vision dynamic` on the NVFP4 pack, the model answered correctly on real pictures: the text "BASALT 4271" drawn
beside two shapes, the Tencent Hy logo, the DFly2.1 diagram and two charts from Tencent's release, and two images in one message,
in order. These are single answers read by hand, not a score.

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
