# Hy4-flash

Tencent's Hy4-flash (`tencent/Hy4-flash`). Runs with the same command as any model: `basalt serve PACK`. What it supports next
to the others: [models](index.md). Rounding and quality: [precision](../precision/hy4-flash.md).

## Pack

### Hy4.1-flash from BF16

**Q6_K is the default for all 41 routed expert layers** of Hy4.1-flash. Dense projections stay Q8_0,
Engram tables use E4M3 and DFly2.1 uses its BF16 projections. The standard pack takes about 183.5 GiB
on disk and loaded 122.1 GiB of weights in the [WikiText-2 comparison](../precision/hy4-flash.md#hy41-flash).
Allow additional room for the context and working buffers. The KV cache defaults to FP16.
For a smaller sparse cache, experimental `--kv int8` kept 89.06% top-1 agreement on the short WikiText-2 check.
`--kv fp8` and `--kv nvfp4` save more memory with [larger losses in agreement](../precision/hy4-flash.md#hy41-q6_k-cache-precision).
Image processing remains unverified.

From the Basalt checkout, set `LLAMA` to a llama.cpp checkout with Hy4.1 support (tested with
`3a4d30417`). Install the Python dependencies for both converters. Start with
[Tencent's BF16 tensors](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff).
The full BF16 GGUF takes another 409 GiB. Skip the download or GGUF export if you have those inputs.

```sh
HF="$PWD/Hy4.1-flash"
hf download tencent/Hy4.1-flash --revision e08355106a4203e212bc512c809912a28d2509ff --local-dir "$HF"
python3 "$LLAMA/convert_hf_to_gguf.py" "$HF" --outtype bf16 --outfile Hy4.1-flash-BF16.gguf
python3 "$LLAMA/convert_hf_to_gguf.py" "$HF" --outtype bf16 --mmproj --outfile mmproj-Hy4.1-flash.gguf
python3 tools/convert/convert.py --gguf Hy4.1-flash-BF16.gguf --hf-dir "$HF" \
    --mmproj mmproj-Hy4.1-flash.gguf --dfly "$HF/model-00132-of-00132.safetensors" \
    --workers 16 --out Hy4.1-flash-Q6_K.basalt
python3 tools/convert/convert.py --verify Hy4.1-flash-Q6_K.basalt --gguf Hy4.1-flash-BF16.gguf \
    --hf-dir "$HF" --workers 16
```

The converter recognizes a `Hy4.1-flash` prefix in the BF16 GGUF name or filename. For generic filenames
pass `--name "Hy4.1-flash Q6_K"`. Omit `--dfly` for a target-only pack. For text only, skip the projector
export and replace `--mmproj mmproj-Hy4.1-flash.gguf` with `--no-vision`. For the smaller NVFP4 variant,
add `--nvfp4` and change both output and verification filenames. The separate `--dense-q6k` option
changes dense projections on the NVFP4 path. Rebuild from BF16 to change expert precision.

### Attaching DFly2.1 to an existing INT4 pack

For a target-only Hy4.1 INT4 pack whose config describes a separate FP8 drafter head, use the BF16
checkpoint's shared-head drafter instead. Set `HF` to the BF16 checkpoint directory. This changes the
pack in place, so use a working copy. Keep the undo directory for rollback.

```sh
python3 tools/convert/convert.py --into Hy4.1-INT4-copy.basalt --undo-dir undo-dfly21 \
  --dfly "$HF/model-00132-of-00132.safetensors" --hf-dir "$HF"
```

The converter compares the target and donor drafter settings, allowing the head and its provenance
to differ. It preserves the original target config. The standalone FP8 drafter head remains unsupported.

### Smaller intermediate GGUF

To save intermediate disk space during Q6_K or NVFP4 conversion, the BF16 GGUF can omit **all** routed expert
matrices. Keep the routers and shared experts. Pass the original BF16 checkpoint as `--hf-dir` for both
conversion and `--verify`. Basalt reads each expert's gate and up halves from the fused `gate_up_proj` and
the matching `down_proj` from the checkpoint, then applies the same rounding as for a complete GGUF.
The source files must come from the same checkpoint revision. A partially populated expert set fails conversion.

For the pinned Hy4.1 checkpoint, the 82 routed expert tensors each occupy their own shard. To prepare a smaller
GGUF, create a separate directory with links to the tokenizer, configuration files and all shards except those
holding `model.layers.*.mlp.experts.*` or `model.dfly_layers.*`. Give that directory a copy of the safetensors
index listing only the linked shards. Keep the original checkpoint intact. Run llama.cpp's
`convert_hf_to_gguf.py` on the separate directory with `--outtype bf16 --no-ple`. This leaves the Engram
metadata in the GGUF. Basalt reads the four BF16 tables from the original checkpoint in layer order.

### Building the BF16 reference

For a [WikiText KLD reference](../precision/quality.md), use the **full** GGUF from the first example.
The smaller GGUF above needs Basalt's checkpoint reader and cannot run by itself in llama.cpp. With
llama.cpp `3a4d30417`, check the dry run for 1,380 tensors (about 438.8 GB), including 41 sets of
gate, up and down expert weights and the combined Engram table. Use a separate output from Hy4-flash.
Keep automatic BOS insertion off so each chunk uses the same first token that Basalt reads from the base.

```sh
llama-perplexity -m Hy4.1-flash-BF16.gguf -f wikitext-2-raw/wiki.test.raw --no-escape \
    --kl-divergence-base hy41flash-bf16-base.kld -c 512 -b 2048 -ub 2048 --chunks 100 \
    --override-kv tokenizer.ggml.add_bos_token=bool:false --cpu-moe -ot per_layer_token_embd=CPU \
    --load-mode mmap --no-repack
```

### Benchmarking DFly2.1

To benchmark DFly2.1 alone, disable prompt lookup. Use the same fixtures and placement for plain decode.
The drafter takes about 1.59 GiB of GPU memory. Check the expert counts in both logs and set `--expert-cache`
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

### Comparing expert offload

Hy4.1-flash and Hy4-flash share the expert tier. Their standard packs give it different amounts
of work. Each routed expert has three 1,536 × 1,536 matrices.

| Expert format | Bytes per expert | All 41 × 512 experts |
| --- | ---: | ---: |
| Hy4.1-flash Q6_K | 5,806,080 | 113.5 GiB |
| Hy4-flash NVFP4 | 3,981,328 | 77.8 GiB |

Q6_K uses 210 bytes per 256 weights. NVFP4 uses 36 per 64 plus 16 bytes of scales per expert.
At the same cache budget, fewer Q6_K experts fit and each miss that requires a full transfer moves
about 46% more data. The actual CPU share depends on which experts the router selects.
See [the Hy4.1 precision comparison](../precision/hy4-flash.md#hy41-flash) before changing formats.

To compare worker counts, keep both GPU reserves fixed and check the starting placement in each
engine log. With promotions enabled, compare the `TIER final` shares for the main card, second card,
bus copies and CPU. The CPU pool's GB/s measures its own expert batches. Check the generated
tokens per second too, since the CPU and GPUs work concurrently. The [original Hy4-flash speed
figures](#speed) use a warmed server, so use the same benchmark and warm-up for both packs.

#### Q6_K CPU scheduling with DFly2.1

On a Core Ultra 9 285K the shared CPU expert kernels use AVX-VNNI for a single Q6_K token.
For multiple tokens on the same expert, CPUs with AVX-VNNI-INT8 can reuse centered weights
across signed dot products. Hybrid CPUs split Q6_K batches into smaller pieces so faster cores
can take more work. The pack and its activation format stay the same.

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

#### DFly2.1 verification time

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

#### Q6_K expert cache and VRAM reserves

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

### Original Hy4-flash

The pack is `Hy4-flash-NVFP4.basalt` (158.7 GB), built from Tencent's BF16 checkpoint (Tencent Hy License 1.0) with the vision
projector and the DFly2 drafter:

- Routed experts: NVFP4, rounded once from BF16 (83.6 GB).
- Attention, latent, shared-expert, dense-FFN, Engram and indexer projections and the token embedding: Q8_0 of the BF16 values.
- Output head: BF16 in the file; the engine rounds it to Q8_0 as it loads. Norms, hyper-connections, router and biases: F32,
  as stored.
- Engram table: E4M3 codes, one byte per value, rounded once from BF16 (63.4 GB). It stays in the file and is read by row.
- Vision projector (BF16, 1.0 GB) and the drafter (BF16 in the file, 1.7 GB), whole.

Download it from [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt)
(`hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models`), or build the same file yourself:
[model file](../model-file/hy4-flash.md#hy4-flash-nvfp4-pack). A test pack from AngelSlim's Q4_K_M GGUF converts too
([model file](../model-file/hy4-flash.md#hy4-flash-test-pack)).

### Community hybrid packs

Three deterministic, uncalibrated hybrid packs built directly from Tencent's BF16 checkpoint keep the 25 most sensitive MoE
layers (`L01..08`, `L17..33`) at higher precision than the 16 less sensitive layers (`L09..16`, `L34..41`). All three keep the
same Q8_0 dense weights, E4M3 Engram table (59.0 GiB in the file, not in loaded RAM), BF16 head, vision projector and DFly2
drafter. Precision figures: [precision](../precision/hy4-flash.md#hybrid-k-quant-packs).

| Pack | Sensitive 25L / Other 16L | Disk | RAM loaded (+ ~7.2 GiB GPU) | System RAM |
|---|---|---:|---:|---|
| [25L-Q6_K / 16L-NVFP4](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt) | Q6_K / NVFP4 | 169.6 GiB | 100.0 GiB (107.2 tot.) | 192 GB (128 GB tight) |
| [25L-Q5_K / 16L-Q4_K-Q5_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) | Q5_K / Q4_K gate+up, Q5_K down | 159.7 GiB | 91.0 GiB (98.2 tot.) | 128 to 192 GB |
| Official [Hy4-flash-NVFP4](https://huggingface.co/jesdga/Hy4-flash-Basalt) | NVFP4 / NVFP4 | 147.8 GiB | 77.8 GiB (85.4 tot.) | 128 GB (96 GB tight) |
| [25L-Q4_K / 16L-Q3_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) | Q4_K / Q3_K | 139.7 GiB | 71.0 GiB (78.2 tot.) | 96 GB (64 GB with SSD spill or 2-GPU `--peer-exclusive`) |

## Architecture

The `hy4flash` architecture (code in `src/models/hy4flash`): 42 layers over four identity hyper-connection streams.

- **Attention:** MLA over one shared latent. A position's cache row is 576 values (the normed 512-value latent and 64 roped
  values); attention has a learnable sink and a sigmoid output gate. 12 sparse layers (0, 1, 5, 9, ..., 41; 32 heads) keep
  every position's row, and an indexer picks the 2,048 positions each row attends: it pools one key per 4 positions and keeps
  the best 511 groups plus the current one. Up to 2,048 positions it keeps them all. Beyond that point, a small difference
  in scores can change which four positions make the cutoff. Verification windows of up to eight rows score each row
  in the same FP32 accumulation order as single-token decoding. The 30 sliding-window layers (64 heads) attend the last
  512 positions.
- **MoE:** layer 0 is a dense FFN; layers 1 to 41 have 512 routed experts (top 16) and one shared expert. The routed experts
  run in a 1,536-wide latent: the layer projects its input down to it and the experts' sum back up, so an expert's three
  matrices are 1,536 x 1,536.
- **Engram:** layers 1, 11, 21 and 31 add rows of a hashed n-gram table, 16 rows of 96 values per token and layer.

## Memory

- **Experts:** the shared expert tier, placed as DeepSeek's ([memory](deepseek41.md#memory)): the main card holds copies of
  the most routed experts, each peer card holds experts of its own, and system RAM holds the rest (the routed experts are
  77.8 GiB), computed there by the CPU. The start line `expert homes of 512 per layer: ...` gives the split. The start places
  experts by the shipped routing profile `data/profiles/hy4flash-42x512.prof`, so the first request after a start finds the
  most routed ones resident. The early layers route more widely and get more of the main card's copies (layers 0 to 3 about
  1.4 times the mean, the quietest 0.73), the same total.
- **Experts beyond RAM:** when RAM cannot take every expert (the start warns `N experts on SSD`), the least routed stay in the
  pack. Decode reads the ones a token routes to into the RAM tier and the CPU computes them there; a prompt chunk reads its
  file experts through two pinned buffers of 16 blobs straight to the card, one buffer filling while the other's copies run.
  A long prompt rereads them every chunk, so it reads slower than with every expert in RAM.
- **Copies give way by use:** an expert that earns a main card slot takes the one whose expert was looked up least lately (every
  lookup counts, up to 15; the counts halve every 256 tokens and start again with each prompt), the one used longest ago among
  equals. An expert that recurs every few tokens keeps its copy through runs of experts that come once, and the experts of an
  earlier topic do not hold the card through the next one. DeepSeek's slots give way by age alone.
- **Cards:** the main card holds the dense weights (6.76 GiB with the Q8_0 head), the caches and the drafter (0.87 GiB); the other cards
  are peers ([cards](#cards)).
- **Waits:** while a decode layer's expert sum waits for the CPU's and a peer's rows, the main card's memory is idle
  once its own experts are done. It then reads the next layer's attention gate and output products (the head after the last
  layer) into its L2, up to 56 MB, and stops when the rows are in; those products then read L2 instead of memory.
- **Engram table:** read by row from the pack by default (`--ple-io direct`), so it takes no RAM of its own; `--ple-io ram`
  reserves its RAM before the expert tier is sized, then stages the table sequentially into 2 MiB-aligned anonymous memory
  (hugetlb / transparent huge pages via `MADV_HUGEPAGE`, reading unbuffered where supported) and locks it in RAM once the
  experts load, falling back to a read-only file mapping if anonymous allocation fails.
- **Context:** `--max-context` from 1,024 up to 1,048,576, default 8,192. The 12 sparse layers keep a row of every position;
  the window layers' rings do not grow.
- **Cache precision** defaults to `--kv fp16`. Choose `--kv fp8` or the experimental `--kv int8` and `--kv nvfp4`
  to compress the sparse rows. The window rings and pooled keys stay in FP16. See the
  [layouts](../precision/hy4-flash.md#attention-caches) and [Hy4.1 quality results](../precision/hy4-flash.md#hy41-q6_k-cache-precision).
  With the pooled indexer keys, a position takes:

  | | Per position | 128K | 256K | 1M |
  | --- | ---: | ---: | ---: | ---: |
  | `--kv fp16` | 14.6 KB | 1.8 GiB | 3.6 GiB | 14.3 GiB |
  | `--kv fp8` | 8.6 KB | 1.1 GiB | 2.1 GiB | 8.4 GiB |
  | `--kv int8` | 9.2 KB | 1.1 GiB | 2.3 GiB | 9.0 GiB |
  | `--kv nvfp4` | 5.8 KB | 0.7 GiB | 1.4 GiB | 5.6 GiB |

- **KV pool:** every conversation backs its caches, and its slot's rings and logits, from each card's KV pool as it grows
  ([continuous batching](../architecture/continuous.md)). The pool holds one conversation of the whole `--max-context`; the
  expert tier gives its copies way to the caches as they grow and takes the room back once idle conversations leave VRAM. A
  prompt whose positions the pool cannot back is refused.
- **VRAM:** `--vram-reserve-mib` and `POST /v1/vram` set what stays free, as for DeepSeek.

## Cards

`gpu` names the cards and `gpu-mode` what they do ([GPUs](../configuration/gpus.md)): `"gpu": "all", "gpu-mode": "peer"` on a
machine with several. The model runs `peer` on up to four cards (the main card and three peers) and `split` on two; `tensor` is
refused with the modes it runs.

- **Peer:** the shared expert tier as DeepSeek's: each peer holds the experts of one block of layers, sized to its free memory (or by
  `gpu-share`), computes them in every decode window and takes its share of each prompt chunk. A peer that would hold nothing is
  refused. An sm_89 peer is taken in a `-DPEER_ADA=ON` build, and an sm_86 or sm_80 peer in a `-DPEER_AMPERE=ON` build ([older peer card](../configuration/gpus.md#an-older-peer-card)). Best for
  asymmetric pairs (such as a 32 GB main card paired with a 16 GB peer) or three to four cards.
- **Split:** a two-card layer split: the first card runs embeddings, vision, and layers `0..cut-1`, the second runs layers `cut..41`
  with the output head, sampling, and the DFly2 drafter; each card runs its own expert tier over one shared CPU expert pool and
  its own KV pool, and the slots work across both cards. The automatic cut weights each routed layer by its share of both cards' leftover
  expert VRAM so both cards balance expert hit rates; a cut past layer 25 is refused while drafting (the drafter reads target layers
  25..41 on the second card). Best for two symmetric smaller Blackwell cards (such as two 16 GB cards), where splitting dense weights,
  caches, and expert slots raises per-layer VRAM residency over `peer`; on a single 32 GB card or strongly asymmetric dual-GPU setups,
  single-GPU or `peer` remains faster.

## Long prompts

- Chunks are up to 16,384 tokens, halved to fit memory. Inside a chunk the attention runs in steps of 2,048 rows; the window
  layers' rings and the indexer's rows of the last positions take a step's rows 256 at a time, so a slot's rings stay small.
- A prompt of 1,024 tokens or more borrows only the tier slots its buffers and the expert ring need; the ring copies the next
  layer's experts to the card while a layer computes. The slots it leaves keep their experts, and the next turn finds them. A
  shorter prompt keeps the card's slots and puts its buffers beside them; the CPU takes RAM experts of 8 rows or fewer.
- With a peer, each chunk's experts split between the cards: the peer computes its own and the RAM experts its
  link prices lower.
- The indexer scores every pooled key for every row, so its cost grows with the context. At 1,015,207 tokens with `--kv fp8`
  the prompt read in 486 s (2,090 tok/s, both cards at their default power limits) and a needle at 50 % was found. Needles at
  10, 50 and 90 % of a 253,410-token prompt were found with either cache format.

## Drafting

Hy4.1-flash uses DFly2.1. It drafts up to seven tokens starting at the anchor, with an eight-token verification
window. With `--suffix-draft 0`, the default window is still eight rows for DFly2.1 and six for DFly2.
Use `--spec 6` to cap DFly2.1 at five drafts plus the anchor.

The draft policy estimates the cost of a verification window from the fraction of routed
experts outside GPU memory. It counts expert slots across both cards in peer or split mode
and excludes the dense layer. This gives wider windows a higher starting cost when experts
spill to RAM. Measured window times refine the estimate unless `--reproducible` is set.

Three gates mix the same projection into the first three rows. At each step a rank-128 correction,
scaled for that slot, changes the vocabulary scores before greedy selection. Confidence uses both the hidden
row and the scaled correction. Once the first slot passes the confidence check, DFly2.1 scores the full
vocabulary for all requested rows together. It applies corrections in order because each one uses the
previous token. A later early stop skips the remaining corrections. DFly2.1 keeps its own matrices in
BF16 with FP32 activations. The shared target head stays Q8_0. This costs about 729 MiB more GPU memory
than rounding the drafter projections to Q8_0 while keeping the KV expansion in BF16. The on-disk pack
is unchanged.

The following describes the original Hy4-flash.

On when the pack has the DFly2 drafter. One block pass drafts up to 5 tokens and states each one's chance of acceptance, and the
draft policy picks the window by expected tokens per millisecond, as for DeepSeek
(`include/basalt/spec/draft_policy.hpp`). The heads run one draft at a time, each draft's chance before its pass over the
vocabulary's rows, and stop at the first draft no window could hold. `--spec N` caps the window (default 8; 6, the last
accepted token plus the whole block, with `--suffix-draft 0`); `--spec 0` turns it off.

The drafter is five dense MLA layers that read target layers 25, 29, 33, 37 and 41: each attends the positions that target layer's
indexer selected, in that layer's cache, so its cost does not grow with the context. It keeps no cache of its own, and
the target checks every draft: output is plain decoding's ([precision](../precision/hy4-flash.md#drafting)). Its projections
are rounded as they load, the attention's gate and output and the MLP to Q4_0 and the rest to Q8_0. Its drafts pick from the
target's own Q8_0 head through a 2-bit copy of every row (116 MB): the rows near the copy's best are scored exactly, as the
target scores them. DFly can read FP16, FP8, INT8 and NVFP4 sparse rows. The start line:

```
basalt hy4flash: drafter: 5 layers reading target layers 25..41, 0.66 GiB on the GPU (Q8_0 and Q4_0 projections)
```

## Parallel slots

Slots come from the KV pool: one request runs at a time unless `--max-running N` (the server's `max-running`) asks for up to 64
([continuous batching](../architecture/continuous.md)). An idle slot holds
nothing: its rings, logits and drafter are made with its first position and go with its last. The busy slots decode together
in batch windows of 8 rows a slot up to 64 (sized for N at start), the experts of a window asked of the tier once for all its rows, so an expert's weights are
read once for every row that routed to it. A prompt reads alone, the other slots waiting between its chunks (its chunks lend
the expert tier and the CPU pool). With experts in RAM a row's expert can run on the card in a batch and on the CPU alone, so
a request's tokens are not guaranteed the same alone and batched (as DeepSeek's).

## Images

`--vision dynamic` only ([vision](../running.md#vision---vision)). The encoder (a SigLIP2-derived ViT and its projector, 928 MiB)
is staged once in pinned RAM; a request's pictures borrow room on the main card from the expert tier while they are encoded,
and the tier takes it back. A picture is resized (Pillow's bicubic, as transformers' processor) to 4 to 4,096 merged tokens; one
more than 200 times longer than wide is refused. Its rows take three-axis rotary positions, and the Engram rows of picture
positions are masked.

## Chat, thinking and tools

- **Template:** the pack's own Jinja template. Its special tokens carry a suffix (`:opensource` in Tencent's release, another in
  AngelSlim's), which the server reads from the template, so the stop token, thinking tags, tool tags and image tokens follow the
  pack. Token text inside a message stays text.
- **Thinking** with `reasoning_effort` set to `none` renders `no_think` (an empty `<think></think>`). The levels
  `low`, `medium` and `high` render `high`. Only the original release accepts `max`.
  [Hy4.1-flash](hy41-flash.md#chat) refuses it. Both refuse numbers. `chat_template_kwargs.preserve_reasoning` is the template's
  `preserved_thinking`. A thinking budget closes the thinking with `</think>`.
- **Tools:** the model writes
  `<tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call></tool_calls>`. Each value is read by the
  request's schema for that parameter (text where a string is allowed, JSON otherwise); several calls per turn are supported.
  When the request offers no tools, a call stays in the thinking or answer as text.
- **Sampling:** the pack's defaults are temperature 0.9, top_p 1.0 and no top_k; a request's fields win.

## Lossy flags

Off by default. `--route-prior` and `--route-tail-skip` change output, and each is named in one start warning. What they do on
every MoE model: [quality](../precision/quality.md#lossy-routing-flags); what they cost and gain here:
[precision](../precision/hy4-flash.md#lossy-routing-flags). Without them, output still depends on which experts are resident, so a
different tier size can change the text ([precision](../precision/hy4-flash.md#experts-and-placement)).

## Limits

- No video.
- `split` takes two cards; three or four cards use `peer`.
- After a very long prompt the main card holds fewer expert slots, as the caches took their room: 75 of 129 per layer after
  1,015,207 tokens with `--kv fp8`, against 114 to 122 after 253,410. Decode then computes more experts on the CPU.

## Speed

Serve `bench.sh` (the second pass of a server), RTX 5090 at 400 W with an RTX 5060 Ti at 180 W, the published pack:

| | Result |
| --- | --- |
| Decode: conversation, struct, prose | 92.2, 171.5, 83.8 tok/s |
| Prompt read | 3,454 tok/s |
