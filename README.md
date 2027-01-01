<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4.1-flash**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

## Local addition: Turing (sm_75) TP2 for Muse-Glimmer 1.5 30B

This checkout also adds an opt-in **two-card tensor-parallel (TP2)** engine for **Muse-Glimmer 1.5 30B** (NVFP4
`.basalt` pack, 52 layers, DFlash2 drafter, optional vision sidecar) on NVIDIA Turing (`sm_75`, NVLink/CUDA P2P). It is
a standalone executable, `bin/basalt-tp2-museglimmer`, with its own vision sidecar
`bin/basalt-vision-tp2-museglimmer`; the Qwen4 TP2 target and the Blackwell `bin/basalt` engine are unchanged.
Enable it with `-DBASALT_MUSEGLIMMER_TP2=ON` (which requires `-DBASALT_TP2=ON` for the shared `tp2_grammar` library).

### Model download

Download the `.basalt` pack from [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt):

```sh
hf download jesdga/Muse-Glimmer-1.5-Basalt --local-dir /path/to/Muse-Glimmer-1.5
```

The downloaded pack is self-contained: it holds the NVFP4 weights, the tokenizer files under `tokenizer/`, the sampling
defaults, and the vision tensors (`v.*`) read by the vision sidecar.

### Metadata pack

The engine reads the model pack directly, while Basalt's Python server mounts it through a metadata/tokenizer `.basalt`
pack built by `tools/tp2_meta_pack.py`. Extract the tokenizer directory from the model pack and generate the metadata
pack (run from the repository root):

```sh
PACK=/path/to/Muse-Glimmer-1.5/<downloaded>.basalt
TOK_DIR=/tmp/glimmer-tokenizer
META=/path/to/glimmer-meta.basalt
mkdir -p "$TOK_DIR"
python3 - "$PACK" "$TOK_DIR" <<'PYEOF'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from model_file import ModelFile
pack, out = sys.argv[1], Path(sys.argv[2])
m = ModelFile(pack)
for name in ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja"):
    (out / name).write_bytes(m.read("tokenizer/" + name))
PYEOF

python3 tools/tp2_meta_pack.py \
  --tokenizer "$TOK_DIR" \
  --name muse-glimmer-1.5-30b-nvfp4-tp2 \
  --arch museglimmer \
  --chat-protocol museglimmer \
  --sampling-from "$PACK" \
  --vision-source "$PACK" \
  --out "$META"
```

`--sampling-from` copies the pack's sampling defaults (temperature 1.0, top-p 0.95, top-k 64) into the metadata pack;
`--vision-source` records a reference to the model pack's vision tensors (no projector copy). Omit `--vision-source`
for a text-only deployment (and start with `VISION=off`). The example launcher below extracts the tokenizer and
generates this metadata pack automatically under `$CACHE` on its first start, so the manual steps are only needed for a
pre-built pack or custom paths.

### Build

Use a dedicated build directory so the Qwen4 TP2 build (`build/` and its `release` preset) is left unchanged:

```sh
cmake -S . -B build-museglimmer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON -DBASALT_MUSEGLIMMER_TP2=ON \
  -DBASALT_PYTHON_ENV=OFF
cmake --build build-museglimmer --target basalt-tp2-museglimmer basalt-vision-tp2-museglimmer -j 16
```

`BASALT_TP2=ON` is required because `BASALT_MUSEGLIMMER_TP2` links the shared `tp2_grammar` library;
`BASALT_MODELS=qwen4exp` is the model set that provides it. Both targets build for `sm_75` (CUDA architecture
`75-real`) and install to `bin/basalt-tp2-museglimmer` and `bin/basalt-vision-tp2-museglimmer`. `-DBASALT_PYTHON_ENV=OFF`
assumes an existing Python server environment; omit it to let CMake create `.venv` with `uv`.

### Run

[basalt_museglimmer-tp2-nvlink-example.sh](basalt_museglimmer-tp2-nvlink-example.sh) wraps the server mount: it
extracts the tokenizer, builds the metadata pack and runs Basalt's `serve.server` through `tools/tp2_engine.py`. Set
`PACK` to the downloaded model pack:

```sh
PACK=/path/to/Muse-Glimmer-1.5/<downloaded>.basalt \
  ./basalt_museglimmer-tp2-nvlink-example.sh start

# Override the cards and API port as needed (for example GPUs 0,1):
PACK=/path/to/Muse-Glimmer-1.5/<downloaded>.basalt GPUS=0,1 PORT=8096 VISION=1 \
  ./basalt_museglimmer-tp2-nvlink-example.sh start
```

`start` and `restart` wait for `/v1/status` to report `loaded=true` and run the warm-up; `up` stays in the foreground,
prints the ready URL and tails the logs (Ctrl-C stops); `status`, `stop` and `log` are also supported. Defaults are
GPUs 0,1, port 8096, `MAX_CONTEXT=1048576`, `SPEC=7`, `DRAFT=dflash2`, `LOOKUP=7`, `LOOKUP_NGRAM=8`,
`DRAFT_MIN_JOINT_P=0.25`, `VISION=1` (vision sidecar on GPU 1), a 2048 MiB conversation cache with 4 slots and 6 prompt
checkpoints. Set `VISION=off` for text-only serving; other overrides are listed in the script header. The server
exposes the OpenAI and Anthropic compatible APIs at `http://127.0.0.1:8096/v1`.

To run the engine directly without the Python server (sFNX line protocol over stdin/stdout):

```sh
CUDA_VISIBLE_DEVICES=0,1 bin/basalt-tp2-museglimmer --serve \
  --native "$PACK" \
  --draft dflash2 --draft-model "$PACK" \
  --max-context 1048576 --spec 7 --lookup 7 --lookup-ngram 8 \
  --conversation-cache-mib 2048
```

### Benchmark

Measured on two RTX 2080 Ti cards in TP2 (GPUs 0,1, `--spec 7 --lookup 7`, 1M-token context, temperature 0, 256
generated tokens). Prefill is prompt throughput; decode is predicted throughput. The warm 200k row reused 9,391 prefix
tokens; the cold row reused none.

| Context | Prefill | Decode (256 tokens) |
| --- | ---: | ---: |
| 10k (9,405 tokens, cold) | **2,788 ms / 3,373 tok/s** | **119.6 tok/s** |
| 200k (188,112 tokens, 9,391 prefix reused) | **81,845 ms / 2,184 tok/s** | **95.5 tok/s** |
| 200k (188,113 tokens, cold) | **84,044 ms / 2,238 tok/s** | **92.5 tok/s** |

GPUs 0,1 are symmetric (about 146-151 TOPS each in INT8 GEMM). On GPUs 2,3, where GPU 3 also drives the desktop, the
same build measured about 4-5.6% lower prefill/decode throughput.

### Optimizations

**Prefill:**

- INT8 prefill path: block-256 Walsh-Hadamard transform and per-row INT8 weights/activations through cuBLAS INT8 GEMM,
  a direct NVFP4 to INT8 dequant kernel, 8,192-token chunks with FFN gate/up token tiling, and a side-stream asynchronous
  weight-dequant pipeline using double-buffered per-layer slabs with gate/up deduplication.
- FA2 sm_75 prompt attention: vendored FlashAttention-2/CUTLASS kernel with `128x128` tiles, Q kept in registers, a
  shared Q/K memory tile and a head-inner grid; sliding-window layers use FA2 `Is_local` over a staged sliding-window ring.
- Fused epilogues: bit-exact SwiGLU + WHT256 INT8 quantization and attention-gate + quantization kernels; bidirectional
  NVLink P2P reduce + norm + next-layer norm; TP2-parallel INT8 tap projections for the drafter.

**Decode:**

- Weight/embedding placement fix, fast E2M1 NVFP4 decode, in-place 1-byte UE4M3 scale reads, 4-warp/`rpw=4` GEMV
  scheduling, and fused multi-segment QKV / gate-up GEMV projections.
- Tensor-core FlashDecoding (`tc_64`, 64-key `RPC=4/8` and 32-key 2-CTA/SM full-attention splits), single-pass
  shared-memory merge with fused attention gating/quantization, verification-row KV sharing, and event-free peer-flag
  TP2 synchronization with per-draft-width CUDA graphs.
- DFlash2 drafter: TP2 gate/up and down splits, BF16-to-Q8S convolution projections, tensor-core sliding-window
  attention, multi-block top-k, dual-card head with pinned transfers, fused dynamic-conv pre/quantization,
  stream-integrated commit, adaptive SPEC 3/5/7 with joint-confidence early exit, 8-gram context lookup, and startup
  graph warm-up.
- Multi-block sampling (24-way float4 splits) and pinned candidate/argmax staging; asynchronous dual-card NVFP4 token
  embedding.

**Cache and stability:**

- Token and image-fingerprint prefix KV reuse plus a multi-session conversation cache (RAM LRU and optional `.glc` disk
  tier, sliding-ring checkpoints, drafter window rebuild).
- Fixed a prefill P2P race where rank 0 could overwrite `pf_o_[0]` before rank 1 finished reading it, which had
  corrupted the first generated token after a chunked prefill and leaked reasoning into content.

## Local addition: Turing (sm_75) TP2 for Qwen4-35B-A3B

This checkout adds an opt-in **two-card tensor-parallel (TP2)** engine for **Qwen4-35B-A3B** on NVIDIA Turing (`sm_75`,
with NVLink/CUDA P2P), ported from Strata's sFNX split engine. It is a separate executable,
`bin/basalt-tp2`; the Blackwell `bin/basalt` engine and its `.basalt` packs are unchanged.

### What was added

- **Build:** `-DBASALT_TP2=ON` builds `bin/basalt-tp2` for `sm_75` (CUDA architecture `75-real`) with the Qwen4-35B-A3B
  (`q4lite`) geometry and two cards (`FNX_NCARD=2`, `FNX_Q4LITE=1`), and the F16 `sm_75` vision sidecar
  `bin/basalt-vision-tp2` it depends on (`tp2_kernels_p2.cu` uses `--split-compile=8` to speed up builds); the option
  is off by default and lives in [CMakeLists.txt](CMakeLists.txt) and [qwen4exp.cmake](src/models/qwen4exp/qwen4exp.cmake).
- **Engine:** the Qwen4 topology is split across both cards on every layer: query/attention heads, GDN heads,
  routed and shared expert widths, and the output vocabulary. The hyper-connections, router and embeddings are
  replicated; each layer exchanges its partial sums across the cards. K/V pages are split across the cards by
  position; each card computes its partial attention on its pages and the cards merge the partials on the ring,
  while the output heads are split.
- **sm_75 tensor-core kernels:** QSA 8-token block-union `Q8->FP16` prompt attention (`k_qsa_build_union` +
  `k_pf_attn_union_hmma`) using zero-I2F `0x6400`/`0xE480` int8-to-f16 unpacking, full 16-row `HMMA.1688`
  (`mma.sync.aligned.m16n8k8`), double-buffered cell/mask metadata, 0-spill V register prefetch overlapped with `QK^T`
  (via `Q_REG_C16=12` + 4-slice `s_qspill`), `ex2.approx.ftz.f32`, and dead `p.k`/`p.v` workspace reuse for zero extra
  VRAM (`AU_TGRP=8`, chosen over `AU_TGRP=16` which regressed at 800K span due to union inflation and reduced CTA waves;
  `FNX_PFX_ATTN_I8=2` selects the legacy single-token INT8 IMMA kernel `k_pf_attn_i8` with sm_75 register software
  prefetch); the GDN chunk scan with `mma.sync.aligned.m16n8k8`, single-buffered shared memory
  (62,480 B / 63,504 B with the fused tail norm), multi-tile `NTL=2` occupancy on 16-head splits, and the 64 KiB GDN
  layout; prompt-path routed experts on Turing's `HMMA.1688` (`k_moe_mma_128` 128x64 tiles for `IQ4_NL`, `IQ4_XS`,
  `Q4_K` and `Q4_0`, using 32/64-bit aligned loads, `0x6480`/`0x6408` `half2` SIMD dequantization and `ldmatrix.x4`,
  bit-exact to `64x64` `HMMA.1688`; `FNX_PFX_MOE_884=1` falls back to `HMMA.884`); QSA active-pool trimming, the 32-row Q-resident 16-page
  tensor-core scorer, 16-bit scores, `uint4`-vectorized warp-coalesced radix select (`k_idx_select` Pass 4 uses
  `__ldg` + `uint4` 256-key warp block-skipping with exact scalar fallback on hits, cutting realistic 800K select
  from `3.48 ms` to `2.91 ms` with `diff = 0`), and the decode tensor-core scorer
  and full-SM parallel decode select (both extended up to `T <= 8`). In TP2 decode over NVLink P2P,
  `k_idx_score_tc_dec` shards the key range across both cards and dual-writes scores, with deterministic ascending cell
  emission.
- **Decode & MoE micro-optimizations:** 4-lane/row warp-shuffle `Q4_0` and `IQ4_NL` MoE down (`k_moe_down_q4_0_4l`
  and `k_moe_down_iq4_nl_4l` paired with `k_moe_h` for `ffs == 256`, eliminating `dn_part` shared memory and the
  second block barrier via `__ldcs` register-cached weights and `get_int_from_table_16` LUT unpacking for `IQ4_NL`;
  on GPU microbenchmarks, `IQ4_NL` down drops from `0.0447` to `0.0299 ms` at `T=5, nj=35` and `0.0648` to `0.0387 ms`
  at `T=8, nj=46`), 64-bit `uint2`
  `__ldcs` streaming loads in `vec_dot_iq4_xs_q8_1` (`k_moe_gu_sd`), streaming `__ldcs` weights for large dense matrices
  (`output.weight`, `rows >= 8192` in `k_q8s`), LPT job sorting (descending by row count) for wide MoE windows
  (`T > 8`), and single-kernel `k_hc` without barrier `__nanosleep` and with hoisted `inj_g` / `__ldg` weights. Small-launch
  fusion keeps decode and prompt passes compact: the shared expert's gate/up and down in the routed-expert launches
  (`FNX_SH_FUSE`), the router and routing in one launch, `attn_prep` and `kv_append` in one launch, the QSA indexer's
  prep and pooling in one launch, the GDN `ab` projection beside `qkvz` where shapes allow, and one-barrier
  hyper-connection reads for short windows (`FNX_HC1`, default `3`; ABBA against `5` with `k_moe_down_iq4_nl_4l`
  measured `308.8` vs `305.5 tok/s` on Short CSV and `379.8` vs `380.1 tok/s` on Short LRU).
- **Decode optimizations (bit-exact):** `k_attn_part` keeps Q8/f16 K/V in native form with 16-byte-padded
  shared rows, resolves row offsets in parallel, uses `uint4`/`float4` loads and 2 CTAs/SM (`0.635 -> 0.243
  ms/round`); router weights stream with `__ldcs` and odd `T` drops the unused pair; `k_moe_down` splits each row's
  dot over its `vdot` chunks (8 lanes `IQ4_XS`, 16 `Q4_K`), preserving the original accumulation and FMA chain
  (shuffle `IQ4_XS`, shared partials `Q4_K`), takes two rows per thread and precomputes `Q4_K`'s `silu(gate)*up`
  with `k_moe_h` (`115.3 -> 86.4 ms/159 rounds`); `k_moe_gu_sd`/`k_moe_gu_q4k` reuse a weight block across a job's
  tokens and give the shared-expert down two rows per warp (`Q8S_SHROWS=16`; `gu_sd` `125.7 -> 118.1 ms`); QSA
  select histogram and pick kernels are fused with per-row arrival counters (4 -> 2 launches); q/k/v run in one
  segmented `q8s` launch from 4096 rows (5120 here, `R=2` at 2048–8191 rows); DFlash2's round is split into
  `df2_launch()`/`df2_finish()` so `commit()`, the incremental `LookupIndex` 3-gram build and emit callbacks overlap
  its GPU time, early context survives partial commits, and `gemm4_rows` uses 32-thread `R=2`/`R=4` blocks. MoE
  kernels total `250.5 -> 217.9 ms`; 10K cached 256-token decode runs `8.77–8.81 ms/round` (`213–215 tok/s`).
- **Block-256 routed down experts:** the TP2 MoE paths now run column-sliced down experts (`ffn_down_exps.weight`)
  in 256-value block types (`Q4_K`, `Q5_K`, `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`) as well as the block-32 types
  (`Q4_0`, `Q5_1`, `Q8_0`, `IQ4_NL`), so a K/IQ quant set keeps its own down experts instead of being requantized to
  `Q4_0`. [model.cpp](src/models/qwen4exp/tp2/src/model.cpp) slices down columns by the tensor's own block size (each
  card's FF slice must be whole blocks; 2 cards × 256 columns for Qwen4-35B-A3B), and the down kernels in
  [moe.cuh](src/models/qwen4exp/tp2/src/moe.cuh) dot one full type block per unit (normal and big-job windows), with
  the `IQ4_XS` dot loading its shared-memory `q8_1` blocks without `__ldg`
  ([qdot.cuh](src/models/qwen4exp/tp2/src/qdot.cuh)). Verified on 2x RTX 2080 Ti with a converted ISTA-DASLab
  `Q4_K_S`-derived set (its 27 `IQ4_XS` + 13 `Q4_K` down layers, `Q8_0` PLE, and the 5 layers whose gate/up experts
  are `Q2_K`/`Q3_K`—types the engine still does not read—replaced by `IQ4_XS` from the Unsloth set) through load,
  greedy generation, and the `FNX_PF_MOE_Q8=1` big-job down path.
- **P2P / NVLink path:** decode sums and the prompt-path exchange use device-memory rings and the prompt P2P push
  (`FNX_HOSTRING=0`), skipping the redundant device-to-device receive copy when peer access is on. The engine checks
  the PCI IOMMU groups (`iommu=pt`) and BAR1 before using it. A prompt chunk's sums run on a copy-engine stream while
  the next chunk computes (`FNX_PF_OVERLAP`), in passes of up to four chunks (`FNX_PF_PASS`).
- **Prompt path:** dense matrices, the GDN `ab` projection and the bf16 QSA indexer projections (`k_bf16_f16` reusing
  `p.xh`) are converted to f16 and multiplied through cuBLAS tensor cores (`fp32` accumulation), while the router stays
  `f32` sgemm by default (`FNX_PF_ROUTER_F16=1` opts into FP16 Tensor Core router GEMM reusing `p.wh` and skipping
  `k_f16_f32` in `swap_join` when `p.moe_q8` is off; measured ~2.5%–3% faster 32K–500K prefill, but kept opt-in because
  FP16 weight rounding flips borderline top-8 routing decisions). `Engine::embed_rows` parallelizes token embedding and
  24-head PLE n-gram unpacking across up to 8 CPU threads when `T >= 256`. `k_hcb_prep`, `k_hcb_mixinj`, `k_pfr_addend`,
  `k_q8s_f16`, `k_f16_f32`/`k_f32_f16` and the P2P ring
  pack/add/out kernels use `float4` / `uint2` 4-element vectorized memory accesses. Each chunk's hyper-connection read
  is split across the cards: by default (`FNX_PF_HCSPLIT=2`) each card reads its half of the rows and the cards swap
  the resulting `mixed` rows through host memory (as f16 with `FNX_PF_HCSPLIT_F16=1`), using a cublasLt algorithm
  calibrated at start to give row-count-independent results, and `swap_join` passes `p.mixhk[j]` directly as `f16`
  (skipping `k_f16_f32` on attention halves and eliminating `p.xh` D2D copies across both attention and FFN halves);
  `FNX_PF_HCSPLIT=1` keeps the split bit-identical to the unsplit read. QSA block selection for prompt rows is split as
  well: each card selects half of the rows for both cards and exchanges the peer's cell lists over NVLink.
- **Qwen4/MTP support:** the `q4lite` shape metadata, a uniform q4lite expert profile
  ([expert-routes-q4lite.bin](src/models/qwen4exp/tp2/data/expert-routes-q4lite.bin)), MTP v2 drafter loading with split
  `Q4_0` (`Q4S`) draft-head quantization (`mc.head`, saving ~54 MiB/card and running `k_q4s` on the last window row
  only in `mtp_enqueue`), calibrated adaptive chain-length parameters in `session.cpp`, n-gram lookup drafting and the
  sFNX stdin/stdout request protocol (`GEN`, `BGEN`, `STOP`, `BYIELD`, `QUIT`).
- **DFlash2 block drafter (`FNX_DF2=1`):** self-contained Turing `sm_75` kernels and bridge
  ([df2_kernels.cuh](src/models/qwen4exp/tp2/src/df2_kernels.cuh), [df2_bridge.cpp](src/models/qwen4exp/tp2/src/df2_bridge.cpp),
  [df2_bridge.hpp](src/models/qwen4exp/tp2/src/df2_bridge.hpp)) adapted for Qwen4-35B-A3B (`kNEmbd=2048`, `5` layers,
  `16` Q heads / `2` KV heads, FP16 KV ring + `HMMA.1688` Tensor Core causal block attention, `Q4_0` trunk + `Q8_0`/`Q4_0`
  selector codebooks, `Q4_0` split `106,299`-token draft head with `Q4S_R=4`, GPU-side `Q8_0` anchor dequant, early
  context precompute overlapped with verify tail `L36..39/head`, CUDA graph capture for `n_new=0..8`), tapping
  `b.mixed` / `p.mixed` at `target_layers = {20, 24, 28, 32, 36}`. [dflash2_gguf_pack.py](src/models/qwen4exp/tp2/tools/dflash2_gguf_pack.py)
  converts `dflash-Qwen4-35B-A3B-Q8_0.gguf` into the `DF2P` `.pack` format (`Q4_0` trunk). Enable with
  `--draft dflash2 --draft-model PACK --draft-vocab FILE --spec 7` (or `DRAFT=dflash2` in
  [basalt_qwen4-tp2-nvlink-example.sh](basalt_qwen4-tp2-nvlink-example.sh)).
- **Grammar (single-batch and multi-batch):** the `--grammar on` path in the TP2 engine uses Basalt's grammar
  library. It builds the vocabulary from the GGUF tokenizer, enforces JSON Schema, JSON object and tools (raw GBNF
  through the server's `--gbnf-grammar on` raw APIs) and samples under the allow mask from the full logits. The
  single-batch (`BATCH=1`) grammar request disables MTP drafts and ends as `error` when no token is allowed.
  Multi-batch (`BATCH>1`) works too: each batch slot has its own grammar guard, a grammar lane emits one token a
  window with no drafts while the other lanes keep their MTP drafts, and a dead grammar ends only that slot.
  `gprompt` continuation and pause/resume keep the grammar state. The sFNX input path also handles the server's
  held prompts (`PROMPTI`/`PMATCH`/`PFREE` and `#handle`/`#handle+ids` references in `BGEN`/`BGENI`), so the
  Python server's batch and continued requests run end to end.
- **sm_75 vision tower (F16):** the image encoder sidecar is ported to Turing F16 tensor cores.
  A `BASALT_VISION_SM75` build compiles the vision kernels for `sm_75` as `bin/basalt-vision-tp2` (Basalt's own sidecar,
  no Strata runtime): F16 activations and cuBLAS F16 GEMM with F32 accumulation, an `mma.sync.aligned.m16n8k8`
  attention fallback for Turing, and the pack's BF16 projector matrices converted to F16 at load. The CPU path
  remains and the Blackwell `bin/basalt-vision` (BF16) is unchanged. Measured on a 2080 Ti: a picture of 64 image
  tokens took about 28 ms and a picture of 1,400 image tokens about 0.29 s, against about 0.77 s and 36.9 s on the
  CPU path.
- **Runtime and memory:** the verify windows (1..MAXT rows), MTP draft windows and batched windows are captured as
  CUDA graphs and reused (unused uniform batched layouts can be precaptured at start with `FNX_PRECAP=1`); int8 paged
  K/V supports a 1M-token context, `--conversation-cache-mib` parks and reuses conversation prefixes, and
  `FNX_EXPERT_RAM_GIB` with the q4lite expert profile places cold experts in host RAM. The MTP draft experts are
  stored as Q4_0 (`FNX_MTP_EXPERTS`).
- **Tuning switches:** `FNX_PFX_ATTN_I8`, `FNX_PFX_GDN_TC`, `FNX_PF_HCSPLIT=1`, `FNX_PF_ROUTER_F16`,
  `FNX_DEC_QSA_SHARD`, `FNX_PF_JOB` and `FNX_HC1` expose the measured fast paths for A/B runs.
- **Thinking-loop mitigation (`FNX_L39_ZERO_HEADS=1` + `--thinking-loop-coverage 0.7`):**
  - `FNX_L39_ZERO_HEADS=1` (enabled by default in `bin/basalt-tp2` at weight load in
    [model.cpp](src/models/qwen4exp/tp2/src/model.cpp); set `FNX_L39_ZERO_HEADS=0` to disable): zeroes the
    `blk.39.attn_output.weight` columns of **Heads 9 and 12** (`2304–2559` and `3072–3327`, 16 blocks on card 1 in
    TP2) in the host staging buffer before GPU upload, leaving the GGUF file on disk untouched and adding zero
    runtime overhead. Per community weight-circuit analysis (HF `Qwen/Qwen4-35B-A3B` #130 / Strata #9003), Layer 39
    KV Group 1 sits directly upstream of `lm_head`: Head 9 suppresses closing delimiters while boosting `\n\n` breaks,
    and Head 12 carries the strongest negative `'Wait' → </think>` coupling, while Head 13 (the primary `</think>` /
    `<tool_call>` emitter) remains untouched. In local long-context agent runs up to ~382K tokens, enabling this
    curbed the 180K+ deliberation loops; treat it as an experimental mitigation (`FNX_L39_ZERO_HEADS=0` reverts it).
  - `--thinking-loop-coverage` (server option in [flags.toml](data/flags.toml), default `0` in `serve.server`, set to
    `0.7` by default in [basalt_qwen4-tp2-nvlink-example.sh](basalt_qwen4-tp2-nvlink-example.sh)): every 256 reasoning
    tokens, [service_think.py](serve/service_think.py) checks whether 12-word passages seen at least three times cover
    at least that share of the last 2,000 reasoning words (or a periodic tail). When triggered, the server closes
    thinking with the dialect's `reasoning_wrap_up` prompt (`</think>`) and continues generation so the model outputs
    its answer or tool call rather than spinning until `max_tokens`. TP2's [sfnx.cpp](src/models/qwen4exp/tp2/tools/sfnx.cpp)
    also accepts the server's `reply=` continuation hint so wrapped passes succeed without error.
- **Conversion tools:** `tools/convert/qwen4_split_gguf.py`, `qwen4_split_native.py`, `qwen4_mtp_lr288.py`,
  `mtp_qwen4_rt.py`, `draft_vocab.py` and their GGUF/quant libraries (`basalt_gguf.py`, `basalt_quants.py`,
  `basalt_quant_tables.py`); `test_qwen4_split_gguf.py` passes.
- **Docs:** [Qwen4-35B-A3B on two Turing cards](docs/models/qwen4-35b-a3b-tp2.md), linked from the model page and
  the models index.

### Build and run

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp -DBASALT_TP2=ON
cmake --build --preset release --target basalt-tp2 basalt-vision-tp2

# Default MTP drafter:
CUDA_VISIBLE_DEVICES=0,1 bin/basalt-tp2 --serve \
  --native /path/to/split-native-iq4nl-q8ple.gguf \
  --mtp /path/to/mtp-bf16/rt-lr288-v2 \
  --max-context 1048576 --spec 3 --lookup 15 \
  --conversation-cache-mib 4096 --batch 1 --vision

# DFlash2 block drafter (Q4_0 pack + draft vocabulary):
CUDA_VISIBLE_DEVICES=0,1 bin/basalt-tp2 --serve \
  --native /path/to/split-native-iq4nl-q8ple.gguf \
  --draft dflash2 \
  --draft-model /path/to/dflash-Qwen4-35B-A3B-q4_0.pack \
  --draft-vocab /path/to/mtp-bf16/rt-lr288-v2/draft_vocab.bin \
  --max-context 1048576 --spec 7 --lookup 15 \
  --conversation-cache-mib 4096 --batch 1 --vision
```

### Preparing the DFlash2 drafter (`DF2P` pack)

1. **Download `dflash-Qwen4-35B-A3B-Q8_0.gguf`** (`412 MiB`, SHA-256 `641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c`) from
   [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`, or mirror `hf-mirror.com`):

   ```sh
   hf download unsloth/Qwen4-35B-A3B-GGUF \
     --include "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" \
     --local-dir /path/to/Qwen4-35B-A3B
   # If downloaded into MTP/, move or reference MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
   ```

2. **Convert the GGUF to a `DF2P` `.pack`** with [dflash2_gguf_pack.py](src/models/qwen4exp/tp2/tools/dflash2_gguf_pack.py) (requires `numpy`). By default it quantizes the 5-layer dense trunk (`fc`, attention, MLP, dynamic conv projections, and `selector_hidden`) to `Q4_0` and keeps the selector codebooks in `Q8_0` (`286.2 MB`, `273 MiB`, 81 tensors):

   ```sh
   python3 src/models/qwen4exp/tp2/tools/dflash2_gguf_pack.py \
     /path/to/Qwen4-35B-A3B/dflash-Qwen4-35B-A3B-Q8_0.gguf \
     /path/to/Qwen4-35B-A3B/dflash-Qwen4-35B-A3B-q4_0.pack
   # Optional flags:
   #   --q8           keep 2D trunk matrices in Q8_0 (420.2 MB)
   #   --q4-selector  also quantize selector predecessor/successor codebooks to Q4_0
   ```

3. **Prepare the draft vocabulary (`draft_vocab.bin`)**: DFlash2 shares the `int32` frequent-token list used by MTP (`--draft-vocab /path/to/mtp-bf16/rt-lr288-v2/draft_vocab.bin`, `106,299` tokens). If you do not have an MTP runtime directory, build one from the target GGUF using [draft_vocab.py](tools/convert/draft_vocab.py):

   ```sh
   python3 tools/convert/draft_vocab.py \
     --gguf /path/to/Qwen4-35B-A3B-00001-of-00002.gguf \
     --base src/models/qwen4exp/tp2/data/draft_vocab_en.bin \
     --add cjk --out /path/to/Qwen4-35B-A3B/draft_vocab.bin
   ```

4. **Run via the example launcher or directly**:
   - Via [basalt_qwen4-tp2-nvlink-example.sh](basalt_qwen4-tp2-nvlink-example.sh) (`DRAFT=dflash2`, `SPEC=7`, and `FNX_EXPERT_RAM_GIB=1.0` are the defaults):

     ```sh
     BASE="/path/to/Qwen4-35B-A3B" ./basalt_qwen4-tp2-nvlink-example.sh start
     # Override back to MTP if desired:
     # BASE="/path/to/Qwen4-35B-A3B" DRAFT=mtp ./basalt_qwen4-tp2-nvlink-example.sh start
     ```

   - Relevant environment variables: `FNX_DF2_HEAD_Q4=1` (default `1`: quantizes the gathered `106,299`-row `output.weight` draft head to `Q4_0` split `Q4S`; `0` keeps `Q8_0`), `FNX_DF2_CONF=0.45` (cumulative selector probability cutoff for block draft length `1..7`), `FNX_DF2_ADAPT=0` (default `0`: use the selector's `kmax`; `1` applies the MTP adaptive `chain_len` cutoff to DFlash2), and `FNX_DF2_TRACE=1` (per-round catch-up and drafter timing trace).

The executable speaks the sFNX line protocol. It also mounts in Basalt's own Python server through
`tools/tp2_meta_pack.py` (a metadata/tokenizer pack, with the vision projector when images are enabled: the engine
loads its own native files) and
`tools/tp2_engine.py` (the engine adapter). The engine accepts `--grammar on` and enforces the server's grammar
objects (JSON schema, JSON object, tools and raw GBNF) on solo and batch (`--batch`/`max-running`) windows alike;
the batch path also handles the server's held prompts. A grammar lane takes one row a window (no drafts), while
other batch lanes keep their MTP drafts. Images use Basalt's `bin/basalt-vision-tp2` sidecar (CPU or an sm_75 GPU on
F16 tensor cores). Both MTP (`--draft mtp`, default) and DFlash2 (`--draft dflash2 --draft-model PACK --draft-vocab FILE`)
are supported alongside n-gram lookup. The full
options, conversion commands, server configuration and limits are in the
[TP2 guide](docs/models/qwen4-35b-a3b-tp2.md).

### Example server launcher

[basalt_qwen4-tp2-nvlink-example.sh](basalt_qwen4-tp2-nvlink-example.sh) packages the server mount into a small
`start`/`stop` script. It builds the metadata/tokenizer pack with `tools/tp2_meta_pack.py` and runs Basalt's
`serve.server` through the `tools/tp2_engine.py` adapter; it does not use Strata at runtime. The example contains no
machine-specific paths: `BASALT` defaults to the checkout holding the script, while `BASE` is a placeholder for the
directory holding `split-native-*.gguf`, `tokenizer/` and `mtp-bf16/`.

```sh
# Start in the background; waits for /v1/status loaded=true, then warms the model.
BASE="/path/to/Qwen4-35B-A3B" ./basalt_qwen4-tp2-nvlink-example.sh start

# Foreground mode: prints the ready URL and tails the server and engine logs (Ctrl-C stops).
BASE="/path/to/Qwen4-35B-A3B" ./basalt_qwen4-tp2-nvlink-example.sh up

# Enable strict JSON/tools grammar and use a GPU vision sidecar (GPU 2; -1 is CPU, 0 is GPU 0).
BASE="/path/to/Qwen4-35B-A3B" GRAMMAR=1 VISION_GPU=2 ./basalt_qwen4-tp2-nvlink-example.sh restart
```

The defaults are `DRAFT=dflash2` (`SPEC=7`), `GRAMMAR=0` (structured/tool grammar off), `VISION_GPU=-1` (CPU image encoder; `0` selects GPU 0), `BATCH=1`,
`QUANT=iq4nl` (`FNX_EXPERT_RAM_GIB=1.0` at 1M ctx), `PORT=8095`, `THINKING_LOOP_COVERAGE=0.7` (`--thinking-loop-coverage 0.7`,
set `0` to disable repeated-passage wrap-up), and `FNX_L39_ZERO_HEADS=1` (set `0` to keep `blk.39.attn_output` heads 9 & 12
unmodified). `start` and `restart` wait for the server to report `loaded=true` and run the warm-up; `up` runs in the
foreground, prints the ready URL once the server is loaded and continues tailing the logs; `stop`, `status` and `log` do what
their names say. The other overrides (`SPEC`, `LOOKUP`, `MAX_CONTEXT`, `GPUS`, `VISION`, `CACHE`, `BASALT`, `BASE`) are listed
in the script header.

### Benchmark: IQ4_NL

Measured on a two-card Turing (`sm_75`) TP2 setup over NVLink/CUDA P2P, with the IQ4_NL split-native pack, the
`rt-lr288-v2` MTP runtime, `--max-context 1048576`, int8 KV cache, `--spec 3 --lookup 15`, `FNX_EXPERT_RAM_GIB=2.0`,
`--conversation-cache-mib 0` (KV/prefix cache reuse disabled), temperature 0, thinking off, and at most 256 generated
tokens. Prompt token counts were exact at each tier. Prefill is the engine's prompt throughput and decode is its
predicted throughput (MTP enabled).

| Context tier | Metric | IQ4_NL MTP (`SPEC=3`, `2.0G` RAM) | IQ4_NL DFlash2 (`SPEC=7`, `1.0G` RAM, `CONF=0.45`) |
| --- | --- | ---: | ---: |
| Short conversation (40–62 tok; 48–512 out) | Prefill | **303.0 tok/s** (0.18 s; 54 tok) | **615.4 tok/s** (median: 420.6 / 615.4 / 686.6) |
| | Decode | **257.1 tok/s** (median of 3: 253.9 / 257.1 / 306.6) | **312.0 tok/s** (median of 3: 312.0 / 392.5 / 230.0) |
| 32K (31,147 / 32,000 tok) | Prefill | **7,255.3 tok/s** (4.29 s) | **7,517.0 tok/s** (4.257 s) |
| | Decode | **224.2 tok/s** (12.98 ms/round) | **283.6 tok/s** (71.4% acc, 12.20 ms/round) |
| 200K (199,999 / 200,000 tok) | Prefill | **7,019.8 tok/s** (28.49 s) | **7,204.6 tok/s** (27.760 s) |
| | Decode | **249.8 tok/s** (11.39 ms/round) | **303.0 tok/s** (77.8% acc, 12.61 ms/round) |
| 500K (500,000 tok) | Prefill | **6,316.5 tok/s** (79.16 s) | **6,510.8 tok/s** (76.795 s) |
| | Decode | **256.8 tok/s** (12.16 ms/round) | **301.2 tok/s** (77.6% acc, 13.08 ms/round) |
| 800K (800,000 tok) | Prefill | **5,792.2 tok/s** (138.12 s) | **5,985.8 tok/s** (133.650 s) |
| | Decode | **215.3 tok/s** (13.51 ms/round) | **281.7 tok/s** (73.1% acc, 15.67 ms/round) |

For MTP, the short-conversation figures are the medians of three 512-token runs (CSV, LRU, Math: prefill 253.2 / 383.4 / 303.0 tok/s; decode 257.1 / 253.9 / 306.6 tok/s), and long-context tiers generated 256 tokens at 32K and 800K, and 128 tokens at 200K/500K.
For DFlash2 (`dflash-Qwen4-35B-A3B-q4_0.pack` + `Q4_0` 106,299-token draft head, `405.7 MiB` VRAM on card 0, `279 / 692 MiB` free at `1M` ctx, `1,414,656` K/V pool positions free), the table reflects the latest lossless defaults: `FNX_DF2_CONF=0.45` (`FNX_DF2_ADAPT=0`), `FNX_DF2_EARLY=1` (early context overlap with verify tail), FP16 `HMMA.1688` attention, GPU `Q8_0` anchor dequant, `k_moe_down_iq4_nl_4l`, `k_idx_select` Pass 4 `uint4` block-skipping, multi-threaded `embed_rows`, `FNX_HC1=3`, `FNX_PF_ROUTER_F16=0`, and `FNX_EXPERT_RAM_GIB=1.0` (`607/10240` experts in RAM, `780,096` native KV positions before dynamic arena lending; `800K` lends `0.18 GiB` per card; mean drafter wall time **`1.31 ms/call`**). The three short runs (CSV 53→512 tok, LRU 40→512 tok, Math 46→48 tok) accepted `368/541` (`68.0%`), `399/496` (`80.4%`), and `26/46` (`56.5%`) drafts respectively, and long-context tiers (`32K`–`800K`) generated 256 tokens each. Greedy output is bitwise identical to `--draft none` (1,072/1,072 tokens verified). On a separate `8095` HTTP structured JSON run (382 tok), DFlash2 engine decode reached **396.0 tok/s** (`318/432` drafts, `309.4 tok/s` end-to-end).

These figures are from a clean-rebuild rerun of the same source and prompt set. Arena placement varied between that run and an earlier one (`280 / 1345 MiB` free, `1,328,064` pool positions, `0.68 GiB` lent at `800K`): the earlier run measured `250.5 tok/s` (`17.62 ms/round`) at `800K` against `281.7 tok/s` (`15.67 ms/round`) now, with the same `198/271` drafts and 58 rounds. The other long-context decode rates differed by about 1%–1.5%; keep that 800K spread in mind when comparing runs.

Notes on the latest optimization wave (compared to the previous DFlash2 defaults of Short `307.1 / 387.1 / 228.5 tok/s`, 32K `4.31 s` / `280.2 tok/s`, 200K `27.92 s` / `299.4 tok/s`, 500K `77.64 s` / `280.7 tok/s`, and 800K `135.83 s` / `258.4 tok/s`):

- **Enabled by default (lossless):** `k_moe_down_iq4_nl_4l` (`moe.cuh`, `max_err = 9.5e-7`), `k_idx_select` Pass 4 `uint4` block-skipping (`qsa.cuh`, `diff = 0`; 8-way privatized histogram was rejected after measuring `3.79 -> 3.77 ms` on skewed 800K scores), and multi-threaded `embed_rows` for `T >= 256` (`engine.cu`). In the round-2 run, long-context prefill improved by `-0.66 s` at 500K (`77.64 -> 76.98 s`) and `-1.80 s` at 800K (`135.83 -> 134.03 s`), and 500K decode moved from `280.7` to `297.5 tok/s` (256 tokens vs 128 in the prior run); single-shot Short CSV measured `11.99 ms/round`. 800K's decode round time has varied more between runs (`17.62` and `15.67 ms/round`), so treat that tier's decode as the least stable.
- **Kept opt-in (`FNX_PF_ROUTER_F16=1`, default `0`):** FP16 Tensor Core router GEMM (`prefill.cu`) sped up prefill (`32K` `4.16 s`, `200K` `27.27 s`, `500K` `76.56 s`, `800K` `135.55 s` in a 5-tier run), but rounding `L.router` to FP16 shifted borderline top-8 routing and caused Short CSV `--draft none` greedy output to diverge at token 169 against the FP32-router baseline (`none` vs `dflash2` still matched `1,064/1,064` tokens internally with `FNX_PF_ROUTER_F16=1`).
- **Kept at prior default (`FNX_HC1=3`):** ABBA alternating runs (2× RTX 2080 Ti, `250 W` power limit) with `k_moe_down_iq4_nl_4l` measured `FNX_HC1=3` at `1692 / 1624 ms` (mean `1658 ms`, `308.8 tok/s`) on Short CSV and `1343 / 1353 ms` (mean `1348 ms`, `379.8 tok/s`) on Short LRU, versus `FNX_HC1=5` at `1720 / 1632 ms` (mean `1676 ms`, `305.5 tok/s`) and `1347 / 1347 ms` (mean `1347 ms`, `380.1 tok/s`).

`SPEC=15` enables a 16-row MTP window; the engine's adaptive chain-length cutoff still chooses the verified
window per round. The launcher defaults to `DRAFT=dflash2` (`SPEC=7`, `dflash-Qwen4-35B-A3B-q4_0.pack`), while `DRAFT=mtp`
defaults to `SPEC=3` because the wider MTP window was not faster on the tested code and long-context prompts, and a fixed
16-row window was substantially slower. `MAX_CONTEXT` at or below
700000 keeps all 10240 routed experts in VRAM. At `1M` context, the launchers default to `FNX_EXPERT_RAM_GIB=1.0`
(raising short–500K decode by `3.7%–13.3%` over `2.0`; the Arena lends expert slots dynamically once the K/V pool
passes its own ~0.72–0.78M positions, measured at `0.18–0.68 GiB` by `800K` depending on the load).

On the same setup, 32K decode measured 239.5 tok/s with all routed experts resident against 221.1 tok/s with
`FNX_EXPERT_RAM_GIB=2.0`. At 1M the all-resident setting lends 2.11 GiB of experts per card to the K/V pool and
prefill measured 3339.9 tok/s against 4985.4 tok/s with the 2 GiB host budget, which is why the launcher keeps the
context-dependent policy. 32K decode measured 236.8 tok/s with adaptive `SPEC=15` against 239.5 tok/s with `SPEC=3`.

### System prerequisites

Peak compute throughput and NVLink direct P2P rely on two host kernel-level settings.

**1. Unlock full-speed FP16 Tensor Cores on RTX 2080 Ti (nlzy/turing-unlock)**

Consumer Turing (TU102) caps FP16 Tensor Core (FP32 accumulate) throughput by default. Installing and enabling the
turing-unlock kernel module restores full FP16 Tensor Core speed (the official cuBLAS M=N=K=2048 benchmark rises
from 55.7 to 91.4 TFLOPS; note that power draw under heavy load increases significantly—evaluate cooling and PSU
headroom at your own risk).

Install the module (Debian/Ubuntu example; requires kernel headers and the build toolchain):

```sh
git clone https://github.com/nlzy/turing-unlock.git
cd turing-unlock
make install   # detects the distro, builds and installs the DKMS package, and adds it to initramfs
```

The module does nothing by default unless it is explicitly targeted in the kernel command line. `targets=all`
unlocks all cards; individual cards can be named by their `lspci -D` PCI addresses, for example
`turing_unlock.targets=0000:21:00.0,0000:22:00.0`.

**2. Enable `iommu=pt` (required for TP2 NVLink P2P)**

The TP2 engine's NVLink P2P direct writes verify that every GPU's IOMMU group is in identity (passthrough) mode.
If the kernel defaults to DMA-FQ translation, P2P cannot be enabled and cross-GPU transfers fall back to a slow
host-memory relay (~6 GB/s) or trigger DMAR write faults.

**3. Add both options to the GRUB kernel command line (Ubuntu / Debian)**

```sh
sudo nano /etc/default/grub
```

Add `turing_unlock.targets=all` and `iommu=pt` to `GRUB_CMDLINE_LINUX_DEFAULT`. On Intel platforms where IOMMU is
off by default, or needs explicit enablement, use `intel_iommu=on iommu=pt`:

```text
GRUB_CMDLINE_LINUX_DEFAULT="quiet splash turing_unlock.targets=all iommu=pt"
```

```sh
sudo update-grub
sudo reboot
```

If `turing_unlock` exits with an error during boot, perform a full power-off cycle to release its reserved DMA
buffers before retrying.

**4. Verify after reboot**

```sh
# Confirm both parameters are present in the kernel command line.
cat /proc/cmdline

# Confirm turing_unlock successfully unlocked FP16 Tensor Cores.
journalctl -k -b | grep turing_unlock

# Confirm all GPU IOMMU groups are in identity mode (not DMA-FQ).
cat /sys/kernel/iommu_groups/*/type | sort | uniq -c
```

Both settings are active when all IOMMU groups show identity, `journalctl` confirms `turing_unlock` succeeded, and
the engine startup logs print `NVLink/CUDA P2P enabled between 2 cards`.

### Model download and format reproduction

The TP2 engine uses native files built from the Unsloth GGUF release. The conversion scripts are in
`tools/convert/`: `qwen4_split_native.py`, `qwen4_mtp_lr288.py`, `mtp_qwen4_rt.py`, `qwen4_split_gguf.py` and
`draft_vocab.py`; all are present.

**1. Model and file sources**

- Main model (UD-IQ4_NL), latest MTP and vision encoder (mmproj): [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`HF_ENDPOINT=https://hf-mirror.com` for the mainland China mirror).
- Trunk shard: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` (21.6 GB).
- Latest MTP (Dec 7+ release): `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2.0 GB).
- Vision encoder: `mmproj-F16.gguf` (899 MB).
- Alternative n-gram table: `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` (or `engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file`, IQ4_NL precision).
- Q8_0 precision n-gram table (PLE): from the Unsloth Q8_0 shard 2, or a standalone `Qwen4-35B-A3B-PLE-Q8_0.gguf` provided by Strata.

**2. Example download command**

```sh
export HF_ENDPOINT=https://hf-mirror.com   # omit if using Hugging Face directly

hf download unsloth/Qwen4-35B-A3B-GGUF \
    UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    mmproj-F16.gguf \
    --local-dir ./qwen4-src
```

Add `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf` to this command if you will use the second IQ4_NL
shard as the PLE source.

**3. One-command conversion and reproduction**

```sh
cd /path/to/basalt
OUT="/path/to/models/Qwen4-35B-A3B"
mkdir -p "$OUT"

# 1) Main model + PLE -> split-native-iq4nl-q8ple.gguf
#    Drops blk.40.*, splits merged tensors, pads HC to LR=288, requantizes down_exps to Q4_0, and appends the PLE.
python3 tools/convert/qwen4_split_native.py \
    --gguf ./qwen4-src/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q8_0.gguf \
    --out "$OUT/split-native-iq4nl-q8ple.gguf"

# 2) Draft vocabulary for the MTP runtime (whole int32 token ids).
#    Start from the shipped English subset, add the CJK scripts, and write the expanded list.
python3 tools/convert/draft_vocab.py \
    --gguf ./qwen4-src/UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
    --base src/models/qwen4exp/tp2/data/draft_vocab_en.bin \
    --add cjk \
    --out "$OUT/draft_vocab.bin"

# 3) Latest official MTP -> mtp-bf16/rt-lr288-v2
#    Uses mtp_qwen4_rt.py (no +1 norm offset), pads HC to LR=288, and converts the experts to q4_0.
DRAFT_VOCAB="${DRAFT_VOCAB:-$OUT/draft_vocab.bin}"
python3 tools/convert/qwen4_mtp_lr288.py \
    --gguf ./qwen4-src/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
    --out "$OUT/mtp-bf16/rt-lr288-v2" \
    --vocab "$DRAFT_VOCAB"
```

Passing `UD-IQ4_NL-00002-of-00002.gguf` or `engram-IQ4_NL.gguf_file` as `--ple-gguf` also works; the converter only
warns that the precision is not Q8_0. The MTP converter internally calls `mtp_qwen4_rt.py`; the split-native
converter internally uses `qwen4_split_gguf.py`.

The MTP runtime directory needs `draft_vocab.bin` (whole `int32` token ids). `qwen4_mtp_lr288.py` copies the file
passed to `--vocab`; if you already have a runtime's `draft_vocab.bin`, point `DRAFT_VOCAB` at it and skip the
generation step. `tools/convert/draft_vocab.py` reads the source GGUF tokenizer; the example above starts from the
shipped English subset and adds the CJK scripts, producing the 106,299-id list used by the reference runtime.

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

---

# XSLOT draft telemetry fixes + console hardening + expert heatmap restoration — dual-2080Ti production field report

# XSLOT 草稿遥测修复 + 监控台显示加固 + 专家热力图恢复——双 2080Ti 生产实测报告

## Background / 背景

This branch carries one full day of production field work on **Qwen4-35B-A3B TP2** (dual RTX 2080 Ti 22G, batch 2, MTP draft, ctx 524K): the console's draft/telemetry figures were systematically broken or misleading, and the hero numbers jumped around under multi-slot load. 26 commits on top of current `main` (`588bdc41c`), zero divergence, no forced rebase needed.

本分支承载一天生产实测的全部沉淀（Qwen4-35B-A3B TP2，双 2080Ti 22G，batch 2，MTP 草稿，ctx 524K）：控制台草稿/遥测数值曾系统性错乱，多槽负载下 hero 大数字乱跳。26 个提交干净叠在当前 main（`588bdc41c`）之上，零分叉。

## Engine side (C++): XSLOT draft telemetry, three breakpoints / 引擎侧：XSLOT 草稿遥测三层断点

1. `0dc8332c1` — field 4 semantics: it is **hits**, not misses; the parse mapping had them inverted (draft hit-rate was wrong)
   第 4 字段语义颠倒：是 hits 不是 misses，解析映射写反（草稿命中率显示错误）
2. `17b58f292` — the fully-resident early-return path skipped `cache_plan`, so GPU-side counters stayed zero even though everything worked; now the plan runs whenever `FNX_CONSOLE` counts, and hits are counted on the early-return path too
   全驻留 early-return 路径跳过 `cache_plan`，GPU 侧计数恒零；现改为只要 `FNX_CONSOLE` 在计数就跑 plan，early-return 路径也计 hits
3. `6623c9d37` — per-request hit rate never went through XSLOT at all: serve reads it from the **BDONE tail fields**; `sfnx finish_slot` BDONE extended to 12 fields (hits/lookups/offloaded/ssd), old 8-field format preserved when `FNX_CONSOLE` is off
   请求级命中率根本不走 XSLOT——serve 从 BDONE 尾字段取数；`sfnx finish_slot` BDONE 扩为 12 字段，`FNX_CONSOLE` 关闭时保持旧 8 字段格式（向后兼容）

Debug method, in case it helps future bisects: temporary `DEBUG-XSLOT` fprintf at each layer (engine.cu stat allocation, ffn_half cache_live/plan entry, sfnx STATS handler, emit_xslots), removed after locating.
调试方法备查：各层临时 DEBUG-XSLOT fprintf 定位后撤码。

## Console side (serve Python + web frontend) / 监控台侧（serve Python + 前端）

- **Draft display three-state fix** `c020ef8dc` (+ retention chain `df0d2bf82`, `68cc94e01`): the drafting column used to vanish entirely when all slots had no data, and showed "-" during prefill; running rows now fall back to the slot's kept figures, finish carries offered/accepted symmetrically, and the frontend keeps the column sticky once shown. Zero-window requests no longer erase a previous request's average draft window.
  草稿显示三态修复：全槽无数据时整列消失、prefill 期显 "-"；现 running 行回退槽位保持值、finish 对称携带 offered/accepted、前端粘柱；零窗口请求不再抹掉上一请求的平均窗口。
- **Hero figure chain**: `4712fd30c` hold through handover gaps (≤3 s, in-flight only); `24a8173a8` serve-side `_pp_hold` so chunk-granular PP lines no longer punch nulls into the hero chart; `777d08215` prefill figure follows **any** slot in prefill (`run_state` folds parallel requests into one state — a decode on another slot used to mask the reader); `cb110282f` the hold now lasts until the next *substantive* read (≥5000 new tokens) replaces it, so dual-decode and idle keep the round's own rate instead of dropping to whatever small continuation request finished last.
  hero 数值链：转换期保持（≤3s）→ serve 侧 _pp_hold 堵曲线 null 洞 → prefill 大数字池级 any 语义（并行 decode 不再掩蔽 reader）→ 保持值持续到下一次实质性读取（≥5000 新 token）为止，会话续流小读段不再顶掉 headline。
- **Badges & mobile**: slot badge stays visible when idle (0/N, tab width never jumps) `5657f7e7c`; mobile slot cards ended up as the stacked vertical scroll after the carousel experiment was reverted `5d9112226`→`6856fa808`.
  徽标空闲常驻 0/N；手机端轮播实验后回退为纵堆上下滑。
- **Layout polish series** `2e1a11367`…`04883ded0`: frozen 1600×900 design scaled by zoom, split centered, freed vertical space given to the lower panel, hero charts and expert map resized. *This part is opinionated — maintainers can drop these commits if the default re-flow is preferred.*
  布局打磨系列：冻结 1600×900 设计缩放、分割居中、空闲纵向空间给下方面板。**此部分偏个人口味，维护者不喜欢可单独丢弃这几颗 commit。**

## Expert heatmap restored: XMAP glow on TP2 / 专家热力图恢复：TP2 上的 XMAP 辉光

The console's expert honeycomb stayed a flat single-colour grid on this build. The glow layer needs the engine's per-cell `XMAP` telemetry, and the TP2 engine (`sfnx`) never emitted it — the desktop serve path carries that emission, but it is not compiled into `bin/basalt-tp2`. Ported in `46144fea7`: once armed with `STATS`, sfnx emits standard XMAP lines (at most two a second), aggregating `FNX_ROUTE_COUNT`'s per-expert pick tallies — tensor parallel, so card 0 routes every layer and its counts are the whole picture — into the 576 map cells via `core::expert_map_build`; homes are constant Vram for the resident deployment. Start-up needs `FNX_ROUTE_COUNT=1` plus `FNX_ROUTE_FILE=<path>` (the file is a write-only dump for offline analysis). Verified on both dual-Q5K and dual-IQ4NL containers: glow and ripple animations live, `experts_map` fully populated (10,240 pairs over 576 cells) under two-slot load.

控制台专家蜂窝在此构建上一度是平的单色网格：辉光层需要引擎的 per-cell `XMAP` 遥测，而 TP2 引擎（sfnx）从未发射过——桌面版 serve 路径有这套发射，但不会编进 `bin/basalt-tp2`。`46144fea7` 完成移植：STATS 武装后 sfnx 发射标准 XMAP 行（≤2 次/秒），把 `FNX_ROUTE_COUNT` 的 per-expert picking 计数——张量并行下 card 0 路由所有层，其计数即完整图景——经 `core::expert_map_build` 聚合为 576 格；常驻部署下 homes 恒为 Vram。启动需 `FNX_ROUTE_COUNT=1` + `FNX_ROUTE_FILE=<路径>`（该文件为只写落盘，供离线分析）。双 Q5K 与双 IQ4NL 容器均实测通过：辉光与涟漪动画正常，双槽负载下 `experts_map` 满数据（10,240 对 / 576 格）。

Heatmap restored — dual-Q5K (quality tier) under two-slot load:
热力图恢复——双 Q5K（质量档）双槽负载中：

![heatmap-q5k](https://raw.githubusercontent.com/kidultwoo/basalt-dual-2080ti22g-fixed/basalt-2080ti-nvlink-fixes-assets/shot-heatmap-q5k.png)

Same fix verified on dual-IQ4NL (daily tier):
同一修复在双 IQ4NL（日常档）验证通过：

![heatmap-q4](https://raw.githubusercontent.com/kidultwoo/basalt-dual-2080ti22g-fixed/basalt-2080ti-nvlink-fixes-assets/shot-heatmap-q4.png)

## Field numbers / 实测数据（dual 2080Ti, Q5K abl, ctx 524K）

- Prefill: ~218K-token prompt in 32 s @ **6,800 tok/s** (uncontended); a second concurrent reader settles at ~5,700 tok/s while the first slot decodes (scheduler contention, now documented on the panel itself)
  无竞争单读 ~218K token / 32s @ 6,800 tok/s；并发第二读手 ~5,700（调度竞争，非回归——面板口径已在注释中说明）
- Dual-slot simultaneous decode: ~250 + ~150 tok/s, 6,144-token generations saturating (end=length)
  双槽同解 ~250+~150 tok/s，6,144 token 拉满
- Draft acceptance 54–86% in production traffic; conversation-cache hits up to 100% on continuations
  生产流量草稿接受率 54–86%；续流会话缓存命中最高 100%

## Screenshots (after the fixes) / 修复后截图

Idle, both slots holding their last figures:
空闲态（双槽保持各自上一轮数值）：

![idle](https://raw.githubusercontent.com/kidultwoo/basalt-dual-2080ti22g-fixed/basalt-2080ti-nvlink-fixes-assets/shot-idle.png)

Both slots busy — prefill headline live at 6,606 tok/s while two requests decode:
双槽忙态——prefill 大数字 6,606 tok/s 实时激活，两请求同解：

![dual-busy](https://raw.githubusercontent.com/kidultwoo/basalt-dual-2080ti22g-fixed/basalt-2080ti-nvlink-fixes-assets/shot-dual-busy.png)

## Video / 视频

Douyin (Chinese), field test of the dual-2080Ti build: 《双2080Ti升级Basalt引擎起飞实测》
https://www.douyin.com/video/7725831067000655104

## Maintenance note / 维护说明

The branch (`turing-tp2-field-fixes`) lives on my fork (kidultwoo/basalt-dual-2080ti22g-fixed). If the fixes are not accepted as-is, I will keep maintaining them against upstream `main` on this branch — either way works for me. Happy to split, reword, or drop the layout-polish series on request.

分支常驻我的 fork。若不便按原样接受，我会在本分支上继续对着上游 main 自行维护——怎样都行。需要拆分/改写/丢弃布局系列随时说。

---

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- Use an R580 or newer NVIDIA driver on x64 and Linux Arm64. Windows Arm64 needs R616 or newer. See [driver and library requirements](docs/platforms.md#release-archives).
- Native installs need CUDA 13 cuBLAS at runtime. Source builds need the CUDA 13 toolkit, CMake 3.30+ for presets or 3.24+ for [manual configuration](docs/building.md), and GCC 13+ on Linux or MSVC 19.44+ on Windows. The presets use Ninja on Linux and Visual Studio 2022+ with the C++ workload on Windows.
- Check [memory sizing](docs/metrics.md) and [GPU placement](docs/configuration/gpus.md) before downloading a pack. With `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`, [supported older cards](docs/configuration/gpus.md#an-older-peer-card) can handle experts for selected models. The main GPU must be Blackwell.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Choose a [release](#prebuilt-release), [Docker](#docker) or a [source build](#build-from-source), then [load Qwen4](#load-qwen4).
This README follows `main`. For example, Hy4.1-flash support arrived after [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).
Check the README at your release tag for the features in that archive.

### Prebuilt release

Download the [latest archive](https://github.com/jesdga95/basalt/releases/latest) for your OS and CPU (Linux or Windows, x64 or Arm64).
Extract it and install [uv](https://docs.astral.sh/uv/getting-started/installation/). Substitute your extracted folder name below.
Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Continue with [the native installation check](#check-a-native-installation).

### Docker

Install Docker and the NVIDIA container runtime on the host. From a clean checkout, build the image before adding local
configuration or secrets. It includes the Python environment, cuBLAS and FFmpeg runtime libraries.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build just the Qwen4 and Flash-Next adapter, add `--build-arg BASALT_MODELS=qwen4exp` before the final dot.
See [architecture IDs](docs/building.md#building-only-some-models) for other choices. Skip ahead to [load Qwen4](#load-qwen4).

### Build from source

The release preset creates `.venv` and fetches uv if needed.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

See [building](docs/building.md#building-only-some-models) to select architectures or opt into the deprecated Qwen3.6-35B-A3B with `-DBASALT_MODELS=qwen35moe`.

### Check a native installation

Run `bin/basalt doctor` (PowerShell `.\bin\basalt.exe doctor`) after installing a release or building from source.
It checks the driver, GPU, cuBLAS and Python packages and warns if FFmpeg is missing. See the
[installation guide](docs/install.md) and [cuBLAS setup](docs/platforms.md#release-archives) for missing libraries.

### Load Qwen4

This example uses one Blackwell card. From the Basalt folder on the host, use [uv](https://docs.astral.sh/uv/getting-started/installation/) to download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

For a native install, save this as `basalt_config.json` in the Basalt folder. Relative paths start at the config file's directory.
For Docker, save it as `appdata/basalt/basalt_config.json` and change `model` to `/models/Qwen4-35B-A3B-NVFP4.basalt`.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

### Start the server

For **native installs**, [check the configuration](docs/configuration/config-check.md) before starting. In PowerShell use `.\bin\basalt.exe` in both commands.

```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

For **Docker**, make sure UID 1000 can write to `appdata/basalt` (mounted at `/data`) and read the pack under `models/`.
Run these commands from the checkout. See [container permissions](docs/platforms.md#container-image) and [hardened deployment](docs/platforms.md#hardened-deployment).

```sh
docker run --rm -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  --entrypoint basalt basalt config check /data/basalt_config.json

docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" \
  -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 \
  basalt
```

### Try a chat

The server can answer requests at <http://127.0.0.1:8080/health> while weights are loading. Wait for `"loaded": true`,
then open the [web console](docs/console.md) at <http://127.0.0.1:8080> or use a second terminal.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs reduce memory use by storing weights at lower bit rates. Compare [pack sizes and quality against BF16](docs/precision/index.md),
including [DeepSeek 1214 and 1017](docs/precision/deepseek41.md#1214-stq-packs) and [ERNIE 5.5](docs/precision/ernie55.md).
Check the [model guide](docs/models/index.md) for supported GPU layouts and context limits.

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and the opt-in Qwen3.6-35B-A3B support video.
Enable `--vision` (`--vision dynamic` for Muse Glimmer) and install the FFmpeg runtime libraries for native installs.
See [video requests and limits](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Setup:** [web console](docs/console.md), [GPU configuration](docs/configuration/gpus.md), [configuration validation](docs/configuration/config-check.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4.1-flash](docs/models/hy41-flash.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [GLM-5.3-Flash](docs/models/glm-5-3-flash.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by [DumiFlex](https://github.com/DumiFlex) (MIT).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
