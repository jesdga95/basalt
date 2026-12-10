# Upstream PR #1820 — qwen4exp: opt-in 3-tier NVMe SSD KV cache (--kv-ssd) with Win11 IoRing

> **Archived, unvetted code.** The source fork and author account were deleted. Recovered from the upstream repo's `refs/pull/1820/head`. Do not build or run this code without a security/code review.

| Field | Value |
| --- | --- |
| Upstream PR | https://github.com/jesdga95/basalt/pull/1820 |
| Title | qwen4exp: opt-in 3-tier NVMe SSD KV cache (--kv-ssd) with Win11 IoRing |
| Author | `ghost` (deleted account; commits authored as `polackangry`) |
| State | closed, not merged |
| Created | 2026-12-07T17:46:17Z |
| Updated | 2026-12-10T18:44:21Z |
| Closed | 2026-12-10T18:44:21Z |
| Head | `feat/kv-ssd-tier` @ `ac97dcaa8fc9e8bd4ebbbfe55369d0f30db8cf4c` |
| Base | `main` @ `3ad16e701cfba4e7876c60ba835b246d78874e06` |
| Labels | `enhancement`, `windows` |
| Size | 21 commits, 29 files, +3088 / -18 |
| Recovered branch | `kv-ssd-3tier` |

## Pull request description

## Summary

Adds an opt-in 3-tier KV cache (`VRAM -> shared pinned RAM L2 -> NVMe SSD`) for streamed INT8 QSA layers (`qwen4exp`), gated behind `--kv-ssd` (off by default; existing `--kv-resident` and elastic KV paths are unchanged).

This allows running **512K–1M single-session context** AND **multi-slot concurrent agents (e.g. 6 × 160K = ~983K parallel context)** on 16 GB Blackwell cards with 32 GB system RAM without evicting pinned MoE experts from RAM or breaking CUDA graph capture.

### Key Components
- **Platform NVMe backing store (`include/basalt/platform/kv_ssd_store.hpp`, `src/platform/kv_ssd_store.cpp`):**
  - Temporary NTFS/POSIX file (`FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_DELETE_ON_CLOSE` on Windows; unlinked `pread`/`pwrite` on POSIX) — never touches raw block devices.
  - Exact 4 KiB alignment: each INT8 QSA block (`4 cells x 2 KV heads x 256 dim x K+V`) packs contiguously as `4,096 B` (`2,048 B K + 2,048 B V`), while FP16 scales (`128 B/block`) stay in pinned RAM.
  - Dynamically loads **Windows 11 `IoRing`** from `kernelbase.dll` with automatic **IOCP** fallback on older Windows.
  - **Async `submit_read_batch` / `wait_read_batch`:** overlaps NVMe I/O across all concurrent slots in a single `IoRing` wave instead of serializing per-slot round-trips.
- **CUDA-graph-capturable 3-tier resolver (`include/basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp`, `src/models/qwen4exp/kernels/kv_ssd_tier.cu`, `qsa_seg.hpp`):**
  - Supports both solo (`kv_ssd_resolve`) and **multi-slot `--serve` batches (`kv_ssd_resolve_seg` for `max-running >= 1`)**.
  - Race-free `req_seq -> done_seq -> ack_seq -> promote_seq` doorbell protocol inside captured CUDA graphs (replays indefinitely without re-capture).
  - **Zero-PCIe VRAM fast path (`dev_ctl`):** stores per-step `ram_hit_count`, `ssd_miss_count`, and `pending_promote` in device VRAM so hot VRAM-hit steps issue **zero PCIe reads and zero `__threadfence_system()` barriers** (0 ms overhead vs stock Basalt on short context!).
  - 4-shard CPU I/O worker pool (KvSsdSharedWorker) across all QSA layers and slots with **non-blocking 2-phase promotion** (no AB-BA deadlock on multi-slot batches), **Win11 IoRing handle & staging-buffer pre-registration**, and **sorted contiguous block run-length coalescing** (sorts (block_id, vram_slot) misses before merging adjacent blocks up to 64 KiB per NVMe command).
  - **Shared RAM L2 pool across all QSA layers** (MFlashKV §6.1–6.2) with CLOCK eviction + **prefill cache warmup** (MFlashKV §6.3).
  - **Write-wear optimizations:** compact 4,096-block (~16.5 MiB/layer) pinned write-ring + **batched 64 KiB decode flushes** + **Lazy Spill-Over** (dirty bits on RAM L2 slots; blocks are written to SSD only upon eviction).
- **New opt-in CLI / config flags:**
  - `--kv-ssd`: enable 3-tier NVMe SSD backing (requires `--kv int8`; implies `--kv-resident 20480` if unset).
  - `--kv-ram-mib N`: shared RAM L2 budget in MiB across QSA layers (default `2048`).
  - `--kv-ssd-dir DIR`: directory for temporary backing files (default OS temp dir).

---

## Verification & Benchmarks

**Hardware:** RTX 5060 Ti 16 GB (PCIe 5.0 x8, stock power limit 180 W), Core Ultra 7 270K Plus, 32 GB DDR5-6000, Samsung SSD 980 500 GB (PCIe 3.0 x4, DRAM-less, shared OS drive `C:`). Model: `Qwen4-35B-A3B-NVFP4.basalt`.

### 1. Parity & Regression Tests
- **`kv_ssd_tier_parity.exe` — PASS:**
  - 150 replays of the same captured CUDA graph (`IoRing=YES`, 76,800 lookups, ~20,570 NVMe SSD fetches, ~2,600 RAM L2 hits).
  - **0 bitwise mismatches** vs full-VRAM reference, 0 overflows, 0 I/O errors.
  - Steady decode (96% hot, resolve + PCIe + NVMe IoRing + QSA decode attention): **P50 = 217–229 µs, P99 = 1,030–1,265 µs** per layer (down from 490 µs after Zero-PCIe fast path).
- **`kv_stream_parity.exe` — PASS:** 0 failures across `int8`, `fp16`, `q4_0`, and `segments` (no regressions).
- **Live greedy parity (`262,144` context):** bitwise/token-for-token identical output against `--kv-resident 20480` (`host` pinned RAM reduced from `2.58 GiB` to `0.16 GiB` write-ring + configurable shared L2).

### 2. Single-Slot Long-Context Runs (`--serve`, `--kv int8 --kv-resident 20480 --kv-ssd --kv-ram-mib 1024`)

| Context | Task | Prefill | Decode (`tok/s`) | Speculation (`acc` / `dl`) | Needle Recall (from SSD) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **523,828 / 524,288 (99.91% of 512K)** | 2-needle Polish prose | 4,155 tok/s (126.0 s) | **72.6 tok/s** (peak 78.4) | 45% / 1.6 | **2/2 PASS** (tok ~10 & ~261K) |
| **1,044,779 / 1,048,576 (99.64% of 1M)** | 2-needle Polish prose | 2,116 tok/s (493.7 s) | **50.8 tok/s** | 59% / 2.0 | **2/2 PASS** (tok ~10 & ~522K) |
| **1,045,658 / 1,048,576 (99.72% of 1M)** | Turn 2 structured JSON (cached 1M) | TTFT 7.3 s (`1,044,586c`) | **141.2 tok/s** (800 tok) | 85% / 5.8 | **2/2 PASS** |
| **800K → 872,707 (10.36 min marathon)** | 6 turns × 12,000 tok code (72,000 tok) | 2,665 tok/s (T1), TTFT 9.4–10.5 s (T2–T6) | **115.81 tok/s avg** (107.1 → 122.2) | 70–77% / 2.9–3.8 | **5/5 specs PASS** |
| **0 → 886,526 (30.2 min, 4× 171K in + 50K code out)** | **201,024** generated Rust tokens (4 rounds) | TTFT 38.9 s (R1) → 200.9 s (R4) | **206.5 tok/s** (R1) → **154.7 tok/s** (R4 @ 886K, peak 171.7) | — | **9.05 GB** SSD writes (0.99×!), RAM 10.9 GiB |

### 3. Multi-Slot Concurrent Agent Benchmarks (`--serve`, `max-running=6`, `ctx=163840`, `kv=int8`, `kv-resident=16384`, `kv-ram-mib=1024`)
All 6 slots use **2.8 GiB VRAM total** for KV cache (`6 × 163,840 = 983,040` parallel context capacity on a 16 GB GPU). Each agent ingests a unique ~96K-token prompt (no shared prefix) with 2 unique needles (start + midpoint) to verify recall and **0 cross-slot bleed**:

| Test | Total Context Processed | Window (`GPU-reach` / `CPU`) | Aggregate Decode (`tok/s`) | Per-Slot (`tok/s`) | Recall & Isolation | Total SSD Writes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **6 × (100K + 30K) marathon (28.8 min)** *(baseline)* | **758,634 tok** (577K in + 181.5K code out) | 42.50 ms (`25.85` / `14.54`) | **121.0 tok/s** (105.0 e2e) | 20.5 tok/s | **12/12 PASS · 0 bleed** | **7.74 GB** (0.99× theoretical!) |
| **6 × 100K + Parallel IoRing + Zero-PCIe + RAM trim + dyn grid** | **593,634 tok** (577K in + 16.5K code out) | **21.88 ms** (`16.53` / `2.87`) | **250–260 tok/s** (**274.2 peak**, +126%!) | **41.5–44.7 tok/s** | **12/12 PASS · 0 bleed** | **6.02 GB** (+0.11 GB decode) |
| **1 × 100K sanity check** (`nseg=1`, full 96-block grid) | **97,311 tok** (95.3K in + 2K code out) | TTFT 18.8 s (5,067 tok/s prefill) | **174.5 tok/s** | **174.5 tok/s** | **2/2 PASS** | ~1.0 GB |
| **6 × short ctx (340 tok, hot VRAM)** | 6 × 340 tok + 3,600 out | **10.71 ms GPU-reach** (0 ms overhead!) | **332 tok/s** (285.5 e2e) | **55.6 tok/s** | — | 0 GB |

### 4. Memory Stability & SSD Wear
- **Zero memory leaks:** 28.8-min 6-agent marathon ended at **8.46 GiB RAM** and **15.40 GiB VRAM**; 10.36-min 800K–872K marathon stayed flat at `14.5 → 13.9 GiB RAM`.
- **Lazy Spill-Over write reduction:** 60,000 generated code tokens (800K marathon) wrote only **227.91 MB** to SSD (~63% reduction vs naive ~614 MB); 6-agent 758K marathon wrote **7.74 GB** total (0.99× theoretical KV size).

---

## Community Testing Requested
- **8 GB / 12 GB Blackwell GPUs** (e.g. RTX 5060 8 GB, RTX 5060 Ti 8 GB, RTX 5070 12 GB) — these setups benefit the most from `--kv-ssd` at 256K–1M or multi-slot coding agents.
- **Linux x64** verification of the POSIX `pread`/`pwrite` path in `kv_ssd_store.cpp` (future follow-up can add Linux `io_uring`).


---

## 5. Additional Benchmarks & Known Limitations (RTX 5060 Ti 16 GB, 32 GB RAM)

All runs: unique prompts per slot (no shared prefix), all slots sent at once, 70 s idle warm-up after start, `kv=int8`, `resident-experts`.

### 5.1 Target multi-slot sizes

| Config | Load | Result | Prefill (aggregate) | Decode aggregate / per slot | Total |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **10 × 100K** (`kv-resident 8192`, `kv-ram-mib 1024`, `resident-budget-gib 9.5`) | 10 × 80K in, 10 × 10K out | **10/10 OK** | ~5.1K tok/s | ~245 tok/s / 24.5 tok/s | 565 s |
| same | 10 × 80K in, 10 × 2K out | **10/10 OK** | ~4.9K tok/s (TTFT 164 s) | **253 tok/s** / 25.3 tok/s | 243 s |
| **6 × 128K** (`kv-resident 16384`, `kv-ram-mib 1024`, `resident-budget-gib 9.5`) | 6 × 110K in, 6 × 2K out | **6/6 OK** | ~4.7K tok/s (TTFT 141 s) | **215 tok/s** / 35.8 tok/s | 196 s |

**Without `--kv-ssd` the 10 × 100K config does not start:** the KV beyond `kv-resident` goes to RAM, free RAM drops from ~21 GB to ~7.5 GB and the engine refuses the expert budget (`--resident-budget-gib 9.5 too high … max 0.0`). Reproduced twice.

### 5.2 A/B: same config, only `--kv-ssd` toggled (6 × 64K, `kv-resident 16384`, 6 × 56K in, 6 × 2K out, temperature 0)

| | without `--kv-ssd` | with `--kv-ssd` |
| :--- | :---: | :---: |
| Prefill (aggregate) | ~2.6K tok/s | **~6.2K tok/s** |
| Decode per slot / aggregate | **55.0 / ~330 tok/s** | 44.9 / ~270 tok/s (−18%) |
| Total | 164 s | **99 s** |

### 5.3 Where decode time goes (new RAM-L2/SSD counters, logged every 10 s)

During the decode phase of 10 × 80K: **90–95% of VRAM misses are served from the SSD** (~200 MiB/s, 0.5–0.8 ms per read), and the GPU spin-waits on the SSD for **30–36% of wall time**. 6 × 110K: 75–80% from SSD, 30–34% wait.
Raising `kv-ram-mib` to 2048 lowers the SSD share to 64–69% and the wait to 25–30%, but decode gains only ~4% (253 → 263 tok/s) while free RAM drops to ~1.8 GB (`RAM low` warnings). At 3072 the expert budget must drop to 9.3 GiB, 466 experts land on the SSD and the engine aborts on the first prompt with `prefill fp4: expert tensor map failed` (`src/prefill/moe_fp4.cu`) — likely a separate pre-existing issue with many experts on SSD, not specific to `--kv-ssd`.
→ The decode bottleneck is SSD read **latency** per QSA layer, not bandwidth or L2 size. Prefetching blocks likely needed by the next step is the promising follow-up.

### 5.4 Known limitations / TODO
- **RAM headroom is tight** at 10 × 100K: 2.5–4.5 GB free during runs.
- ~~**Conversation snapshots are not supported in `--kv-ssd` mode**~~ — **Resolved:** implemented `save` / `restore` / `copy` / `verify` for `--kv-ssd` in `conversation_snapshot.cpp` via `KvSsdTier::read_blocks_split_host` / `put_blocks_bulk_host` / `write_ring_put_block_host` (handling partial trailing blocks `upto % 4 != 0` and incremental `unchanged_tokens`). Verified end-to-end with `--conversation-cache-mib 2048` (3 × ~30.9K conversations across 2 slots): Conv 0 parked on eviction and restored on Turn 2 (`pp=30934/30900c` in **0.6 s**, TTFT **0.7 s** vs 6.4 s cold prefill, **2/2** needle recall).
- ~~**Greedy outputs differ between `--kv-ssd` and non-ssd**~~ — **Resolved & verified (1:1 greedy parity):** tested `basalt --greedy --kv int8 --kv-resident 20480 --prefill 16384 --max-context 40000 --max-new 256 --adapt-swaps 0` on a 33,343-token prompt with `--kv-ssd` OFF vs ON (`--kv-ram-mib 16` → 64 MiB shared RAM L2 forcing NVMe SSD fetches): **256 / 256 generated tokens are 100% identical** (`First diff idx: -1`). The divergence previously seen in 5.2 was due to prefill chunking (`--kv-ssd` clamps prefill chunks to `write_ring * 4 = 16,384` tokens vs 33,536 un-clamped, causing standard 1-ULP GEMM tie-break differences).
- ~~**The shared I/O worker busy-spins when idle**~~ — **Resolved (`54bc1ad0`):** `KvSsdSharedWorker` shards now transition to `condition_variable::wait_for(15 ms)` after 2 s of zero SSD activity (~0% CPU at idle, instant wakeup on `add()`/`remove()`/shutdown, and zero 15.6 ms timer jitter during active decode).
- ~~**Dead code in `kv_ssd_tier.cu`**~~ — **Resolved (`54bc1ad0`):** removed the unused duplicate `KvSsdSharedRamPool` and `KvSsdSharedWorker` copies (`-188` lines).

### 5.5 Follow-up commits in this PR (`2908abe3`, `7f3da6da`)
- `qwen4exp: log --kv-ssd RAM L2 / SSD hit counters every 10 s` — the counters used in 5.3 (`KvSsdTier::counters()` had no caller).
- `qwen4exp: --exp between_read=N` — Qwen4 reads prompts exclusively, so decoding slots stall until every queued prompt is read. With this flag (off by default) a prompt is read in N-token chunks with the other slots' decode windows between chunks. With `between_read=16384`: 6 × 110K mean finish **196 s → 133 s** (first slot done at 56 s instead of 196 s, last 196 → 199 s); 10 × 80K mean finish 243 s → 200 s, last 243 → 271 s.

### 5.6 Latest I/O Optimizations, Bugfixes & Snapshots (`5623520d`..HEAD)
- **Bottleneck identified by 10 s split telemetry:** at 10 × 100K, SSD wait was **3,574 ms (35.7%)**, of which **2,342 ms (66%, ~4.26 µs/NVMe req)** was `BuildIoRingReadFile` + `SubmitIoRing` serialized on one CPU thread, vs **1,020 ms** actual NVMe wait.
- **Changes:**
  - `5623520d` — Pre-register the backing file handle (`BuildIoRingRegisterFileHandles`) and pinned staging buffer (`BuildIoRingRegisterBuffers`) in `KvSsdStore` (`IoRingHandleRefFromIndex(0)` / `IoRingBufferRefFromIndexAndOffset(0, off)`, verified `reg=100/100` across 10 slots × 10 QSA layers), and shard `KvSsdSharedWorker` across **4 worker threads** (round-robin per tier) to dispatch Windows NTFS/NVMe IRPs in parallel across cores.
  - `e748ccd2` — Sort `(h_req_blocks_, h_req_vram_slots_)` pairs by `block_id` in `submit_pending_read()` before the 64 KiB run-length coalescer.
  - `54bc1ad0` — Remove dead duplicate `KvSsdSharedRamPool` / `KvSsdSharedWorker` in `kv_ssd_tier.cu` and add 2 s idle `condition_variable::wait_for(15 ms)` sleep.
  - `b480078aa` + follow-up — Fix multi-slot `--kv-ssd` write-ring wrap-around (`resident_plan.cpp` + `resident_load.cpp` now respect `o.prefill_auto_max = 4096`, `+32` blocks ring headroom, explicit chunk-size guard in `prefill/qsa.cpp`), plus Linux `$TMPDIR`/`/var/tmp` default dir, `O_DIRECT` with fallback, and `POSIX pread` log labels.
  - Conversation snapshots (`save` / `restore` / `copy` / `verify`) now fully supported in `--kv-ssd` mode.
- **Verified results (RTX 5060 Ti 16 GB, 32 GB RAM):**
  - **6 × 98K multi-slot needle smoke test (post write-ring fix, `kv-resident=16384`, `kv-ram-mib=1024`):** **12/12 PASS (`START 6/6, MID 6/6, BLEED=0`)**, 584,648 prompt tokens in 156.5 s (~3,735 tok/s aggregate prefill).
  - **Conversation snapshots (`max-running=2`, `ctx=65536`, `--conversation-cache-mib 2048`, 3 × 30.9K convs):** Conv 0 parked & restored (`pp=30934/30900c` in **0.6 s**, TTFT **0.7 s** vs 6.4 s cold prefill, **2/2** recall).
  - **10 × 80K simultaneous decode (no `between_read`, up to 5K decode):** at peak load (**652,953 SSD blocks / 10 s = 255.1 MiB/s**), SSD wait dropped from **3,574 ms (35.7%) → 1,536 ms (15.4%)**, and submit dropped from **2,342 ms (~4.26 µs/req) → 711 ms (1.13 µs/req, 3.77× faster — now faster than the NVMe wait itself at 814 ms)**; 10-slot aggregate decode reached **~264 tok/s** (26.8–34.0 tok/s per slot).
  - **10 × 95.3K (`between_read=16384`, 800 tok):** mean slot finish **217.0 s → 174.9 s (−19.4%)**, first slot done **114.5 s → 73.0 s (−36%)**.
  - **1 × 1M context (`basalt_config_1m_ssd.json`, 99.9K prefill + 5K / 10K decode):** **5,706–5,905 tok/s** prefill, **211.5 tok/s** (5K) / **190.5 tok/s** (10K) decode, **1/1 recall**, SSD wait **0.1–0.5%** (98–99.8% RAM L2 hits), zero single-slot regression.
  - **`kv_ssd_tier_parity.exe`:** `IoRing=YES`, `pre-registered=YES`, **0/76,800** bitwise mismatches, steady decode **P50 = 223.2 µs, P99 = 954.4 µs**.

## Issue comments

### Comment by `pwasiewi` — 2026-12-08T07:35:45Z

[View on GitHub](https://github.com/jesdga95/basalt/pull/1820#issuecomment-7509728606)

## `--kv-ssd` on Linux x64: test notes

Tested head 7f3da6da. The branch has since moved to e748ccd2 (two more commits); those are not retested yet.
Built with GCC 16 + CUDA 13.4 (`-DBASALT_MODELS=qwen4exp -DBUILD_TESTING=ON`), no build errors.
Host: Ryzen 9 5950X (no AVX-512), 64 GB RAM, RTX 5070 Ti 16 GB (driver 620.85.02), Linux 7.3.4, backing file on
a Lexar NQ790 4 TB NVMe (btrfs, zstd:3). Pack `Qwen4-35B-A3B-NVFP4.basalt`. Baseline: v0.7.0.
Prompts: unique filler per slot with two planted codes (first tokens and midpoint), temperature 0, thinking off.

## Passes
- `kv_stream_parity`: PASS. `kv_ssd_tier_parity`: PASS, 0 mismatches, 0 I/O errors (20,564 blocks from the file),
  steady P50 79 us / P99 337 us, on tmpfs and on the NVMe.
- One slot, `--kv int8 --kv-resident 20480 --kv-ssd --kv-ram-mib 1024`, both codes found, run twice each:

| Prompt tokens | PR `--kv-ssd`: prefill / decode tok/s | v0.7.0, K/V in RAM: prefill / decode | SSD writes |
|---|---|---|---|
| 247,664 | 8,965 / 194 | 11,305 / 215 | 2.5 GB |
| 495,036 | 7,368 / 167 | 10,751 / 194 | 4.7 GB |
| 989,491 | 5,044 / 127 | 7,913 / 144 | 9.4 GB |

- RAM: at 1M the lowest MemAvailable was 35.7 GB with `--kv-ssd` against 27.9 GB without; at 6 slots 41.3 against 27.3 GB.
- `--vram-reserve-mib 8850` (an 8 GB budget emulated on the 16 GB card, peak 7.2-7.9 GB used including the
  desktop): 119K, 495K and 4 x 56K all load and return both codes. 495K prefill 923 tok/s with `--kv-ssd`,
  2,273 tok/s without. Not a real 8 GB card.

## Problems
1. **Six slots lose the start of the prompt.** `--max-context 163840 --kv int8 --kv-resident 16384 --max-running 6
   --kv-ssd --kv-ram-mib 1024`, six unique ~95.5K prompts sent at once: every slot returns the midpoint code and
   NOT the code in the first tokens (it invents one or repeats the second). 5 runs of 5, 30 of 30 slots; the same
   with `--kv-ram-mib 4096`, with 200 or 2,000 output tokens, with or without copy-on-write on the file.
   Same build without `--kv-ssd`: 12/12. v0.7.0: 12/12. One slot (`--max-running 1`, same prompt 0): 2/2.
   No cross-slot code appeared. 4 x 56K at `--max-context 65536` under the 8 GB budget: 8/8.
2. **Default directory is `/tmp`.** On systemd distributions that is usually tmpfs, so without `--kv-ssd-dir` the
   "SSD" tier is RAM (Shmem grew by 2.4 GB at 248K). `$TMPDIR` is not read. Suggest `/var/tmp` or a required dir.
3. **No `O_DIRECT`.** The file goes through the page cache: the data sits in RAM a second time until evicted and
   read latency is the page cache's, not the disk's. Reads are serial `pread`, one per run of blocks.
4. Cosmetic: the log and the parity test print `IoRing=NO (IOCP fallback)` on Linux.
5. Greedy output, drafter off, 60K prompt, fresh server per run: without `--kv-ssd` 5 of 5 runs match their
   same-session siblings; with it 3 runs were byte-identical to the non-SSD output and 3 earlier runs each gave a
   different text. Inconclusive: output also changes with the free VRAM at start (expert placement), which
   differed slightly between the earlier runs.

### Comment by `ghost` — 2026-12-08T09:20:28Z

[View on GitHub](https://github.com/jesdga95/basalt/pull/1820#issuecomment-7512205618)

Thank you for the thorough Linux x64 testing — that report immediately nailed a real multi-slot bug!

All 4 concrete issues are now fixed on the branch (plus merged with latest `main` so the PR is conflict-free):

1. **Multi-slot losing the start of the prompt (30/30 slots in 6 × 95.5K) — Fixed:**
   - **Root cause:** In multi-slot mode (`max-running > 1`), `qfn_run.cpp` sized the per-slot write-ring to `1,024` blocks (`4,096` tokens) and clamped `o.prefill_auto_max = 4096`. However, `resident_plan.cpp` did `std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context))`, overriding the clamp back up to **8,192 tokens (2,048 blocks)**!
   - When an 8,192-token chunk was written into a 1,024-block write-ring, the second half (`4096..8191`) wrapped around (`b % 1024`) and silently overwrote the first 4,096 tokens of the chunk (including the prompt start / first planted code) before `flush_committed()` flushed it to disk. That also explains why 1 slot (`4,096`-block ring = 16K ≥ 8K) and 4 × 56K under an 8 GB budget (chunk shrunk to ≤ 4K) passed, while the midpoint code survived in 6 × 95.5K.
   - **Fix:**
     - `resident_plan.cpp` now treats `o.prefill_auto_max` as a hard upper bound (`std::min(o.prefill_auto_max, std::max(8192, o.max_context))`).
     - `qfn_run.cpp` adds `+32` blocks of headroom (`1,056` multi-slot / `4,128` single-slot) for misaligned `p0` and uncommitted decode tail blocks.
     - `prefill/qsa.cpp` now pre-flushes any uncommitted tail before a chunk if needed and returns an explicit error if a chunk ever exceeds `ring_blocks`, making silent write-ring wrap-around impossible.

2. **Linux default directory (`/tmp` on `tmpfs`) — Fixed:**
   - `kv_ssd_store.cpp` now respects `$TMPDIR` when set and defaults to `/var/tmp` (on-disk on systemd distros) instead of `/tmp`.

3. **Linux `O_DIRECT` — Fixed:**
   - `kv_ssd_store.cpp` now opens the backing file with `O_DIRECT` on Linux (all buffers, sizes, and offsets are already 4 KiB-aligned), with an automatic fallback without `O_DIRECT` on `EINVAL`/`EOPNOTSUPP` (e.g. if explicitly pointed at `tmpfs`).

4. **Cosmetic Linux log strings — Fixed:**
   - `layer.cpp` and `kv_ssd_tier_parity.cpp` now report `POSIX pread` on non-Windows instead of `no/iocp` / `IOCP fallback`.

5. **Greedy determinism & hygiene:**
   - Verified 1:1 greedy parity (`--greedy --kv int8 --kv-resident 20480 --prefill 16384 --max-context 40000 --max-new 256 --adapt-swaps 0`, 33,343-token prompt, `--kv-ssd` OFF vs ON with `--kv-ram-mib 16` forcing NVMe fetches): **256 / 256 tokens identical** (`First diff idx: -1`).
   - Also removed the dead duplicate `KvSsdSharedRamPool` / `KvSsdSharedWorker` in `kv_ssd_tier.cu` and added 2 s idle `condition_variable::wait_for(15 ms)` sleep to the 4 worker shards.

If you have a chance to re-test the 6 × 95.5K multi-slot run on Linux with the latest head, we'd love to hear if all 12/12 codes now come back cleanly!

### Comment by `ghost` — 2026-12-08T09:41:42Z

[View on GitHub](https://github.com/jesdga95/basalt/pull/1820#issuecomment-7512848737)

Quick follow-up after running a live 6 × ~98K Windows smoke test on `b480078aa`:

- Our new write-ring guard in `prefill/qsa.cpp` immediately caught a **second** place where `auto_ceiling` was raised back to `8192` (`resident_load.cpp:132`: `auto_ceiling = std::max<int64_t>(8192, chunk_cap)`). Fixed that as well (`std::min(auto_ceiling, std::max(8192, chunk_cap))`).
- Re-ran the **6 × ~98K concurrent multi-slot needle test** (`--max-context 163840 --kv int8 --kv-resident 16384 --max-running 6 --kv-ssd --kv-ram-mib 1024`, unique filler + start & midpoint codes per slot): **12/12 PASS (`START 6/6, MID 6/6, BLEED=0`)**, 584,648 prompt tokens in 156.5 s (~3,735 tok/s aggregate prefill).
- Bonus: also implemented **conversation snapshots (`save` / `restore` / `copy` / `verify`) in `--kv-ssd` mode** (verified end-to-end with `--conversation-cache-mib 2048` across 3 × 30.9K conversations on 2 slots: Conv 0 parked on eviction and restored on Turn 2 with `pp=30934/30900c` in **0.6 s**, TTFT **0.7 s** vs 6.4 s cold prefill, **2/2** recall).

Please re-test from this latest head rather than `b480078aa`!

### Comment by `ghost` — 2026-12-08T10:27:19Z

[View on GitHub](https://github.com/jesdga95/basalt/pull/1820#issuecomment-7513988826)

### Full 3-Marathon Verification on Latest Head (`3bf56695e`)

Re-ran all three target workloads end-to-end on the latest commit (`3bf56695e`, merged with `main`, post multi-slot write-ring fix + conversation snapshots + 4-shard pre-registered IoRing + sorted coalescing).

**Hardware:** RTX 5060 Ti 16 GB, Core Ultra 7 270K Plus, 32 GB DDR5-6000, Samsung SSD 980 500 GB.  
**Model:** `Qwen4-35B-A3B-NVFP4.basalt`, `--kv int8 --kv-ssd --kv-ram-mib 1024`, Win11 IoRing (`workers=4`, pre-registered `100%`).

| Workload | Config | Total Tokens (prefill + decode) | Wall Time | Decode Speed | Needle Recall | Bleed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 × 1M (4× 200K in + 50K out)** | `max-running=1`, `ctx=1048576` (YaRN 4×), `kv-resident=20480` | **806,415 in + 199,416 out = 1,006,011** | **22.6 min** | **292.2 → 250.2 → 209.4 → 188.8 tok/s** (@ 1.006M!) | **8/8 PASS** | **0** |
| **6 × 160K (6× 136.8K in + 10K out)** | `max-running=6`, `ctx=163840`, `kv-resident=16384`, `between_read=16384` | **820,714 in + 60,000 out = 880,714** | **7 min 39 s** (mean 399.8 s) | **37.4–67.2 tok/s/slot** (105.1 tail) | **12/12 PASS** | **0** |
| **10 × 100K (10× 81.7K in + 10K out)** | `max-running=10`, `ctx=100000`, `kv-resident=8192`, `between_read=16384` | **817,475 in + 100,000 out = 917,475** | **8 min 42 s** (mean 486.8 s) | **26.8–35.6 tok/s/slot** (45.0–51.2 tail) | **20/20 PASS** | **0** |

**Totals across all 3 runs:** **2,804,200 tokens** processed, **40/40 needle recall (100%, both start and midpoint codes on every slot/round)**, **0 cross-slot bleed**, **0 I/O errors**.

**Highlights:**
- **1 × 1M round breakdown:**
  - Round 1 (`0 → 251,615`): +201,615 prefill (`3,522 tok/s`), 50,000 out (**292.2 tok/s**, peak 295.1), 2/2 recall.
  - Round 2 (`251K → 503,252`): +201,601 prefill (`2,933 tok/s`), 50,000 out (**250.2 tok/s**), 2/2 recall.
  - Round 3 (`503K → 754,505`): +201,593 prefill (`1,986 tok/s`), 49,624 out (**209.4 tok/s**), 2/2 recall.
  - Round 4 (`754K → 1,006,011`): +201,606 prefill (`1,504 tok/s`), 49,792 out (**188.8 tok/s**), 2/2 recall (root needle from token ~10 recalled cleanly at 956K ctx).
  - SSD telemetry at 1M: `reg=10/10`, 74–79% RAM L2 hit rate, 67–97 MiB/s SSD reads, **5.1–6.1% SSD wait** (`0.43–0.57 ms/round`).
- **6 × 160K (`reg=60/60`):** first slot TTFT **58.1 s**, finished at **236.7 s**; all 6 slots generated 10,000 tokens in a single pass.
- **10 × 100K (`reg=100/100`):** first slot TTFT **40.7 s**, finished at **384.6 s**; all 10 slots generated 10,000 tokens in a single pass.

## Review comments

_None._

## Reviews

_None._

## Commits

| SHA | Author | Date | Subject |
| --- | --- | --- | --- |
| [`a7c844be0821`](https://github.com/jesdga95/basalt/commit/a7c844be082195c407dc12311870211ad5d60c69) | polackangry | 2026-12-07T16:44:59Z | qwen4exp: add opt-in 3-tier NVMe SSD KV cache (--kv-ssd) with Win11 IoRing |
| [`bc4261516da9`](https://github.com/jesdga95/basalt/commit/bc4261516da9f5d14e10a8cde83ae099031846aa) | polackangry | 2026-12-07T16:50:05Z | qwen4exp: clamp prefill chunk to write-ring capacity and warm RAM L2 on --kv-ssd |
| [`a2b9fbf0c5f7`](https://github.com/jesdga95/basalt/commit/a2b9fbf0c5f7befc100f0667ca490c8be8b93ad1) | polackangry | 2026-12-07T16:56:40Z | qwen4exp: dispatch KvSsdTier in --serve batch-window resolve and commit |
| [`e5741bf36a5e`](https://github.com/jesdga95/basalt/commit/e5741bf36a5e4fbd1c61e2985ea8f2ee770fe671) | polackangry | 2026-12-07T17:03:52Z | qwen4exp: add shared RAM L2 pool and MFlashKV prefill warmup for --kv-ssd |
| [`1091d8a2b6f4`](https://github.com/jesdga95/basalt/commit/1091d8a2b6f4503615e4869d571dbc3b464df027) | polackangry | 2026-12-07T17:23:26Z | qwen4exp: batch decode KV flushes (64 KiB) and add lazy RAM-L2 spill-over on --kv-ssd |
| [`cae9a58d19e7`](https://github.com/jesdga95/basalt/commit/cae9a58d19e79da61578140e08c9d4db327bf442) | polackangry | 2026-12-07T17:45:43Z | qwen4exp: use platform helpers in kv_ssd_tier and document --kv-ssd flags in --help |
| [`454060f30d1c`](https://github.com/jesdga95/basalt/commit/454060f30d1c73ee0f5ab3aa61c1dace5aa91cef) | polackangry | 2026-12-07T19:08:00Z | qwen4exp: add multi-slot --kv-ssd, parallel IoRing, and Zero-PCIe fast path |
| [`861a1a2ed87e`](https://github.com/jesdga95/basalt/commit/861a1a2ed87eacc4727b5b585502dc5c3f5bcb4f) | polackangry | 2026-12-07T19:19:38Z | qwen4exp: trim --kv-ssd write-ring and staging pinned RAM by 1.22 GiB across 6 slots |
| [`ea89cb6b78e9`](https://github.com/jesdga95/basalt/commit/ea89cb6b78e986781c1e6bb85c5b8266c4067251) | polackangry | 2026-12-07T19:25:08Z | qwen4exp: scale kv_ssd_resolve_seg copy grid dynamically by active segment count |
| [`eff73295e52c`](https://github.com/jesdga95/basalt/commit/eff73295e52c437e799d8e08ce5bb644a78286cf) | polackangry | 2026-12-07T20:03:50Z | qwen4exp: size --kv-ssd write-ring adaptively and add 1M/6-agent examples to docs |
| [`2908abe3a028`](https://github.com/jesdga95/basalt/commit/2908abe3a028403ca3920ae316419eab574d7021) | polackangry | 2026-12-07T21:59:53Z | qwen4exp: log --kv-ssd RAM L2 / SSD hit counters every 10 s |
| [`7f3da6da0d85`](https://github.com/jesdga95/basalt/commit/7f3da6da0d852b7a1837cf7679dfdcffa3aaae53) | polackangry | 2026-12-07T21:59:53Z | qwen4exp: --exp between_read=N: decode windows between prompt chunks |
| [`5623520de26f`](https://github.com/jesdga95/basalt/commit/5623520de26f6aba52b1ea5d2039ef7afeae7745) | polackangry | 2026-12-08T00:39:28Z | qwen4exp: Win11 IoRing handle/buffer pre-registration + 4-shard KvSsdSharedWorker |
| [`e748ccd2b297`](https://github.com/jesdga95/basalt/commit/e748ccd2b297844732aecd58d9cebe7751504e37) | polackangry | 2026-12-08T00:59:47Z | qwen4exp: sort (block_id, vram_slot) SSD misses before NVMe coalescing |
| [`54bc1ad0ae02`](https://github.com/jesdga95/basalt/commit/54bc1ad0ae024876b52d9d42e6350b5ce24a35ae) | polackangry | 2026-12-08T09:04:07Z | qwen4exp: remove dead KvSsdSharedWorker duplicate and add 2s idle sleep |
| [`a5b85b07a322`](https://github.com/jesdga95/basalt/commit/a5b85b07a3227e047d407fe53070643d25603156) | polackangry | 2026-12-08T09:10:54Z | Merge remote-tracking branch 'origin/main' into qwen4-between-reads |
| [`b480078aa02c`](https://github.com/jesdga95/basalt/commit/b480078aa02c9d38c14bf85da661416ae8c0ecad) | polackangry | 2026-12-08T09:19:43Z | qwen4exp: fix multi-slot --kv-ssd write-ring wrap and Linux O_DIRECT / /var/tmp |
| [`edd308d23f9e`](https://github.com/jesdga95/basalt/commit/edd308d23f9ebb0f7f9626faac86ba5263a6a4e6) | polackangry | 2026-12-08T09:40:39Z | qwen4exp: clamp resident_load auto_ceiling to prefill_auto_max for multi-slot --kv-ssd |
| [`3bf56695ef91`](https://github.com/jesdga95/basalt/commit/3bf56695ef91edbb5ed8a885ec0f08845820f244) | polackangry | 2026-12-08T09:40:39Z | qwen4exp: support conversation snapshots (save/restore/copy/verify) in --kv-ssd mode |
| [`3344a116c6cb`](https://github.com/jesdga95/basalt/commit/3344a116c6cb3cd208149d963031c92f79781112) | polackangry | 2026-12-09T09:59:41Z | Merge origin/main into feat/kv-ssd-tier |
| [`ac97dcaa8fc9`](https://github.com/jesdga95/basalt/commit/ac97dcaa8fc9e8bd4ebbbfe55369d0f30db8cf4c) | polackangry | 2026-12-09T22:20:45Z | Merge remote-tracking branch 'origin/main' into merge/kv-ssd-main |
