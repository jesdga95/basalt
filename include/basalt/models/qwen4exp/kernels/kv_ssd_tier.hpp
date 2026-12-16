// include/basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp - 3-tier (VRAM -> pinned RAM L2 -> NVMe SSD) KV cache
// for streamed QSA layers in INT8 or NVFP4, fully capturable inside CUDA graphs.
//
// Layout (QSA block: 4 cells x 2 KV heads x 256 head_dim):
//   - INT8:  K codes 2,048 B + V codes 2,048 B (code_bytes 4,096) plus 64 B + 64 B of fp16 scales kept apart.
//   - NVFP4: K 1,152 B + V 1,152 B (code_bytes 2,304) of 18-byte block_q4_0 slots that carry their own E4M3
//            scales (kv_q4.cu's fp4_group), so there are no separate scale arrays.
//   - On SSD (KvSsdStore): 1 block = one 4,096 B disk slot ([K][V] then zero padding), since direct I/O needs
//     4 KiB-aligned offsets and sizes.
//   - In pinned, device-mapped RAM:
//       * INT8 only: scales for ALL blocks (128 B/block -> 32 MiB/layer at 1M, always in RAM);
//       * `n_ram_slots` code slots of `code_bytes` (L2 cache, so NVFP4 fits 1.78x the blocks of INT8)
//         + `ram_table[n_blocks]` (block -> ram_slot or -1);
//       * `staging_codes` (max_miss x 4 KiB disk slots, pinned, 4 KiB-aligned, device-mapped) for IoRing fetches.
//   - In VRAM (L1): existing KvStreamMap + QsaAttnPools (unchanged).
//
// Inside a captured CUDA graph:
//   1. `kv_stream_resolve` (VRAM CLOCK) produces miss_block[0..n_miss-1] -> miss_slot[0..n_miss-1].
//   2. `kv_ssd_resolve` partitions misses into RAM-L2 hits vs SSD misses, rings the CPU worker (`req_seq`) if any
//      block is on SSD, copies RAM-L2 hits (+ INT8 scales) to VRAM in parallel with IoRing, waits on `done_seq` (only
//      when `req_count > 0`), copies fetched blocks from `staging_codes` to VRAM, and sets `ack_seq` so the CPU
//      worker can safely promote them into RAM-L2 while the GPU computes attention and the next 3 GDN layers.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/platform/kv_ssd_store.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::kernels {

inline constexpr uint32_t kKvSsdDiskBytes = 4096;      ///< one block's slot on SSD and in staging (direct-I/O aligned)
inline constexpr uint32_t kKvSsdInt8HalfBytes = 2048;  ///< INT8: K or V codes per block
inline constexpr uint32_t kKvSsdFp4HalfBytes = 1152;   ///< NVFP4: K or V block_q4_0 slots per block (8 rows x 144 B)
inline constexpr uint32_t kKvSsdScaleBytes = 64;       ///< INT8: K or V fp16 scales per block (32 uint16_t = 64 B)

/// One part of a tier block, as conversation_kv_source's four readers see it (parts 0-3).
enum KvSsdPart : int { kKvPartK = 0, kKvPartV = 1, kKvPartKScale = 2, kKvPartVScale = 3 };

/// The block format a tier moves: INT8 codes with separate scales, or NVFP4 slots with their scales inline.
struct KvSsdLayout {
    uint32_t half_bytes = kKvSsdInt8HalfBytes;  ///< K or V bytes per block (a multiple of 16)
    bool has_scales = true;                     ///< INT8: separate fp16 scales; NVFP4: none
    uint32_t code_bytes() const { return 2 * half_bytes; }
    static KvSsdLayout int8() { return {kKvSsdInt8HalfBytes, true}; }
    static KvSsdLayout fp4() { return {kKvSsdFp4HalfBytes, false}; }
};

/// The host pointers of a pinned write-ring: block `b` sits at `b % blocks` (`half_bytes` of K codes and of V codes;
/// INT8 also 32 K and 32 V fp16 scales, null for NVFP4).
struct KvSsdHostRing {
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    uint16_t* k_scale = nullptr;
    uint16_t* v_scale = nullptr;
    int64_t blocks = 0;
    uint32_t half_bytes = kKvSsdInt8HalfBytes;
};

/// A pinned, device-mapped write-ring of `blocks` blocks of `layout`: `dev` (device pointers, `ring_blocks` set:
/// INT8 k_q/v_q and scales, NVFP4 k_q4/v_q4) for the appends, `host` for the flushes, `base` for `kv_ssd_ring_free`.
/// false: no pinned memory.
bool kv_ssd_ring_alloc(int64_t blocks, KvSsdLayout layout, KvHostPools& dev, KvSsdHostRing& host, void*& base);
void kv_ssd_ring_free(void* base);
/// Block `block` from ring `src` to ring `dst` (host copies; each ring at `block % its blocks`, the same layout).
void kv_ssd_ring_copy_block(const KvSsdHostRing& src, const KvSsdHostRing& dst, int64_t block);

/// Pinned, device-mapped doorbell + request ring shared between GPU (inside CUDA graph) and CPU I/O worker.
struct alignas(64) KvSsdRing {
    volatile uint32_t req_seq = 0;      ///< GPU -> CPU: incremented when req_count > 0
    volatile uint32_t req_count = 0;    ///< GPU -> CPU: number of SSD-only misses in this call
    volatile uint32_t done_seq = 0;     ///< CPU -> GPU: set to req_seq once staging_codes is filled
    volatile uint32_t ack_seq = 0;      ///< GPU -> CPU: set to req_seq once GPU finished reading staging_codes
    volatile uint32_t promote_seq = 0;  ///< CPU -> GPU: set to req_seq once staging_codes is promoted to RAM L2
    volatile uint32_t abort = 0;        ///< CPU -> GPU: permanent shutdown kill-switch (1 = tier shutting down;
                                        ///< shutdown also sets done_seq and promote_seq to gpu_seq)
    volatile int32_t committed_blocks = 0; ///< CPU -> GPU: blocks < committed_blocks are on SSD/RAM L2; >= are in write_ring
    volatile uint32_t gpu_seq = 0;      ///< GPU-private monotonic counter (allows infinite graph replay)
    uint32_t ram_hit_count = 0;         ///< GPU-private: misses served from RAM L2 in this call
    volatile uint32_t ram_busy = 0;     ///< GPU -> CPU: 1 while resolve/RAM-copy accesses RAM L2 codes
    uint64_t total_ram_hits = 0;        ///< cumulative misses served from RAM L2
    uint64_t total_ssd_misses = 0;      ///< cumulative misses served from SSD
    uint64_t total_ssd_calls = 0;       ///< cumulative calls that touched SSD (req_count > 0)
};

/// Device-accessible view passed by value to CUDA kernels (all addresses fixed for CUDA graph capture).
struct KvSsdTierDev {
    KvSsdRing* ring = nullptr;          ///< device-mapped KvSsdRing
    int32_t* ram_table = nullptr;       ///< (n_blocks,) device-mapped: block -> ram_slot or -1
    uint8_t* ram_codes = nullptr;       ///< (n_ram_slots * code_bytes) device-mapped pinned RAM L2 codes
    uint8_t* ram_slot_ref = nullptr;    ///< (n_ram_slots,) device-mapped CLOCK ref bits: the kernel sets them on RAM L2 hits (perf P4)
    uint16_t* ram_k_scale = nullptr;    ///< INT8: (n_blocks * 32) device-mapped pinned K scales; NVFP4: null
    uint16_t* ram_v_scale = nullptr;    ///< INT8: (n_blocks * 32) device-mapped pinned V scales; NVFP4: null
    uint8_t* staging_codes = nullptr;   ///< (max_miss * kKvSsdDiskBytes) device-mapped pinned SSD fetch staging
    int32_t* req_blocks = nullptr;      ///< (max_miss,) device-mapped: block ids to read from SSD
    int32_t* req_vram_slots = nullptr;  ///< (max_miss,) device-mapped: destination VRAM slots for SSD misses
    int32_t* dev_ctl = nullptr;         ///< (4,) device-only VRAM counters: [0]=ram_hits, [1]=ssd_misses, [2]=pending_promote
    int32_t* ram_hit_blocks = nullptr;  ///< (max_miss,) device-side scratch: RAM L2 hit block ids
    int32_t* ram_hit_rslots = nullptr;  ///< (max_miss,) device-side scratch: RAM L2 slot ids
    int32_t* ram_hit_vslots = nullptr;  ///< (max_miss,) device-side scratch: destination VRAM slots
    KvHostPools write_ring{};           ///< optional pinned write-ring for uncommitted tail blocks (ring_blocks > 0)
    int64_t n_blocks = 0;
    int64_t n_ram_slots = 0;
    int64_t max_miss = 0;
    uint32_t half_bytes = kKvSsdInt8HalfBytes;  ///< K or V bytes per block (VRAM page, write-ring, RAM L2)
    uint32_t code_bytes = 2 * kKvSsdInt8HalfBytes;  ///< RAM L2 slot stride
    bool has_scales = true;             ///< INT8: copy scales and read k_q/v_q; NVFP4: k_q4/v_q4 only
};

struct KvSsdCounters {
    uint64_t ram_hits = 0;
    uint64_t ssd_misses = 0;
    uint64_t ssd_calls = 0;
    uint64_t ssd_io_errors = 0;
    bool using_ioring = false;
    bool ioring_registered = false;
    const char* backend = nullptr;   ///< the store's backend name ("IoRing", "IOCP", "POSIX pread")
};

struct KvSsdPinnedBytes {
    uint64_t shared_l2 = 0;       ///< process-wide shared RAM L2 codes + CLOCK ref bits
    uint64_t scales = 0;          ///< INT8 per-block fp16 scale arrays (0 for NVFP4)
    uint64_t staging_tables = 0;  ///< staging_codes + ram_table + req_* + KvSsdRing (+ private L2)
    uint64_t write_rings = 0;     ///< attached pinned write-rings across active tiers
    int64_t tiers = 0;            ///< active KvSsdTier count
    uint64_t total() const { return shared_l2 + scales + staging_tables + write_rings; }
};

/// Owns the backing SSD file (KvSsdStore), pinned RAM L2 cache, scales (INT8), staging buffer, and CPU I/O thread
/// for one streamed INT8 or NVFP4 QSA layer.
class KvSsdTier {
public:
    KvSsdTier() = default;
    ~KvSsdTier();

    KvSsdTier(const KvSsdTier&) = delete;
    KvSsdTier& operator=(const KvSsdTier&) = delete;

    /// Initialize for `n_blocks` total blocks of `layout`, `n_ram_slots` L2 RAM cache slots (or shared pool if
    /// `use_shared_ram`; every tier of the process must then use the same layout), and `max_miss` max VRAM slots.
    bool init(const std::string& ssd_dir, int64_t n_blocks, int64_t n_ram_slots, int64_t max_miss,
              KvSsdLayout layout, std::string* err = nullptr, bool use_shared_ram = false,
              int64_t shared_total_slots = 0);
    void shutdown();

    bool is_ready() const { return ready_; }
    const KvSsdTierDev& dev() const { return dev_; }

    /// Host-side write of a committed block (K and V `half_bytes` each; INT8 also 64 B K and V scales, which
    /// NVFP4 passes as null). Writes scales to RAM, codes to SSD, and optionally inserts into RAM L2.
    bool put_block_host(int64_t block_id, const uint8_t* k_codes, const uint8_t* v_codes,
                        const uint16_t* k_scale, const uint16_t* v_scale, bool cache_in_ram = false);

    /// Bulk sequential write of `n` contiguous blocks starting at `first_block` (fast prefill / test load).
    /// `packed_codes` must be 4 KiB-aligned, `n * kKvSsdDiskBytes` bytes ([K][V][zero padding] per block);
    /// the scales are null for NVFP4.
    bool put_blocks_bulk_host(int64_t first_block, int64_t n, const uint8_t* packed_codes_aligned,
                              const uint16_t* k_scales, const uint16_t* v_scales);

    /// Evict all blocks from RAM L2 (blocks remain on SSD; useful for tests / reset).
    void clear_ram_cache();

    /// Reset for a new conversation: clears RAM L2 and sets committed_blocks = 0.
    void reset();
    /// Rewind a branched/restored conversation to `pos_cells`: reloads any non-block-aligned partial tail block back
    /// into the write-ring, lowers `committed_blocks`, and invalidates RAM L2 / pending writes at or above `keep_blocks`.
    bool rewind(int64_t pos_cells, int64_t page_size = 4);

    /// Attach the layer's pinned write-ring (`dev_ring` has device-mapped pointers and `ring_blocks > 0`;
    /// `h_*` are the corresponding host pointers for CPU-side flushing to SSD).
    /// `h_k`/`h_v` are the K and V codes (INT8 k_q/v_q, NVFP4 k_q4/v_q4); the scales are null for NVFP4.
    void attach_write_ring(const KvHostPools& dev_ring, const uint8_t* h_k, const uint8_t* h_v,
                           const uint16_t* h_k_scale, const uint16_t* h_v_scale);

    /// Flush newly committed complete blocks `[committed_blocks .. new_committed_blocks)` from the attached
    /// write-ring into RAM L2 (lazy spill-over to SSD on eviction when `cache_in_ram=true`) or directly to SSD.
    /// When `force=false` (decode path), batches writes until at least `kDecodeFlushMinBlocks` (16 blocks)
    /// accumulate in the write-ring to eliminate small-write amplification.
    bool flush_committed(int64_t new_committed_blocks, bool cache_in_ram = true, bool force = false);
    /// The same from another ring of this tier's layout (a prompt path's own, `ring` holds the blocks to flush at
    /// `block % ring.blocks`).
    bool flush_committed_from(const KvSsdHostRing& ring, int64_t new_committed_blocks, bool cache_in_ram, bool force);
    /// The attached write-ring's host pointers.
    KvSsdHostRing write_ring_host() const;

    /// Stage `[0 .. n_blocks)` from SSD/RAM L2 + write-ring into a device staging pool (for prefill chunks).
    bool stage_to_device(const KvHostPools& stage, int64_t n_blocks, void* stream) const;

    /// Read `[first_block .. first_block + n_blocks)` from SSD/RAM L2 + write-ring into caller-provided
    /// split host buffers (K codes: n*half_bytes, V codes: n*half_bytes; INT8 also K/V scales: n*32 u16 each,
    /// null for NVFP4).
    bool read_blocks_split_host(int64_t first_block, int64_t n_blocks,
                                uint8_t* k_dst, uint8_t* v_dst,
                                uint16_t* k_scale_dst, uint16_t* v_scale_dst) const;

    /// Read just one part of `[first_block .. first_block + n_blocks)` into `dst` (n_blocks * unit bytes; unit =
    /// `half_bytes` for K/V codes, `kKvSsdScaleBytes` for the scales). Committed blocks come from RAM L2 / SSD / the
    /// write-ring exactly like `read_blocks_split_host`, but only the requested part is fetched -- a per-part reader
    /// moves ~1/4 of the bytes instead of all four sections. Scales are RAM-resident and never touch the SSD.
    /// `dst` is only used at all for the code parts.
    bool read_part_host(KvSsdPart part, int64_t first_block, int64_t n_blocks, uint8_t* dst) const;

    /// Write a single (e.g. partial trailing) block into the pinned write-ring without advancing `committed_blocks`.
    bool write_ring_put_block_host(int64_t block_id, const uint8_t* k_src, const uint8_t* v_src,
                                   const uint16_t* k_scale_src, const uint16_t* v_scale_src);

    int64_t committed_blocks() const { return h_ring_ ? (int64_t) h_ring_->committed_blocks : 0; }
    const KvSsdLayout& layout() const { return layout_; }

    /// Read cumulative counters.
    KvSsdCounters counters() const;
    /// Page-locked host memory held by this tier instance (4 KiB-rounded mapped allocations; excludes shared L2).
    uint64_t pinned_scales_bytes() const { return pinned_scales_bytes_; }
    uint64_t pinned_staging_tables_bytes() const { return pinned_staging_tables_bytes_; }
    uint64_t pinned_bytes() const { return pinned_scales_bytes_ + pinned_staging_tables_bytes_; }
    /// Process-wide shared RAM L2 pool pinned bytes currently allocated (0 when released / unused).
    static uint64_t shared_ram_pinned_bytes();
    /// Exact 4 KiB-rounded pinned-RAM estimators shared between KvSsdTier::init() and memory planning.
    static uint64_t estimate_shared_ram_pinned_bytes(int64_t total_slots, KvSsdLayout layout);
    static uint64_t estimate_tier_pinned_bytes(int64_t n_blocks, int64_t max_miss, KvSsdLayout layout);
    bool is_gpu_ram_busy() const { return h_ring_ && h_ring_->ram_busy != 0; }
    void clear_ram_table_entry(int32_t block) {
        if (h_ram_table_ && block >= 0 && block < dev_.n_blocks) h_ram_table_[block] = -1;
    }
    void restore_ram_table_entry(int32_t block, int32_t rsl) {
        if (h_ram_table_ && block >= 0 && block < dev_.n_blocks) h_ram_table_[block] = rsl;
    }

private:
    /// Read committed blocks `[first .. first + nb)` into `tmp_packed` (4 KiB disk slot stride) atomically across
    /// RAM L2 (under pool mutex when shared), pending eviction writes, and NVMe SSD without TOCTOU or 0-block reqs.
    bool read_committed_chunk(int64_t first, int64_t nb, uint8_t* tmp_packed) const;
    /// Shared committed-range core of `read_blocks_split_host` / `read_part_host`.
    bool fetch_committed_range(int64_t first_block, int64_t n_blocks,
                               const std::function<void(int64_t, int64_t, const uint8_t*)>& out) const;

public:

    /// Warm RAM L2 with a list of block IDs (MFlashKV §6.3 prefill warmup: blocks selected by the last ~512 prompt
    /// tokens are loaded from SSD into RAM L2 in one IoRing batch before decode starts).
    bool warm_blocks_host(const int32_t* block_ids, size_t count);

    /// Called by the shared I/O worker thread: non-blocking RAM L2 promotion once GPU acks staging_codes.
    bool poll_promote();

    /// Shared I/O worker thread only: true while a finished read waits for its RAM L2 promotion.
    bool promote_pending() const { return pending_promote_seq_ != 0; }

    /// Shared I/O worker thread only: NVMe requests submitted so far.
    uint64_t worker_nvme_requests() const { return worker_nvme_reqs_; }

    /// Called by the shared I/O worker thread: coalesce contiguous misses and submit async IoRing read batch.
    bool submit_pending_read();

    /// Called by the shared I/O worker thread: wait for submitted IoRing read batch and wake GPU (`done_seq`).
    void finish_pending_read();

    /// Called by the shared RAM L2 pool when evicting a block owned by this tier (persists to SSD if `dirty`).
    void on_shared_evict(int32_t old_block, int32_t rsl, bool dirty);

    /// @brief Drain deferred dirty-eviction writes on the shard worker thread, outside the shared RAM pool
    /// mutex (perf H2). Called by KvSsdSharedWorker at the top of every round; readers meanwhile serve the
    /// not-yet-written blocks from the bounce copies (see find_pending). force=true (shutdown / pre-read) waits
    /// for a concurrent drain instead of skipping, returning true iff the batch drained cleanly.
    bool has_pending_evict_writes() const { return pending_count_.load(std::memory_order_acquire) != 0; }
    bool drain_evict_writes(bool force = false);
    /// @brief Drain only the pending entries whose block is in `blocks[0..n)` (perf O1): the pre-read guard in
    /// submit_pending_read needs the blocks about to be read from SSD to be on SSD first, not the whole queue.
    /// force=true waits out a concurrent drain. Returns true iff every selected entry wrote cleanly.
    bool drain_blocks(const int32_t* blocks, uint32_t n, bool force = false);

    /// @brief Test-only seam invoked inside drain_locked() right after the pending batch is copied and before any
    /// write_blocks I/O -- the exact window the reset()-vs-in-flight-drain stale-KV race lives in. Lets a test
    /// block a drain mid-batch to make reset()'s exclusion deterministic. Null in production (a no-op branch);
    /// guarded by pending_mu_. See reset_vs_inflight_drain in kv_ssd_tier_parity.cpp.
    void set_drain_pre_io_hook(std::function<void()> h);

    /// @brief Test-only seam: overrides the next finished read's result so a test can exercise the read-failure
    /// recovery path deterministically (zeros staging and advances done_seq/promote_seq without promoting into
    /// RAM L2; the store's own I/O still runs and completes). Null in production: false.
    void set_read_fail_test(bool f);

private:
    int32_t alloc_ram_slot_and_evict_locked(int32_t new_block, bool dirty = false);
    void ram_slot_put_packed_private(int32_t block, const uint8_t* packed_codes, bool dirty, bool overwrite_existing);
    void ram_slot_put_split_range_private(int64_t first, int64_t n, const uint8_t* k_base, const uint8_t* v_base,
                                          int64_t rb, bool dirty);
    /// Write one RAM L2 slot to its disk slot (through an aligned bounce buffer when `code_bytes` is not 4 KiB).
    bool write_ram_slot_to_ssd(int32_t block, int32_t rsl);

    /// @brief Defer a dirty slot's SSD write: copy the slot into a pending-write bounce (a cheap memcpy under the
    /// pool lock) and let drain_evict_writes do the I/O later. Returns false when the queue is full, the copy
    /// fails, or the tier is not ready -- callers must then write inline.
    bool queue_evict_write(int32_t block, int32_t rsl);
    /// @brief Read-path serving of a pending (not yet written) eviction: copies `bytes` of the bounced slot
    /// into `dst` and returns true; false when the block has no pending write. `bytes` is layout_.code_bytes()
    /// (the slot stride), NOT the whole 4 KiB disk slot -- an NVFP4 slot is 2304 B and a 4096 B copy would
    /// overflow a smaller destination. dst == nullptr is a pure membership check.
    bool find_pending(int64_t block, uint8_t* dst, size_t bytes) const;
    /// @brief Body of drain_evict_writes once drain_busy_ is held: copy the pending list (leaving it in place),
    /// run the coalesced write_blocks, remove exactly the landed entries by seq. Callers MUST hold drain_busy_.
    /// Returns true if all entries in the batch wrote cleanly (or list was empty).
    bool drain_locked();
    // Deferred dirty-eviction writes (perf H2): the bounce copy and its queue entry. Defined before DrainItem,
    // which holds a shared_ptr<const PendingBuf>.
    struct PendingBuf {
        uint8_t bytes[kKvSsdDiskBytes];
    };
    struct PendingEntry {
        uint64_t seq = 0;
        std::shared_ptr<const PendingBuf> data;
    };
    /// @brief One pending-drain entry: a block id, the seq it was queued under, and its bounce copy.
    struct DrainItem {
        int32_t block = -1;
        uint64_t seq = 0;
        std::shared_ptr<const PendingBuf> data;
    };
    /// @brief Write one drained batch (already copied out of pending_map_) coalesced and erase the landed
    /// entries by seq. Shared by drain_locked (whole queue) and drain_blocks (pre-read subset). Callers MUST
    /// hold drain_busy_; `gen` is the pending_gen_ the batch was copied under.
    bool drain_batch(std::vector<DrainItem>&& batch, uint64_t gen);

    bool ready_ = false;
    KvSsdLayout layout_{};
    basalt::platform::KvSsdStore store_;
    KvSsdTierDev dev_{};

    // Host pointers for pinned allocations
    KvSsdRing* h_ring_ = nullptr;
    int32_t* h_ram_table_ = nullptr;
    uint8_t* h_ram_codes_ = nullptr;
    uint16_t* h_ram_k_scale_ = nullptr;
    uint16_t* h_ram_v_scale_ = nullptr;
    uint8_t* h_staging_codes_ = nullptr;
    int32_t* h_req_blocks_ = nullptr;
    int32_t* h_req_vram_slots_ = nullptr;

    // Device-only scratch
    int32_t* d_scratch_ = nullptr;

    // CPU-side RAM L2 CLOCK eviction state (used when !use_shared_ram_)
    bool use_shared_ram_ = false;
    // Guards private-pool RAM L2 metadata/slots when !use_shared_ram_; lock order:
    // sh.mu -> drain_busy_ -> ram_l2_mu_ -> pending_mu_. mutable because read_committed_chunk is const.
    mutable std::mutex ram_l2_mu_;
    std::vector<int32_t> ram_slot_block_;
    uint8_t* h_ram_slot_ref_ = nullptr;   // mapped CLOCK ref bits (perf P4): kernel + scan share one view
    std::vector<uint8_t> ram_slot_dirty_;
    int64_t ram_clock_hand_ = 0;
    uint8_t* h_write_scratch_ = nullptr;  // 4 KiB aligned scratch for single-block put_block_host
    uint8_t* h_drain_scratch_ = nullptr;  // 64 KiB aligned scratch reused across drain_locked() calls
    // Perf M2: grow-on-demand scratch for flush_committed_from's bulk SSD write (min(count, 1024) disk slots,
    // freed in shutdown). One flush runs at a time per tier, so a single member buffer is safe.
    uint8_t* h_flush_scratch_ = nullptr;
    size_t h_flush_scratch_n = 0;
    // Perf M2: stage_to_device scratch (const method -> mutable): the packed disk-slot area and the K/V
    // de-interleave buffers, grown on demand to the 1024-block chunk size, freed in shutdown.
    mutable uint8_t* h_stage_packed_ = nullptr;
    mutable size_t h_stage_packed_n = 0;
    mutable uint8_t* h_stage_k_ = nullptr;
    mutable uint8_t* h_stage_v_ = nullptr;
    mutable size_t h_stage_half_n = 0;
    const uint8_t* h_ring_k_q_ = nullptr;
    const uint8_t* h_ring_v_q_ = nullptr;
    const uint16_t* h_ring_k_scale_ = nullptr;
    const uint16_t* h_ring_v_scale_ = nullptr;

    uint32_t worker_last_seq_ = 0;
    uint32_t pending_promote_seq_ = 0;
    uint32_t pending_promote_count_ = 0;
    uint32_t inflight_seq_ = 0;
    uint32_t inflight_count_ = 0;
    bool inflight_submit_ok_ = true;
    std::vector<basalt::platform::KvSsdStore::ReadReq> worker_reqs_;
    uint64_t worker_nvme_reqs_ = 0;
    std::atomic<uint64_t> io_errors_{0};
    // Deferred dirty-eviction writes (perf H2). queue_evict_write runs under the shared RAM pool's global mutex
    // (a <= 4 KiB memcpy into an immutable PendingBuf); the SSD I/O happens on the shard worker outside sh.mu.
    // pending_mu_ is never held while taking the pool mutex, and the pool mutex is never held while taking it.
    mutable std::mutex pending_mu_;   // mutable: find_pending() is const (const-callable read paths)
    std::unordered_map<int32_t, PendingEntry> pending_map_;
    std::atomic<size_t> pending_count_{0};
    uint64_t next_seq_ = 0;           ///< seq allocator (guarded by pending_mu_)
    // Serializes drains: the worker thread, submit_pending_read, shutdown AND reset() may all drain.
    // A skipped drain loses nothing (entries stay queued and servable), but two concurrent drains could write
    // the same re-evicted block out of order, so only one drain runs at a time. reset() additionally holds this
    // flag across its clear (pending_map_.clear) so an in-flight drain cannot land the
    // outgoing conversation's bytes after the map is cleared (stale-KV class -- see reset()).
    std::atomic<bool> drain_busy_{false};
    // Perf O2: set while the shard worker has a submitted read for this tier that it is about to wait on
    // (outside sh.mu). reset()/rewind() spin on it before touching tier state, so a read that was in flight
    // when the wait moved off sh.mu can never promote stale staging bytes into the new conversation.
    std::atomic<bool> read_inflight_{false};
    // Test-only seam invoked inside drain_locked() before any write_blocks I/O (see set_drain_pre_io_hook).
    std::function<void()> drain_pre_io_hook_;
    // Test-only: overrides the next finished read's result (see set_read_fail_test).
    std::atomic<bool> read_fail_test_{false};
    uint64_t pinned_scales_bytes_ = 0;
    uint64_t pinned_staging_tables_bytes_ = 0;
    uint64_t pending_total_ = 0;   ///< lifetime queued count, for stats (guarded by pending_mu_)
    // Bumped by reset(): a drain that started before the reset must not erase new entries after it.
    uint64_t pending_gen_ = 0;
};

/// Drop-in 3-tier replacement for `kv_stream_resolve` (INT8 or NVFP4 QSA). Fully capturable inside CUDA graphs.
void kv_ssd_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvSsdTierDev& tier,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream);

}  // namespace basalt::kernels
