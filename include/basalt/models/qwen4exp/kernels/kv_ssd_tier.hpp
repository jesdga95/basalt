// include/basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp - 3-tier (VRAM -> pinned RAM L2 -> NVMe SSD) KV cache
// for QSA INT8 layers, fully capturable inside CUDA graphs.
//
// Layout (INT8 QSA: 4 cells x 2 KV heads x 256 head_dim):
//   - On SSD (KvSsdStore): 1 block = 4,096 B contiguous ([2,048 B K codes][2,048 B V codes]).
//   - In pinned, device-mapped RAM:
//       * scales for ALL blocks (128 B/block -> 32 MiB/layer at 1M, always in RAM);
//       * `n_ram_slots` 4 KiB-aligned code slots (L2 cache) + `ram_table[n_blocks]` (block -> ram_slot or -1);
//       * `staging_codes` (max_miss x 4 KiB, pinned, 4 KiB-aligned, device-mapped) for race-free IoRing fetches.
//   - In VRAM (L1): existing KvStreamMap + QsaAttnPools (unchanged).
//
// Inside a captured CUDA graph:
//   1. `kv_stream_resolve` (VRAM CLOCK) produces miss_block[0..n_miss-1] -> miss_slot[0..n_miss-1].
//   2. `kv_ssd_resolve` partitions misses into RAM-L2 hits vs SSD misses, rings the CPU worker (`req_seq`) if any
//      block is on SSD, copies RAM-L2 hits + ALL scales to VRAM in parallel with IoRing, waits on `done_seq` (only
//      when `req_count > 0`), copies fetched blocks from `staging_codes` to VRAM, and sets `ack_seq` so the CPU
//      worker can safely promote them into RAM-L2 while the GPU computes attention and the next 3 GDN layers.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/platform/kv_ssd_store.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace basalt::kernels {

inline constexpr uint32_t kKvSsdCodeBytes = 4096;  ///< 2,048 B K + 2,048 B V per INT8 QSA block
inline constexpr uint32_t kKvSsdHalfBytes = 2048;  ///< K or V codes per block
inline constexpr uint32_t kKvSsdScaleBytes = 64;   ///< K or V fp16 scales per block (32 uint16_t = 64 B)

/// Pinned, device-mapped doorbell + request ring shared between GPU (inside CUDA graph) and CPU I/O worker.
struct alignas(64) KvSsdRing {
    volatile uint32_t req_seq = 0;      ///< GPU -> CPU: incremented when req_count > 0
    volatile uint32_t req_count = 0;    ///< GPU -> CPU: number of SSD-only misses in this call
    volatile uint32_t done_seq = 0;     ///< CPU -> GPU: set to req_seq once staging_codes is filled
    volatile uint32_t ack_seq = 0;      ///< GPU -> CPU: set to req_seq once GPU finished reading staging_codes
    volatile uint32_t promote_seq = 0;  ///< CPU -> GPU: set to req_seq once staging_codes is promoted to RAM L2
    volatile uint32_t abort = 0;        ///< CPU -> GPU: non-zero aborts spin wait on error/shutdown
    volatile int32_t committed_blocks = 0; ///< CPU -> GPU: blocks < committed_blocks are on SSD/RAM L2; >= are in write_ring
    uint32_t gpu_seq = 0;               ///< GPU-private monotonic counter (allows infinite graph replay)
    uint32_t ram_hit_count = 0;         ///< GPU-private: misses served from RAM L2 in this call
    uint32_t pad0 = 0;
    uint64_t total_ram_hits = 0;        ///< cumulative misses served from RAM L2
    uint64_t total_ssd_misses = 0;      ///< cumulative misses served from SSD
    uint64_t total_ssd_calls = 0;       ///< cumulative calls that touched SSD (req_count > 0)
};

/// Device-accessible view passed by value to CUDA kernels (all addresses fixed for CUDA graph capture).
struct KvSsdTierDev {
    KvSsdRing* ring = nullptr;          ///< device-mapped KvSsdRing
    int32_t* ram_table = nullptr;       ///< (n_blocks,) device-mapped: block -> ram_slot or -1
    uint8_t* ram_codes = nullptr;       ///< (n_ram_slots * 4096) device-mapped pinned RAM L2 codes
    uint16_t* ram_k_scale = nullptr;    ///< (n_blocks * 32) device-mapped pinned K scales
    uint16_t* ram_v_scale = nullptr;    ///< (n_blocks * 32) device-mapped pinned V scales
    uint8_t* staging_codes = nullptr;   ///< (max_miss * 4096) device-mapped pinned SSD fetch staging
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
};

struct KvSsdCounters {
    uint64_t ram_hits = 0;
    uint64_t ssd_misses = 0;
    uint64_t ssd_calls = 0;
    uint64_t ssd_io_errors = 0;
    bool using_ioring = false;
    bool ioring_registered = false;
};

/// Owns the backing SSD file (KvSsdStore), pinned RAM L2 cache, scales, staging buffer, and CPU I/O thread
/// for one streamed INT8 QSA layer.
class KvSsdTier {
public:
    KvSsdTier() = default;
    ~KvSsdTier();

    KvSsdTier(const KvSsdTier&) = delete;
    KvSsdTier& operator=(const KvSsdTier&) = delete;

    /// Initialize for `n_blocks` total blocks, `n_ram_slots` L2 RAM cache slots (or shared pool if `use_shared_ram`),
    /// and `max_miss` max VRAM slots.
    bool init(const std::string& ssd_dir, int64_t n_blocks, int64_t n_ram_slots, int64_t max_miss,
              std::string* err = nullptr, bool use_shared_ram = false, int64_t shared_total_slots = 0);
    void shutdown();

    bool is_ready() const { return ready_; }
    const KvSsdTierDev& dev() const { return dev_; }

    /// Host-side write of a committed INT8 block (K codes 2048 B, V codes 2048 B, K scales 64 B, V scales 64 B).
    /// Writes scales to RAM, writes codes to SSD, and optionally inserts into RAM L2 if `cache_in_ram` is true.
    bool put_block_host(int64_t block_id, const int8_t* k_q, const int8_t* v_q,
                        const uint16_t* k_scale, const uint16_t* v_scale, bool cache_in_ram = false);

    /// Bulk sequential write of `n` contiguous blocks starting at `first_block` (fast prefill / test load).
    /// `packed_codes` must be 4 KiB-aligned, `n * 4096` bytes ([2048 K][2048 V] per block).
    bool put_blocks_bulk_host(int64_t first_block, int64_t n, const uint8_t* packed_codes_aligned,
                              const uint16_t* k_scales, const uint16_t* v_scales);

    /// Evict all blocks from RAM L2 (blocks remain on SSD; useful for tests / reset).
    void clear_ram_cache();

    /// Reset for a new conversation: clears RAM L2 and sets committed_blocks = 0.
    void reset();

    /// Attach the layer's pinned write-ring (`dev_ring` has device-mapped pointers and `ring_blocks > 0`;
    /// `h_*` are the corresponding host pointers for CPU-side flushing to SSD).
    void attach_write_ring(const KvHostPools& dev_ring, const int8_t* h_k_q, const int8_t* h_v_q,
                           const uint16_t* h_k_scale, const uint16_t* h_v_scale);

    /// Flush newly committed complete blocks `[committed_blocks .. new_committed_blocks)` from the attached
    /// write-ring into RAM L2 (lazy spill-over to SSD on eviction when `cache_in_ram=true`) or directly to SSD.
    /// When `force=false` (decode path), batches writes until at least `kDecodeFlushMinBlocks` (16 blocks = 64 KiB)
    /// accumulate in the write-ring to eliminate 4 KiB write amplification.
    bool flush_committed(int64_t new_committed_blocks, bool cache_in_ram = true, bool force = false);

    /// Stage `[0 .. n_blocks)` from SSD/RAM L2 + write-ring into a device staging pool (for prefill chunks).
    bool stage_to_device(const KvHostPools& stage, int64_t n_blocks, void* stream) const;

    /// Read `[first_block .. first_block + n_blocks)` from SSD/RAM L2 + write-ring into caller-provided
    /// split host buffers (K codes: n*2048 B, V codes: n*2048 B, K scales: n*32 u16, V scales: n*32 u16).
    bool read_blocks_split_host(int64_t first_block, int64_t n_blocks,
                                uint8_t* k_dst, uint8_t* v_dst,
                                uint16_t* k_scale_dst, uint16_t* v_scale_dst) const;

    /// Write a single (e.g. partial trailing) block into the pinned write-ring without advancing `committed_blocks`.
    bool write_ring_put_block_host(int64_t block_id, const uint8_t* k_src, const uint8_t* v_src,
                                   const uint16_t* k_scale_src, const uint16_t* v_scale_src);

    int64_t committed_blocks() const { return h_ring_ ? (int64_t) h_ring_->committed_blocks : 0; }

    /// Read cumulative counters.
    KvSsdCounters counters() const;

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

private:
    int32_t alloc_ram_slot_and_evict(int32_t new_block, bool dirty = false);

    bool ready_ = false;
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
    std::vector<int32_t> ram_slot_block_;
    std::vector<uint8_t> ram_slot_ref_;
    std::vector<uint8_t> ram_slot_dirty_;
    int64_t ram_clock_hand_ = 0;
    uint8_t* h_write_scratch_ = nullptr;  // 4 KiB aligned scratch for single-block put_block_host
    const int8_t* h_ring_k_q_ = nullptr;
    const int8_t* h_ring_v_q_ = nullptr;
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
};

/// Drop-in 3-tier replacement for `kv_stream_resolve` (INT8 QSA). Fully capturable inside CUDA graphs.
void kv_ssd_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvSsdTierDev& tier,
                    const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                    const QsaShapes& s, void* stream);

}  // namespace basalt::kernels
