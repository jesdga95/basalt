// include/basalt/models/qwen4exp/kernels/kv_disk.hpp - disk-backed extension of qwen4exp KV streaming (INT8, FP16,
// NVFP4).
//
// Keeps KvStreamMap + CLOCK residency unchanged on GPU, holds a small circular host ring for in-flight / recent KV
// blocks plus compact per-block FP16 scales in RAM (INT8 only), and stores committed blocks in one shared DirectFile
// backing store on disk: INT8 K+V code blocks (4096 B), unquantized FP16 K+V blocks (8192 B, no scales), or NVFP4
// blocks (1152 + 1152 B with inline E4M3 scales) in one 4096 B sector with 1792 B of zero padding, so every offset
// stays sector aligned and scattered decode reads keep INT8's one-sector granularity.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "basalt/models/qwen4exp/kernels/kv_disk_prefetch.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/platform/direct_file.hpp"

namespace basalt::kernels {

/// One committed KV block on disk: one 4096-byte sector (4 cells x 2 kv_heads x 256 dims) for INT8 and NVFP4;
/// FP16 blocks are 8192 B (raw K + V).
inline constexpr int64_t kKvDiskPageBytes = 4096;
/// Whether `fmt` has a disk backing store: INT8 (codes + FP16 scale tables in RAM), FP16 (raw K/V) or NVFP4 (scales
/// inline in the packed groups).
inline bool kv_disk_format(int fmt) { return fmt == kKvInt8 || fmt == kKvF16 || fmt == kKvQ4; }
/// One half (K or V) of a disk block in bytes: INT8 codes, raw FP16 K/V, or packed NVFP4 groups with inline E4M3
/// scales. 0 for a format without a disk store.
inline int64_t kv_disk_half_code_bytes(const QsaShapes& s, int fmt) {
    const int64_t rows = (int64_t) s.n_head_kv * (int64_t) s.page_size;
    if (fmt == kKvInt8) return rows * (int64_t) s.head_dim;
    if (fmt == kKvF16) return rows * (int64_t) s.head_dim * 2;
    if (fmt == kKvQ4) return rows * (int64_t) (s.head_dim / QK4_0) * (int64_t) sizeof(block_q4_0);
    return 0;
}
/// One half's FP16 scale run in bytes: INT8 only (one scale per 64 values); FP16 and NVFP4 carry none.
inline int64_t kv_disk_half_scale_bytes(const QsaShapes& s, int fmt) {
    if (fmt != kKvInt8) return 0;
    return (int64_t) s.n_head_kv * (int64_t) s.page_size * (int64_t) (s.head_dim / KV_Q8_GROUP) * (int64_t) sizeof(uint16_t);
}
/// Bytes one block takes on disk and in the staging/flush buffers: INT8 and NVFP4 use one 4096 B sector, FP16 K + V.
inline int64_t kv_disk_page_bytes(const QsaShapes& s, int fmt) {
    if (fmt == kKvF16) return kv_disk_half_code_bytes(s, fmt) * 2;
    return kKvDiskPageBytes;
}
/// Byte offset of `block_id` of `layer` in the backing file: one `page`-byte block per id, layers contiguous, so every
/// offset is a multiple of DirectFile::alignment().
inline uint64_t kv_disk_file_offset(int layer, int64_t max_blocks, int64_t block_id,
                                    int64_t page = kKvDiskPageBytes) {
    return (uint64_t) ((int64_t) layer * max_blocks + block_id) * (uint64_t) page;
}
/// Host ring slot of `block_id`: the un-flushed blocks live in the circular ring of `ring_blocks` blocks.
inline int64_t kv_disk_ring_slot(int64_t block_id, int64_t ring_blocks) { return block_id % ring_blocks; }
/// Default per-layer circular host ring capacity in blocks (512 blocks = 2048 tokens).
inline constexpr int64_t kKvDiskDefaultRingBlocks = 512;
/// Maximum distinct blocks a single 8-row verify window (main's widest: 8 queries x 514 blocks) can select: the
/// staging floor. Wider windows size their staging with kv_disk_staging_blocks.
inline constexpr int64_t kKvDiskMaxWindowBlocks = 4112;
/// Bounded wait timeout (30 s) for host disk read completion before aborting via wait_abort.
inline constexpr uint64_t kKvDiskWaitTimeoutNs = 30000000000ull;
/// Contiguous aligned DirectFile write batch (1 MiB) and the bounded async read queue depth (kv_disk.cpp).
inline constexpr int64_t kKvDiskFlushBatchBlocks = 256;
inline constexpr uint32_t kKvDiskMaxReadInFlight = 256;
/// The longest run of blocks that stage_selected reads although no query selected them, to join two reads.
inline constexpr int64_t kKvDiskMaxGapBlocks = 2;

/// Staging a window of `rows` queries needs: every distinct block the window can select in one resolve
/// (kv_stream.hpp's kv_stream_window_blocks), never less than the 8-row figure buffers were sized for.
inline int64_t kv_disk_staging_blocks(const QsaShapes& s, int64_t rows) {
    const int64_t need = kv_stream_window_blocks(s, rows);
    return need > kKvDiskMaxWindowBlocks ? need : kKvDiskMaxWindowBlocks;
}

/// Pinned mapped host doorbell shared between the GPU disk-resolve kernels and the CPU I/O worker.
/// Padded so req_seq, done_seq and pf_req_seq sit on separate 64-byte cache lines.
struct KvDiskDoorbell {
    uint64_t gpu_seq;
    uint64_t active_seq;
    volatile uint32_t layer;
    volatile uint32_t miss_count;
    volatile uint32_t ring_count;
    volatile uint32_t failed;
    volatile uint32_t multi_owner;
    uint32_t pad0a_;
    uint64_t pad0_[3];
    volatile uint64_t req_seq;
    uint64_t pad1_[7];
    volatile uint64_t done_seq;
    uint64_t pad2_[7];
    uint64_t pf_gpu_seq;
    volatile uint32_t pf_layer;
    volatile uint32_t pf_count;
    uint64_t pad3_[6];
    volatile uint64_t pf_req_seq;
    uint64_t pad4_[7];
};

/// What one KvDiskBacking::init takes, in one place so the memory plan and the allocation cannot drift apart.
/// `pinned` is what cudaHostAlloc maps (doorbell, miss arrays, staging codes/scales, flushed counts); `pageable`
/// is ordinary RAM (the per-layer scale tables and the aligned I/O and flush buffers); `vram` is the two ring
/// index buffers plus the device-side control block.  The per-layer host rings belong to the layer state, not to the backing store.
struct KvDiskBytes {
    uint64_t pinned = 0;
    uint64_t pageable = 0;
    uint64_t vram = 0;
};
/// Device-side control state: `resolve_disk_kernel` writes all fields before releasing dependents; those prepare
/// fields stay immutable throughout `disk_ring_wait_kernel`, which publishes wait failures solely to `wait_failed`
/// for `disk_copy_staging_kernel` so concurrent CTAs never race on `prep_failed` / `ring_count`.
struct KvDiskDevCtl {
    uint64_t active_seq = 0;
    int32_t ring_count = 0;
    int32_t miss_count = 0;
    int32_t prep_failed = 0;
    int32_t wait_failed = 0;
};
inline KvDiskBytes kv_disk_bytes(const QsaShapes& s, int n_layers, int64_t max_blocks, int64_t staging_blocks,
                                 int fmt = kKvInt8, int n_slots = 1) {
    const uint64_t slots_u = (uint64_t) (n_slots > 1 ? n_slots : 1);
    const uint64_t streams = (uint64_t) n_layers * slots_u;
    const uint64_t owner_idx = n_slots > 1 ? (uint64_t) staging_blocks * sizeof(int32_t) : 0ull;
    const uint64_t page_bytes = (uint64_t) kv_disk_page_bytes(s, fmt);   // one block: K + V
    const uint64_t half_scale_bytes = (uint64_t) kv_disk_half_scale_bytes(s, fmt);   // FP16 scales, K and V (INT8 only)
    const bool prefetch = n_slots <= 1 && fmt != kKvQ4;   // NVFP4 has no prefetch path (its scales are inline)
    const uint64_t pf_cap =
        prefetch ? (uint64_t) (staging_blocks < kKvDiskMaxPrefetchBlocks ? staging_blocks : kKvDiskMaxPrefetchBlocks) : 0;
    const uint64_t q8p_vram = prefetch && s.idx_dim > 0
                                  ? (uint64_t) n_layers * (uint64_t) max_blocks * ((uint64_t) s.idx_dim + sizeof(uint16_t)) +
                                        (uint64_t) n_layers * sizeof(int32_t)
                                  : 0;
    const uint64_t pf_vram = prefetch
                                 ? (uint64_t) kKvDiskPfMaxRows * (uint64_t) kKvDiskPfHistBins * sizeof(uint32_t) +
                                       (uint64_t) (kKvDiskPfMaxRows + 8) * sizeof(int32_t)
                                 : 0;
    KvDiskBytes b;
    b.pinned = sizeof(KvDiskDoorbell) + (uint64_t) staging_blocks * 2 * sizeof(int32_t) + owner_idx +
               pf_cap * sizeof(int32_t) +
               (uint64_t) staging_blocks * page_bytes +
               (uint64_t) staging_blocks * 2 * half_scale_bytes + streams * sizeof(int64_t);
    b.pageable = streams * (uint64_t) max_blocks * 2 * half_scale_bytes +               // per-(slot,layer) scale tables
                 (uint64_t) kKvDiskFlushBatchBlocks * page_bytes +                      // h_flush_buf_
                 pf_cap * page_bytes;                                                   // h_pf_codes_
    b.vram = (uint64_t) staging_blocks * 2 * sizeof(int32_t) + owner_idx + sizeof(KvDiskDevCtl) +
             q8p_vram + pf_vram;
    return b;
}

/// Plain device-side descriptor passed by value to kv_stream disk kernels.
struct KvDiskDev {
    KvDiskDoorbell* doorbell = nullptr;
    KvDiskDevCtl* dev_ctl = nullptr;
    int32_t* miss_owners = nullptr;    ///< mapped host [staging_blocks] (multi-slot batch mode only)
    int32_t* miss_blocks = nullptr;    ///< mapped host [staging_blocks]
    int32_t* miss_slots = nullptr;     ///< mapped host [staging_blocks]
    int32_t* ring_owners = nullptr;    ///< device [staging_blocks] (multi-slot batch mode only)
    int32_t* ring_blocks = nullptr;    ///< device [staging_blocks]
    int32_t* ring_slots = nullptr;     ///< device [staging_blocks]
    uint8_t* stage_codes = nullptr;    ///< mapped host [staging_blocks * (2 * half_code_bytes)] (INT8 codes or FP16 K+V)
    uint16_t* stage_scales = nullptr;  ///< mapped host [staging_blocks * 2 * half_scale_elems] (int8 only)
    int64_t max_blocks = 0;
    int64_t staging_blocks = 0;
    const volatile int64_t* flushed_blocks = nullptr;   ///< mapped [1] (solo) or [n_slots * n_qsa_layers] (batch)
    int half_code_bytes = 0;
    int half_scale_bytes = 0;
    int page_bytes = (int) kKvDiskPageBytes;   ///< one staged block: K + V (4096 INT8/NVFP4, 8192 FP16)
    int fmt = 0;                                       ///< kKvInt8 (codes + scales), kKvF16 (raw fp16 K/V) or kKvQ4 (NVFP4)
    int n_qsa_layers = 0;                              ///< QSA layers per conversation slot (stride in flushed_blocks)
};

struct KvDiskCounters {
    uint64_t disk_reads = 0;
    uint64_t disk_writes = 0;
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    uint64_t read_batches = 0;
    uint64_t write_batches = 0;
    uint64_t ring_copies = 0;
    uint64_t prefetch_reads = 0;
    uint64_t prefetch_hits = 0;
    uint64_t prefetch_batches = 0;
};

/// Shared disk backing store + single async I/O worker for all layers of a single active conversation.
class KvDiskBacking {
public:
    KvDiskBacking() = default;
    ~KvDiskBacking();

    KvDiskBacking(const KvDiskBacking&) = delete;
    KvDiskBacking& operator=(const KvDiskBacking&) = delete;

    /// Initializes the backing file in `dir`, shared staging buffers, and the host I/O worker.
    /// `fmt`: kKvInt8 (default; 4096 B codes + per-64 FP16 scales), kKvF16 (unquantized; 8192 B raw FP16 K/V) or kKvQ4
    /// (NVFP4: 4096 B sector, inline E4M3 scales).
    /// `n_slots`: concurrent conversation slots sharing this backing file (default 1); stream_id = slot * n_layers + qsa_layer.
    bool init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
              int64_t ring_blocks = kKvDiskDefaultRingBlocks, int64_t staging_blocks = kKvDiskMaxWindowBlocks,
              int fmt = kKvInt8, int n_slots = 1);

    /// Stops the worker, releases CUDA/host buffers, and closes the backing file (DirectFile cleans it up on close).
    void release();

    /// Registers one layer's host circular ring pointers (CPU-accessible host addresses) and allocates scale tables.
    /// INT8: ring_k/ring_v are the int8 codes, ring_ks/ring_vs the scales.  FP16: ring_k/ring_v are the raw FP16 K/V
    /// buffers (the same byte layout), ring_ks/ring_vs are null (no scales).  NVFP4: ring_k/ring_v are the packed
    /// blocks (scales inline), ring_ks/ring_vs are null.
    bool register_layer(int layer, int8_t* ring_k, int8_t* ring_v, uint16_t* ring_ks, uint16_t* ring_vs,
                        std::string& err);

    /// Flushes committed blocks `[flushed_blocks, upto_blocks)` from layer's host circular ring to disk.
    bool flush_committed(int layer, int64_t upto_blocks, std::string& err);

    /// Flushes committed blocks `[flushed_blocks, upto_blocks)` for all registered layers of conversation `slot_id`
    /// when at least `min_batch` new blocks are pending.
    bool flush_slot_layers(int slot_id, int64_t upto_blocks, std::string& err, int64_t min_batch = 1);

    /// Flushes committed blocks `[flushed_blocks, upto_blocks)` for all registered layers (slot 0 in multi-slot mode).
    bool flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch = 1);

    /// Packs `[b0, b0 + count)` from GPU staging `stage[0..count)` and writes them synchronously to disk for `layer`.
    bool flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                          std::string& err);

    /// Packs `[b0, b0 + count)` from identity-layout GPU staging `stage` (starting at block `b0`) on `copy_stream`
    /// after `compute_stream` reaches `ready_ev`, then writes them to disk on a host thread while `compute_stream`
    /// continues. Call `wait_async_flush` before reusing staging buffers or switching layers.
    bool begin_flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count,
                                void* compute_stream, void* copy_stream, void* ready_ev, void* pack_ev,
                                std::string& err);

    /// Waits for any in-flight `begin_flush_from_stage` operation to finish. Safe to call when idle.
    bool wait_async_flush(std::string& err);

    /// Loads committed blocks `[first_block, n_blocks)` from disk/ring into the same blocks of GPU staging `stage` for
    /// prefill.
    bool stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream, std::string& err,
                         int64_t first_block = 0);

    /// Loads the blocks of `[0, n_blocks)` (all flushed) that the selections of `rows` queries name (ids and steps as in
    /// kv_stage_selected) into the same blocks of `stage`: from `resident` where its page_table has the block, else from
    /// disk. Of the other blocks, only those in gaps of up to kKvDiskMaxGapBlocks are loaded too. `block_mask` is
    /// device scratch of `(n_blocks + 31) / 32` words. Runs on the prompt path, where no decode window has a disk
    /// request in flight; returns with `stream` idle.
    bool stage_selected(int layer, const QsaAttnPools& stage, const QsaAttnPools& resident, int64_t n_blocks,
                        int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps, uint32_t* block_mask,
                        void* stream, std::string& err);

    /// Copies one partial tail block `block_id` from GPU staging `stage` into layer's host circular ring.
    bool copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                 std::string& err);

    /// Ensures decode at token `pos` for `slot_id` has un-flushed state in its ring; rewinds `flushed_blocks` if `pos` steps back.
    bool prepare_slot_decode_pos(int slot_id, int64_t pos, int64_t page_size, bool& rewound, std::string& err);

    /// Ensures decode at token `pos` (slot 0) has un-flushed state in the ring; rewinds `flushed_blocks` if `pos` steps back.
    bool prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err);

    /// Resets conversation state for all slots (flushed counts, latched errors, doorbell fail flag).
    void reset_state();

    /// Resets flushed block counts for ONLY conversation `slot_id` without disturbing peer slots or doorbell state.
    void reset_slot(int slot_id);

    /// Rewinds flushed block count on `layer` to `min(flushed_blocks, new_blocks)`.
    void rewind_blocks(int layer, int64_t new_blocks);

    /// Returns device descriptor for one flat stream `layer` (solo mode).
    KvDiskDev dev_for_layer(int layer) const;

    /// Returns device descriptor for multi-slot batch resolve on QSA layer ordinal `qsa_layer`.
    KvDiskDev dev_for_batch(int qsa_layer) const;

    /// Returns device prefetch descriptor for `layer` (valid when single-slot prefetch is enabled and `idx_dim > 0`).
    KvDiskPrefetchDev prefetch_dev(int layer) const;

    /// True when single-slot R[L-1.5] async NVMe prefetch buffers are active (`n_slots == 1`).
    bool prefetch_enabled() const { return pf_cap_ > 0; }

    /// Blocks until the I/O worker finishes reaping any in-flight async prefetch CQEs (called outside decode windows).
    void drain_prefetch();

    int n_slots() const { return n_slots_; }
    int n_qsa_layers() const { return n_qsa_layers_; }

    int64_t ring_blocks() const { return ring_blocks_; }
    int64_t staging_blocks() const { return staging_blocks_; }
    int64_t max_blocks() const { return max_blocks_; }
    int half_code_bytes() const { return half_code_bytes_; }
    int half_scale_bytes() const { return half_scale_bytes_; }
    int64_t flushed_blocks(int layer) const;
    bool bypasses_cache() const { return file_.bypasses_cache(); }
    const std::string& file_path() const { return file_path_; }

    bool has_error() const;
    std::string last_error() const;
    KvDiskCounters counters() const;
    void reset_counters();
    /// Total host RAM currently held by this backing store plus registered layer rings.
    uint64_t host_bytes() const;
    /// Actually allocated bytes (tracked as allocations succeed in `init` and `register_layer`).
    KvDiskBytes actual_bytes() const;
    /// Test helper: truncates the open backing file handle (works with delete-on-close / unlinked files).
    bool truncate_backing_for_test(uint64_t bytes, std::string& err);

    /// Internal: called by `kv_stream_resolve_disk` on ring-only copies if tracked, or test accounting.
    void note_ring_copies(uint64_t n);

    /// Drains any in-flight async stage flush and background prefetch before reading or restoring snapshots.
    bool drain_for_snapshot(std::string& err);
    void invalidate_snapshot_reader();

    /// Transient bounded-RAM reader for streaming conversation parking (holds an aligned deinterleave cache).
    class SnapshotReader {
    public:
        ~SnapshotReader();
        SnapshotReader(const SnapshotReader&) = delete;
        SnapshotReader& operator=(const SnapshotReader&) = delete;
        /// Reads `byte_len` bytes of part `part` (0=K, 1=V, 2=K_scale, 3=V_scale) at `byte_offset` for `layer`.
        bool read_part(int layer, int part, uint64_t byte_offset, uint8_t* dst, uint64_t byte_len, std::string& err);

    private:
        friend class KvDiskBacking;
        struct CacheSlot {
            uint8_t* buf = nullptr;
            int layer = -1;
            int64_t blk0 = 0;
            int64_t count = 0;
            uint64_t lru = 0;
        };
        explicit SnapshotReader(KvDiskBacking& owner);
        KvDiskBacking& owner_;
        std::mutex mu_;
        std::vector<CacheSlot> slots_;
        int64_t cache_cap_blocks_ = 0;
        uint64_t lru_clock_ = 0;
    };

    /// Transient bounded-RAM thread-safe streaming restorer for ConversationKvRead / ConversationKv.
    class RestoreSession {
    public:
        ~RestoreSession();
        RestoreSession(const RestoreSession&) = delete;
        RestoreSession& operator=(const RestoreSession&) = delete;
        /// Writes `byte_len` bytes of part `part` (0=K, 1=V, 2=K_scale, 3=V_scale) at `byte_offset` for `layer`.
        bool write_part(int layer, int part, uint64_t byte_offset, const uint8_t* src, uint64_t byte_len,
                        std::string& err);
        /// Validates completeness across all target layers, publishes `flushed_blocks`, and releases stripe buffers.
        bool finish(std::string& err);

    private:
        friend class KvDiskBacking;
        struct Stripe {
            uint8_t* buf = nullptr;
            uint64_t k_have = 0;
            uint64_t v_have = 0;
            uint64_t seq = 0;
            bool spilled = false;
            bool done = false;
            bool io_in_flight = false;
        };
        struct LayerRestore {
            bool active = false;
            std::vector<Stripe> stripes;
            uint64_t tail_k_have = 0;
            uint64_t tail_v_have = 0;
            uint64_t ks_have = 0;
            uint64_t vs_have = 0;
        };
        RestoreSession(KvDiskBacking& owner, const std::vector<int>& layers, int64_t upto_cells);
        void free_buffers_locked();
        bool write_codes(int layer, int part, uint64_t byte_offset, const uint8_t* src, uint64_t byte_len,
                         std::string& err);
        bool write_scales(int layer, int part, uint64_t byte_offset, const uint8_t* src, uint64_t byte_len,
                          std::string& err);
        KvDiskBacking& owner_;
        std::vector<int> target_layers_;
        std::vector<LayerRestore> layers_;
        int64_t upto_cells_ = 0;
        int64_t total_blocks_ = 0;
        int64_t complete_blocks_ = 0;
        bool has_tail_ = false;
        int64_t stripe_blocks_ = kKvDiskFlushBatchBlocks;
        int64_t n_stripes_ = 0;
        size_t max_active_stripes_ = 12;
        std::mutex mu_;
        std::condition_variable cv_;
        std::vector<uint8_t*> free_bufs_;
        size_t total_allocs_ = 0;
        uint64_t clock_ = 0;
        uint64_t written_blocks_ = 0;
        uint64_t written_batches_ = 0;
        bool finished_ = false;
    };

    /// Acquires (or shares an active) SnapshotReader after draining in-flight flushes and prefetches.
    std::shared_ptr<SnapshotReader> acquire_snapshot_reader(std::string& err);

    /// Begins a bounded-RAM streaming restore for `layers` up to exact token count `upto_cells`.
    std::unique_ptr<RestoreSession> begin_snapshot_restore(const std::vector<int>& layers, int64_t upto_cells,
                                                           std::string& err);

private:
    struct LayerState {
        int8_t* ring_k = nullptr;
        int8_t* ring_v = nullptr;
        uint16_t* ring_ks = nullptr;
        uint16_t* ring_vs = nullptr;
        std::vector<uint16_t> h_k_scale;
        std::vector<uint16_t> h_v_scale;
        int64_t flushed_blocks = 0;
        bool registered = false;
    };

    struct MissEntry {
        uint64_t key = 0;   ///< ((uint64_t) stream_id << 32) | (uint32_t) blk
        int32_t slot = 0;
    };

    void publish_flushed(int layer, int64_t blocks);
    bool write_staged_blocks(int layer, int64_t blk0, int64_t n, std::string& err);
    uint64_t file_offset(int layer, int64_t block_id) const;
    void worker_loop();
    void handle_read_batch(uint32_t layer, uint32_t count, bool multi_owner = false);
    void latch_error(const std::string& msg);

    // Async prefetch host state and helpers (implemented in kv_disk_prefetch.cpp, worker-thread exclusive).
    struct PrefetchFlight {
        int active_layer = -1;
        uint32_t gen = 0;
        uint32_t count = 0;
        uint32_t runs_total = 0;
        uint32_t runs_submitted = 0;
        uint32_t runs_completed = 0;
        std::vector<int32_t> blocks;       ///< sorted unique block IDs [0..count)
        std::vector<uint64_t> runs;        ///< packed (start << 32) | len
        std::vector<uint32_t> blk_to_run;  ///< block index -> run index
        std::vector<uint8_t> run_state;    ///< 0=pending, 1=ok, 2=failed
    };
    struct PendingPfHit {
        uint32_t miss_idx;   ///< index into h_stage_codes_ / miss_scratch_
        uint32_t pf_idx;     ///< index into h_pf_codes_
        uint32_t pf_run;     ///< index into pf_.runs
    };
    bool init_prefetch(std::string& err);
    void release_prefetch();
    void reset_prefetch_device(int layer, int32_t limit);
    void handle_prefetch_request(uint32_t layer, uint32_t count);
    void pump_prefetch_cqes(bool block_all);
    bool pf_has_inflight() const { return pf_.runs_completed < pf_.runs_submitted; }
    void resolve_with_prefetch(uint32_t layer, uint32_t count, bool multi_owner = false);

    basalt::platform::DirectFile file_;
    std::string file_path_;
    int n_qsa_layers_ = 0;
    int n_slots_ = 1;
    int n_layers_ = 0;   ///< total flat streams = n_qsa_layers_ * n_slots_
    int64_t max_blocks_ = 0;
    int64_t ring_blocks_ = 0;
    int64_t staging_blocks_ = 0;
    QsaShapes shapes_{};
    int half_code_bytes_ = 0;
    int half_scale_bytes_ = 0;
    int half_scale_elems_ = 0;
    int64_t page_bytes_ = kKvDiskPageBytes;   ///< one block on disk: 4096 INT8/NVFP4 / 8192 FP16
    int fmt_ = kKvInt8;

    // Pinned mapped host allocations (CPU writes/reads via host ptr, GPU via dev ptr).
    KvDiskDoorbell* h_doorbell_ = nullptr;
    KvDiskDoorbell* d_doorbell_ = nullptr;
    int32_t* h_miss_owners_ = nullptr;
    int32_t* d_miss_owners_ = nullptr;
    int32_t* h_miss_blocks_ = nullptr;
    int32_t* d_miss_blocks_ = nullptr;
    int32_t* h_miss_slots_ = nullptr;
    int32_t* d_miss_slots_ = nullptr;
    uint8_t* h_stage_codes_ = nullptr;
    uint8_t* d_stage_codes_ = nullptr;
    uint16_t* h_stage_scales_ = nullptr;
    uint16_t* d_stage_scales_ = nullptr;
    int64_t* h_flushed_blocks_ = nullptr;
    int64_t* d_flushed_blocks_ = nullptr;

    // Device-only scratch for in-ring copy indices and per-call control state.
    int32_t* d_ring_owners_ = nullptr;
    int32_t* d_ring_blocks_ = nullptr;
    int32_t* d_ring_slots_ = nullptr;
    KvDiskDevCtl* d_dev_ctl_ = nullptr;

    // Async prefetch buffers (pinned block list, pageable aligned read buffer, device INT8 key cache + histogram).
    int64_t pf_cap_ = 0;
    int32_t* h_pf_blocks_ = nullptr;
    int32_t* d_pf_blocks_ = nullptr;
    uint8_t* h_pf_codes_ = nullptr;
    int8_t* d_idx_q8p_codes_ = nullptr;
    uint16_t* d_idx_q8p_scales_ = nullptr;
    int32_t* d_idx_q8p_synced_ = nullptr;
    uint32_t* d_pf_hist_ = nullptr;
    int32_t* d_pf_ctl_ = nullptr;
    PrefetchFlight pf_{};
    std::vector<PendingPfHit> pf_ready_hits_;
    std::vector<PendingPfHit> pf_pending_hits_;
    std::vector<uint32_t> pf_miss_rem_;
    std::mutex drain_mu_;
    std::condition_variable drain_cv_;
    std::atomic<bool> drain_pending_{false};
    uint64_t drain_req_ = 0;
    uint64_t drain_ack_ = 0;

    // 4KB-aligned host buffer for DirectFile write batching (safe under O_DIRECT / FILE_FLAG_NO_BUFFERING).
    uint8_t* h_flush_buf_ = nullptr;
    std::vector<MissEntry> miss_scratch_;  ///< pre-reserved ((stream_id, blk), slot) items for handle_read_batch's sort
    std::vector<uint64_t> run_scratch_;    ///< pre-reserved (start, n_blocks) runs of handle_read_batch

    std::vector<LayerState> layers_;

    std::atomic<bool> initialized_{false};
    std::atomic<bool> stop_requested_{false};
    std::thread worker_;
    std::future<bool> async_flush_fut_;
    std::string async_flush_err_;

    std::atomic<bool> error_latched_{false};
    mutable std::mutex err_mu_;
    std::string last_error_;

    mutable std::mutex cnt_mu_;
    KvDiskCounters counters_{};

    KvDiskBytes actual_bytes_{};
    uint64_t registered_ring_bytes_ = 0;

    std::mutex snap_mu_;
    std::weak_ptr<SnapshotReader> weak_reader_;
};

/// Resolves KV block selections with CLOCK residency in VRAM; serves un-flushed recent blocks from the host circular
/// ring and previously committed blocks from the disk backing store via DirectFile.
void kv_stream_resolve_disk(KvStreamMap m, const QsaAttnPools& slots, const KvHostPools& host, const KvDiskDev& disk,
                            int layer, const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap,
                            const QsaShapes& s, void* stream);

/// Packs `count` KV blocks from `stage[stage_off..stage_off+count)` into `disk.stage_codes` / `disk.stage_scales` (scales: INT8 only).
void kv_disk_pack_from_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream);

/// Unpacks `count` KV blocks from `disk.stage_codes` / `disk.stage_scales` (scales: INT8 only) into `stage[stage_off..stage_off+count)`.
void kv_disk_unpack_to_stage(const QsaAttnPools& stage, int64_t stage_off, int64_t count, const KvDiskDev& disk,
                             void* stream);

/// The same for scattered blocks: staged block `i` goes to `stage[disk.miss_slots[i]]`.
void kv_disk_unpack_selected(const QsaAttnPools& stage, int64_t count, const KvDiskDev& disk, void* stream);

/// Marks in `block_mask` the blocks of `[0, n_blocks)` that the selections name, then copies the marked blocks that
/// `resident` holds into `stage` and unmarks them: the blocks left are the ones to read. False on a CUDA error.
bool kv_disk_select_blocks(const QsaAttnPools& stage, const QsaAttnPools& resident, const QsaShapes& s,
                           int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                           uint32_t* block_mask, void* stream, int fmt = kKvInt8);

}  // namespace basalt::kernels
