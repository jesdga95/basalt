// include/basalt/platform/kv_ssd_store.hpp - 4 KiB-aligned NVMe backing store for offloaded KV blocks.
//
// Uses a temporary filesystem file (unlinked / DELETE_ON_CLOSE on exit, never raw block devices) with
// unbuffered async I/O: Windows 11 IoRing (single-syscall batch submit) with automatic IOCP fallback,
// and pread/pwrite on POSIX. Every block is a multiple of 4,096 bytes (for Qwen4 INT8 QSA: 1 block =
// 4 cells x 2 KV heads x 256 dim x (K+V) = 4,096 B).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::platform {

class KvSsdStore {
public:
    struct ReadReq {
        uint64_t block_id = 0;        ///< starting block index in the file
        void* dst_aligned = nullptr;  ///< 4 KiB-aligned destination (e.g. pinned RAM cache slot)
        uint32_t n_blocks = 1;        ///< contiguous blocks to read (1 = 4 KiB, 4 = 16 KiB)
    };

    KvSsdStore() = default;
    ~KvSsdStore();

    KvSsdStore(const KvSsdStore&) = delete;
    KvSsdStore& operator=(const KvSsdStore&) = delete;

    /// Open a new temporary backing file in `dir` (empty -> OS temp dir).
    /// `block_bytes` must be a non-zero multiple of 4,096.
    bool open(const std::string& dir, uint64_t block_bytes, uint64_t max_blocks, std::string* err = nullptr);
    void close();

    bool is_open() const;
    bool using_ioring() const;
    bool ioring_registered() const;
    /// The backend this store selected, as a name for log lines: "IoRing", "IOCP" or "POSIX pread".
    const char* backend_name() const;
    uint64_t block_bytes() const { return block_bytes_; }
    uint64_t max_blocks() const { return max_blocks_; }
    const std::string& path() const { return path_; }

    /// Pre-register a contiguous 4 KiB-aligned read buffer with Win11 IoRing so subsequent
    /// read SQEs use IoRingBufferRefFromIndexAndOffset without per-SQE kernel page pinning.
    /// Pass `(nullptr, 0)` to unregister before freeing the buffer. No-op on non-IoRing backends.
    bool register_read_buffer(void* base_aligned, size_t bytes);

    /// Write `n_blocks` contiguous blocks starting at `first_block`.
    /// `src_aligned` must be 4 KiB-aligned and hold `n_blocks * block_bytes()` bytes.
    bool write_blocks(uint64_t first_block, const void* src_aligned, uint64_t n_blocks);

    /// Read a batch of blocks directly into 4 KiB-aligned destination buffers.
    /// Blocks until every request in `reqs[0..count-1]` completes.
    bool read_blocks_batch(const ReadReq* reqs, size_t count);

    /// Non-blocking submit of a read batch (overlaps NVMe I/O across multiple concurrent slots via IoRing).
    /// Must be paired with `wait_read_batch()` before reading the destination buffers.
    bool submit_read_batch(const ReadReq* reqs, size_t count);

    /// Wait for the batch previously submitted via `submit_read_batch()` to complete.
    bool wait_read_batch();

private:
    struct Impl;
    Impl* impl_ = nullptr;
    uint64_t block_bytes_ = 0;
    uint64_t max_blocks_ = 0;
    std::string path_;
};

}  // namespace basalt::platform
