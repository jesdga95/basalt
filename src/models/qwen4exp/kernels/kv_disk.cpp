// src/models/qwen4exp/kernels/kv_disk.cpp - host lifecycle and DirectFile I/O worker for disk-backed KV (INT8 or FP16).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::kernels {
namespace {

constexpr int64_t kFlushBatchBlocks = kKvDiskFlushBatchBlocks;   // 1 MiB contiguous aligned DirectFile writes
constexpr uint32_t kMaxReadInFlight = kKvDiskMaxReadInFlight;
constexpr uint32_t kMaxCoalesceBlocks = 64;
constexpr int kDirectWorkers = 4;

template <typename T>
bool alloc_mapped(size_t count, T** out_h, T** out_d, std::string& err, const char* label) {
    void* h = nullptr;
    void* d = nullptr;
    const size_t bytes = count * sizeof(T);
    const cudaError_t e1 = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (e1 != cudaSuccess) {
        err = std::string(label) + ": cudaHostAlloc: " + cudaGetErrorString(e1);
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        cudaFreeHost(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
    return true;
}

template <typename T>
void free_mapped(T*& h, T*& d) {
    if (h != nullptr) {
        cudaFreeHost(h);
        h = nullptr;
    }
    d = nullptr;
}

bool alloc_direct_mapped(size_t bytes, uint8_t** out_h, uint8_t** out_d, std::string& err, const char* label) {
    void* h = platform::DirectFile::alloc_aligned(bytes);
    if (h == nullptr) {
        err = std::string(label) + ": aligned allocation failed";
        return false;
    }
    std::memset(h, 0, bytes);
    const cudaError_t e1 = cudaHostRegister(h, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
    if (e1 != cudaSuccess) {
        (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        err = std::string(label) + ": cudaHostRegister: " + cudaGetErrorString(e1);
        return false;
    }
    void* d = nullptr;
    const cudaError_t e2 = cudaHostGetDevicePointer(&d, h, 0);
    if (e2 != cudaSuccess) {
        if (cudaHostUnregister(h) != cudaSuccess) (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        err = std::string(label) + ": cudaHostGetDevicePointer: " + cudaGetErrorString(e2);
        return false;
    }
    *out_h = static_cast<uint8_t*>(h);
    *out_d = static_cast<uint8_t*>(d);
    return true;
}

void free_direct_mapped(uint8_t*& h, uint8_t*& d) {
    if (h != nullptr) {
        if (cudaHostUnregister(h) != cudaSuccess) (void) cudaGetLastError();
        platform::DirectFile::free_aligned(h);
        h = nullptr;
    }
    d = nullptr;
}

}  // namespace

static_assert(offsetof(KvDiskDoorbell, req_seq) == 64 && offsetof(KvDiskDoorbell, done_seq) == 128,
              "KvDiskDoorbell req_seq/done_seq must stay on separate 64-byte cache lines");

KvDiskBacking::~KvDiskBacking() { release(); }

bool KvDiskBacking::init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
                         int64_t ring_blocks, int64_t staging_blocks, int fmt, int n_slots) {
    release();

    if (dir.empty()) {
        err = "kv_disk: --kv-disk directory is empty";
        return false;
    }
    if (n_layers <= 0 || n_slots <= 0 || max_blocks <= 0 || ring_blocks <= 0 || staging_blocks <= 0) {
        err = "kv_disk: invalid dimensions for backing store";
        return false;
    }
    if (fmt != kKvInt8 && fmt != kKvF16) {
        err = "kv_disk: unsupported KV format for disk backing (int8 or fp16 only)";
        return false;
    }

    const int64_t rows = (int64_t) s.n_head_kv * (int64_t) s.page_size;
    const int elem_bytes = fmt == kKvF16 ? 2 : 1;
    const int half_codes = (int) (rows * (int64_t) s.head_dim * elem_bytes);   // K (or V): bytes of one block's half
    const int scale_elems = fmt == kKvInt8 ? (int) (rows * ((int64_t) s.head_dim / KV_Q8_GROUP)) : 0;
    const int half_scales = scale_elems * (int) sizeof(uint16_t);
    const int64_t page_bytes = (int64_t) half_codes * 2;   // one block: K + V (INT8 4096 B, FP16 8192 B)
    if (half_codes % 16 != 0 || half_scales % 16 != 0) {
        err = "kv_disk: block byte runs must be 16-byte aligned";
        return false;
    }

    if (!platform::make_dirs(dir)) {
        err = "kv_disk: failed to create directory '" + dir + "'";
        return false;
    }

    char name_buf[128];
    std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin", (long long) platform::process_id(),
                  (unsigned long long) reinterpret_cast<uintptr_t>(this));
    const char sep = (dir.back() == '/' || dir.back() == '\\') ? '\0' : '/';
    file_path_ = sep ? (dir + sep + name_buf) : (dir + name_buf);

    const int direct_workers = std::min(std::max(kDirectWorkers, n_slots * 4), 32);
    if (!file_.create_rw_exclusive(file_path_, err, direct_workers)) {
        // exclusive create: a false here means we did not create the file (it already existed, or the create
        // failed), so there is nothing of ours to remove.
        file_path_.clear();
        return false;
    }

    n_qsa_layers_ = n_layers;
    n_slots_ = n_slots;
    n_layers_ = n_layers * n_slots;
    max_blocks_ = max_blocks;
    ring_blocks_ = ring_blocks;
    staging_blocks_ = staging_blocks;
    shapes_ = s;
    half_code_bytes_ = half_codes;
    half_scale_bytes_ = half_scales;
    half_scale_elems_ = scale_elems;
    page_bytes_ = page_bytes;
    fmt_ = fmt;

    auto cleanup_on_fail = [&]() { release(); };

    auto alloc_pin = [&](auto count, auto** out_h, auto** out_d, const char* label) -> bool {
        if (count == 0) return true;   // FP16: no scale buffers
        using Elem = std::remove_pointer_t<std::remove_reference_t<decltype(*out_h)>>;
        if (!alloc_mapped<Elem>((size_t) count, out_h, out_d, err, label)) return false;
        actual_bytes_.pinned += (uint64_t) count * sizeof(Elem);
        return true;
    };

    const size_t stage_code_bytes = (size_t) staging_blocks_ * (size_t) page_bytes_;
    if (!alloc_pin(1, &h_doorbell_, &d_doorbell_, "kv_disk doorbell") ||
        !alloc_pin(n_slots_ > 1 ? staging_blocks_ : 0, &h_miss_owners_, &d_miss_owners_, "kv_disk miss_owners") ||
        !alloc_pin(staging_blocks_, &h_miss_blocks_, &d_miss_blocks_, "kv_disk miss_blocks") ||
        !alloc_pin(staging_blocks_, &h_miss_slots_, &d_miss_slots_, "kv_disk miss_slots") ||
        !alloc_pin((size_t) staging_blocks_ * 2 * (size_t) half_scale_elems_, &h_stage_scales_, &d_stage_scales_,
                   "kv_disk stage_scales") ||
        !alloc_pin(n_layers_, &h_flushed_blocks_, &d_flushed_blocks_, "kv_disk flushed_blocks")) {
        cleanup_on_fail();
        return false;
    }
    if (!alloc_direct_mapped(stage_code_bytes, &h_stage_codes_, &d_stage_codes_, err, "kv_disk stage_codes")) {
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.pinned += stage_code_bytes;
    wait_abort_init();

    const size_t ring_idx_bytes = (size_t) staging_blocks_ * sizeof(int32_t);
    if (n_slots_ > 1) {
        if (cudaMalloc(&d_ring_owners_, ring_idx_bytes) != cudaSuccess) {
            err = "kv_disk: cudaMalloc ring owner buffer failed";
            cleanup_on_fail();
            return false;
        }
        actual_bytes_.vram += ring_idx_bytes;
    }
    if (cudaMalloc(&d_ring_blocks_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;
    if (cudaMalloc(&d_ring_slots_, ring_idx_bytes) != cudaSuccess) {
        err = "kv_disk: cudaMalloc ring index buffers failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += ring_idx_bytes;
    if (cudaMalloc(&d_dev_ctl_, sizeof(KvDiskDevCtl)) != cudaSuccess ||
        cudaMemset(d_dev_ctl_, 0, sizeof(KvDiskDevCtl)) != cudaSuccess) {
        err = "kv_disk: cudaMalloc dev_ctl failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.vram += sizeof(KvDiskDevCtl);

    const size_t flush_buf_bytes = (size_t) kFlushBatchBlocks * (size_t) page_bytes_;
    h_flush_buf_ = static_cast<uint8_t*>(platform::DirectFile::alloc_aligned(flush_buf_bytes));
    if (h_flush_buf_ != nullptr) actual_bytes_.pageable += flush_buf_bytes;
    if (h_flush_buf_ == nullptr) {
        err = "kv_disk: aligned I/O buffer allocation failed";
        cleanup_on_fail();
        return false;
    }

    if (n_slots_ == 1 && !init_prefetch(err)) {
        cleanup_on_fail();
        return false;
    }

    miss_scratch_.reserve((size_t) staging_blocks_);
    run_scratch_.reserve((size_t) staging_blocks_);

    layers_.assign((size_t) n_layers_, LayerState{});
    error_latched_.store(false, std::memory_order_relaxed);
    stop_requested_.store(false, std::memory_order_relaxed);
    initialized_.store(true, std::memory_order_release);

    worker_ = std::thread(&KvDiskBacking::worker_loop, this);
    return true;
}

void KvDiskBacking::release() {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (initialized_.exchange(false, std::memory_order_acq_rel)) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        drain_cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    } else if (worker_.joinable()) {
        stop_requested_.store(true, std::memory_order_release);
        file_.wake();
        drain_cv_.notify_all();
        worker_.join();
    }
    drain_pending_.store(false, std::memory_order_relaxed);

    file_.close();
    file_path_.clear();

    release_prefetch();

    platform::DirectFile::free_aligned(h_flush_buf_);
    h_flush_buf_ = nullptr;

    if (d_ring_owners_ != nullptr) {
        cudaFree(d_ring_owners_);
        d_ring_owners_ = nullptr;
    }
    if (d_ring_blocks_ != nullptr) {
        cudaFree(d_ring_blocks_);
        d_ring_blocks_ = nullptr;
    }
    if (d_ring_slots_ != nullptr) {
        cudaFree(d_ring_slots_);
        d_ring_slots_ = nullptr;
    }
    if (d_dev_ctl_ != nullptr) {
        cudaFree(d_dev_ctl_);
        d_dev_ctl_ = nullptr;
    }

    free_mapped(h_doorbell_, d_doorbell_);
    free_mapped(h_miss_owners_, d_miss_owners_);
    free_mapped(h_miss_blocks_, d_miss_blocks_);
    free_mapped(h_miss_slots_, d_miss_slots_);
    free_direct_mapped(h_stage_codes_, d_stage_codes_);
    free_mapped(h_stage_scales_, d_stage_scales_);
    free_mapped(h_flushed_blocks_, d_flushed_blocks_);

    layers_.clear();
    miss_scratch_.clear();
    miss_scratch_.shrink_to_fit();
    run_scratch_.clear();
    run_scratch_.shrink_to_fit();
    actual_bytes_ = KvDiskBytes{};
    registered_ring_bytes_ = 0;
    n_qsa_layers_ = 0;
    n_slots_ = 1;
    n_layers_ = 0;
    max_blocks_ = 0;
    ring_blocks_ = 0;
    staging_blocks_ = 0;
}

void KvDiskBacking::publish_flushed(int layer, int64_t blocks) {
    layers_[(size_t) layer].flushed_blocks = blocks;
    if (h_flushed_blocks_ != nullptr) {
        std::atomic_thread_fence(std::memory_order_release);
        h_flushed_blocks_[layer] = blocks;
    }
}

bool KvDiskBacking::register_layer(int layer, int8_t* ring_k, int8_t* ring_v, uint16_t* ring_ks, uint16_t* ring_vs,
                                   std::string& err) {
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer index for register_layer";
        return false;
    }
    if (ring_k == nullptr || ring_v == nullptr) {
        err = "kv_disk: null host ring pointer";
        return false;
    }
    if (half_scale_elems_ > 0 && (ring_ks == nullptr || ring_vs == nullptr)) {
        err = "kv_disk: null host ring scale pointer";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    L.ring_k = ring_k;
    L.ring_v = ring_v;
    L.ring_ks = ring_ks;
    L.ring_vs = ring_vs;
    if (L.registered) {
        actual_bytes_.pageable -= (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
        registered_ring_bytes_ -= (uint64_t) ring_blocks_ * ((uint64_t) page_bytes_ + 2ull * (uint64_t) half_scale_bytes_);
    }
    L.h_k_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
    L.h_v_scale.assign((size_t) max_blocks_ * (size_t) half_scale_elems_, 0);
    actual_bytes_.pageable += (uint64_t) (L.h_k_scale.size() + L.h_v_scale.size()) * sizeof(uint16_t);
    registered_ring_bytes_ += (uint64_t) ring_blocks_ * ((uint64_t) page_bytes_ + 2ull * (uint64_t) half_scale_bytes_);
    publish_flushed(layer, 0);
    L.registered = true;
    return true;
}

uint64_t KvDiskBacking::file_offset(int layer, int64_t block_id) const {
    return ((uint64_t) layer * (uint64_t) max_blocks_ + (uint64_t) block_id) * (uint64_t) page_bytes_;
}

bool KvDiskBacking::flush_committed(int layer, int64_t upto_blocks, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_committed";
        return false;
    }
    LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
        err = "kv_disk: unregistered layer in flush_committed";
        return false;
    }
    if (upto_blocks <= L.flushed_blocks) return true;
    if (upto_blocks > max_blocks_) {
        err = "kv_disk: upto_blocks exceeds max_blocks";
        latch_error(err);
        return false;
    }
    const int64_t pending = upto_blocks - L.flushed_blocks;
    if (pending > ring_blocks_) {
        err = "kv_disk: un-flushed ring blocks wrapped before flush";
        latch_error(err);
        return false;
    }

    int64_t cur = L.flushed_blocks;
    while (cur < upto_blocks) {
        const int64_t n = std::min<int64_t>(kFlushBatchBlocks, upto_blocks - cur);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = cur + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_flush_buf_ + (size_t) i * page_bytes_;
            std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) half_code_bytes_, (size_t) half_code_bytes_);
            std::memcpy(dst + half_code_bytes_, L.ring_v + (size_t) slot * (size_t) half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                            L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        if (!file_.write_all(file_offset(layer, cur), h_flush_buf_, (uint32_t) (n * page_bytes_), err)) {
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_writes += (uint64_t) n;
            counters_.bytes_written += (uint64_t) n * page_bytes_;
            counters_.write_batches += 1;
        }
        cur += n;
    }

    publish_flushed(layer, upto_blocks);
    return true;
}

bool KvDiskBacking::flush_slot_layers(int slot_id, int64_t upto_blocks, std::string& err, int64_t min_batch) {
    if (!wait_async_flush(err)) return false;
    if (slot_id < 0 || slot_id >= n_slots_) {
        err = "kv_disk: invalid slot_id in flush_slot_layers";
        return false;
    }
    const int lo = slot_id * n_qsa_layers_;
    const int hi = lo + n_qsa_layers_;
    for (int l = lo; l < hi; ++l) {
        if (!layers_[(size_t) l].registered) continue;
        if (upto_blocks - layers_[(size_t) l].flushed_blocks < min_batch) continue;
        if (!flush_committed(l, upto_blocks, err)) return false;
    }
    return true;
}

bool KvDiskBacking::flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch) {
    return flush_slot_layers(0, upto_blocks, err, min_batch);
}

bool KvDiskBacking::prepare_slot_decode_pos(int slot_id, int64_t pos, int64_t page_size, bool& rewound,
                                            std::string& err) {
    rewound = false;
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    if (slot_id < 0 || slot_id >= n_slots_) {
        err = "kv_disk: invalid slot_id in prepare_slot_decode_pos";
        return false;
    }
    const int64_t blk = pos / page_size;
    const bool partial = (pos % page_size) != 0;
    const int lo = slot_id * n_qsa_layers_;
    const int hi = lo + n_qsa_layers_;
    bool drained = false;
    for (int l = lo; l < hi; ++l) {
        LayerState& L = layers_[(size_t) l];
        if (!L.registered || blk >= L.flushed_blocks) continue;
        if (!drained) {
            drain_prefetch();
            drained = true;
        }
        rewound = true;
        if (partial) {
            if (!file_.read_all(file_offset(l, blk), h_flush_buf_, (uint32_t) page_bytes_, err)) {
                latch_error(err);
                return false;
            }
            const int64_t slot = blk % ring_blocks_;
            std::memcpy(L.ring_k + (size_t) slot * (size_t) half_code_bytes_, h_flush_buf_, (size_t) half_code_bytes_);
            std::memcpy(L.ring_v + (size_t) slot * (size_t) half_code_bytes_, h_flush_buf_ + half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += 1;
            counters_.bytes_read += (uint64_t) page_bytes_;
            counters_.read_batches += 1;
        }
        publish_flushed(l, blk);
        reset_prefetch_device(l, (int32_t) blk);
    }
    return true;
}

bool KvDiskBacking::prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err) {
    return prepare_slot_decode_pos(0, pos, page_size, rewound, err);
}

void KvDiskBacking::reset_state() {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    drain_prefetch();
    error_latched_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        last_error_.clear();
    }
    if (h_doorbell_ != nullptr) {
        h_doorbell_->active_seq = 0;
        h_doorbell_->miss_count = 0;
        h_doorbell_->ring_count = 0;
        h_doorbell_->failed = 0;
        h_doorbell_->multi_owner = 0;
        h_doorbell_->pf_count = 0;
    }
    for (int l = 0; l < (int) layers_.size(); ++l) publish_flushed(l, 0);
    reset_prefetch_device(-1, 0);
}

void KvDiskBacking::reset_slot(int slot_id) {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (slot_id < 0 || slot_id >= n_slots_) return;
    drain_prefetch();
    const int lo = slot_id * n_qsa_layers_;
    const int hi = lo + n_qsa_layers_;
    for (int l = lo; l < hi && l < (int) layers_.size(); ++l) {
        publish_flushed(l, 0);
        reset_prefetch_device(l, 0);
    }
}

void KvDiskBacking::rewind_blocks(int layer, int64_t new_blocks) {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (layer >= 0 && layer < (int) layers_.size()) {
        drain_prefetch();
        const int64_t clamped = std::min(layers_[(size_t) layer].flushed_blocks, std::max<int64_t>(0, new_blocks));
        publish_flushed(layer, clamped);
        reset_prefetch_device(layer, (int32_t) clamped);
    }
}

KvDiskDev KvDiskBacking::dev_for_layer(int layer) const {
    KvDiskDev d{};
    d.doorbell = d_doorbell_;
    d.dev_ctl = d_dev_ctl_;
    d.miss_owners = d_miss_owners_;
    d.miss_blocks = d_miss_blocks_;
    d.miss_slots = d_miss_slots_;
    d.ring_owners = d_ring_owners_;
    d.ring_blocks = d_ring_blocks_;
    d.ring_slots = d_ring_slots_;
    d.stage_codes = d_stage_codes_;
    d.stage_scales = d_stage_scales_;
    d.max_blocks = max_blocks_;
    d.staging_blocks = staging_blocks_;
    d.flushed_blocks = (d_flushed_blocks_ != nullptr && layer >= 0 && layer < n_layers_) ? (d_flushed_blocks_ + layer) : nullptr;
    d.half_code_bytes = half_code_bytes_;
    d.half_scale_bytes = half_scale_bytes_;
    d.fmt = fmt_;
    d.n_qsa_layers = n_qsa_layers_;
    return d;
}

KvDiskDev KvDiskBacking::dev_for_batch(int qsa_layer) const {
    KvDiskDev d = dev_for_layer(qsa_layer);
    d.flushed_blocks = d_flushed_blocks_;
    return d;
}

int64_t KvDiskBacking::flushed_blocks(int layer) const {
    if (layer < 0 || layer >= (int) layers_.size()) return 0;
    return layers_[(size_t) layer].flushed_blocks;
}

bool KvDiskBacking::has_error() const {
    if (error_latched_.load(std::memory_order_acquire)) return true;
    return h_doorbell_ != nullptr && h_doorbell_->failed != 0;
}

std::string KvDiskBacking::last_error() const {
    std::lock_guard<std::mutex> lk(err_mu_);
    return last_error_;
}

KvDiskCounters KvDiskBacking::counters() const {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    return counters_;
}

void KvDiskBacking::reset_counters() {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_ = KvDiskCounters{};
}

uint64_t KvDiskBacking::host_bytes() const {
    return actual_bytes_.pinned + actual_bytes_.pageable + registered_ring_bytes_;
}

KvDiskBytes KvDiskBacking::actual_bytes() const {
    return actual_bytes_;
}

bool KvDiskBacking::truncate_backing_for_test(uint64_t bytes, std::string& err) {
    return file_.truncate(bytes, err);
}

void KvDiskBacking::note_ring_copies(uint64_t n) {
    std::lock_guard<std::mutex> lk(cnt_mu_);
    counters_.ring_copies += n;
}

void KvDiskBacking::latch_error(const std::string& msg) {
    {
        std::lock_guard<std::mutex> lk(err_mu_);
        if (last_error_.empty()) last_error_ = msg;
    }
    error_latched_.store(true, std::memory_order_release);
    if (h_doorbell_ != nullptr) {
        h_doorbell_->failed = 1;
        std::atomic_thread_fence(std::memory_order_release);
    }
    basalt::log::error("basalt", "%s", msg.c_str());
}

void KvDiskBacking::worker_loop() {
    constexpr auto kYieldEvery = std::chrono::microseconds(50);
    constexpr auto kSpinBeforeSleep = std::chrono::milliseconds(200);
    uint64_t handled_seq = 0;
    uint64_t handled_pf_seq = 0;
    uint32_t idle_spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    auto yield_at = idle_since + kYieldEvery;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        const uint64_t req = h_doorbell_->req_seq;
        if (req != handled_seq) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t layer = h_doorbell_->layer;
            const uint32_t count = h_doorbell_->miss_count;
            const bool multi_owner = h_doorbell_->multi_owner != 0;
            const uint64_t pf_req = h_doorbell_->pf_req_seq;
            if (pf_req != handled_pf_seq && !multi_owner && h_doorbell_->pf_layer == layer) handled_pf_seq = pf_req;
            handle_read_batch(layer, count, multi_owner);
            handled_seq = req;
            std::atomic_thread_fence(std::memory_order_release);
            h_doorbell_->done_seq = req;
            idle_since = std::chrono::steady_clock::now();
            yield_at = idle_since + kYieldEvery;
            continue;
        }
        const uint64_t pf_req = h_doorbell_->pf_req_seq;
        if (pf_req != handled_pf_seq) {
            idle_spins = 0;
            std::atomic_thread_fence(std::memory_order_acquire);
            const uint32_t pf_layer = h_doorbell_->pf_layer;
            const uint32_t pf_count = h_doorbell_->pf_count;
            handled_pf_seq = pf_req;
            if (prefetch_enabled()) handle_prefetch_request(pf_layer, pf_count);
            idle_since = std::chrono::steady_clock::now();
            yield_at = idle_since + kYieldEvery;
            continue;
        }
        if (pf_has_inflight()) {
            pump_prefetch_cqes(false);
            platform::cpu_relax();
            continue;
        }
        if (drain_pending_.load(std::memory_order_relaxed)) {
            std::unique_lock<std::mutex> lk(drain_mu_);
            if (drain_req_ > drain_ack_) {
                const uint64_t target = drain_req_;
                lk.unlock();
                handled_pf_seq = h_doorbell_->pf_req_seq;
                if (pf_has_inflight()) pump_prefetch_cqes(true);
                pf_.active_layer = -1;
                pf_.count = 0;
                {
                    std::lock_guard<std::mutex> lk2(drain_mu_);
                    drain_ack_ = target;
                    if (drain_ack_ >= drain_req_) drain_pending_.store(false, std::memory_order_release);
                }
                drain_cv_.notify_all();
                continue;
            }
            drain_pending_.store(false, std::memory_order_release);
        }
        platform::cpu_relax();
        if ((++idle_spins & 63u) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (now - idle_since < kSpinBeforeSleep) {
            if (now >= yield_at) {
                std::this_thread::yield();
                yield_at = now + kYieldEvery;
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    if (pf_has_inflight()) pump_prefetch_cqes(true);
    {
        std::lock_guard<std::mutex> lk(drain_mu_);
        drain_ack_ = drain_req_;
    }
    drain_cv_.notify_all();
}

void KvDiskBacking::handle_read_batch(uint32_t layer, uint32_t count, bool multi_owner) {
    if (!multi_owner && prefetch_enabled()) {
        resolve_with_prefetch(layer, count);
        return;
    }
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        return;
    }
    if (count == 0 || (int64_t) count > staging_blocks_ ||
        (multi_owner ? (layer >= (uint32_t) n_qsa_layers_ || h_miss_owners_ == nullptr)
                     : (layer >= (uint32_t) n_layers_))) {
        latch_error("kv_disk: invalid read request metadata");
        return;
    }
    if (!multi_owner && !layers_[(size_t) layer].registered) {
        latch_error("kv_disk: read requested for unregistered layer");
        return;
    }

    bool read_ok = true;
    std::string first_err;
    uint32_t next_run = 0;
    uint32_t scales_done = 0;
    uint32_t completed_runs = 0;
    std::string err;

    miss_scratch_.resize(count);
    uint64_t prev_key = 0;
    bool sorted = true;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t stream_id = (int32_t) layer;
        if (multi_owner) {
            const int32_t owner = h_miss_owners_[i];
            if (owner < 0 || owner >= n_slots_) {
                latch_error("kv_disk: read requested for out-of-range owner " + std::to_string(owner));
                return;
            }
            stream_id = owner * n_qsa_layers_ + (int32_t) layer;
            if (!layers_[(size_t) stream_id].registered) {
                latch_error("kv_disk: read requested for unregistered slot layer");
                return;
            }
        }
        const int32_t blk = h_miss_blocks_[i];
        if (blk < 0 || (int64_t) blk >= layers_[(size_t) stream_id].flushed_blocks) {
            latch_error("kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk));
            return;
        }
        const uint64_t key = ((uint64_t) (uint32_t) stream_id << 32) | (uint64_t) (uint32_t) blk;
        if (i > 0 && key < prev_key) sorted = false;
        prev_key = key;
        miss_scratch_[i] = MissEntry{key, h_miss_slots_[i]};
    }
    if (!sorted) {
        std::sort(miss_scratch_.begin(), miss_scratch_.end(),
                  [](const MissEntry& a, const MissEntry& b) { return a.key < b.key; });
    }

    run_scratch_.clear();
    for (uint32_t r = 0; r < count;) {
        const uint64_t start_key = miss_scratch_[r].key;
        uint32_t len = 1;
        while (r + len < count && len < kMaxCoalesceBlocks &&
               miss_scratch_[r + len].key == start_key + (uint64_t) len) {
            ++len;
        }
        run_scratch_.push_back(((uint64_t) r << 32) | (uint64_t) len);
        r += len;
    }
    const uint32_t n_runs = (uint32_t) run_scratch_.size();

    platform::ReadRequest reqs[kMaxReadInFlight];
    platform::Completion comps[128];

    while (completed_runs < n_runs) {
        if (read_ok && next_run < n_runs && (next_run - completed_runs) < kMaxReadInFlight) {
            const uint32_t room = kMaxReadInFlight - (next_run - completed_runs);
            const uint32_t want = std::min<uint32_t>(n_runs - next_run, room);
            for (uint32_t i = 0; i < want; ++i) {
                const uint32_t r_idx = next_run + i;
                const uint32_t start = (uint32_t) (run_scratch_[r_idx] >> 32);
                const uint32_t n_blks = (uint32_t) (run_scratch_[r_idx] & 0xFFFFFFFFull);
                const uint64_t k0 = miss_scratch_[start].key;
                const int stream_id = (int) (k0 >> 32);
                const int32_t blk0 = (int32_t) (k0 & 0xFFFFFFFFull);
                reqs[i] = platform::ReadRequest{
                    file_offset(stream_id, blk0),
                    h_stage_codes_ + (size_t) start * page_bytes_,
                    n_blks * (uint32_t) page_bytes_,
                    (uint64_t) r_idx,
                };
            }
            const size_t n_acc = file_.submit_batch(reqs, want, err);
            next_run += (uint32_t) n_acc;
            if (n_acc < want) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: DirectFile::submit_batch failed: " + err;
            }
        }

        const uint32_t scales_target = (next_run < n_runs) ? (uint32_t) (run_scratch_[next_run] >> 32) : count;
        if (scales_done < scales_target) {
            for (; scales_done < scales_target; ++scales_done) {
                const MissEntry& e = miss_scratch_[scales_done];
                const int stream_id = (int) (e.key >> 32);
                const int32_t blk = (int32_t) (e.key & 0xFFFFFFFFull);
                if (!sorted) h_miss_slots_[scales_done] = e.slot;
                if (half_scale_elems_ > 0) {   // FP16 has no scale tables (and a null staging scale buffer)
                    const LayerState& Ls = layers_[(size_t) stream_id];
                    std::memcpy(h_stage_scales_ + (size_t) scales_done * 2 * (size_t) half_scale_elems_,
                                Ls.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                    std::memcpy(h_stage_scales_ + ((size_t) scales_done * 2 + 1) * (size_t) half_scale_elems_,
                                Ls.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                }
            }
        }

        if (completed_runs == next_run && !read_ok) break;

        const int n = file_.wait(comps, 128, 5000);
        if (n < 0) {
            read_ok = false;
            if (first_err.empty()) first_err = "kv_disk: DirectFile::wait failed";
            break;
        }
        if (n == 0) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                read_ok = false;
                if (first_err.empty()) first_err = "kv_disk: worker stopped during pending read";
                break;
            }
            continue;
        }
        for (int j = 0; j < n; ++j) {
            if (comps[j].tag == platform::DirectFile::WAKE_TAG) continue;
            const uint64_t r_idx = comps[j].tag;
            const uint32_t expect = (r_idx < (uint64_t) n_runs)
                                        ? (uint32_t) (run_scratch_[(size_t) r_idx] & 0xFFFFFFFFull) *
                                              (uint32_t) page_bytes_
                                        : 0u;
            if (!comps[j].ok || expect == 0 || comps[j].bytes != expect) {
                read_ok = false;
                if (first_err.empty()) {
                    first_err = "kv_disk: short or failed disk read (bytes=" + std::to_string(comps[j].bytes) +
                                ", " + platform::os_error_text(comps[j].os_error) + ")";
                }
            }
            ++completed_runs;
        }
    }

    if (!read_ok) {
        latch_error(first_err);
        return;
    }

    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_reads += (uint64_t) count;
        counters_.bytes_read += (uint64_t) count * page_bytes_;
        counters_.read_batches += 1;
    }
}

}  // namespace basalt::kernels
