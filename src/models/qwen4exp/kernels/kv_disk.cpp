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

    if (d_ring_owners_ != nullptr) { cudaFree(d_ring_owners_); d_ring_owners_ = nullptr; }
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
    if (slot_id < 0 || slot_id >= n_slots_) { err = "kv_disk: invalid slot_id in flush_slot_layers"; return false; }
    const int lo = slot_id * n_qsa_layers_, hi = lo + n_qsa_layers_;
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

bool KvDiskBacking::write_staged_blocks(int layer, int64_t blk0, int64_t n, std::string& err) {
    LayerState& L = layers_[(size_t) layer];
    if (half_scale_elems_ > 0) {
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = blk0 + i;
            std::memcpy(L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            std::memcpy(L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_,
                        h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
        }
    }
    if (!file_.write_all(file_offset(layer, blk0), h_stage_codes_, (uint32_t) (n * page_bytes_), err)) {
        latch_error(err);
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(cnt_mu_);
        counters_.disk_writes += (uint64_t) n;
        counters_.bytes_written += (uint64_t) n * page_bytes_;
        counters_.write_batches += 1;
    }
    return true;
}

bool KvDiskBacking::flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count, void* stream,
                                     std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in flush_from_stage";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid range in flush_from_stage";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    while (off < count) {
        const int64_t n = std::min<int64_t>(staging_blocks_, count - off);
        kv_disk_pack_from_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
        off += n;
    }

    publish_flushed(layer, b0 + count);
    return true;
}

bool KvDiskBacking::wait_async_flush(std::string& err) {
    if (!async_flush_fut_.valid()) return true;
    const bool ok = async_flush_fut_.get();
    if (!ok && err.empty()) err = async_flush_err_;
    async_flush_err_.clear();
    return ok;
}

bool KvDiskBacking::begin_flush_from_stage(int layer, const QsaAttnPools& stage, int64_t b0, int64_t count,
                                           void* compute_stream, void* copy_stream, void* ready_ev, void* pack_ev,
                                           std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (count <= 0) return true;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || b0 < 0 || b0 + count > max_blocks_) {
        err = "kv_disk: invalid layer or range in begin_flush_from_stage";
        return false;
    }
    auto* const cs = static_cast<cudaStream_t>(compute_stream);
    auto* const copy_s = static_cast<cudaStream_t>(copy_stream);
    auto* const rev = static_cast<cudaEvent_t>(ready_ev);
    auto* const pev = static_cast<cudaEvent_t>(pack_ev);
    if (cs == nullptr || copy_s == nullptr || rev == nullptr || pev == nullptr) {
        err = "kv_disk: null stream or event in begin_flush_from_stage";
        return false;
    }
    if (cudaEventRecord(rev, cs) != cudaSuccess || cudaStreamWaitEvent(copy_s, rev, 0) != cudaSuccess) {
        err = std::string("kv_disk: ordering async stage flush: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    int64_t off = 0;
    while (off + staging_blocks_ < count) {
        const int64_t n = staging_blocks_;
        kv_disk_pack_from_stage(stage, b0 + off, n, dev, copy_s);
        const cudaError_t se = cudaStreamSynchronize(copy_s);
        if (se != cudaSuccess) {
            err = std::string("kv_disk: async stage pack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        if (!write_staged_blocks(layer, b0 + off, n, err)) return false;
        publish_flushed(layer, b0 + off + n);
        off += n;
    }

    const int64_t blk0 = b0 + off;
    const int64_t n = count - off;
    kv_disk_pack_from_stage(stage, blk0, n, dev, copy_s);
    if (cudaEventRecord(pev, copy_s) != cudaSuccess) {
        err = std::string("kv_disk: recording async stage pack: ") + cudaGetErrorString(cudaGetLastError());
        latch_error(err);
        return false;
    }
    int cuda_dev = -1;
    (void) cudaGetDevice(&cuda_dev);
    async_flush_err_.clear();
    async_flush_fut_ = std::async(std::launch::async, [this, cuda_dev, layer, blk0, n, pev]() -> bool {
        if (cuda_dev >= 0) (void) cudaSetDevice(cuda_dev);
        const cudaError_t se = cudaEventSynchronize(pev);
        if (se != cudaSuccess) {
            async_flush_err_ = std::string("kv_disk: async stage pack wait: ") + cudaGetErrorString(se);
            latch_error(async_flush_err_);
            return false;
        }
        if (!write_staged_blocks(layer, blk0, n, async_flush_err_)) return false;
        publish_flushed(layer, blk0 + n);
        return true;
    });
    return true;
}

bool KvDiskBacking::stage_to_device(int layer, const QsaAttnPools& stage, int64_t n_blocks, void* stream,
                                    std::string& err, int64_t first_block) {
    if (!wait_async_flush(err)) return false;
    if (n_blocks <= first_block) return true;
    drain_prefetch();
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in stage_to_device";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || n_blocks > max_blocks_) {
        err = "kv_disk: invalid range in stage_to_device";
        return false;
    }

    const KvDiskDev dev = dev_for_layer(layer);
    const int64_t disk_end = std::min(n_blocks, L.flushed_blocks);
    int64_t off = first_block;
    while (off < disk_end) {
        const int64_t n = std::min<int64_t>(staging_blocks_, disk_end - off);
        if (!file_.read_all(file_offset(layer, off), h_stage_codes_, (uint32_t) (n * page_bytes_), err)) {
            latch_error(err);
            return false;
        }
        if (half_scale_elems_ > 0) {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t blk = off + i;
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(cnt_mu_);
            counters_.disk_reads += (uint64_t) n;
            counters_.bytes_read += (uint64_t) n * page_bytes_;
            counters_.read_batches += 1;
        }
        off += n;
    }

    while (off < n_blocks) {
        const int64_t n = std::min<int64_t>(staging_blocks_, n_blocks - off);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t blk = off + i;
            const int64_t slot = blk % ring_blocks_;
            uint8_t* dst = h_stage_codes_ + (size_t) i * page_bytes_;
            std::memcpy(dst, L.ring_k + (size_t) slot * (size_t) half_code_bytes_, (size_t) half_code_bytes_);
            std::memcpy(dst + half_code_bytes_, L.ring_v + (size_t) slot * (size_t) half_code_bytes_,
                        (size_t) half_code_bytes_);
            if (half_scale_elems_ > 0) {
                std::memcpy(h_stage_scales_ + (size_t) i * 2 * (size_t) half_scale_elems_,
                            L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                std::memcpy(h_stage_scales_ + ((size_t) i * 2 + 1) * (size_t) half_scale_elems_,
                            L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
            }
        }
        kv_disk_unpack_to_stage(stage, off, n, dev, stream);
        const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (se != cudaSuccess) {
            err = std::string("kv_disk: ring stage unpack sync: ") + cudaGetErrorString(se);
            latch_error(err);
            return false;
        }
        off += n;
    }
    return true;
}

bool KvDiskBacking::stage_selected(int layer, const QsaAttnPools& stage, const QsaAttnPools& resident,
                                   int64_t n_blocks, int64_t rows, int64_t cap, const int32_t* ids,
                                   const int32_t* steps, uint32_t* block_mask, void* stream, std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (n_blocks <= 0) return true;
    drain_prefetch();
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_ ||
        !layers_[(size_t) layer].registered || n_blocks > layers_[(size_t) layer].flushed_blocks) {
        err = "kv_disk: invalid layer or range in stage_selected";
        return false;
    }
    // after a failed request the resident map can name slots whose data never arrived
    if (has_error()) {
        err = "kv_disk: an earlier request failed: " + last_error();
        return false;
    }
    const auto cs = static_cast<cudaStream_t>(stream);
    auto sync = [&](const char* what) {
        const cudaError_t e = cudaStreamSynchronize(cs);
        if (e == cudaSuccess) return true;
        err = std::string("kv_disk: ") + what + ": " + cudaGetErrorString(e);
        latch_error(err);
        return false;
    };
    std::vector<uint32_t> mask((size_t) ((n_blocks + 31) / 32));
    if (!kv_disk_select_blocks(stage, resident, shapes_, n_blocks, rows, cap, ids, steps, block_mask, stream, fmt_) ||
        cudaMemcpyAsync(mask.data(), block_mask, mask.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, cs) != cudaSuccess) {
        err = "kv_disk: selecting the blocks to read";
        latch_error(err);
        return false;
    }
    if (!sync("selected blocks sync")) return false;

    const KvDiskDev dev = dev_for_layer(layer);
    int64_t n = 0;
    auto load = [&]() {
        handle_read_batch((uint32_t) layer, (uint32_t) n);
        if (has_error()) {
            err = last_error();
            return false;
        }
        kv_disk_unpack_selected(stage, n, dev, stream);
        n = 0;
        return sync("selected unpack sync");   // the next batch reuses the staging buffers
    };
    int64_t next = 0;   // the block after the last one listed
    for (size_t w = 0; w < mask.size(); ++w)
        for (uint32_t bits = mask[w]; bits != 0; bits &= bits - 1) {
            const int64_t block = (int64_t) w * 32 + std::countr_zero(bits);
            // the blocks of a short gap are read too: one longer read costs less than two
            if (next == 0 || block - next > kKvDiskMaxGapBlocks) next = block;
            for (; next <= block; ++next) {
                h_miss_blocks_[n] = h_miss_slots_[n] = (int32_t) next;
                if (++n == staging_blocks_ && !load()) return false;
            }
        }
    return n == 0 || load();
}

bool KvDiskBacking::copy_tail_block_to_ring(int layer, const QsaAttnPools& stage, int64_t block_id, void* stream,
                                            std::string& err) {
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || layer < 0 || layer >= n_layers_) {
        err = "kv_disk: invalid layer in copy_tail_block_to_ring";
        return false;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered || block_id < 0 || block_id >= max_blocks_) {
        err = "kv_disk: invalid block in copy_tail_block_to_ring";
        return false;
    }
    const KvDiskDev dev = dev_for_layer(layer);
    kv_disk_pack_from_stage(stage, block_id, 1, dev, stream);
    const cudaError_t se = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
    if (se != cudaSuccess) {
        err = std::string("kv_disk: tail pack sync: ") + cudaGetErrorString(se);
        latch_error(err);
        return false;
    }
    const int64_t slot = block_id % ring_blocks_;
    std::memcpy(L.ring_k + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_, (size_t) half_code_bytes_);
    std::memcpy(L.ring_v + (size_t) slot * (size_t) half_code_bytes_, h_stage_codes_ + half_code_bytes_,
                (size_t) half_code_bytes_);
    if (half_scale_elems_ > 0) {
        std::memcpy(L.ring_ks + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_, (size_t) half_scale_bytes_);
        std::memcpy(L.ring_vs + (size_t) slot * (size_t) half_scale_elems_, h_stage_scales_ + half_scale_elems_,
                    (size_t) half_scale_bytes_);
    }
    return true;
}

bool KvDiskBacking::prepare_slot_decode_pos(int slot_id, int64_t pos, int64_t page_size, bool& rewound,
                                            std::string& err) {
    rewound = false;
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    if (slot_id < 0 || slot_id >= n_slots_) { err = "kv_disk: invalid slot_id in prepare_slot_decode_pos"; return false; }
    const int64_t blk = pos / page_size;
    const bool partial = (pos % page_size) != 0;
    const int lo = slot_id * n_qsa_layers_, hi = lo + n_qsa_layers_;
    bool drained = false;
    for (int l = lo; l < hi; ++l) {
        LayerState& L = layers_[(size_t) l];
        if (!L.registered || blk >= L.flushed_blocks) continue;
        if (!drained) { drain_prefetch(); drained = true; }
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
    { std::string ignored; (void) wait_async_flush(ignored); }
    if (slot_id < 0 || slot_id >= n_slots_) return;
    drain_prefetch();
    const int lo = slot_id * n_qsa_layers_, hi = lo + n_qsa_layers_;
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
    resolve_with_prefetch(layer, count, multi_owner);
}

}  // namespace basalt::kernels
