// src/models/qwen4exp/kernels/kv_disk.cpp - host lifecycle and DirectFile I/O worker for disk-backed KV (INT8 or FP16).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

namespace basalt::kernels {
namespace {

constexpr int64_t kFlushBatchBlocks = kKvDiskFlushBatchBlocks;   // 1 MiB contiguous aligned DirectFile writes
constexpr uint32_t kMaxReadInFlight = kKvDiskMaxReadInFlight;    // bounded async DirectFile read queue depth
constexpr uint32_t kMaxCoalesceBlocks = 64;                      // 256 KiB cap per contiguous DirectFile read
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

KvDiskBacking::~KvDiskBacking() { release(); }

bool KvDiskBacking::init(const std::string& dir, int n_layers, int64_t max_blocks, const QsaShapes& s, std::string& err,
                         int64_t ring_blocks, int64_t staging_blocks, int fmt) {
    release();

    if (dir.empty()) {
        err = "kv_disk: --kv-disk directory is empty";
        return false;
    }
    if (n_layers <= 0 || max_blocks <= 0 || ring_blocks <= 0 || staging_blocks <= 0) {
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

    if (!file_.create_rw_exclusive(file_path_, err, kDirectWorkers)) {
        // exclusive create: a false here means we did not create the file (it already existed, or the create
        // failed), so there is nothing of ours to remove.
        file_path_.clear();
        return false;
    }

    n_layers_ = n_layers;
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
        if (worker_.joinable()) worker_.join();
    } else if (worker_.joinable()) {
        stop_requested_.store(true, std::memory_order_release);
        worker_.join();
    }

    file_.close();
    file_path_.clear();

    platform::DirectFile::free_aligned(h_flush_buf_);
    h_flush_buf_ = nullptr;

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
    return (uint64_t) ((layer * max_blocks_) + block_id) * (uint64_t) page_bytes_;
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

bool KvDiskBacking::flush_all_layers(int64_t upto_blocks, std::string& err, int64_t min_batch) {
    if (!wait_async_flush(err)) return false;
    for (int l = 0; l < n_layers_; ++l) {
        if (!layers_[(size_t) l].registered) continue;
        if (upto_blocks - layers_[(size_t) l].flushed_blocks < min_batch) continue;
        if (!flush_committed(l, upto_blocks, err)) return false;
    }
    return true;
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

bool KvDiskBacking::prepare_decode_pos(int64_t pos, int64_t page_size, bool& rewound, std::string& err) {
    rewound = false;
    if (!wait_async_flush(err)) return false;
    if (!initialized_.load(std::memory_order_acquire) || pos < 0 || page_size <= 0) return true;
    const int64_t blk = pos / page_size;
    const bool partial = (pos % page_size) != 0;
    for (int l = 0; l < n_layers_; ++l) {
        LayerState& L = layers_[(size_t) l];
        if (!L.registered || blk >= L.flushed_blocks) continue;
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
    }
    return true;
}

void KvDiskBacking::reset_state() {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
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
    }
    for (int l = 0; l < (int) layers_.size(); ++l) publish_flushed(l, 0);
}

void KvDiskBacking::rewind_blocks(int layer, int64_t new_blocks) {
    {
        std::string ignored;
        (void) wait_async_flush(ignored);
    }
    if (layer >= 0 && layer < (int) layers_.size())
        publish_flushed(layer, std::min(layers_[(size_t) layer].flushed_blocks, std::max<int64_t>(0, new_blocks)));
}

KvDiskDev KvDiskBacking::dev_for_layer(int layer) const {
    KvDiskDev d{};
    d.doorbell = d_doorbell_;
    d.dev_ctl = d_dev_ctl_;
    d.miss_blocks = d_miss_blocks_;
    d.miss_slots = d_miss_slots_;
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
    uint32_t idle_spins = 0;
    auto idle_since = std::chrono::steady_clock::now();
    auto yield_at = idle_since + kYieldEvery;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        const uint64_t req = h_doorbell_->req_seq;
        if (req == handled_seq) {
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
            continue;
        }
        idle_spins = 0;
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t layer = h_doorbell_->layer;
        const uint32_t count = h_doorbell_->miss_count;
        handle_read_batch(layer, count);
        handled_seq = req;
        std::atomic_thread_fence(std::memory_order_release);
        h_doorbell_->done_seq = req;
        idle_since = std::chrono::steady_clock::now();
        yield_at = idle_since + kYieldEvery;
    }
}

void KvDiskBacking::handle_read_batch(uint32_t layer, uint32_t count) {
    if (error_latched_.load(std::memory_order_acquire)) {
        h_doorbell_->failed = 1;
        return;
    }
    if (layer >= (uint32_t) n_layers_ || count == 0 || (int64_t) count > staging_blocks_) {
        latch_error("kv_disk: invalid read request metadata");
        return;
    }
    const LayerState& L = layers_[(size_t) layer];
    if (!L.registered) {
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
    int32_t prev_blk = -1;
    bool sorted = true;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t blk = h_miss_blocks_[i];
        if (blk < 0 || (int64_t) blk >= L.flushed_blocks) {
            latch_error("kv_disk: read requested for out-of-range or un-flushed block " + std::to_string(blk));
            return;
        }
        if (blk < prev_blk) sorted = false;
        prev_blk = blk;
        miss_scratch_[i] = ((uint64_t) (uint32_t) blk << 32) | (uint64_t) (uint32_t) h_miss_slots_[i];
    }
    if (!sorted) std::sort(miss_scratch_.begin(), miss_scratch_.end());

    run_scratch_.clear();
    for (uint32_t r = 0; r < count;) {
        const int32_t start_blk = (int32_t) (miss_scratch_[r] >> 32);
        uint32_t len = 1;
        while (r + len < count && len < kMaxCoalesceBlocks &&
               (int32_t) (miss_scratch_[r + len] >> 32) == start_blk + (int32_t) len) {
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
                const int32_t blk0 = (int32_t) (miss_scratch_[start] >> 32);
                reqs[i] = platform::ReadRequest{
                    file_offset((int) layer, blk0),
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
                const uint64_t packed = miss_scratch_[scales_done];
                const int32_t blk = (int32_t) (packed >> 32);
                if (!sorted) h_miss_slots_[scales_done] = (int32_t) (packed & 0xFFFFFFFFull);
                if (half_scale_elems_ > 0) {   // FP16 has no scale tables (and a null staging scale buffer)
                    std::memcpy(h_stage_scales_ + (size_t) scales_done * 2 * (size_t) half_scale_elems_,
                                L.h_k_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
                    std::memcpy(h_stage_scales_ + ((size_t) scales_done * 2 + 1) * (size_t) half_scale_elems_,
                                L.h_v_scale.data() + (size_t) blk * (size_t) half_scale_elems_, (size_t) half_scale_bytes_);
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
