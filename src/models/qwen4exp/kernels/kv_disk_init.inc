// src/models/qwen4exp/kernels/kv_disk_init.inc - KvDiskBacking::init() and release() extracted from kv_disk.cpp.
#pragma once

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
    if (!kv_disk_format(fmt)) {
        err = "kv_disk: unsupported KV format for disk backing (int8, fp16 or nvfp4 only)";
        return false;
    }

    const int64_t rows = (int64_t) s.n_head_kv * (int64_t) s.page_size;
    // one half (K or V): INT8 codes, raw FP16 K/V, or packed NVFP4 groups with their inline E4M3 scales
    const int half_codes = (int) kv_disk_half_code_bytes(s, fmt);
    const int scale_elems = fmt == kKvInt8 ? (int) (rows * ((int64_t) s.head_dim / KV_Q8_GROUP)) : 0;
    const int half_scales = (int) kv_disk_half_scale_bytes(s, fmt);
    // one block on disk: INT8 and NVFP4 one 4096 B sector (NVFP4 zero-padded), FP16 K + V
    const int64_t page_bytes = kv_disk_page_bytes(s, fmt);
    if (half_codes <= 0 || half_codes * 2 > page_bytes) {
        err = "kv_disk: K+V block of " + std::to_string(half_codes * 2) + " B does not fit a " +
              std::to_string((long long) page_bytes) + " B disk page";
        return false;
    }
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
    if (h_flush_buf_ == nullptr) {
        err = "kv_disk: aligned I/O buffer allocation failed";
        cleanup_on_fail();
        return false;
    }
    actual_bytes_.pageable += flush_buf_bytes;
    std::memset(h_flush_buf_, 0, flush_buf_bytes);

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

