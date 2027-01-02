// src/models/qwen4exp/prefill/grouped_stage.inc - stage pool and page-touch helpers extracted from grouped.cpp.
#pragma once

// Carves (or sizes when `base == nullptr`) one identity-layout KV staging pool of `n_pages` pages with 256-byte alignment.
size_t carve_stage_pool(uint8_t* base, size_t off, const core::QsaState& q0, const basalt::kernels::QsaShapes& s,
                        int64_t n_pages, basalt::kernels::KvHostPools& st) {
    auto take = [&](size_t bytes) -> uint8_t* {
        off = (off + 255u) & ~size_t(255u);
        uint8_t* p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    const size_t rows = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size;
    st = basalt::kernels::KvHostPools{};
    if (q0.kv_k8v5) {
        st.k_q80 = take(rows * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim));
        st.v_q51 = take(rows * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim));
    } else if (q0.kv_q4) {
        const size_t b = rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        st.k_q4 = take(b);
        st.v_q4 = take(b);
    } else if (q0.kv_int8) {
        const size_t cb = rows * (size_t) s.head_dim;
        const size_t sb = rows * (size_t) (s.head_dim / 64) * sizeof(uint16_t);
        st.k_q = reinterpret_cast<int8_t*>(take(cb));
        st.v_q = reinterpret_cast<int8_t*>(take(cb));
        st.k_scale = reinterpret_cast<uint16_t*>(take(sb));
        st.v_scale = reinterpret_cast<uint16_t*>(take(sb));
    } else {
        const size_t fb = rows * (size_t) s.head_dim * sizeof(uint16_t);
        st.k_pool = reinterpret_cast<uint16_t*>(take(fb));
        st.v_pool = reinterpret_cast<uint16_t*>(take(fb));
    }
    return (off + 255u) & ~size_t(255u);
}

// Temporary device slab carved into `(S - 1)` extra per-layer KV staging pools for the duration of one prompt read.
// Always drains in-flight streams and async disk flushes before freeing so cancellation or errors never UAF.
struct TempStageSlab {
    int device = -1;
    cudaStream_t cs = nullptr;
    cudaStream_t history_copy = nullptr;
    basalt::kernels::KvDiskBacking* kv_disk = nullptr;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    std::vector<basalt::kernels::KvHostPools> pools;

    bool allocate(int dev, cudaStream_t compute_s, cudaStream_t hist_s, basalt::kernels::KvDiskBacking* disk,
                  const core::QsaState& q0, const basalt::kernels::QsaShapes& s, int64_t n_pages, int64_t max_extra, size_t reserve, std::string& err) {
        device = dev;
        cs = compute_s;
        history_copy = hist_s;
        kv_disk = disk;
        if (max_extra <= 0 || n_pages <= 0) return true;

        basalt::kernels::KvHostPools dummy;
        const size_t one_bytes = carve_stage_pool(nullptr, 0, q0, s, n_pages, dummy);
        if (one_bytes == 0) return true;

        reserve = std::max(reserve, size_t(1024) << 20);
        size_t avail_vram = 0, total_vram = 0;
        const cudaError_t info = basalt::core::gpu_mem_info_after_reserve(reserve, &avail_vram, &total_vram);
        if (info != cudaSuccess) {
            err = std::string("prefill: querying disk stage memory: ") + cudaGetErrorString(info);
            return false;
        }
        // Spend at most half of post-reserve free VRAM so concurrent allocations and driver pools stay comfortable.
        const size_t budget = avail_vram / 2;
        int64_t extra = std::min<int64_t>(max_extra, (int64_t) (budget / one_bytes));
        while (extra > 0) {
            const size_t need = (size_t) extra * one_bytes;
            void* raw = nullptr;
            const cudaError_t rc = cudaMalloc(&raw, need);
            if (rc == cudaSuccess) {
                ptr = static_cast<uint8_t*>(raw);
                bytes = need;
                pools.resize((size_t) extra);
                size_t off = 0;
                for (int64_t i = 0; i < extra; ++i)
                    off = carve_stage_pool(ptr, off, q0, s, n_pages, pools[(size_t) i]);
                return true;
            }
            if (rc != cudaErrorMemoryAllocation) {
                err = std::string("prefill: allocating disk stages: ") + cudaGetErrorString(rc);
                return false;
            }
            (void) cudaGetLastError();
            extra /= 2;
        }
        return true;
    }

    ~TempStageSlab() {
        if (ptr == nullptr) return;
        const core::OnDevice od(device);
        if (kv_disk != nullptr) {
            try {
                std::string ignored;
                (void) kv_disk->wait_async_flush(ignored);
            } catch (...) {}
        }
        if (cs != nullptr) (void) cudaStreamSynchronize(cs);
        if (history_copy != nullptr) (void) cudaStreamSynchronize(history_copy);
        (void) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
    }
};

// Touch 4 KiB pages on CPU threads so CUDA pageable D2H transfers never stall faulting pages one by one.
void touch_pages(uint8_t* p, size_t n, const std::atomic<bool>& stop) {
    for (size_t i = 0; i < n; i += 4096) {
        if ((i & 0xFFFFFu) == 0 && stop.load(std::memory_order_acquire)) return;
        p[i] = 0;
    }
}

void touch_pages_parallel(uint8_t* p, size_t n, const std::atomic<bool>& stop) {
    if (p == nullptr || n == 0 || stop.load(std::memory_order_acquire)) return;
    constexpr size_t kWorkers = 4;
    if (n >= (size_t{32} << 20)) {
        std::thread sub[kWorkers - 1];
        for (size_t w = 1; w < kWorkers; ++w) {
            const size_t a = (n * w / kWorkers) & ~size_t(4095);
            const size_t b = (w + 1 == kWorkers) ? n : ((n * (w + 1) / kWorkers) & ~size_t(4095));
            sub[w - 1] = std::thread([p, a, b, &stop] { touch_pages(p + a, b - a, stop); });
        }
        touch_pages(p, (n / kWorkers) & ~size_t(4095), stop);
        for (auto& t : sub) t.join();
    } else {
        touch_pages(p, n, stop);
    }
}

// Overlaps per-chunk page pre-faulting of host_rb and host_taps with Group 0 GPU compute.
struct RbPreFaulter {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    size_t chunk_ready = 0;
    bool all_done = false;
    std::thread thr;

    void start(uint8_t* rb_data, const std::vector<size_t>& rb_offs, const std::vector<size_t>& rb_bytes,
               size_t rb_total, uint8_t* taps_data, size_t taps_chunk_bytes, size_t taps_total) {
        thr = std::thread([this, rb_data, rb_offs, rb_bytes, rb_total, taps_data, taps_chunk_bytes, taps_total] {
            size_t rb_covered = 0;
            size_t taps_covered = 0;
            for (size_t k = 0; k < rb_bytes.size(); ++k) {
                if (stop.load(std::memory_order_acquire)) break;
                if (taps_data != nullptr && taps_chunk_bytes > 0) {
                    const size_t t_off = k * taps_chunk_bytes;
                    if (t_off < taps_total) {
                        const size_t tn = std::min(taps_chunk_bytes, taps_total - t_off);
                        touch_pages_parallel(taps_data + t_off, tn, stop);
                        taps_covered = std::max(taps_covered, t_off + tn);
                    }
                }
                if (stop.load(std::memory_order_acquire)) break;
                touch_pages_parallel(rb_data + rb_offs[k], rb_bytes[k], stop);
                rb_covered = std::max(rb_covered, rb_offs[k] + rb_bytes[k]);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    chunk_ready = k + 1;
                }
                cv.notify_all();
            }
            if (!stop.load(std::memory_order_acquire)) {
                if (rb_covered < rb_total) touch_pages_parallel(rb_data + rb_covered, rb_total - rb_covered, stop);
                if (taps_data != nullptr && taps_covered < taps_total)
                    touch_pages_parallel(taps_data + taps_covered, taps_total - taps_covered, stop);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                all_done = true;
            }
            cv.notify_all();
        });
    }

    bool wait_chunk(size_t k_plus_1) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return all_done || stop.load(std::memory_order_acquire) || chunk_ready >= k_plus_1; });
        return !stop.load(std::memory_order_acquire) && (all_done || chunk_ready >= k_plus_1);
    }

    void finish() {
        if (thr.joinable()) thr.join();
    }

    void abort() {
        stop.store(true, std::memory_order_release);
        cv.notify_all();
        if (thr.joinable()) thr.join();
    }

    ~RbPreFaulter() { abort(); }
};

// Async ping-pong D2H/H2D and drafter-tap save worker over the two BF16 halves of m.R (zero extra VRAM) on a side stream.
struct RbPingPong {
    struct TapCopy {
        void* dst = nullptr;
        size_t dst_pitch = 0;
        const void* src = nullptr;
        size_t src_pitch = 0;
        size_t width = 0;
        size_t rows = 0;
    };

    struct Job {
        uint16_t* save_host = nullptr;
        size_t save_bytes = 0;
        uint16_t* load_host = nullptr;
        size_t load_bytes = 0;
        int parity = 0;
        int64_t load_chunk = -1;
        bool mark_free = false;
        size_t pf_wait_chunk = 0;
        std::vector<TapCopy> save_taps;
    };

    int device = -1;
    cudaStream_t compute_stream = nullptr;
    RbPreFaulter* prefaulter = nullptr;
    uint16_t* dev_slot[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t comp_done[2] = {nullptr, nullptr};
    cudaEvent_t load_done[2] = {nullptr, nullptr};
    cudaEvent_t save_done[2] = {nullptr, nullptr};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    int64_t slot_ready[2] = {-1, -1};
    bool slot_free[2] = {true, true};
    size_t pending = 0;
    bool stop = false;
    bool failed = false;
    std::string err_msg;
    std::thread worker;

    bool init(int dev, cudaStream_t cs, uint16_t* slot0, uint16_t* slot1, RbPreFaulter* pf, std::string& err) {
        device = dev;
        compute_stream = cs;
        prefaulter = pf;
        dev_slot[0] = slot0;
        dev_slot[1] = slot1;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: creating grouped Rb copy stream failed";
            return false;
        }
        for (int p = 0; p < 2; ++p) {
            if (cudaEventCreateWithFlags(&comp_done[p], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&load_done[p], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&save_done[p], cudaEventDisableTiming) != cudaSuccess) {
                err = "prefill: creating grouped Rb events failed";
                release();
                return false;
            }
        }
        worker = std::thread([this] { run(); });
        return true;
    }

    void reset_group() {
        std::lock_guard<std::mutex> lk(mu);
        slot_ready[0] = -1;
        slot_ready[1] = -1;
        slot_free[0] = true;
        slot_free[1] = true;
    }

    void enqueue(Job j) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ++pending;
            if (j.mark_free) slot_free[j.parity] = false;
            q.push_back(std::move(j));
        }
        cv.notify_all();
    }

    bool wait_loaded(int parity, int64_t chunk_idx, std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || slot_ready[parity] == chunk_idx; });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    bool wait_free(int parity, std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || slot_free[parity]; });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    bool wait_idle(std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || (q.empty() && pending == 0); });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    void run() {
        const core::OnDevice od(device);
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) return;
                job = std::move(q.front());
                q.pop_front();
            }
            bool ok = true;
            std::string local_err;
            if (job.save_host != nullptr && job.save_bytes > 0) {
                if (job.pf_wait_chunk > 0 && prefaulter != nullptr && !prefaulter->wait_chunk(job.pf_wait_chunk)) {
                    ok = false;
                    local_err = "cancelled";
                }
                if (ok &&
                    (cudaStreamWaitEvent(stream, comp_done[job.parity], 0) != cudaSuccess ||
                     cudaMemcpyAsync(job.save_host, dev_slot[job.parity], job.save_bytes, cudaMemcpyDeviceToHost,
                                     stream) != cudaSuccess ||
                     (job.mark_free && cudaEventRecord(save_done[job.parity], stream) != cudaSuccess) ||
                     cudaStreamSynchronize(stream) != cudaSuccess)) {
                    ok = false;
                    local_err = std::string("prefill: async grouped Rb D2H: ") + cudaGetErrorString(cudaGetLastError());
                }
                for (const TapCopy& tc : job.save_taps) {
                    if (!ok) break;
                    if (cudaMemcpy2D(tc.dst, tc.dst_pitch, tc.src, tc.src_pitch, tc.width, tc.rows,
                                     cudaMemcpyDefault) != cudaSuccess) {
                        ok = false;
                        local_err = std::string("prefill: async saving drafter taps: ") +
                                    cudaGetErrorString(cudaGetLastError());
                    }
                }
            }
            if (ok && job.load_host != nullptr && job.load_bytes > 0) {
                if (cudaMemcpyAsync(dev_slot[job.parity], job.load_host, job.load_bytes, cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess ||
                    cudaEventRecord(load_done[job.parity], stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    ok = false;
                    local_err = std::string("prefill: async grouped Rb H2D: ") + cudaGetErrorString(cudaGetLastError());
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok && !failed) {
                    failed = true;
                    err_msg = std::move(local_err);
                } else if (ok) {
                    if (job.load_chunk >= 0) slot_ready[job.parity] = job.load_chunk;
                    if (job.mark_free) slot_free[job.parity] = true;
                }
                if (pending > 0) --pending;
            }
            cv.notify_all();
        }
    }

    void release() {
        bool had_pending = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            had_pending = !q.empty() || pending > 0;
            stop = true;
            q.clear();
        }
        if (had_pending && prefaulter != nullptr) prefaulter->abort();
        cv.notify_all();
        if (worker.joinable()) worker.join();
        const core::OnDevice od(device);
        if (had_pending && compute_stream != nullptr) (void) cudaStreamSynchronize(compute_stream);
        if (stream != nullptr) {
            (void) cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        for (int p = 0; p < 2; ++p) {
            if (comp_done[p] != nullptr) { cudaEventDestroy(comp_done[p]); comp_done[p] = nullptr; }
            if (load_done[p] != nullptr) { cudaEventDestroy(load_done[p]); load_done[p] = nullptr; }
            if (save_done[p] != nullptr) { cudaEventDestroy(save_done[p]); save_done[p] = nullptr; }
        }
    }

    ~RbPingPong() { release(); }
};

}  // namespace

