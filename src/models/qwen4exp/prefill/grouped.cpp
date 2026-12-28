#include "grouped_plan.hpp"
#include "run.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

// Allocate pageable host memory without throwing on low-memory hosts.
struct HostBuf {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    HostBuf() = default;
    ~HostBuf() { reset(); }
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        data = new (std::nothrow) uint8_t[n];
        if (!data) return false;
        bytes = n;
        return true;
    }
    void reset() {
        delete[] data;
        data = nullptr;
        bytes = 0;
    }
};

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

bool Prefill::Run::execute_grouped(bool& handled) {
    handled = false;
    if (!first_stage || owner.next_ != nullptr || owner.on_stage_chunk || owner.keep_last_ || m.tp_sync != nullptr)
        return true;
    if (g.n_qsa_layers() <= 0 || ss.qsa_states == nullptr) return true;
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return true;
    if (n <= chunk_len(0)) return true;

    std::vector<int64_t> chunk_c0;
    std::vector<int64_t> chunk_lens;
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        chunk_c0.push_back(c0);
        chunk_lens.push_back(chunk_len(c0));
    }
    if (chunk_lens.size() < 2) return true;

    // Count total QSA layers in [LB, LE).
    int64_t total_qsa = 0;
    for (int64_t l = LB; l < LE; ++l)
        if (core::is_qsa_layer(g, l)) ++total_qsa;
    if (total_qsa <= 0) return true;

    const int fmt = core::qsa_kv_format(q0);
    const bool disk_kv = q0.kv_disk != nullptr;

    // Optionally spend spare post-reserve VRAM (never touching expert-cache slots) on temporary per-layer staging pools
    // sized only to this prompt's blocks. Fewer groups mean proportionally less host Rb traffic; when all QSA layers fit
    // (qsa_per_group == total_qsa), the prompt runs in 1 group with zero host Rb traffic and zero disk re-reads.
    TempStageSlab temp_slab;
    if (disk_kv && total_qsa > 1) {
        const int64_t prompt_pages = std::min<int64_t>(q0.n_pages, (pos0 + n + s.page_size - 1) / s.page_size);
        if (!temp_slab.allocate(m.device, m.cs, m.history_copy, ss.kv_disk, q0, s, prompt_pages, total_qsa - 1,
                                owner.stage_reserve_bytes, err)) {
            handled = true;
            return false;
        }
    }
    const int64_t qsa_per_group = 1 + (int64_t) temp_slab.pools.size();
    const std::vector<LayerGroup> groups = build_layer_groups(LB, LE, g.qsa_interval, qsa_per_group);
    if (groups.empty()) return true;

    // Identify drafter tap slots populated in groups before the final group so they can be preserved per chunk.
    std::vector<int64_t> tap_group;
    int64_t earlier_taps = 0;
    const int64_t last_gi = (int64_t) groups.size() - 1;
    if (groups.size() > 1 && owner.df_taps_ != nullptr && !owner.df_layers_.empty()) {
        tap_group.assign(owner.df_layers_.size(), -1);
        for (size_t k = 0; k < owner.df_layers_.size(); ++k) {
            const int64_t wl = tap_write_layer(owner.df_layers_[k], g.n_layers, owner.df_hc_mean_);
            for (int64_t gi = 0; gi < (int64_t) groups.size(); ++gi) {
                if (wl >= groups[(size_t) gi].lb && wl < groups[(size_t) gi].le) {
                    tap_group[k] = gi;
                    if (gi < last_gi) ++earlier_taps;
                    break;
                }
            }
        }
    }
    const int64_t max_tap_rows = owner.dflash2_tap_rows(m.T);
    const uint64_t tap_slot_bytes = (uint64_t) max_tap_rows * (uint64_t) N * sizeof(uint16_t);
    const uint64_t tap_bytes_per_chunk = (uint64_t) earlier_taps * tap_slot_bytes;
    const uint64_t rb_row_bytes = (uint64_t) D * sizeof(uint16_t);

    const uint64_t avail_mib = basalt::platform::process_memory().avail_mib;
    uint64_t budget = grouped_host_budget_bytes(avail_mib);

    GroupedPlanInput pin;
    pin.chunk_lens = chunk_lens;
    pin.pos0 = pos0;
    pin.n_groups = (int64_t) groups.size();
    pin.n_qsa_groups = total_qsa;
    pin.rb_row_bytes = rb_row_bytes;
    pin.tap_bytes_per_chunk = tap_bytes_per_chunk;
    pin.kv_block_bytes = basalt::kernels::kv_block_bytes(s, fmt);
    pin.page_size = s.page_size;
    pin.disk_kv = disk_kv;
    pin.link_gbps = m.link_gbps;
    pin.card_bw_gbps = m.card_bw_gbps;
    pin.qsa_interval = g.qsa_interval;
    pin.host_budget_bytes = budget;

    GroupedPlan plan = plan_layer_grouped(pin);
    if (!plan.use_grouped) return true;

    HostBuf host_rb;
    HostBuf host_taps;
    if (groups.size() > 1) {
        while (true) {
            const size_t rb_bytes = (size_t) plan.max_win_tokens * (size_t) rb_row_bytes;
            const size_t tap_bytes = (size_t) plan.max_win_chunks * (size_t) tap_bytes_per_chunk;
            if (host_rb.alloc(rb_bytes) && host_taps.alloc(tap_bytes)) break;
            host_rb.reset();
            host_taps.reset();
            budget /= 2;
            if (budget < 2 * (size_t) m.T * rb_row_bytes + 2 * tap_bytes_per_chunk) {
                basalt::log::warn("basalt prefill", "layer-grouped prefill: host RAM allocation refused; using chunk-major");
                return true;
            }
            pin.host_budget_bytes = budget;
            plan = plan_layer_grouped(pin);
            if (!plan.use_grouped || plan.windows.empty()) return true;
        }
    }

    std::vector<int64_t> tap_slot_idx(tap_group.size(), -1);
    {
        int64_t idx = 0;
        for (size_t k = 0; k < tap_group.size(); ++k)
            if (tap_group[k] >= 0 && tap_group[k] < last_gi) tap_slot_idx[k] = idx++;
    }

    std::vector<bool> grp_stream_adapted(groups.size(), false);
    if (groups.size() > 1 && owner.adapter_ >= 0 && g.adapters != nullptr) {
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            for (int64_t l = groups[gi].lb; l < groups[gi].le; ++l) {
                const int pl = basalt::models::qwen4exp::adapter_place(l, basalt::models::qwen4exp::Proj::Stream);
                if (g.adapters->host(pl, owner.adapter_) != nullptr) {
                    grp_stream_adapted[gi] = true;
                    break;
                }
            }
        }
    }

    // Destruction order: ping_pong joins before prefaulter and before host_rb/host_taps/temp_slab are freed.
    uint16_t* const rb_base = reinterpret_cast<uint16_t*>(m.R);
    uint16_t* const rb_upper = rb_base + (size_t) m.T * (size_t) D;
    uint16_t* const orig_df_taps = owner.df_taps_;
    struct PtrRestore {
        uint16_t*& rb_ref;
        uint16_t* rb_orig;
        uint16_t*& df_ref;
        uint16_t* df_orig;
        ~PtrRestore() {
            rb_ref = rb_orig;
            df_ref = df_orig;
        }
    } ptr_restore{m.Rb, rb_base, owner.df_taps_, orig_df_taps};

    bool prefault_started = false;
    RbPreFaulter prefaulter;

    RbPingPong ping_pong;
    const bool pp_ready = groups.size() > 1 && ping_pong.init(m.device, m.cs, rb_base, rb_upper, &prefaulter, err);
    if (!pp_ready) err.clear();

    // Build reusable stage-pool vector [m.stage, temp_slab.pools[0], ...].
    std::vector<basalt::kernels::KvHostPools> stage_slots;
    stage_slots.reserve((size_t) qsa_per_group);
    stage_slots.push_back(m.stage);
    for (const auto& sp : temp_slab.pools) stage_slots.push_back(sp);

    handled = true;
    basalt::log::info("basalt prefill",
                      "layer-grouped prefill: %lld tokens in %zu chunks, %zu super-window(s), %zu group(s) "
                      "(%lld QSA/group, %.1f MiB host Rb, %.1f MiB temp VRAM stage)",
                      (long long) n, chunk_lens.size(), plan.windows.size(), groups.size(), (long long) qsa_per_group,
                      (double) (host_rb.bytes + host_taps.bytes) / 1048576.0,
                      (double) temp_slab.bytes / 1048576.0);

    for (const SuperWindow& win : plan.windows) {
        const size_t w_chunks = win.chunk_end - win.chunk_begin;
        const int64_t win_pos0 = pos0 + win.tok_begin;

        if (w_chunks == 1) {
            if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                err = "prefill: a CUDA error was pending between chunks";
                return false;
            }
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
            Chunk chunk(*this, chunk_c0[win.chunk_begin]);
            if (!chunk.execute()) return false;
            const int flow = chunk.finish();
            if (flow < 0) return false;
            if (flow > 0) break;
            continue;
        }

        std::vector<int64_t> win_tok_off(w_chunks, 0);
        std::vector<size_t> win_byte_off(w_chunks, 0);
        std::vector<size_t> win_chunk_bytes(w_chunks, 0);
        if (groups.size() > 1) {
            int64_t off = 0;
            for (size_t k = 0; k < w_chunks; ++k) {
                win_tok_off[k] = off;
                win_byte_off[k] = (size_t) off * (size_t) rb_row_bytes;
                win_chunk_bytes[k] = (size_t) chunk_lens[win.chunk_begin + k] * (size_t) rb_row_bytes;
                off += chunk_lens[win.chunk_begin + k];
            }
            if (!prefault_started) {
                prefault_started = true;
                prefaulter.start(host_rb.data, win_byte_off, win_chunk_bytes, host_rb.bytes,
                                 host_taps.data, (size_t) tap_bytes_per_chunk, host_taps.bytes);
            }
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const LayerGroup& grp = groups[gi];
            const bool is_single = (groups.size() == 1);
            const bool is_first = (gi == 0);
            const bool is_last = (gi + 1 == groups.size());
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

            const int64_t grp_qsa_count = grp.qsa_end - grp.qsa_begin;
            bool grp_has_staged_qsa = false;
            for (int64_t ord = grp.qsa_begin; ord < grp.qsa_end; ++ord) {
                core::QsaState& st = ss.qsa_states[ord];
                if (st.kv_mode != 1) continue;
                grp_has_staged_qsa = true;
                const basalt::kernels::KvHostPools& sp = stage_slots[(size_t) (ord - grp.qsa_begin)];
                if (st.kv_disk != nullptr) {
                    if (!st.kv_disk->wait_async_flush(err)) return false;
                    const int64_t b_win0 = win_pos0 / s.page_size;
                    const int64_t prev_fl = st.kv_disk->flushed_blocks(st.kv_disk_layer);
                    if (b_win0 > prev_fl) {
                        if (!st.kv_disk->flush_committed(st.kv_disk_layer, b_win0, err)) return false;
                        basalt::kernels::kv_disk_idx_q8p_quantize_range(
                            st.idx_pooled, st.idx_pooled_stride, st.kv_disk->prefetch_dev(st.kv_disk_layer),
                            prev_fl, b_win0, m.cs);
                    }
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!st.kv_disk->stage_to_device(st.kv_disk_layer, pools_of(sp, m.ident_table),
                                                         hist_blocks, m.cs, err, 0))
                            return false;
                    }
                    if (b_win0 < st.kv_disk->flushed_blocks(st.kv_disk_layer))
                        st.kv_disk->rewind_blocks(st.kv_disk_layer, b_win0);
                } else {
                    if (m.history_busy && !m.sync_history_copy(err)) return false;
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!basalt::kernels::kv_stage_from_host(pools_of(sp, m.ident_table), st.host,
                                                                 core::qsa_kv_format(st), hist_blocks, s, m.cs)) {
                            err = "prefill: staging KV history";
                            return false;
                        }
                    }
                }
            }

            std::vector<size_t> taps_in_grp;
            if (!is_single && orig_df_taps != nullptr && !is_last && earlier_taps > 0) {
                for (size_t t = 0; t < tap_group.size(); ++t)
                    if (tap_group[t] == (int64_t) gi && tap_slot_idx[t] >= 0) taps_in_grp.push_back(t);
            }
            const bool any_tap_in_grp = !taps_in_grp.empty();
            const bool can_async_tap =
                any_tap_in_grp && taps_in_grp.size() == 1 && owner.df_layers_.size() >= 2;
            const size_t async_tap_t = can_async_tap ? taps_in_grp[0] : 0;
            const size_t async_tap_alt = (async_tap_t == 0) ? 1 : 0;

            const bool use_pp_save = pp_ready && !is_single && is_first && !ple_on && !grp_stream_adapted[gi] && w_chunks >= 2;
            const bool use_pp_both = pp_ready && !is_single && !is_first && !is_last && !grp_stream_adapted[gi] && w_chunks >= 2;
            const bool use_pp = use_pp_save || use_pp_both;
            if (use_pp) {
                ping_pong.reset_group();
                if (use_pp_both) {
                    for (size_t init_k = 0; init_k < 2; ++init_k) {
                        RbPingPong::Job j;
                        j.load_host = reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[init_k] * D;
                        j.load_bytes = win_chunk_bytes[init_k];
                        j.parity = (int) (init_k & 1);
                        j.load_chunk = (int64_t) init_k;
                        ping_pong.enqueue(std::move(j));
                    }
                }
            } else {
                m.Rb = rb_base;
            }

            for (size_t k = 0; k < w_chunks; ++k) {
                if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                    err = "prefill: a CUDA error was pending between chunks";
                    return false;
                }
                if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

                const size_t ci = win.chunk_begin + k;
                const int parity = (int) (k & 1);
                uint16_t* const rb_slot =
                    is_single ? nullptr : (reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[k] * D);

                if (use_pp_both) {
                    if (!ping_pong.wait_loaded(parity, (int64_t) k, err)) return false;
                    if (cudaStreamWaitEvent(m.cs, ping_pong.load_done[parity], 0) != cudaSuccess) {
                        err = std::string("prefill: waiting for grouped Rb preload: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    m.Rb = ping_pong.dev_slot[parity];
                } else if (use_pp_save) {
                    if (!ping_pong.wait_free(parity, err)) return false;
                    if (k >= 2 && cudaStreamWaitEvent(m.cs, ping_pong.save_done[parity], 0) != cudaSuccess) {
                        err = std::string("prefill: waiting for grouped Rb save slot: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    m.Rb = ping_pong.dev_slot[parity];
                }

                if (use_pp && can_async_tap) {
                    const int64_t col_delta = parity == 0 ? 0 : ((int64_t) async_tap_alt - (int64_t) async_tap_t);
                    owner.df_taps_ = orig_df_taps + col_delta * N;
                } else {
                    owner.df_taps_ = orig_df_taps;
                }

                Chunk chunk(*this, chunk_c0[ci], grp.lb, grp.le);
                chunk.grouped = !is_single;
                chunk.grouped_first = is_first;
                chunk.grouped_last = is_last;
                chunk.grouped_stage_live = grp_has_staged_qsa;
                chunk.grouped_rb_preloaded = use_pp_both;
                chunk.grouped_rb_host = rb_slot;
                chunk.grouped_stages = grp_qsa_count > 0 ? stage_slots.data() : nullptr;
                chunk.grouped_qsa_base = grp.qsa_begin;
                chunk.grouped_qsa_count = grp_qsa_count;
                chunk.ple_pending = ple_on && is_first;

                if (!chunk.execute()) return false;

                if (is_single) {
                    const int flow = chunk.finish();
                    if (flow < 0) return false;
                    if (flow > 0) break;
                } else if (use_pp) {
                    if (!chunk.finish_grouped_async()) return false;
                    if (cudaEventRecord(ping_pong.comp_done[parity], m.cs) != cudaSuccess) {
                        err = std::string("prefill: recording grouped Rb compute event: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    RbPingPong::Job j;
                    j.save_host = rb_slot;
                    j.save_bytes = win_chunk_bytes[k];
                    j.parity = parity;
                    if (use_pp_save) {
                        j.mark_free = true;
                        j.pf_wait_chunk = k + 1;
                    } else if (k + 2 < w_chunks) {
                        j.load_host = reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[k + 2] * D;
                        j.load_bytes = win_chunk_bytes[k + 2];
                        j.load_chunk = (int64_t) (k + 2);
                    }
                    if (can_async_tap) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            const size_t col = parity == 0 ? async_tap_t : async_tap_alt;
                            const size_t row_bytes = (size_t) N * sizeof(uint16_t);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(uint16_t);
                            uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[async_tap_t]) *
                                                                (size_t) tap_slot_bytes;
                            j.save_taps.push_back(RbPingPong::TapCopy{
                                dst, row_bytes, orig_df_taps + col * N, src_pitch, row_bytes, (size_t) nt});
                        }
                    }
                    ping_pong.enqueue(std::move(j));
                    if (any_tap_in_grp && !can_async_tap) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            if (is_first && !prefaulter.wait_chunk(k + 1)) { err = "cancelled"; return false; }
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = std::string("prefill: syncing drafter taps: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            const size_t row_bytes = (size_t) N * sizeof(uint16_t);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(uint16_t);
                            for (size_t t : taps_in_grp) {
                                uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                                    (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(dst, row_bytes, orig_df_taps + t * N, src_pitch, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    err = std::string("prefill: saving drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                } else if (!is_last) {
                    if (is_first && !prefaulter.wait_chunk(k + 1)) { err = "cancelled"; return false; }
                    if (!chunk.finish_grouped_step(rb_slot)) return false;
                    if (any_tap_in_grp) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            const size_t row_bytes = (size_t) N * sizeof(uint16_t);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(uint16_t);
                            for (size_t t : taps_in_grp) {
                                uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                                    (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(dst, row_bytes, orig_df_taps + t * N, src_pitch, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    err = std::string("prefill: saving drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    if (orig_df_taps != nullptr && earlier_taps > 0) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = std::string("prefill: syncing final drafter taps: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            const size_t row_bytes = (size_t) N * sizeof(uint16_t);
                            const size_t dst_pitch = (size_t) owner.df_ld_ * sizeof(uint16_t);
                            for (size_t t = 0; t < tap_group.size(); ++t) {
                                if (tap_slot_idx[t] < 0) continue;
                                const uint8_t* src = host_taps.data +
                                                     (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                         (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(orig_df_taps + t * N, dst_pitch, src, row_bytes, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    err = std::string("prefill: restoring drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                    const int flow = chunk.finish();
                    if (flow < 0) return false;
                    if (flow > 0) break;
                }
            }

            owner.df_taps_ = orig_df_taps;
            if (use_pp) {
                if (!ping_pong.wait_idle(err)) return false;
                m.Rb = rb_base;
            }
            if (is_first && !is_single) prefaulter.finish();

            if (grp_has_staged_qsa) {
                if (ss.kv_disk != nullptr) {
                    if (!ss.kv_disk->wait_async_flush(err)) return false;
                    const int64_t win_end = win_pos0 + win.tok_count;
                    if (win_end % s.page_size != 0) {
                        for (int64_t ord = grp.qsa_begin; ord < grp.qsa_end; ++ord) {
                            core::QsaState& st = ss.qsa_states[ord];
                            if (st.kv_mode != 1 || st.kv_disk == nullptr) continue;
                            const basalt::kernels::KvHostPools& sp = stage_slots[(size_t) (ord - grp.qsa_begin)];
                            if (!st.kv_disk->copy_tail_block_to_ring(st.kv_disk_layer, pools_of(sp, m.ident_table),
                                                                     win_end / s.page_size, m.cs, err))
                                return false;
                        }
                    }
                } else if (m.history_busy) {
                    if (!m.sync_history_copy(err)) return false;
                }
            }
        }
    }

    return finish();
}

}  // namespace basalt::prefill
