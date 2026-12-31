// Per-card workspace and queued progress records for the DeepSeek prompt loop.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
class DsModel;
}  // namespace basalt::models::deepseek41

namespace basalt::models::deepseek41::prefill_detail {

// One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
struct Card {
    std::unique_ptr<PrefillFfn> ffn;
    std::vector<void*> allocs;
    bool batch_open = false;   // this card's ops hold this read's batched attention
    float *x = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
          *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
    int32_t* ids = nullptr;
    uint8_t* q8 = nullptr;
    // Optional second-chunk buffers for dual-chunk layer-major prefill (layers 0..skip_layer()-1)
    std::vector<void*> dual_allocs;
    float *x1 = nullptr, *sh1 = nullptr, *coef_a1 = nullptr, *coef_f1[2] = {nullptr, nullptr}, *rw1 = nullptr;
    int32_t* ids1 = nullptr;
    cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
    cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
    uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
    size_t stage_raw_bytes = 0;
    cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
    cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
    std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait

    void release_dual() {
        for (void* p : dual_allocs) cudaFree(p);
        dual_allocs.clear();
        x1 = sh1 = coef_a1 = coef_f1[0] = coef_f1[1] = rw1 = nullptr;
        ids1 = nullptr;
    }
    void release_gpu() {
        if (stage_st) cudaStreamSynchronize(stage_st);
        release_dual();   // a copy still landing reads rows_all
        ffn.reset();   // drain the ID stream before freeing its source, even if recording completion failed
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        for (cudaEvent_t e : wait_ev)
            if (e) cudaEventDestroy(e);
        wait_ev.clear();
        for (cudaEvent_t& e : stage_host) {
            if (e) cudaEventDestroy(e);
            e = nullptr;
        }
        if (stage_free) { cudaEventDestroy(stage_free); stage_free = nullptr; }
        if (stage_ready) { cudaEventDestroy(stage_ready); stage_ready = nullptr; }
        if (stage_raw) { cudaFree(stage_raw); stage_raw = nullptr; }
        if (stage_st) { cudaStreamDestroy(stage_st); stage_st = nullptr; }
    }
};

struct Tick {
    const std::function<void(int)>* fn = nullptr;
    int tokens = 0;
};
inline void CUDART_CB tick(void* p) {
    const Tick* t = (const Tick*) p;
    if (t->fn && *t->fn) (*t->fn)(t->tokens);
}

// The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
// holds the reader's pointer into it.
struct EngramReads {
    int64_t pos0 = -1;
    int T = 0;
    uint64_t hash = 0;
    int set = -1;
    std::vector<ngram::PleReader::Ticket> tickets;
    std::vector<uint8_t> open;
};

inline uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0,
                                   const std::vector<int32_t>& hist) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix((uint64_t) pos0);
    mix((uint64_t) T);
    const int np = n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos0 - np + j;
        const int32_t p = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
        mix((uint32_t) p);
    }
    for (int t = 0; t < T; ++t) mix((uint32_t) tokens[t]);
    return h;
}

/// Issues the Engram row reads of tokens[0..T) at pos0 into read set `set` of the prompt host.
void issue_engram_reads(DsModel& m, int set, EngramReads& r, const int32_t* tokens, int T, int64_t pos0,
                        const std::vector<int32_t>& hist);
/// Drains any open reads in `r` and resets it to empty.
void drain_engram_reads(DsModel& m, EngramReads& r);

/// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
/// wait at the layer that reads the rows.
struct EngramTiming {
    double io = 0, dequant = 0, host = 0, wait = 0;
};

/// One worker thread for the Engram staging host work (ticket collect, host dequant, H2D issue) of the next Engram
/// layer, so it runs beside the chunk's layer submission instead of on it. One job at a time: rows_all holds one
/// layer's rows per card. The job must not touch anything the submitting thread owns; `wait` returns its ok/err/timing
/// and `drain` discards an untaken job and waits out a running one, so no job still references a chunk's read set when
/// that chunk exits. Start/stop are called from the owning thread only.
class StageWorker {
public:
    using Job = std::function<bool(std::string& err, EngramTiming& t)>;

    StageWorker() = default;
    StageWorker(const StageWorker&) = delete;
    StageWorker& operator=(const StageWorker&) = delete;
    ~StageWorker() { stop(); }

    /// Idempotent: spawns the thread if it is not running.
    bool start(std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        if (th_.joinable()) return true;
        stop_ = false;
        try {
            th_ = std::thread([this] { run(); });
        } catch (const std::system_error& e) {
            err = e.what();
            return false;
        }
        return true;
    }

    /// Idempotent: discards an untaken job, waits out a running one, joins. Resets the job state.
    void stop() {
        std::thread t;
        {
            std::lock_guard<std::mutex> lk(mu_);
            posted_ = false;
            job_ = nullptr;
            stop_ = true;
            cv_.notify_all();
            t = std::move(th_);
        }
        if (t.joinable()) t.join();
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = false;
        busy_ = false;
        done_ = false;
        ok_ = true;
        err_.clear();
        failure_ = nullptr;
    }

    /// A job posted, running, or finished and not yet collected.
    bool outstanding() const {
        std::lock_guard<std::mutex> lk(mu_);
        return posted_ || busy_ || done_;
    }

    /// Posts `job` when the worker is running and idle; false when busy or not started.
    bool post(Job job) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!th_.joinable() || posted_ || busy_ || done_) return false;
        job_ = std::move(job);
        posted_ = true;
        cv_.notify_all();
        return true;
    }

    /// Waits for the outstanding job (valid only when outstanding()), collects its result and clears it.
    bool wait(std::string& err, EngramTiming& t) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this] { return done_; });
        err = std::move(err_);
        err_.clear();
        t = t_;
        t_ = EngramTiming{};
        done_ = false;
        if (failure_) {
            // Format the failure on the submitting thread, outside the worker's exception handler.
            try {
                std::rethrow_exception(failure_);
            } catch (const std::exception& e) {
                err = e.what();
            } catch (...) {
                err = "Engram staging failed";
            }
            failure_ = nullptr;
        }
        return ok_;
    }

    /// Discards an untaken job and waits out a running one, dropping its result.
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        if (posted_ && !busy_) {
            posted_ = false;
            job_ = nullptr;
        }
        cv_.wait(lk, [this] { return !busy_; });
        done_ = false;
        ok_ = true;
        err_.clear();
        failure_ = nullptr;
        t_ = EngramTiming{};
    }

private:
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || posted_; });
                if (stop_) return;
                job = std::move(job_);
                job_ = nullptr;
                posted_ = false;
                busy_ = true;
                done_ = false;
            }
            EngramTiming t;
            std::string err;
            bool ok = false;
            std::exception_ptr failure;
            try {
                ok = !job || job(err, t);
            } catch (...) {
                failure = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                ok_ = ok;
                failure_ = std::move(failure);
                err_ = std::move(err);
                t_ = t;
                busy_ = false;
                done_ = true;
                cv_.notify_all();
            }
        }
    }

    std::thread th_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    Job job_;
    bool stop_ = false, posted_ = false, busy_ = false, done_ = false, ok_ = true;
    std::string err_;
    std::exception_ptr failure_;
    EngramTiming t_;
};

// dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
inline void dump_rows_to_dir(const std::string& dir, const char* name, int layer, int64_t pos0, int T,
                             const float* dev, size_t width, int device, cudaStream_t st) {
    if (dir.empty()) return;
    core::OnDevice here(device);
    std::vector<float> h((size_t) T * width);
    cudaStreamSynchronize(st);
    basalt::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < T; ++t) {
        const std::string path = dir + "/" + name + "." + std::to_string(layer) + "." +
                                 std::to_string(pos0 + t) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
            std::fclose(f);
        }
    }
}

}  // namespace basalt::models::deepseek41::prefill_detail
