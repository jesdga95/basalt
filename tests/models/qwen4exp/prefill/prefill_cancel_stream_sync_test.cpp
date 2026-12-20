// prefill_cancel_stream_sync_test - Prefill::run() drains both its compute stream and
// non-blocking expert copy stream before returning false on early stop or failure, so
// callers can immediately refill borrowed cache memory without racing in-flight copies.
// Covers: (a) early stop via should_stop(), (b) pending non-blocking copy-stream H2D
// transfers into borrowed staging memory, (c) borrowed cache reuse / subsequent refill
// after cancellation, and (d) normal successful runs leaving ss.ple_prev intact.
// Exit 77 without a CUDA device or with too little free VRAM.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40;
constexpr uint8_t kInitByte = 0x00;
constexpr uint8_t kStreamByte = 0x5A;
constexpr uint8_t kRefillByte = 0xA5;

bool load_nvfp4_layout(int64_t layers, uint64_t& blob_bytes, std::string& err) {
    cpu::NativeFmt f;
    if (!cpu::native_fmt(kNvfp4, kNvfp4, 2560, 640, f, err)) return false;
    blob_bytes = f.bytes;
    std::ostringstream t;
    t << "# experts v6: cancel-sync-test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < layers; ++l) {
        t << l << " " << kNvfp4 << " " << kNvfp4 << " " << off << " " << f.bytes << "\n";
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
}

class PinnedPatternSource final : public basalt::core::ExpertSource {
public:
    PinnedPatternSource(const uint8_t* pinned_blob) : blob_(pinned_blob) {}
    const uint8_t* blob(int64_t, int64_t) override { return blob_; }
    bool pinned(int64_t, int64_t) const override { return true; }

private:
    const uint8_t* blob_;
};

// CUDA host callbacks cannot call CUDA themselves. Keep the compute stream busy until the test releases the gate.
void CUDART_CB wait_for_release(void* data) {
    const auto& release = *static_cast<std::atomic<bool>*>(data);
    while (!release.load(std::memory_order_acquire)) std::this_thread::yield();
}

}  // namespace

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        std::printf("%s %s\n", ok ? "PASS" : "FAIL", name);
        if (!ok) ++failures;
    };

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) return 77;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 77;
    if (free_b < (size_t{2} << 30)) {
        std::printf("SKIP: %zu MiB free; need at least 2 GiB\n", free_b >> 20);
        return 77;
    }

    basalt::core::ModelGeometry g;
    uint64_t blob_bytes = 0;
    std::string err;
    if (!load_nvfp4_layout(g.n_layers, blob_bytes, err)) {
        std::printf("FAIL load_nvfp4_layout: %s\n", err.c_str());
        return 1;
    }

    constexpr int64_t kChunk = 64;
    constexpr int kRing = 64;
    Prefill::set_stream_all_min(kChunk);
    Prefill::set_ring_depth(kRing);

    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = 1024;
    qs.kv_mode = 0;
    qs.kv_int8 = true;
    qs.n_pages = 64;
    ss.qsa_states = &qs;

    const uint64_t borrow_bytes = Prefill::bytes_needed(g, ss, kChunk);
    if (borrow_bytes == 0 || free_b < borrow_bytes + (size_t{512} << 20)) {
        ss.qsa_states = nullptr;
        std::printf("SKIP: borrow_bytes=%llu MiB exceeds headroom\n",
                    (unsigned long long) (borrow_bytes >> 20));
        return 77;
    }

    uint8_t* pinned_blob = nullptr;
    uint8_t* borrow = nullptr;
    cudaStream_t cs = nullptr;
    cudaStream_t refill_stream = nullptr;
    if (cudaHostAlloc((void**) &pinned_blob, (size_t) blob_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &borrow, (size_t) borrow_bytes) != cudaSuccess ||
        cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&refill_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        if (refill_stream) cudaStreamDestroy(refill_stream);
        if (cs) cudaStreamDestroy(cs);
        if (borrow) cudaFree(borrow);
        if (pinned_blob) cudaFreeHost(pinned_blob);
        ss.qsa_states = nullptr;
        return 77;
    }
    std::memset(pinned_blob, kStreamByte, (size_t) blob_bytes);
    PinnedPatternSource src(pinned_blob);

    basalt::core::WeightTable wt;
    Prefill pf;
    if (!pf.init(wt, g, ss, &src, nullptr, nullptr, kChunk, cs, err, borrow, borrow_bytes)) {
        std::printf("FAIL Prefill::init: %s\n", err.c_str());
        ++failures;
    }

    std::vector<float> emb_storage((size_t) kChunk * (size_t) g.n_embd, 0.0f);
    std::vector<const float*> emb_ptrs((size_t) kChunk);
    for (int64_t t = 0; t < kChunk; ++t) emb_ptrs[(size_t) t] = emb_storage.data() + (size_t) t * (size_t) g.n_embd;
    pf.embd_rows = emb_ptrs.data();

    std::vector<int64_t> tokens((size_t) kChunk);
    for (int64_t t = 0; t < kChunk; ++t) tokens[(size_t) t] = 1000 + t;

    std::vector<uint8_t> host_check((size_t) borrow_bytes);

    auto run_cancelled_once = [&](bool check_streamed_landed, bool immediate_refill, int& stop_calls) -> bool {
        stop_calls = 0;
        pf.should_stop = [&] {
            ++stop_calls;
            if (stop_calls == 1) return false;  // allow chunk entry, inputs(), and start_stream()
            // Give the issuer thread a brief moment to queue non-blocking H2D copies into borrow.
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            return true;
        };
        err.clear();
        const bool ok = pf.run(tokens.data(), kChunk, 0, err);
        if (ok || err != "cancelled") {
            std::printf("FAIL cancelled run returned ok=%d err=%s\n", (int) ok, err.c_str());
            return false;
        }
        if (cudaStreamQuery(cs) != cudaSuccess) {
            std::printf("FAIL compute stream still busy after cancelled run\n");
            return false;
        }
        if (check_streamed_landed) {
            if (cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("FAIL device-to-host readback of borrow\n");
                return false;
            }
            size_t streamed_bytes = 0;
            for (uint8_t b : host_check) streamed_bytes += (b == kStreamByte);
            if (streamed_bytes < (size_t) blob_bytes) {
                std::printf("FAIL expected streamed H2D copies in borrow (>= %llu B), saw %zu B\n",
                            (unsigned long long) blob_bytes, streamed_bytes);
                return false;
            }
        }
        if (immediate_refill) {
            // Immediately refill the borrowed memory on an independent non-blocking stream with
            // zero caller-side synchronization of prefill streams. Any still-running copy-stream
            // H2D transfer would overwrite kRefillByte with kStreamByte.
            if (cudaMemsetAsync(borrow, kRefillByte, (size_t) borrow_bytes, refill_stream) != cudaSuccess ||
                cudaStreamSynchronize(refill_stream) != cudaSuccess) {
                std::printf("FAIL immediate refill on independent stream\n");
                return false;
            }
            // Wait for the whole device only after refill_stream completed so any racing copy-stream
            // transfer has also landed before we inspect borrow.
            cudaDeviceSynchronize();
            if (cudaMemcpy(host_check.data(), borrow, (size_t) borrow_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("FAIL readback after refill\n");
                return false;
            }
            size_t bad = 0;
            for (uint8_t b : host_check) bad += (b != kRefillByte);
            if (bad != 0) {
                std::printf("FAIL %zu bytes in refilled borrow were overwritten after cancellation\n", bad);
                return false;
            }
        }
        return true;
    };

    if (failures == 0) {
        // Cancel before the first chunk with known pending compute-stream work. Unlike the streaming/refill checks
        // below, this does not depend on a particular DMA rate or on how much work the issuer managed to queue.
        std::atomic<bool> release{false};
        std::promise<bool> queued;
        auto queued_result = queued.get_future();
        pf.should_stop = [&] {
            queued.set_value(cudaLaunchHostFunc(cs, wait_for_release, &release) == cudaSuccess);
            return true;
        };
        auto cancelled_run = std::async(std::launch::async, [&] { return pf.run(tokens.data(), kChunk, 0, err); });
        const bool ready = queued_result.wait_for(std::chrono::seconds(5)) == std::future_status::ready &&
                           queued_result.get();
        const bool waited = ready && cancelled_run.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
        release.store(true, std::memory_order_release);
        const bool ok = cancelled_run.get();
        const bool idle = cudaStreamQuery(cs) == cudaSuccess;
        if (!idle) cudaStreamSynchronize(cs);   // leave the fixture clean even on an unfixed baseline
        check("early cancellation waits for pending compute-stream work",
              waited && !ok && err == "cancelled" && idle);

        // (a) Early stop via should_stop() + (b) verify non-blocking copy-stream transfers landed and drained.
        cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
        cudaDeviceSynchronize();
        ss.ple_prev[0] = 101;
        ss.ple_prev[1] = 202;
        int calls = 0;
        const bool a_ok = run_cancelled_once(/*check_streamed_landed=*/true, /*immediate_refill=*/false, calls);
        check("early stop cancels cleanly, drains streams, and preserves ss.ple_prev",
              a_ok && calls >= 2 && ss.ple_prev[0] == 101 && ss.ple_prev[1] == 202);

        // (b) Repeated immediate refill after cancellation with pending non-blocking copy-stream H2D transfers.
        bool refill_ok = true;
        for (int iter = 0; iter < 6 && refill_ok; ++iter) {
            cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
            cudaDeviceSynchronize();
            refill_ok = run_cancelled_once(/*check_streamed_landed=*/false, /*immediate_refill=*/true, calls);
        }
        check("immediate refill on independent stream after cancellation has zero overwrites", refill_ok);

        // (c) Borrowed cache reuse / relayout + subsequent cancelled run and refill.
        const bool relayout_ok = pf.relayout(kChunk, borrow, borrow_bytes, err);
        bool reuse_ok = relayout_ok;
        if (reuse_ok) {
            cudaMemset(borrow, kInitByte, (size_t) borrow_bytes);
            cudaDeviceSynchronize();
            reuse_ok = run_cancelled_once(/*check_streamed_landed=*/false, /*immediate_refill=*/true, calls);
        }
        check("borrowed cache relayout and subsequent refill after cancellation succeed", reuse_ok);

        // (d) Normal successful run leaves success path and ss.ple_prev unchanged.
        pf.should_stop = [] { return false; };
        ss.ple_prev[0] = 303;
        ss.ple_prev[1] = 404;
        err.clear();
        const bool normal_ok = pf.run(tokens.data(), 0, 0, err);
        const bool normal_idle = cudaStreamQuery(cs) == cudaSuccess;
        check("normal successful run succeeds with ss.ple_prev unchanged",
              normal_ok && err.empty() && normal_idle && ss.ple_prev[0] == 303 && ss.ple_prev[1] == 404);

        const cudaError_t last_err = cudaGetLastError();
        check("no lingering CUDA error", last_err == cudaSuccess);
    }

    pf.reset();
    ss.qsa_states = nullptr;
    cudaStreamDestroy(refill_stream);
    cudaStreamDestroy(cs);
    cudaFree(borrow);
    cudaFreeHost(pinned_blob);
    return failures != 0 ? 1 : 0;
}
