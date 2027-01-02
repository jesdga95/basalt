// tests/models/qwen4exp/host_wait_test.cpp - a decode window's wait for the host's expert plan: published in time, and given
// up while the host is still writing it.
//
//     host_wait_test            (the paths, for both kinds of wait)
//     host_wait_test --bench    (timing only: the waits and the plan's copy when the plan is already there)
//
// Given up: the plan the GPU reads is all zeros (no groups), and the verifier refuses the window and every later one.
#include "../../../src/models/qwen4exp/decode/verify/diagnostics.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace k = basalt::kernels;

namespace basalt::core {
struct VerifierDiskTestAccess {   // the verifier's test friend
    static bool fork_staging() {
        static_assert(Verifier::token_words(8) == 16 && Verifier::token_words(32) == 32);
        int32_t tokens[Verifier::token_words(8)] = {};
        uint16_t tap = 0;
        Verifier v;
        v.max_t_ = k::verify_window_rows(1, 8);
        v.tok_ = tokens;
        v.df_taps_ = &tap;
        v.all_resident_ = true;
        for (int t = 3; t <= 8; ++t)
            if (v.fork_offsets(t) != tokens + t) return false;
        if (v.fork_offsets(2) || v.fork_offsets(9)) return false;
        v.max_t_ = 4;
        if (v.fork_offsets(5)) return false;
        v.batch_rec_ = true;
        return !v.fork_offsets(4);
    }
    static bool fork_sessions() {
        SessionState home{}, slot{}, next{};
        Verifier v;
        v.device_ = 0;
        v.ss_ = v.home_ss_ = &home;
        // An empty graph exercises the real cache without a loaded model.
        const auto capture = [&](int q) {
            cudaGraph_t graph = nullptr;
            cudaGraphNode_t node = nullptr;
            if (cudaGraphCreate(&graph, 0) != cudaSuccess) return false;
            const bool ok = cudaGraphAddEmptyNode(&node, graph, nullptr, 0) == cudaSuccess &&
                            cudaGraphInstantiate(&v.exec_[q][8], graph, 0) == cudaSuccess;
            cudaGraphDestroy(graph);
            return ok;
        };
        std::string err;
        if (!capture(0) || !v.bind_session(&slot, err, true) || !capture(0) || !capture(1)) return false;
        v.fork_ready_[8] = true;
        if (!v.bind_session(&home, err) || v.fork_ready_[8] || !v.exec_[0][8] || v.exec_[1][8]) return false;
        if (!v.bind_session(&slot, err) || !v.fork_ready_[8] || !v.exec_[0][8] || !v.exec_[1][8] ||
            v.stale_[0][8] || v.stale_[1][8]) return false;
        // A cache entry reassigned to a new session must be captured again (both graph variants).
        return v.bind_session(&next, err) && v.exec_[0][8] && v.stale_[0][8] &&
               v.exec_[1][8] && v.stale_[1][8] && !v.fork_ready_[8];
    }
    static bool release_selector() {
        Dflash2Drafter d;
        d.sel_rows_ = 2;
        d.c_.rank = 2;
        const uint16_t pred[] = {1, 2, 3, 4}, succ[] = {5, 6, 7, 8};
        if (!d.map_selector_codebooks(pred, succ, sizeof(pred)) || !d.release_selector_pins()) return false;
        uint16_t p[4], s[4];
        return !d.pred_host_ && !d.succ_host_ && !d.release_selector_pins() &&
               cudaMemcpy(p, d.pred_all_, sizeof(p), cudaMemcpyDeviceToHost) == cudaSuccess &&
               cudaMemcpy(s, d.succ_all_, sizeof(s), cudaMemcpyDeviceToHost) == cudaSuccess &&
               !std::memcmp(p, pred, sizeof(p)) && !std::memcmp(s, succ, sizeof(s));
    }
    static void bind(Verifier& v, SessionState* ss, ModelGeometry* g, cudaStream_t s, uint32_t* flag) {
        v.device_ = 0;
        v.ss_ = ss;
        v.g_ = g;
        v.cs_ = s;
        v.max_t_ = 8;
        v.fl_.T = 1;
        v.h_flagA_ = flag;
    }
    static void unbind(Verifier& v) { v.h_flagA_ = nullptr; v.cs_ = nullptr; }
    static bool release(Verifier& v) { return v.release_gpu_waits(5000) == cudaSuccess; }
    static void forget_release(Verifier& v) { v.released_.store(false); }
    static bool begin(Verifier& v, std::string& err) { const int32_t tok = 1; return v.run_begin(1, &tok, 0, err); }
    static bool end(Verifier& v, int32_t* out, std::string& err) { return v.run_end(out, err); }
};
}  // namespace basalt::core

namespace {
using Access = basalt::core::VerifierDiskTestAccess;
constexpr int kWords = 4096;
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-76s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

struct Rig {
    uint32_t *h_flag = nullptr, *m_flag = nullptr, *skip = nullptr;
    int32_t *h_plan = nullptr, *m_plan = nullptr, *plan = nullptr;
    cudaStream_t s = nullptr;
    Rig() {
        ck(cudaHostAlloc((void**) &h_flag, 64, cudaHostAllocMapped), "flag");
        ck(cudaHostGetDevicePointer((void**) &m_flag, h_flag, 0), "flag alias");
        ck(cudaHostAlloc((void**) &h_plan, kWords * 4, cudaHostAllocMapped), "plan");
        ck(cudaHostGetDevicePointer((void**) &m_plan, h_plan, 0), "plan alias");
        ck(cudaMalloc((void**) &plan, kWords * 4), "device plan");
        ck(cudaMalloc((void**) &skip, 4), "skip");
        ck(cudaMemset(skip, 0, 4), "skip");
        ck(cudaStreamCreate(&s), "stream");
        *(volatile uint32_t*) h_flag = 1;   // the first launch of a kernel may load it, which waits for the ones that run
        for (const bool device_plan : {false, true}) launch(1, device_plan);
        ck(cudaStreamSynchronize(s), "first launches");
    }
    ~Rig() { cudaStreamDestroy(s); cudaFree(skip); cudaFree(plan); cudaFreeHost(h_plan); cudaFreeHost(h_flag); }
    // the window's two launches: the wait for ring `ring`, then the plan's copy
    void launch(uint32_t ring, bool device_plan) {
        if (device_plan) k::wait_flag_ge_or(m_flag, ring, skip, s);
        else k::wait_flag_ge(m_flag, ring, s, k::wait_abort_device_word());
        k::copy_plan_from_mapped(plan, m_plan, kWords, device_plan ? skip : nullptr, ring, s);
    }
    // The stream is done within 5 s. If not, a kernel spins on: its flag is raised so that it ends, and so does the test.
    void drained(const std::string& name) {
        const auto t0 = std::chrono::steady_clock::now();
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(5)) {
                std::printf("  %s: the GPU still waits after 5 s\nFAIL\n", name.c_str());
                std::fflush(stdout);
                *(volatile uint32_t*) h_flag = UINT32_MAX;
                (void) cudaStreamSynchronize(s);
                std::_Exit(1);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    void write(int from, int to) { for (int i = from; i < to; ++i) h_plan[i] = i + 1; }
    std::vector<int32_t> read() {
        std::vector<int32_t> h(kWords);
        ck(cudaMemcpy(h.data(), plan, kWords * 4, cudaMemcpyDeviceToHost), "read the plan");
        return h;
    }
};

void ready_path(Rig& r, bool device_plan, const std::string& name) {
    *(volatile uint32_t*) r.h_flag = 0;
    std::memset(r.h_plan, 0, kWords * 4);
    ck(cudaMemset(r.plan, 0xff, kWords * 4), "fill");
    r.launch(1, device_plan);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(cudaStreamQuery(r.s) == cudaErrorNotReady, name + ": the GPU waits for the plan");
    r.write(0, kWords);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t*) r.h_flag = 1;
    r.drained(name);
    const std::vector<int32_t> h = r.read();
    check(std::equal(h.begin(), h.end(), r.h_plan), name + ": the published plan arrives whole");
    check(k::wait_abort_code() == 0, name + ": no wait gave up");
}

bool all_zero(const std::vector<int32_t>& h) { return std::all_of(h.begin(), h.end(), [](int32_t x) { return x == 0; }); }

// The wait ends through the abort word alone: its flag is never raised.
void word_path(Rig& r, bool device_plan, const std::string& name) {
    *(volatile uint32_t*) r.h_flag = 0;
    ck(cudaMemset(r.plan, 0xff, kWords * 4), "fill");
    r.launch(1, device_plan);
    r.write(0, kWords / 2);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(cudaStreamQuery(r.s) == cudaErrorNotReady, name + ": the GPU waits, no word set");
    k::wait_abort_release();
    r.drained(name);
    check(*(volatile uint32_t*) r.h_flag == 0 && all_zero(r.read()), name + ": the word alone ends the wait, and the GPU reads no groups");
    k::wait_abort_clear();
}

// The engine's own release, which raises the flags too, and what the verifier says after it.
void abort_path(Rig& r, bool device_plan, const std::string& name) {
    basalt::core::SessionState ss{};
    basalt::core::ModelGeometry g{};
    g.n_layers = 40;
    basalt::core::Verifier v;
    Access::bind(v, &ss, &g, r.s, r.h_flag);
    *(volatile uint32_t*) r.h_flag = 0;
    std::memset(r.h_plan, 0, kWords * 4);
    ck(cudaMemset(r.plan, 0xff, kWords * 4), "fill");
    r.launch(1, device_plan);
    r.write(0, kWords / 2);   // the host is halfway through the plan
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(cudaStreamQuery(r.s) == cudaErrorNotReady, name + ": the GPU waits for the unpublished plan");
    check(Access::release(v), name + ": released, the GPU finishes");
    r.drained(name);
    check(all_zero(r.read()), name + ": the GPU reads no groups");
    constexpr int32_t kSentinel = 0x12345678;
    int32_t out[4] = {kSentinel, kSentinel, kSentinel, kSentinel};
    std::string err;
    check(!Access::end(v, out, err) && err.find("the window is discarded") != std::string::npos, name + ": the window is refused");
    check(std::all_of(out, out + 4, [](int32_t x) { return x == kSentinel; }), name + ": the refused window gives no token");
    err.clear();
    check(!Access::begin(v, err) && err.find("restart the engine") != std::string::npos, name + ": so is the next one");
    Access::forget_release(v);   // the abort word alone
    err.clear();
    check(!Access::begin(v, err) && err.find("timed out in an earlier window") != std::string::npos,
          name + ": the abort word alone refuses it too");
    // a window recorded before the word was set, its flag raised: still no groups
    ck(cudaMemset(r.plan, 0xff, kWords * 4), "fill");
    r.launch(1, device_plan);
    r.drained(name);
    check(all_zero(r.read()), name + ": a later copy reads no groups");
    Access::unbind(v);
    k::wait_abort_clear();
}

// us a launch, the median of `reps` batches, with the flag already raised
template <class F>
double timed(cudaStream_t s, F&& f) {
    constexpr int kBatch = 200, kReps = 41;
    std::vector<double> us;
    for (int r = 0; r < kReps; ++r) {
        ck(cudaStreamSynchronize(s), "bench");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kBatch; ++i) f();
        ck(cudaStreamSynchronize(s), "bench");
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kBatch);
    }
    std::nth_element(us.begin(), us.begin() + kReps / 2, us.end());
    return us[kReps / 2];
}

void bench(Rig& r) {
    *(volatile uint32_t*) r.h_flag = 1;
    r.write(0, kWords);
    unsigned long long* const word = k::wait_abort_device_word();
    for (int pass = 0; pass < 2; ++pass) {
        std::printf("  us a launch, the plan already there: wait without an end %.3f, with %.3f; copy of %d words plain %.3f, plan %.3f\n",
                    timed(r.s, [&] { k::wait_flag_ge(r.m_flag, 1, r.s); }),
                    timed(r.s, [&] { k::wait_flag_ge(r.m_flag, 1, r.s, word); }), kWords,
                    timed(r.s, [&] { k::copy_i32_from_mapped(r.plan, r.m_plan, kWords, r.s); }),
                    timed(r.s, [&] { k::copy_plan_from_mapped(r.plan, r.m_plan, kWords, nullptr, 0, r.s); }));
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("host_wait_test:\n");
    k::wait_abort_init();
    k::wait_abort_clear();
    Rig r;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(r);
        return 0;
    }
    using basalt::core::verify_detail::released_note;
    check(released_note(cudaSuccess).find("GPU finished") != std::string::npos, "completed stream");
    check(released_note(cudaErrorNotReady).find("did not finish") != std::string::npos, "stream timeout");
    const auto failed = released_note(cudaErrorLaunchFailure);
    check(failed.find(cudaGetErrorString(cudaErrorLaunchFailure)) != std::string::npos &&
          failed.find("GPU finished") == std::string::npos, "stream query error is not completion");
    check(Access::fork_staging(), "short solo windows have room for every logical row");
    check(Access::fork_sessions(), "fork eligibility follows the cached graph and clears on reassignment");
    check(Access::release_selector(), "verifier can reclaim selector pins once and both tables survive on device");
    for (const bool device_plan : {false, true}) {
        const std::string name = device_plan ? "device-planned" : "host-planned";
        ready_path(r, device_plan, name);
        word_path(r, device_plan, name);
        abort_path(r, device_plan, name);
        ready_path(r, device_plan, name + ", after a clear");
    }
    std::printf("%s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
