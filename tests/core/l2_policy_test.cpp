// tests/core/l2_policy_test.cpp - core::l2_policy planner and RAII guard checks.
// Default mode is pure CPU (no GPU touched); `--gpu` runs a live CUDA smoke test (skips with 77 if no GPU).
#include "basalt/core/l2_policy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

using namespace basalt::core;

namespace {

int g_checks = 0;
int g_fail = 0;

void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        ++g_fail;
    }
}

bool near(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

constexpr size_t mib(size_t n) { return n << 20; }
constexpr size_t kib(size_t n) { return n << 10; }

void run_cpu_tests() {
    // Zero / unsupported inputs produce inactive plans.
    check(!plan_l2_persist(0, mib(64), mib(96)).active(), "want_bytes=0 is inactive");
    check(!plan_l2_persist(mib(16), 0, mib(96)).active(), "max_persist=0 is inactive");
    check(!plan_l2_persist(mib(16), mib(64), 0).active(), "l2_bytes=0 is inactive");
    check(!plan_l2_persist(mib(16), 64, 128).active(), "sub-sector budget collapses to inactive");

    // Blackwell-like geometry: 96 MiB L2, 64 MiB max persist -> 50% headroom caps persist at 48 MiB.
    {
        const L2PersistPlan p = plan_l2_persist(mib(32), mib(64), mib(96));
        check(p.active(), "32 MiB request on 96 MiB L2 is active");
        check(p.persist_bytes == mib(32), "32 MiB fits inside 48 MiB cap");
        check(p.window_bytes == mib(32), "window preserves 32 MiB span");
        check(near(p.hit_ratio, 1.0f), "full fit gives hit_ratio 1.0");
    }

    // Request larger than 50% L2 cap clamps persist_bytes to 48 MiB and scales hit_ratio down.
    {
        const L2PersistPlan p = plan_l2_persist(mib(96), mib(64), mib(96));
        check(p.active(), "96 MiB request on 96 MiB L2 is active");
        check(p.persist_bytes == mib(48), "persist clamped to 50% L2 headroom (48 MiB)");
        check(p.window_bytes == mib(96), "window spans full 96 MiB when max_window=0");
        check(near(p.hit_ratio, 0.5f), "96 MiB over 48 MiB persist gives hit_ratio 0.5");
    }

    // Hardware max_persist stricter than 50% L2 cap binds persist_bytes.
    {
        const L2PersistPlan p = plan_l2_persist(mib(40), mib(20), mib(96));
        check(p.active(), "40 MiB request with 20 MiB max_persist is active");
        check(p.persist_bytes == mib(20), "max_persist binds when below 50% L2");
        check(p.window_bytes == mib(40), "window stays 40 MiB");
        check(near(p.hit_ratio, 0.5f), "40 MiB over 20 MiB persist gives hit_ratio 0.5");
    }

    // Defensive clamp when driver reports max_persist > l2_bytes.
    {
        const L2PersistPlan p = plan_l2_persist(mib(80), mib(128), mib(64));
        check(p.active(), "oversized max_persist still plans safely");
        check(p.persist_bytes == mib(32), "never exceeds 50% of l2_bytes");
        check(near(p.hit_ratio, 0.4f), "32/80 gives hit_ratio 0.4");
    }

    // Alignment: unaligned want_bytes rounds persist up to 64 KiB (within cap), unaligned max_persist rounds down.
    {
        const L2PersistPlan p1 = plan_l2_persist(100000, mib(64), mib(96));
        check(p1.active(), "unaligned 100 KB request is active");
        check(p1.persist_bytes == kib(128), "unaligned request rounds persist up to 128 KiB");
        check(p1.window_bytes == 100000, "window keeps exact requested byte length");
        check(near(p1.hit_ratio, 1.0f), "small unaligned request has hit_ratio 1.0");

        const L2PersistPlan p2 = plan_l2_persist(200000, 100000, mib(1));
        check(p2.active(), "unaligned 100 KB max_persist is active");
        check(p2.persist_bytes == kib(64), "unaligned max_persist rounds down to 64 KiB");
        check(p2.persist_bytes % kL2PersistAlign == 0, "persist_bytes is 64 KiB aligned");
        check(near(p2.hit_ratio, static_cast<float>(kib(64)) / 200000.0f), "hit_ratio matches aligned persist / window");
    }

    // Small cache below 64 KiB falls back to 128 B sector alignment.
    {
        const L2PersistPlan p = plan_l2_persist(1000, kib(16), kib(32));
        check(p.active(), "small L2 uses sector alignment");
        check(p.persist_bytes == 1024, "1000 B rounds up to 1024 B (128 B sector aligned)");
        check(near(p.hit_ratio, 1.0f), "fits inside 16 KiB cap");
    }

    // max_window clamps window_bytes and improves hit_ratio accordingly.
    {
        const L2PersistPlan p = plan_l2_persist(mib(512), mib(64), mib(96), mib(128));
        check(p.active(), "max_window clamped request is active");
        check(p.persist_bytes == mib(48), "persist stays at 48 MiB");
        check(p.window_bytes == mib(128), "window clamped to max_window (128 MiB)");
        check(near(p.hit_ratio, 48.0f / 128.0f), "hit_ratio computed against clamped window");
    }

    // Huge request (SIZE_MAX) never overflows and stays bounded.
    {
        const size_t huge = std::numeric_limits<size_t>::max();
        const L2PersistPlan p = plan_l2_persist(huge, mib(64), mib(96), mib(128));
        check(p.active(), "SIZE_MAX with max_window produces active clamped plan");
        check(p.persist_bytes == mib(48), "SIZE_MAX persist clamped to 48 MiB");
        check(p.window_bytes == mib(128), "SIZE_MAX window clamped to max_window");
        check(p.hit_ratio > 0.0f && p.hit_ratio <= 1.0f, "SIZE_MAX hit_ratio within (0, 1]");

        const L2PersistPlan p_unbounded = plan_l2_persist(huge, mib(64), mib(96), 0);
        check(!p_unbounded.active() || (p_unbounded.persist_bytes == mib(48) &&
                                        p_unbounded.hit_ratio > 0.0f && p_unbounded.hit_ratio <= 1.0f),
              "SIZE_MAX without max_window never overflows or yields invalid hit_ratio");
    }

    // Degenerate guard / helper calls never touch CUDA devices.
    {
        void* const fake_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
        const cudaStream_t fake_stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(0x1000));

        L2PersistGuard g;
        check(!g.active(), "default-constructed guard is inactive");
        check(!g.attach(-1, nullptr, nullptr, 0), "invalid device/null attach is clean no-op");
        check(!g.attach(0, nullptr, fake_ptr, mib(4)), "null stream attach is clean no-op");
        check(!g.attach(0, fake_stream, nullptr, mib(4)), "null ptr attach is clean no-op");
        check(!g.attach(0, fake_stream, fake_ptr, 0), "zero bytes attach is clean no-op");

        // Double reset, move construction, move assignment, and self-move on inactive guards.
        g.reset();
        g.reset();
        check(!g.active(), "double reset on inactive guard stays inactive");

        L2PersistGuard g2(std::move(g));
        check(!g2.active() && !g.active(), "move construction from inactive guard stays inactive");

        L2PersistGuard g3;
        g3 = std::move(g2);
        check(!g3.active() && !g2.active(), "move assignment from inactive guard stays inactive");

        L2PersistGuard* self = &g3;
        g3 = std::move(*self);
        check(!g3.active(), "self-move on inactive guard stays inactive");

        const L2Caps bad_caps = query_l2_caps(-1);
        check(bad_caps.l2_bytes == 0 && bad_caps.max_persist_bytes == 0 && bad_caps.max_window_bytes == 0,
              "query_l2_caps(-1) returns zero caps");
    }
}

int run_gpu_tests() {
    int dev_count = 0;
    const cudaError_t ce = cudaGetDeviceCount(&dev_count);
    (void) cudaGetLastError();
    if (ce != cudaSuccess || dev_count < 1) {
        std::printf("l2_policy_test (gpu): SKIP (no CUDA device)\n");
        return 77;
    }

    check(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0)");
    const L2Caps caps = query_l2_caps(0);
    const L2Caps caps_cached = query_l2_caps(0);
    check(caps.l2_bytes == caps_cached.l2_bytes && caps.max_persist_bytes == caps_cached.max_persist_bytes,
          "query_l2_caps(0) returns stable cached values");
    size_t initial_limit = 0;
    check(cudaDeviceGetLimit(&initial_limit, cudaLimitPersistingL2CacheSize) == cudaSuccess,
          "cudaDeviceGetLimit reads context initial limit");

    void* slab_small = nullptr;
    void* slab_large = nullptr;
    cudaStream_t st1 = nullptr;
    cudaStream_t st2 = nullptr;
    constexpr size_t kSmallBytes = mib(2);
    constexpr size_t kLargeBytes = mib(16);
    check(cudaMalloc(&slab_small, kSmallBytes) == cudaSuccess, "cudaMalloc 2 MiB slab");
    check(cudaMalloc(&slab_large, kLargeBytes) == cudaSuccess, "cudaMalloc 16 MiB slab");
    check(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreateWithFlags st1");
    check(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreateWithFlags st2");

    if (g_fail == 0) {
        const bool persist_supported = caps.max_persist_bytes > 0 && caps.l2_bytes > 0;

        // Single guard: attach, move construct, move assign, self-move, double reset.
        L2PersistGuard g(0, st1, slab_small, kSmallBytes);
        if (persist_supported) {
            check(g.active(), "L2PersistGuard activates on persisting-L2 GPU");
            check(g.plan().persist_bytes > 0 && g.plan().hit_ratio > 0.0f && g.plan().hit_ratio <= 1.0f,
                  "L2PersistGuard active plan has valid persist_bytes and hit_ratio");
        } else {
            check(!g.active(), "L2PersistGuard stays clean no-op when max_persist_bytes==0");
        }

        const bool was_active = g.active();
        L2PersistGuard moved(std::move(g));
        check(!g.active(), "moved-from guard is inactive");
        check(moved.active() == was_active, "moved-to guard retains active state");

        L2PersistGuard assigned;
        assigned = std::move(moved);
        check(!moved.active(), "move-assigned-from guard is inactive");
        check(assigned.active() == was_active, "move-assigned-to guard retains active state");

        L2PersistGuard* self = &assigned;
        assigned = std::move(*self);
        check(assigned.active() == was_active, "self-move preserves active state");

        assigned.reset();
        assigned.reset();
        check(!assigned.active(), "double reset leaves guard inactive");
        if (persist_supported) {
            size_t lim_after_single = 0;
            check(cudaDeviceGetLimit(&lim_after_single, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit after single guard reset");
            check(lim_after_single == initial_limit,
                  "single guard teardown restores context initial persisting limit");

            // Reset to 0 explicitly to verify zero-baseline two-guard lifecycle.
            check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0) == cudaSuccess,
                  "cudaDeviceSetLimit reset to 0 for zero-baseline test");
            (void) cudaCtxResetPersistingL2Cache();
            (void) cudaGetLastError();
        }

        // Two concurrent guards on device 0 with different slab sizes (from zero baseline).
        L2PersistGuard g_small(0, st1, slab_small, kSmallBytes);
        size_t lim_small = 0;
        if (persist_supported) {
            check(g_small.active(), "smaller guard activates");
            check(cudaDeviceGetLimit(&lim_small, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit after attaching smaller guard");
            check(lim_small >= g_small.plan().persist_bytes,
                  "device persisting limit is at least smaller guard request (hardware may round up)");
        }
        L2PersistGuard g_large(0, st2, slab_large, kLargeBytes);
        if (persist_supported) {
            check(g_small.active() && g_large.active(), "both concurrent guards activate");
            size_t lim = 0;
            check(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit after attaching both guards");
            const size_t expected_max = std::max(g_small.plan().persist_bytes, g_large.plan().persist_bytes);
            check(lim >= expected_max && lim >= lim_small,
                  "device persisting limit covers max of active guards");

            // Releasing the larger guard lowers the device limit back to the smaller guard's hardware limit.
            g_large.reset();
            check(!g_large.active() && g_small.active(), "smaller guard remains active after larger resets");
            check(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit after resetting larger guard");
            check(lim == lim_small, "device limit tracks remaining smaller guard");

            // Releasing the last guard resets the device persisting limit to 0.
            g_small.reset();
            check(cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit after resetting all guards");
            check(lim == 0, "device persisting limit resets to 0 when last guard releases");

            // Pre-existing nonzero device limit: teardown and failed first-attach rollback must preserve it.
            const size_t want_pre = std::min(mib(4), std::max(kL2PersistAlign, caps.max_persist_bytes / 4));
            check(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want_pre) == cudaSuccess,
                  "cudaDeviceSetLimit pre-existing nonzero baseline");
            size_t pre_lim = 0;
            check(cudaDeviceGetLimit(&pre_lim, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                  "cudaDeviceGetLimit readback of pre-existing nonzero baseline");
            check(pre_lim > 0, "pre-existing nonzero baseline limit is > 0");

            if (pre_lim > 0) {
                // (a) Teardown preservation after larger attach.
                L2PersistGuard g_bigger(0, st1, slab_large, kLargeBytes);
                check(g_bigger.active(), "larger guard activates atop pre-existing limit");
                size_t lim_bigger = 0;
                check(cudaDeviceGetLimit(&lim_bigger, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                      "cudaDeviceGetLimit after larger attach");
                check(lim_bigger >= pre_lim && lim_bigger >= g_bigger.plan().persist_bytes,
                      "device limit covers larger attach atop pre-existing limit");
                g_bigger.reset();
                size_t lim_after_bigger = 0;
                check(cudaDeviceGetLimit(&lim_after_bigger, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                      "cudaDeviceGetLimit after resetting larger guard");
                check(lim_after_bigger == pre_lim,
                      "teardown after larger attach restores pre-existing nonzero limit");

                // (b) Teardown preservation after smaller attach (<= pre_lim).
                const size_t smaller_bytes = std::min(kSmallBytes, pre_lim);
                L2PersistGuard g_smaller(0, st1, slab_small, smaller_bytes);
                check(g_smaller.active(), "smaller guard activates atop pre-existing limit");
                g_smaller.reset();
                size_t lim_after_smaller = 0;
                check(cudaDeviceGetLimit(&lim_after_smaller, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                      "cudaDeviceGetLimit after resetting smaller guard");
                check(lim_after_smaller == pre_lim,
                      "teardown after smaller attach preserves pre-existing nonzero limit");

                // (c) Two concurrent guards atop pre-existing nonzero limit: releasing the larger guard
                // clamps to pre_lim (respecting baseline while smaller guard stays active), and releasing
                // the smaller guard preserves pre_lim.
                L2PersistGuard g_lo(0, st1, slab_small, smaller_bytes);
                L2PersistGuard g_hi(0, st2, slab_large, kLargeBytes);
                check(g_lo.active() && g_hi.active(), "two concurrent guards activate atop pre-existing limit");
                g_hi.reset();
                size_t lim_mid = 0;
                check(cudaDeviceGetLimit(&lim_mid, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                      "cudaDeviceGetLimit after releasing larger guard atop pre-existing limit");
                check(lim_mid == pre_lim,
                      "releasing larger guard respects pre-existing nonzero limit while smaller guard stays active");
                g_lo.reset();
                size_t lim_after_two = 0;
                check(cudaDeviceGetLimit(&lim_after_two, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                      "cudaDeviceGetLimit after releasing both guards atop pre-existing limit");
                check(lim_after_two == pre_lim,
                      "final release of two guards preserves pre-existing nonzero limit");

                // (d) Failed first stream attachment rollback preservation.
                cudaStream_t cap_st = nullptr;
                check(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking) == cudaSuccess,
                      "cudaStreamCreateWithFlags cap_st");
                if (cap_st != nullptr) {
                    check(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed) == cudaSuccess,
                          "cudaStreamBeginCapture relaxed for rollback test");
                    // Invalidate capture on cap_st so cudaStreamSetAttribute fails deterministically
                    // while cudaStreamCaptureModeRelaxed still allows cudaDeviceSetLimit to execute first.
                    (void) cudaStreamSynchronize(cap_st);
                    (void) cudaGetLastError();

                    L2PersistGuard g_fail_attach;
                    check(!g_fail_attach.attach(0, cap_st, slab_large, kLargeBytes),
                          "first attach fails cleanly on invalidated capturing stream");
                    check(!g_fail_attach.active(), "failed first attach leaves guard inactive");

                    cudaGraph_t cap_graph = nullptr;
                    (void) cudaStreamEndCapture(cap_st, &cap_graph);
                    (void) cudaGetLastError();
                    if (cap_graph != nullptr) (void) cudaGraphDestroy(cap_graph);
                    (void) cudaStreamDestroy(cap_st);

                    size_t lim_after_fail = 0;
                    check(cudaDeviceGetLimit(&lim_after_fail, cudaLimitPersistingL2CacheSize) == cudaSuccess,
                          "cudaDeviceGetLimit after failed first attach rollback");
                    check(lim_after_fail == pre_lim,
                          "failed first attach rollback preserves pre-existing nonzero limit");
                }
            }

            (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, initial_limit);
            if (initial_limit == 0) (void) cudaCtxResetPersistingL2Cache();
            (void) cudaGetLastError();
        } else {
            g_large.reset();
            g_small.reset();
        }

        check(cudaStreamSynchronize(st1) == cudaSuccess, "st1 remains healthy after L2 policy transitions");
        check(cudaStreamSynchronize(st2) == cudaSuccess, "st2 remains healthy after L2 policy transitions");
    }

    if (st2 != nullptr) (void) cudaStreamDestroy(st2);
    if (st1 != nullptr) (void) cudaStreamDestroy(st1);
    if (slab_large != nullptr) (void) cudaFree(slab_large);
    if (slab_small != nullptr) (void) cudaFree(slab_small);

    if (g_fail != 0) {
        std::fprintf(stderr, "l2_policy_test (gpu): %d failures (%d checks)\n", g_fail, g_checks);
        return 1;
    }
    std::printf("l2_policy_test (gpu): OK (%d checks, l2=%.1f MiB, max_persist=%.1f MiB)\n", g_checks,
                static_cast<double>(caps.l2_bytes) / 1048576.0,
                static_cast<double>(caps.max_persist_bytes) / 1048576.0);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const bool run_gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;
    if (!run_gpu) {
        run_cpu_tests();
        if (g_fail != 0) {
            std::fprintf(stderr, "l2_policy_test (cpu): %d failures (%d checks)\n", g_fail, g_checks);
            return 1;
        }
        std::printf("l2_policy_test (cpu): OK (%d checks)\n", g_checks);
        return 0;
    }
    return run_gpu_tests();
}
