#include "models/qwen4exp/prefill/ple_warm.hpp"

#include <atomic>
#include <cstdio>
#include <future>
#include <limits>
#include <thread>

using basalt::prefill::detail::kPleWarmHandleBytes;
using basalt::prefill::detail::kPleWarmHeadroomBytes;
using basalt::prefill::detail::kPleWarmWorkspaceBytes;
using basalt::prefill::detail::ple_warm_fits;
using basalt::prefill::detail::ple_warm_plan;
using basalt::prefill::detail::PleWarmGate;
using basalt::prefill::detail::PleWarmPlan;

int main() {
    int failures = 0;
    auto check = [&](const char* name, bool ok) {
        if (ok) {
            std::printf("PASS %s\n", name);
        } else {
            std::printf("FAIL %s\n", name);
            ++failures;
        }
    };

    constexpr int64_t kE = 2048;
    constexpr int64_t kHD = 8192;

    // 1. Exact sizing math on real geometry.
    {
        PleWarmPlan p{};
        const bool ok = ple_warm_plan(17000, kE, kHD, p);
        const size_t exp_wb = static_cast<size_t>(kHD) * kE * 2;
        const size_t exp_xb = static_cast<size_t>(17000) * kE * 2;
        const size_t exp_yb = static_cast<size_t>(17000) * kHD * 4;
        const size_t exp_alloc = exp_wb + exp_xb + exp_yb + kPleWarmWorkspaceBytes;
        const size_t exp_need = exp_alloc + kPleWarmHandleBytes;
        check("plan exact bytes (17000 rows)",
              ok && p.wb == exp_wb && p.xb == exp_xb && p.yb == exp_yb &&
                  p.wsb == kPleWarmWorkspaceBytes && p.alloc_bytes == exp_alloc &&
                  p.need_bytes == exp_need);
    }

    // 2. Invalid and overflowing shapes are rejected.
    {
        PleWarmPlan p{};
        check("plan rejects zero rows", !ple_warm_plan(0, kE, kHD, p));
        check("plan rejects negative rows", !ple_warm_plan(-1, kE, kHD, p));
        check("plan rejects non-positive dims", !ple_warm_plan(1024, 0, kHD, p) && !ple_warm_plan(1024, kE, -8, p));
        check("plan rejects size_t overflow",
              !ple_warm_plan(std::numeric_limits<int64_t>::max(), kE, kHD, p));
    }

    // 3. Headroom boundary checks (overflow-safe).
    {
        const size_t need = size_t{700} << 20;
        const size_t hr = kPleWarmHeadroomBytes;
        check("fits exact boundary", ple_warm_fits(hr + need, need, hr));
        check("rejects 1 byte below boundary", !ple_warm_fits(hr + need - 1, need, hr));
        check("rejects free <= headroom", !ple_warm_fits(hr, need, hr) && !ple_warm_fits(hr - 1, need, hr));
        check("rejects zero need", !ple_warm_fits(hr + need, 0, hr));
        check("handles max free_bytes without overflow",
              ple_warm_fits(std::numeric_limits<size_t>::max(), need, hr));
    }

    // 4. Tight VRAM skips warm-up and records the shape to avoid repeated queries.
    {
        PleWarmGate gate;
        int queries = 0, launches = 0;
        auto q_tight = [&](size_t& fb) {
            ++queries;
            fb = size_t{747} << 20;
            return true;
        };
        auto launch = [&](const PleWarmPlan&) {
            ++launches;
            std::promise<void> pr;
            pr.set_value();
            return pr.get_future();
        };
        const bool first = gate.try_schedule(0, 17000, kE, kHD, q_tight, launch);
        const bool second = gate.try_schedule(0, 17000, kE, kHD, q_tight, launch);
        check("tight VRAM skips and deduplicates", !first && !second && queries == 1 && launches == 0);
    }

    // 5. Failed memory query skips without launching or permanently locking out the shape.
    {
        PleWarmGate gate;
        int launches = 0;
        auto q_fail = [](size_t&) { return false; };
        auto q_ok = [](size_t& fb) {
            fb = size_t{4} << 30;
            return true;
        };
        auto launch = [&](const PleWarmPlan&) {
            ++launches;
            std::promise<void> pr;
            pr.set_value();
            return pr.get_future();
        };
        const bool first = gate.try_schedule(0, 8192, kE, kHD, q_fail, launch);
        const bool second = gate.try_schedule(0, 8192, kE, kHD, q_ok, launch);
        gate.drain();
        check("failed query skips then recovers", !first && second && launches == 1);
    }

    // 6. Single-flight guard blocks concurrent overlapping allocations and reaps completed futures.
    {
        PleWarmGate gate;
        std::promise<void> release_first;
        std::shared_future<void> barrier = release_first.get_future().share();
        std::atomic<int> launches{0};
        auto q_room = [](size_t& fb) {
            fb = size_t{8} << 30;
            return true;
        };
        auto launch_blocking = [&](const PleWarmPlan&) {
            ++launches;
            return std::async(std::launch::async, [barrier] { barrier.wait(); });
        };
        auto launch_ready = [&](const PleWarmPlan&) {
            ++launches;
            std::promise<void> pr;
            pr.set_value();
            return pr.get_future();
        };
        const bool s1 = gate.try_schedule(0, 22016, kE, kHD, q_room, launch_blocking);
        const bool s1_dup = gate.try_schedule(0, 22016, kE, kHD, q_room, launch_ready);
        const bool s2_blocked = gate.try_schedule(0, 21742, kE, kHD, q_room, launch_ready);
        release_first.set_value();
        gate.drain();
        const bool s2_after = gate.try_schedule(0, 21742, kE, kHD, q_room, launch_ready);
        const bool s2_other_dev = gate.try_schedule(1, 21742, kE, kHD, q_room, launch_ready);
        gate.drain();
        check("single-flight prevents overlap and reaps finished job",
              s1 && !s1_dup && !s2_blocked && s2_after && s2_other_dev && launches.load() == 3);
    }

    return failures != 0;
}
