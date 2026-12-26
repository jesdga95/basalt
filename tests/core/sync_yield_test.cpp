// tests/core/sync_yield_test.cpp - the guarded wait's fallback phase: where a short sleep is not prompt the phase
// cannot sleep, and its checks must stay paced - a check every yield would call the driver at the rate the core
// allows, beside the kernels being waited on.  CPU only.
#include "basalt/core/sync_yield.hpp"

#include <chrono>
#include <cstdio>

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

// The fallback interval is paced by the sleep phase's own budget: N consecutive intervals take at least N times
// kSleepPhaseUs - a hot loop that checked the stream on every yield would take far less - and not so long that a
// window finishing between checks would go unnoticed for milliseconds.
void fallback_is_paced() {
    constexpr int kCalls = 200;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kCalls; ++i) basalt::core::sync_yield::detail::fallback_interval();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    CHECK(us >= kCalls * static_cast<double>(basalt::core::sync_yield::kSleepPhaseUs));
    CHECK(us < kCalls * 1000.0);
}

}  // namespace

int main() {
    fallback_is_paced();
    if (g_fail) return 1;
    std::printf("sync_yield_test: all passed\n");
    return 0;
}
