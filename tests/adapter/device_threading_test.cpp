// tests/adapter/device_threading_test.cpp - contract: adapter::window and adapter::chunk take the card as a
// required, non-defaulted parameter, so every caller must name the card it runs on (split_card_body: its card;
// single-card paths: m_.device(); PromptPath: the card captured at init). The kernels themselves take only the
// caller's stream and a fixed z pointer - no host syncs, no lazy allocs - so a call under OnDevice(device) on that
// card's own stream is CUDA-Graph-capture safe. This test pins the signatures at compile time; the split-vs-single
// bitwise parity run (decode windows + long chunked prefill) needs a GPU on multi-GPU hardware.
#include "basalt/adapter/apply.hpp"

#include <cstdio>
#include <span>
#include <type_traits>

using namespace basalt::adapter;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    failures += ok ? 0 : 1;
}

}  // namespace

int main() {
    // window: (bank, device, steps, x, x_num, y_num, rows, adapter, z, stream, div) - device is the 2nd parameter.
    using WindowFn = void (*)(const Bank&, int, std::span<const Step>, const void*, Num, Num, int, const int32_t*, float*, void*, int);
    static_assert(std::is_same_v<decltype(&window), WindowFn>, "adapter::window must take device as a required parameter");
    // chunk: (bank, device, adapter, steps, x, x_num, y_num, rows, z, stream) - device is the 2nd parameter.
    using ChunkFn = void (*)(const Bank&, int, int, std::span<const Step>, const void*, Num, Num, int64_t, float*, void*);
    static_assert(std::is_same_v<decltype(&chunk), ChunkFn>, "adapter::chunk must take device as a required parameter");

    check(true, "adapter::window takes device as a required (non-defaulted) parameter");
    check(true, "adapter::chunk takes device as a required (non-defaulted) parameter");
    check(basalt::kernels::adapter::kMaxDests == 4, "kMaxDests bounds one launch's dests (ad_z sized for it)");
    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all checks passed\n");
    return 0;
}
