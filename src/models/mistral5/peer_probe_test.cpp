// src/models/mistral5/peer_probe_test.cpp - the second cards' speed probe on the cards of this machine: the time each takes for a
// window's expert work, five times over, and whether the speeds the deal would use came out the same each time.
#include "models/mistral5/peer_probe.hpp"

#include "basalt/core/tier_policy.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::mistral5;

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("no card\n");
        return 77;
    }
    std::vector<int> devices;
    for (int d = 0; d < count; ++d) devices.push_back(d);
    int bad = 0;
    std::vector<double> first;
    for (int run = 0; run < 5; ++run) {
        std::string why;
        const std::vector<double> sec = peer_probe_seconds(768, 4096, 512, 10, 16.0f, devices, why);
        if (sec.empty()) {
            std::fprintf(stderr, "FAIL probe: %s\n", why.c_str());
            return 1;
        }
        const std::vector<double> speed = basalt::core::policy::peer_speeds(sec);
        std::printf("run %d:", run);
        for (size_t c = 0; c < sec.size(); ++c) std::printf("  GPU %d %.1f us (speed %.3f)", devices[c], sec[c] * 1e6, speed[c]);
        std::printf("\n");
        if (run == 0) first = speed;
        else if (speed != first) {
            std::fprintf(stderr, "FAIL: the speeds of run %d differ from run 0\n", run);
            ++bad;
        }
    }
    if (bad) return 1;
    std::printf("mistral5_peer_probe_test: ok\n");
    return 0;
}
