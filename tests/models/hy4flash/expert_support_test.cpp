// Synthetic expert capability matrix; no model files or weight allocations.
#include "models/hy4flash/expert_support.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <string>

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    using namespace basalt::models::hy4flash;
    const int types[] = {16, 21, 22, 23, 13, 14};
    const int block_bytes[] = {66, 110, 82, 136, 176, 210};
    std::string err;
    int cases = 0;
    for (int g = 0; g < 6; ++g) for (int u = 0; u < 6; ++u) for (int d = 0; d < 6; ++d) {
        const uint64_t bytes = 1536ull * 6 * (block_bytes[g] + block_bytes[u] + block_bytes[d]);
        if (!expert_supported(types[g], types[u], types[d], 1536, 1536, bytes, false, err)) {
            std::printf("FAIL admission %d/%d/%d: %s\n", types[g], types[u], types[d], err.c_str());
            return 1;
        }
        ++cases;
    }
    const auto reject = [&](int gate, int up, int down, int width, int ff, uint64_t bytes,
                            bool peer, const char* reason) {
        err.clear();
        const bool rejected = !expert_supported(gate, up, down, width, ff, bytes, peer, err);
        if (!rejected || err.find(reason) == std::string::npos) {
            std::printf("FAIL refusal %d/%d/%d: %s\n", gate, up, down, err.c_str());
            return false;
        }
        return true;
    };
    const auto layout = basalt::kernels::native_expert_layout(21, 23, 1536, 1536, 0.f, 23);
    if (!reject(21, 23, 23, 1536, 1536, layout.bytes - 1, false, "blob size") ||
        !reject(21, 23, 23, 1536, 1536, layout.bytes, true, "peer") ||
        !reject(21, 23, 23, 1535, 1536, layout.bytes, false, "grouped") ||
        !reject(21, 23, 23, 0, 1536, layout.bytes, false, "geometry") ||
        !reject(21, 23, 23, 1536, 0, layout.bytes, false, "geometry") ||
        !reject(21, 23, 23, 1536, 16384, layout.bytes, false, "geometry") ||
        !reject(-1, 23, 23, 1536, 1536, layout.bytes, false, "grouped") ||
        !reject(9999, 23, 23, 1536, 1536, layout.bytes, false, "grouped") ||
        !reject(8, 23, 23, 1536, 1536, layout.bytes, false, "grouped")) return 2;
    const auto uniform = basalt::kernels::native_expert_layout(23, 23, 1536, 1536);
    if (!expert_supported(23, 23, 23, 1536, 1536, uniform.bytes, true, err)) return 3;
    for (int type : {8, 13, 14, 40, 162, 192, 213, 223}) {
        const auto old = basalt::kernels::native_expert_layout(type, type, 1536, 1536);
        if (!expert_supported(type, type, type, 1536, 1536, old.bytes, false, err)) {
            std::printf("FAIL uniform codec %d: %s\n", type, err.c_str());
            return 5;
        }
    }
    err.clear();
    if (expert_prompt_supported(2, 2, 23, 1536, 1536, err) || err.find("prompt MMQ") == std::string::npos) return 4;
    std::printf("PASS: %d expert capabilities and early refusals\n", cases);
    return 0;
}
