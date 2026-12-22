// tests/core/card_link_test.cpp - core::card_link peer access policy (--no-p2p / BASALT_NO_P2P), guard cases,
// and (with `--gpu`) live CUDA probe kernel & multi-GPU disable/re-enable roundtrip.
#include "basalt/core/card_link.hpp"
#include "basalt/platform/process.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::core::detail {
cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, size_t n_words, uint32_t mask,
                                     cudaStream_t stream);
}  // namespace basalt::core::detail

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

int main(int argc, char** argv) {
    const bool run_gpu = argc > 1 && std::strcmp(argv[1], "--gpu") == 0;

    const char* orig_env = std::getenv("BASALT_NO_P2P");
    const std::string saved_env = orig_env ? std::string(orig_env) : std::string();

    if (!run_gpu) {
        // Pure-CPU policy, env-var parsing, and invalid-pair guards (never touches CUDA devices or VRAM).
        core::set_peer_access_disabled(false);
        platform::set_env("BASALT_NO_P2P", "");
        CHECK(!core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "0");
        CHECK(!core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "false");
        CHECK(!core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "off");
        CHECK(!core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "no");
        CHECK(!core::peer_access_disabled());

        platform::set_env("BASALT_NO_P2P", "1");
        CHECK(core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "true");
        CHECK(core::peer_access_disabled());
        platform::set_env("BASALT_NO_P2P", "yes");
        CHECK(core::peer_access_disabled());

        // Explicit disable overrides clear env; env=1 still wins when explicit=false.
        platform::set_env("BASALT_NO_P2P", "");
        core::set_peer_access_disabled(true);
        CHECK(core::peer_access_disabled());
        int tried = -1;
        CHECK(core::enable_peer_access(2, tried) == 0);
        CHECK(tried == 0);
        CHECK(!core::can_access_peer(0, 1));
        CHECK(!core::enable_peer_access_pair(0, 1));

        core::set_peer_access_disabled(false);
        CHECK(!core::peer_access_disabled());

        // Degenerate / invalid pair guards (never touch CUDA devices).
        CHECK(!core::can_access_peer(0, 0));
        CHECK(!core::can_access_peer(-1, 0));
        CHECK(!core::can_access_peer(0, -1));
        CHECK(!core::enable_peer_access_pair(0, 0));
        CHECK(!core::enable_peer_access_pair(-1, 1));
        tried = -1;
        CHECK(core::enable_peer_access(1, tried) == 0);
        CHECK(tried == 0);

        // BASALT_NO_P2P=1 short-circuits enable_peer_access even when explicit flag is false.
        platform::set_env("BASALT_NO_P2P", "1");
        tried = -1;
        CHECK(core::enable_peer_access(2, tried) == 0);
        CHECK(tried == 0);
        CHECK(!core::can_access_peer(0, 1));

        platform::set_env("BASALT_NO_P2P", saved_env);
        core::set_peer_access_disabled(false);
        if (g_fail) {
            std::fprintf(stderr, "card_link_test (cpu): %d failures\n", g_fail);
            return 1;
        }
        std::printf("card_link_test (cpu): OK\n");
        return 0;
    }

    // GPU mode: skip cleanly (77) when no CUDA GPU is available.
    platform::set_env("BASALT_NO_P2P", "");
    core::set_peer_access_disabled(false);
    int dev_count = 0;
    const cudaError_t ce = cudaGetDeviceCount(&dev_count);
    (void) cudaGetLastError();
    if (ce != cudaSuccess || dev_count < 1) {
        platform::set_env("BASALT_NO_P2P", saved_env);
        std::printf("card_link_test (gpu): SKIP (no CUDA device)\n");
        return 77;
    }

    // Live execution of the 64 KiB UVA XOR probe kernel on device 0 (ordered strictly on one non-blocking stream).
    constexpr size_t kWords = 16384;
    constexpr size_t kBytes = kWords * sizeof(uint32_t);
    constexpr uint32_t kMask = 0x5A5A5A5Au;
    std::vector<uint32_t> h_src(kWords), h_dst(kWords, 0);
    for (uint32_t i = 0; i < (uint32_t) kWords; ++i) h_src[i] = (i + 1u) * 2654435761u ^ 0x12345678u;
    uint32_t *d_src = nullptr, *d_dst = nullptr;
    cudaStream_t st = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess);
    CHECK(cudaMalloc(&d_src, kBytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_dst, kBytes) == cudaSuccess);
    CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    if (g_fail == 0) {
        CHECK(cudaMemcpyAsync(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice, st) == cudaSuccess);
        CHECK(cudaMemsetAsync(d_dst, 0xCD, kBytes, st) == cudaSuccess);
        CHECK(core::detail::launch_peer_uva_copy_xor(d_dst, d_src, kWords, kMask, st) == cudaSuccess);
        CHECK(cudaMemcpyAsync(h_dst.data(), d_dst, kBytes, cudaMemcpyDeviceToHost, st) == cudaSuccess);
        CHECK(cudaStreamSynchronize(st) == cudaSuccess);
        size_t bad = 0;
        for (size_t i = 0; i < kWords; ++i)
            if (h_dst[i] != (h_src[i] ^ kMask)) ++bad;
        CHECK(bad == 0);
    }
    if (st) (void) cudaStreamDestroy(st);
    if (d_dst) (void) cudaFree(d_dst);
    if (d_src) (void) cudaFree(d_src);

    // Multi-GPU verification & disable/re-enable roundtrip when 2+ GPUs are visible.
    if (dev_count >= 2) {
        int tried1 = 0;
        const int pairs1 = core::enable_peer_access(2, tried1);
        CHECK(pairs1 >= 0 && pairs1 <= tried1 && tried1 <= 2);
        const bool p01 = core::can_access_peer(0, 1);
        const bool p10 = core::can_access_peer(1, 0);
        CHECK((int) p01 + (int) p10 == pairs1);
        int tried2 = 0;
        CHECK(core::enable_peer_access(2, tried2) == pairs1);
        CHECK(tried2 == tried1);

        core::set_peer_access_disabled(true);
        CHECK(!core::can_access_peer(0, 1));
        CHECK(!core::can_access_peer(1, 0));
        int tried_off = -1;
        CHECK(core::enable_peer_access(2, tried_off) == 0);
        CHECK(tried_off == 0);

        core::set_peer_access_disabled(false);
        int tried3 = 0;
        CHECK(core::enable_peer_access(2, tried3) == pairs1);
        CHECK(tried3 == tried1);
    }

    platform::set_env("BASALT_NO_P2P", saved_env);
    core::set_peer_access_disabled(false);
    if (g_fail) {
        std::fprintf(stderr, "card_link_test (gpu): %d failures\n", g_fail);
        return 1;
    }
    std::printf("card_link_test (gpu): OK (gpus=%d)\n", dev_count);
    return 0;
}
