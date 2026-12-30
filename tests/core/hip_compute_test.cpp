#include "basalt/core/hip.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::core;
void hip_parity();
void hip_stq_attention(const char* path);
void hip_attention();

namespace {
void compute() {
    HipModule module(R"(
        extern "C" __global__ void add(const unsigned* a, const unsigned* b, unsigned* result, unsigned n) {
            unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) result[i] = a[i] + b[i];
        }
    )");
    HipArena arena(65536);
    HipTransfer transfer(4099 * sizeof(unsigned));
    for (unsigned n : {1u, 256u, 4099u}) {
        const auto bytes = n * sizeof(unsigned);
        auto a = arena.allocate(bytes), b = arena.allocate(bytes), out = arena.allocate(bytes);
        std::vector<unsigned> x(n), y(n), result(n);
        for (unsigned i = 0; i < n; ++i) {
            x[i] = i * 7919u;
            y[i] = 0xffffffffu - i;
        }
        arena.upload(a, x.data(), bytes);
        arena.upload(b, y.data(), bytes);
        auto pa = arena.storage().pointer(a.offset()), pb = arena.storage().pointer(b.offset());
        auto dst = arena.storage().pointer(out.offset());
        void* args[]{&pa, &pb, &dst, &n};
        module.launch("add", (n + 63) / 64, 64, args);
        arena.download(out, result.data(), bytes);
        for (unsigned i = 0; i < n; ++i)
            if (result[i] != x[i] + y[i]) throw std::runtime_error("HIP sum mismatch");
        transfer.upload(pa, y.data(), bytes);
        module.enqueue("add", (n + 63) / 64, 64, args);
        transfer.download(result.data(), dst, bytes);
        for (unsigned i = 0; i < n; ++i)
            if (result[i] != y[i] + y[i]) throw std::runtime_error("HIP staged sum mismatch");
        std::printf("%u unsigned sums matched exactly\n", n);
    }
}
}  // namespace

#ifdef ANDESITE_MATCHED_QWEN4
void hip_moe(const char*, const char*);
void hip_picture(const char*, const char*, const char*);
void hip_worker(const char* path, const char* context, const char* option);
void hip_matched_gdn();
void hip_matched(const char* path, const char* output);
#endif

int main(int argc, char** argv) {
    try {
        const auto device = HipDevice::current();
        const auto [free, used] = HipDevice::memory();
        std::printf("HIP %d %s %s wave %u shared %u max threads %u free %llu used %llu\n",
                    device.runtime, device.name.c_str(), device.arch.c_str(), device.wave, device.shared_bytes,
                    device.max_threads, (unsigned long long)free, (unsigned long long)used);
        const std::string mode = argc > 1 ? argv[1] : "";
        if (argc == 2 && mode == "--compute") compute();
        else if (argc == 2 && mode == "--parity") hip_parity();
        else if (argc == 3 && mode == "--stq-attention") hip_stq_attention(argv[2]);
        else if (argc == 2 && mode == "--attention") hip_attention();
#ifdef ANDESITE_MATCHED_QWEN4
        else if (argc == 2 && mode == "--matched-gdn") hip_matched_gdn();
        else if ((argc == 4 || argc == 5) && mode == "--qwen4-vision")
            hip_picture(argv[2], argv[3], argc == 5 ? argv[4] : nullptr);
        else if (argc >= 3 && argc <= 5 && mode == "--qwen4-worker")
            hip_worker(argv[2], argc >= 4 ? argv[3] : nullptr, argc == 5 ? argv[4] : nullptr);
        else if (argc == 4 && mode == "--qwen4-moe") hip_moe(argv[2], argv[3]);
        else if (argc == 4 && mode == "--qwen4-matched") hip_matched(argv[2], argv[3]);
#endif
        else throw std::invalid_argument("invalid HIP test arguments");
        return 0;
    } catch (const std::exception& e) {
        std::printf("HIP test failed: %s\n", e.what());
        return 1;
    }
}
