// tests/core/green_ctx_test.cu - half of the card's SMs (core/green_ctx.hpp): the share's size, that a kernel on its stream
// runs on no more SMs than that while one on the card's own stream reaches more, and that both write the same result.
// --cpu: the arithmetic alone.  Exit 77 (skipped): no GPU, or one that cannot be split.
#include "basalt/core/green_ctx.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace green = basalt::core::green;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

constexpr int kSms = 1024;

// each block marks its SM and works long enough that the blocks of one launch fill every SM they may use
__global__ void mark(int* seen, uint32_t* out, int rounds) {
    unsigned sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    if (threadIdx.x == 0 && sm < (unsigned) kSms) atomicExch(seen + sm, 1);
    uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < rounds; ++i) v = v * 1664525u + 1013904223u;
    out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

struct Buffers {
    int* seen = nullptr;
    uint32_t* out = nullptr;
    ~Buffers() { cudaFree(seen); cudaFree(out); }
};

static int count_sms(cudaStream_t s, Buffers& b, std::vector<uint32_t>& out, int blocks) {
    std::vector<int> seen((size_t) kSms);
    out.resize((size_t) blocks * 256);
    check(cudaMemsetAsync(b.seen, 0, sizeof(int) * (size_t) kSms, s) == cudaSuccess, "the marks are cleared");
    mark<<<blocks, 256, 0, s>>>(b.seen, b.out, 20000);
    check(cudaGetLastError() == cudaSuccess, "the kernel launches");
    check(cudaMemcpyAsync(out.data(), b.out, out.size() * 4, cudaMemcpyDeviceToHost, s) == cudaSuccess, "the rows are copied");
    check(cudaMemcpyAsync(seen.data(), b.seen, seen.size() * sizeof(int), cudaMemcpyDeviceToHost, s) == cudaSuccess, "the marks are copied");
    check(cudaStreamSynchronize(s) == cudaSuccess, "the stream finishes");
    int n = 0;
    for (const int v : seen) n += v != 0;
    return n;
}

static void sizes() {
    check(green::half_share(170, 8, 8) == 80, "half of 170 in steps of 8");
    check(green::half_share(170, 2, 2) == 84, "half of 170 in steps of 2");
    check(green::half_share(64, 8, 8) == 32, "an even half");
    check(green::half_share(14, 8, 8) == 0, "a half under one step");
    check(green::half_share(36, 2, 24) == 0, "a half under the least part");
    check(green::half_share(0, 8, 8) == 0 && green::half_share(170, 0, 8) == 0, "no card or no step");
}

int main(int argc, char** argv) {
    sizes();
    if (argc > 1 && std::strcmp(argv[1], "--cpu") == 0) return g_fail ? 1 : 0;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return g_fail ? 1 : 77;
    std::string why;
    if (!green::init_half(why)) {
        std::printf("no share: %s\n", why.c_str());
        check(green::stream() == nullptr && green::sms() == 0, "no share gives no stream");
        return g_fail ? 1 : 77;
    }
    check(green::init_half(why), "a second init keeps the share");
    const cudaStream_t part = (cudaStream_t) green::stream();
    cudaStream_t whole = nullptr;
    check(part != nullptr, "a stream on the share");
    check(cudaStreamCreateWithFlags(&whole, cudaStreamNonBlocking) == cudaSuccess, "a stream on the card");
    const int blocks = green::card_sms() * 16;
    Buffers b;
    check(cudaMalloc((void**) &b.seen, sizeof(int) * (size_t) kSms) == cudaSuccess, "the marks' buffer");
    check(cudaMalloc((void**) &b.out, (size_t) blocks * 256 * 4) == cudaSuccess, "the rows' buffer");
    if (g_fail) return 1;
    std::vector<uint32_t> on_part, on_whole;
    const int p = count_sms(part, b, on_part, blocks), w = count_sms(whole, b, on_whole, blocks);
    std::printf("share %d of %d SMs; a kernel ran on %d of them, on %d without the share\n", green::sms(), green::card_sms(), p, w);
    check(green::sms() > 0 && 2 * green::sms() <= green::card_sms(), "the share is at most half the card");
    check(p > 0 && p <= green::sms(), "the share's kernel stays on the share");
    check(w > green::sms(), "the card's own stream reaches more SMs");
    check(on_part == on_whole, "both give the same rows");
    cudaStreamDestroy(part);
    cudaStreamDestroy(whole);
    return g_fail ? 1 : 0;
}
