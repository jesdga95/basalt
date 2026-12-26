// tests/kernels/m5_mx_bench.cu - Mistral 5 Nano's dense MXFP8 GEMVs at decode (native_mxfp8_mmvq, one column): each shape
// over enough distinct copies to stay L2-cold, replayed as one graph; the time a call, the weights' GB/s and an FNV hash
// of the outputs (the bits two builds must share).
//
//     build/m5_mx_bench [iters] [n_out n_in ...]   (default: the decode's shapes)
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace K = basalt::kernels;

// The card's read bandwidth: a grid-stride sum of 16-byte loads (the floor the GEMVs are held to)
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    std::vector<std::pair<int, int>> shapes;
    for (int i = 2; i + 1 < argc; i += 2) shapes.push_back({std::atoi(argv[i]), std::atoi(argv[i + 1])});
    if (shapes.empty())   // gdp in, the 3072-row outs (K 4096, 3072, 12288), shared up, dense up, qkv, idx_q
        shapes = {{18432, 3072}, {3072, 4096}, {3072, 3072}, {3072, 12288}, {4096, 3072}, {12288, 3072}, {4608, 3072},
                  {512, 3072}};
    {
        const size_t bytes = (size_t) 1 << 30;
        uint4* p = nullptr;
        unsigned* o = nullptr;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMalloc(&o, 4));
        CK(cudaMemset(p, 1, bytes));
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int per : {4, 8}) {
            read_kernel<<<sms * per, 256>>>(p, bytes / 16, o);
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) read_kernel<<<sms * per, 256>>>(p, bytes / 16, o);
            cudaEventRecord(b);
            CK(cudaEventSynchronize(b));
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("read bandwidth (%d blocks an SM): %.1f GB/s\n", per, 10.0 * bytes / (ms * 1e-3) / 1e9);
        }
        cudaFree(p);
        cudaFree(o);
    }
    std::mt19937 rng(7);
    for (auto [n_out, n_in] : shapes) {
        const size_t wb = (size_t) n_out * (n_in / 128) * 132;
        const int copies = (int) std::max<size_t>(2, (400u << 20) / wb);
        std::vector<uint8_t> hw(wb);
        uint8_t* dw = nullptr;
        CK(cudaMalloc(&dw, wb * copies));
        for (int c = 0; c < copies; ++c) {
            for (size_t i = 0; i < wb; ++i)   // 4 UE8M0 scales near 2^0, then E4M3 codes without NaN
                hw[i] = i % 132 < 4 ? (uint8_t) (118 + rng() % 12) : (uint8_t) (rng() & 0xF6);
            CK(cudaMemcpy(dw + wb * c, hw.data(), wb, cudaMemcpyHostToDevice));
        }
        std::vector<float> hx(n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : hx) v = nd(rng);
        float *dx = nullptr, *dy = nullptr;
        void* dq = nullptr;
        CK(cudaMalloc(&dx, n_in * 4));
        CK(cudaMalloc(&dq, (size_t) n_in / 32 * 36));
        CK(cudaMalloc(&dy, (size_t) n_out * 4 * copies));
        CK(cudaMemcpy(dx, hx.data(), n_in * 4, cudaMemcpyHostToDevice));
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        K::native_quantize_q8_1(dx, dq, n_in, 1, s);
        CK(cudaStreamSynchronize(s));
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        for (int c = 0; c < copies; ++c) K::native_mxfp8_mmvq(dw + wb * c, dq, dy + (size_t) n_out * c, n_in, n_out, 1, s);
        CK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ge;
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, s);
        for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, s);
        cudaEventRecord(b, s);
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        const double us = ms * 1e3 / ((double) iters * copies);
        std::vector<uint32_t> hy((size_t) n_out * copies);
        CK(cudaMemcpy(hy.data(), dy, hy.size() * 4, cudaMemcpyDeviceToHost));
        uint64_t hash = 1469598103934665603ull;
        for (uint32_t v : hy) hash = (hash ^ v) * 1099511628211ull;
        std::printf("[%6d x %5d] %8.2f us a call  %7.1f GB/s  (%d copies)  fnv %016llx\n", n_out, n_in, us, wb / us / 1e3,
                    copies, (unsigned long long) hash);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaStreamDestroy(s);
        cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    }
    return 0;
}
