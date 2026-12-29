// Native prompt products rounded to BF16, including slices with padding and a partial final tile.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T> T* device(const std::vector<T>& src) {
    T* dst;
    check(cudaMalloc((void**) &dst, src.size() * sizeof(T)));
    check(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    using namespace basalt::kernels;
    constexpr int K = 2048, N = 2048, T = 17;
    // Small binary fractions: any 64 products in steps of 1/128 sum to 16 at most, exact in the FP16 partial sums of the
    // product below sm_90 (prefill/f16_gemm.hpp) and in FP32.
    std::mt19937 rng(31);
    std::vector<uint16_t> x(T * K);
    for (auto& v : x) v = f16_from_f32(((int) (rng() % 3) - 1) * 0.25f);
    std::vector<uint8_t> w(N * (K / 256) * 210);
    std::vector<float> row(K);
    std::vector<uint16_t> ref(T * N);
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; k += 256) {
            uint8_t* block = w.data() + (r * K + k) / 256 * 210;
            for (int i = 0; i < 192; ++i) block[i] = (uint8_t) rng();
            for (int i = 192; i < 208; ++i) block[i] = (uint8_t) ((int) (rng() % 3) - 1);
            block[208] = 0;
            block[209] = 0x28;   // Q6_K block scale 1/32
            basalt::dequantize_q6_K(block, row.data() + k);
        }
        for (int t = 0; t < T; ++t) {
            double sum = 0;
            for (int k = 0; k < K; ++k) sum += (double) row[k] * f32_from_f16(x[t * K + k]);
            ref[t * N + r] = bf16_from_f32((float) sum);
        }
    }
    auto* dx = device(x);
    auto* dw = device(w);
    auto* scratch = device(std::vector<float>(T * N + 1));
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, N * K, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    int bad = 0;
    auto run = [&](int t0, int rows, int cols, int stride, int offset, int temp, int batch) {
        std::vector<uint16_t> out(1 + rows * stride + offset, 0xffff), expected = out;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) expected[offset + i * stride + j] = ref[(t0 + i) * N + j];
        auto* dy = device(out);
        gemm.bind_native(scratch + temp, batch * cols);
        gemm.native_bf16(dx + t0 * K, 14, dw, dy + offset, rows, cols, K, stride);
        check(cudaMemcpy(out.data(), dy, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < out.size(); ++i) bad += out[i] != expected[i];
        check(cudaFree(dy));
    };
    run(0, T, N, N, 0, 0, T);
    run(0, T, N, N + 4, 0, 0, 5);
    run(3, 1, N, N, 0, 0, 1);
    run(3, 5, N, N, 1, 0, 2);
    // the cuBLASLt product takes a buffer on 16 bytes only, as the engine's is
    run(3, 5, N, N, 0, BASALT_CUDA_CC < 90 ? 4 : 1, 5);
    run(0, T, N - 1, N + 1, 0, 0, 4);
    check(cudaFree(dx));
    check(cudaFree(dw));
    check(cudaFree(scratch));
    std::printf("native BF16 vs CPU double, including padding: %d differences\n", bad);
    return bad != 0;
}
