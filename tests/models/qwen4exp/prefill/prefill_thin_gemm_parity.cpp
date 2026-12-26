// prefill_thin_gemm_parity - thin BF16 multi-segment prefill GEMM parity against a double-precision host reference,
// batch-width / token-position invariance (T=1 vs T=129), and deterministic 64-bit FNV-1a hashes across packed-tile,
// piggyback-gate (N=1), three-segment, and odd-width shapes.  Pass --bench for CUDA-event timings.  Exit 77 without GPU.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

std::vector<uint16_t> make_bf16(size_t n, uint64_t seed) {
    std::vector<uint16_t> out(n);
    uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        const float f = ((float) (int32_t) (splitmix64(s) >> 40) / 8388608.0f) * 0.5f;
        const __nv_bfloat16 b = __float2bfloat16_rn(f);
        out[i] = std::bit_cast<uint16_t>(b);
    }
    return out;
}

float bf16_to_f32(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}

uint64_t fnv1a_bytes(const void* p, size_t n, uint64_t h = 14695981039346656037ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Case {
    const char* name;
    int64_t K;
    std::vector<int64_t> Ns;
};

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;

    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "stream");
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(stream, 1 << 20, err)) {
        std::printf("gemm.init failed: %s\n", err.c_str());
        return 1;
    }

    const std::vector<Case> cases = {
        {"packed_32_32", 2048, {32, 32}},
        {"piggy_256_1", 2048, {256, 1}},
        {"packed_32_32_1", 2048, {32, 32, 1}},
        {"odd_13_19", 2048, {13, 19}},
        {"odd_65_1", 2048, {65, 1}},
        {"packed_48_16", 2048, {48, 16}},
    };

    if (!do_bench) {
        int fails = 0;
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const auto& cs = cases[ci];
            const int64_t K = cs.K;
            const int64_t T = 129;
            const auto hX = make_bf16((size_t) (T * K), 1000 + ci * 17);
            std::vector<std::vector<uint16_t>> hW(cs.Ns.size());
            std::vector<uint16_t*> dW(cs.Ns.size(), nullptr);
            std::vector<float*> dY(cs.Ns.size(), nullptr);
            std::vector<basalt::prefill::Gemm::BF16Seg> segs(cs.Ns.size());
            uint16_t* dX = nullptr;
            ck(cudaMalloc(&dX, hX.size() * 2), "dX");
            ck(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice), "copy X");

            for (size_t s = 0; s < cs.Ns.size(); ++s) {
                hW[s] = make_bf16((size_t) (cs.Ns[s] * K), 2000 + ci * 31 + s * 7);
                ck(cudaMalloc(&dW[s], hW[s].size() * 2), "dW");
                ck(cudaMemcpy(dW[s], hW[s].data(), hW[s].size() * 2, cudaMemcpyHostToDevice), "copy W");
                ck(cudaMalloc(&dY[s], (size_t) (T * cs.Ns[s]) * 4), "dY");
                ck(cudaMemset(dY[s], 0, (size_t) (T * cs.Ns[s]) * 4), "zero Y");
                segs[s] = {dW[s], dY[s], cs.Ns[s], cs.Ns[s]};
            }

            gemm.bf16_multi(dX, segs.data(), (int) segs.size(), T, K);
            ck(cudaStreamSynchronize(stream), "sync multi");

            double max_abs = 0.0, max_rel = 0.0;
            uint64_t hash = 14695981039346656037ull;
            std::vector<std::vector<float>> hY(cs.Ns.size());
            for (size_t s = 0; s < cs.Ns.size(); ++s) {
                hY[s].resize((size_t) (T * cs.Ns[s]));
                ck(cudaMemcpy(hY[s].data(), dY[s], hY[s].size() * 4, cudaMemcpyDeviceToHost), "copy Y");
                hash = fnv1a_bytes(hY[s].data(), hY[s].size() * 4, hash);
                const int64_t check_ts[] = {0, 1, 15, 31, 63, 64, 65, 127, 128};
                for (int64_t t : check_ts) {
                    for (int64_t n = 0; n < cs.Ns[s]; ++n) {
                        double acc = 0.0;
                        const uint16_t* xr = hX.data() + t * K;
                        const uint16_t* wr = hW[s].data() + n * K;
                        for (int64_t k = 0; k < K; ++k) acc += (double) bf16_to_f32(xr[k]) * (double) bf16_to_f32(wr[k]);
                        const double got = (double) hY[s][(size_t) (t * cs.Ns[s] + n)];
                        if (!std::isfinite(got)) {
                            std::printf("Non-finite result in %s, segment %zu, token %lld, row %lld\n",
                                        cs.name, s, (long long) t, (long long) n);
                            return 1;
                        }
                        const double ae = std::fabs(got - acc);
                        const double re = ae / std::max(1.0, std::fabs(acc));
                        max_abs = std::max(max_abs, ae);
                        max_rel = std::max(max_rel, re);
                    }
                }
            }

            // Width and token-position invariance: T=1 at sampled tokens must match T=129 bitwise
            int inv_bad = 0;
            uint16_t* dX1 = nullptr;
            ck(cudaMalloc(&dX1, (size_t) K * 2), "dX1");
            std::vector<float*> dY1(cs.Ns.size(), nullptr);
            std::vector<basalt::prefill::Gemm::BF16Seg> segs1(cs.Ns.size());
            for (size_t s = 0; s < cs.Ns.size(); ++s) {
                ck(cudaMalloc(&dY1[s], (size_t) cs.Ns[s] * 4), "dY1");
                segs1[s] = {dW[s], dY1[s], cs.Ns[s], cs.Ns[s]};
            }
            for (int64_t t : {int64_t(0), int64_t(17), int64_t(63), int64_t(64), int64_t(128)}) {
                ck(cudaMemcpy(dX1, hX.data() + t * K, (size_t) K * 2, cudaMemcpyHostToDevice), "copy X1");
                gemm.bf16_multi(dX1, segs1.data(), (int) segs1.size(), 1, K);
                ck(cudaStreamSynchronize(stream), "sync 1");
                for (size_t s = 0; s < cs.Ns.size(); ++s) {
                    std::vector<float> y1((size_t) cs.Ns[s]);
                    ck(cudaMemcpy(y1.data(), dY1[s], y1.size() * 4, cudaMemcpyDeviceToHost), "copy Y1");
                    if (std::memcmp(y1.data(), hY[s].data() + t * cs.Ns[s], y1.size() * 4) != 0) ++inv_bad;
                }
            }
            cudaFree(dX1);
            for (auto* p : dY1) cudaFree(p);
            cudaFree(dX);
            for (auto* p : dW) cudaFree(p);
            for (auto* p : dY) cudaFree(p);

            const bool ok = (max_rel < 1e-4) && (inv_bad == 0);
            if (!ok) ++fails;
            std::printf("PARITY %-15s T=%3lld K=%4lld | max_abs=%.3e max_rel=%.3e | inv_bad=%d | hash=%016llx | %s\n",
                        cs.name, (long long) T, (long long) K, max_abs, max_rel, inv_bad,
                        (unsigned long long) hash, ok ? "PASS" : "FAIL");
        }
        cudaStreamDestroy(stream);
        return fails == 0 ? 0 : 1;
    }

    const std::vector<Case> bcases = {
        {"GDN_alpha32_beta32", 2048, {32, 32}},
        {"MoE_router256_gate1", 2048, {256, 1}},
        {"MoE_router512_gate1", 2048, {256, 256, 1}},
    };
    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    for (int64_t T : {int64_t(4096), int64_t(16384)}) {
        for (size_t ci = 0; ci < bcases.size(); ++ci) {
            const auto& cs = bcases[ci];
            const int64_t K = cs.K;
            const auto hX = make_bf16((size_t) (T * K), 500 + ci);
            uint16_t* dX = nullptr;
            ck(cudaMalloc(&dX, hX.size() * 2), "dX");
            ck(cudaMemcpy(dX, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice), "copy X");
            std::vector<uint16_t*> dW(cs.Ns.size(), nullptr);
            std::vector<float*> dY(cs.Ns.size(), nullptr);
            std::vector<basalt::prefill::Gemm::BF16Seg> segs(cs.Ns.size());
            int64_t tot_N = 0;
            for (size_t s = 0; s < cs.Ns.size(); ++s) {
                auto hw = make_bf16((size_t) (cs.Ns[s] * K), 900 + ci * 13 + s);
                ck(cudaMalloc(&dW[s], hw.size() * 2), "dW");
                ck(cudaMemcpy(dW[s], hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), "copy W");
                ck(cudaMalloc(&dY[s], (size_t) (T * cs.Ns[s]) * 4), "dY");
                segs[s] = {dW[s], dY[s], cs.Ns[s], cs.Ns[s]};
                tot_N += cs.Ns[s];
            }
            for (int w = 0; w < 5; ++w) gemm.bf16_multi(dX, segs.data(), (int) segs.size(), T, K);
            ck(cudaStreamSynchronize(stream), "warm");
            constexpr int REPS = 50;
            ck(cudaEventRecord(ev0, stream), "ev0");
            for (int r = 0; r < REPS; ++r) gemm.bf16_multi(dX, segs.data(), (int) segs.size(), T, K);
            ck(cudaEventRecord(ev1, stream), "ev1");
            ck(cudaEventSynchronize(ev1), "ev1 sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double us = (double) ms * 1000.0 / REPS;
            const double flops = 2.0 * (double) T * (double) tot_N * (double) K;
            const double bytes = (double) (T * K + tot_N * K) * 2.0 + (double) (T * tot_N) * 4.0;
            std::printf("BENCH %-20s T=%5lld N=%3lld K=%4lld | %7.2f us/call | %6.2f TFLOP/s | %6.1f GB/s\n",
                        cs.name, (long long) T, (long long) tot_N, (long long) K, us, flops / (us * 1e6), bytes / (us * 1e3));
            cudaFree(dX);
            for (auto* p : dW) cudaFree(p);
            for (auto* p : dY) cudaFree(p);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(stream);
    return 0;
}
