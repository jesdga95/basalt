// Original Engram bytes against independently packed integer codes and a double-precision CPU RMSNorm.
#include "basalt/models/hy4flash/kernels.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {
void cu(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    cu(cudaMalloc(&p, v.size() * sizeof(T)));
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
std::vector<float> read(float* p, size_t n) {
    std::vector<float> v(n);
    cu(cudaMemcpy(v.data(), p, n * sizeof(float), cudaMemcpyDeviceToHost));
    return v;
}
bool compare(const char* name, const std::vector<float>& got, const std::vector<double>& ref) {
    double abs = 0, rel = 0;
    bool ok = true;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::fabs(got[i] - ref[i]);
        abs = std::max(abs, err);
        rel = std::max(rel, err / std::max(1e-12, std::fabs(ref[i])));
        if (!std::isfinite(got[i]) || err > 3e-6 * std::max(1.0, std::fabs(ref[i]))) ok = false;
    }
    std::printf("%s: max_abs=%.9g max_rel=%.9g %s\n", name, abs, rel, ok ? "ok" : "FAIL");
    return ok;
}
}

int run(int type, int W, bool bench) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    bool ok = true;
    constexpr int RT = 67, NC = 16;
    const int block_bytes = type == 6 ? 22 : 34, RB = W / 32 * block_bytes;
    const size_t N = (size_t) RT * NC * W;
    std::mt19937 rng(719);
    // Prefix one byte deliberately makes both half scales and high-bit words unaligned.
    std::vector<uint8_t> raw(1 + (size_t) RT * NC * RB + 1, 0);
    std::vector<double> values(N), ref(N);
    std::vector<float> norm(NC * W), valid(RT, 1.f);
    for (float& v : norm) v = ((int) (rng() % 201) - 100) / 64.f;
    valid[0] = valid[17] = 0.f;
    valid[3] = 0.5f;
    const uint16_t half_bits[] = {0, 0x3c00, 0xb800, 0x0001, 0xc000, 0x3000};
    const double scales[] = {0, 1, -0.5, 0x1p-24, -2, 0.125};
    for (int p = 0; p < RT * NC; ++p) {
        double ss = 0;
        for (int b = 0; b < W / 32; ++b) {
            const int sc = p == NC ? 0 : (p + b) % 6;
            uint8_t* dst = raw.data() + 1 + (size_t) p * RB + b * block_bytes;
            dst[0] = (uint8_t) half_bits[sc];
            dst[1] = (uint8_t) (half_bits[sc] >> 8);
            for (int j = 0; j < 32; ++j) {
                const unsigned code = p == 1 ? (unsigned) j : rng() % (type == 6 ? 32 : 256);
                // Pack each logical value independently; no shared dequantizer in the reference.
                if (type == 6) {
                    dst[2 + j / 8] |= (uint8_t) ((code >> 4) << (j % 8));
                    dst[6 + j % 16] |= (uint8_t) ((code & 15) << (j < 16 ? 0 : 4));
                } else dst[2 + j] = (uint8_t) code;
                const size_t i = (size_t) p * W + b * 32 + j;
                values[i] = (type == 6 ? (int) code - 16 : (int) (int8_t) code) * scales[sc];
                ss += values[i] * values[i];
            }
        }
        const double r = 1 / std::sqrt(ss / W + 0x1p-23);
        for (int j = 0; j < W; ++j)
            ref[(size_t) p * W + j] = values[(size_t) p * W + j] * r * norm[(p % NC) * W + j] * valid[p / NC];
    }
    uint8_t* dr = upload(raw);
    float *dn = upload(norm), *dv = upload(valid), *out = nullptr;
    cu(cudaMalloc(&out, N * sizeof(float)));
    engram_norm(dr + 1, dn, dv, RT, NC, W, type, RB, out, nullptr);
    cu(cudaGetLastError());
    const auto got = read(out, N);
    std::printf("codec=%d W=%d row_bytes=%d\n", type, W, RB);
    ok &= compare("packed Engram vs double CPU", got, ref);
    if (bench) {
        cudaStream_t stream = nullptr;
        cudaEvent_t begin = nullptr, end = nullptr;
        cu(cudaStreamCreate(&stream));
        cu(cudaEventCreate(&begin)); cu(cudaEventCreate(&end));
        constexpr int repeat = 1000;
        for (int i = 0; i < 10; ++i) engram_norm(dr + 1, dn, dv, RT, NC, W, type, RB, out, stream);
        cu(cudaEventRecord(begin, stream));
        for (int i = 0; i < repeat; ++i) engram_norm(dr + 1, dn, dv, RT, NC, W, type, RB, out, stream);
        cu(cudaEventRecord(end, stream)); cu(cudaEventSynchronize(end));
        float ms = 0;
        cu(cudaEventElapsedTime(&ms, begin, end));
        const double us = ms * 1000.0 / repeat;
        const size_t bytes = (size_t) RT * NC * RB + N * sizeof(float) + norm.size() * sizeof(float) + valid.size() * sizeof(float);
        std::printf("Engram codec=%d microbench RT=%d NC=%d W=%d: %.3f us/call %.3f logical GB/s\n",
                    type, RT, NC, W, us, bytes / (us * 1000.0));
        cu(cudaEventDestroy(begin)); cu(cudaEventDestroy(end)); cu(cudaStreamDestroy(stream));
    }
    // Every token must match a single-token call, independent of its position/window width.
    for (int t = 0; t < RT; ++t) {
        engram_norm(dr + 1 + (size_t) t * NC * RB, dn, dv + t, 1, NC, W, type, RB, out, nullptr);
        const auto solo = read(out, NC * W);
        ok &= std::memcmp(solo.data(), got.data() + (size_t) t * NC * W, solo.size() * sizeof(float)) == 0;
    }
    std::printf("packed token/window invariance: %s\n", ok ? "ok" : "FAIL");
    // Unknown codecs, packed-size mismatches, partial blocks and overflowing launch geometry are refused before launch.
    const auto reject = [&](int type, uint32_t rb, int w, int rt, int nc) {
        try { engram_norm(nullptr, nullptr, nullptr, rt, nc, w, type, rb, nullptr, nullptr); }
        catch (const std::invalid_argument&) { return true; }
        return false;
    };
    ok &= reject(12, RB, W, 1, NC) && reject(6, W, W, 1, NC) && reject(6, RB, 95, 1, NC) &&
          reject(43, RB, W, 1, NC) && reject(6, RB, W, std::numeric_limits<int>::max(), NC) &&
          reject(6, RB, W, -1, NC) && reject(6, RB, W, 1, 0);
    cu(cudaFree(dr));
    // The E4M3 dispatcher must use the existing public fast path without changing a bit.
    std::vector<uint8_t> fp8(N);
    for (auto& v : fp8) {
        v = (uint8_t) rng();
        if ((v & 127) == 127) v = 126;
    }
    dr = upload(fp8);
    engram_norm_e4m3(dr, dn, dv, RT, NC, W, out, nullptr);
    const auto old = read(out, N);
    engram_norm(dr, dn, dv, RT, NC, W, 43, W, out, nullptr);
    const auto same = read(out, N);
    const bool exact = std::memcmp(old.data(), same.data(), N * sizeof(float)) == 0;
    ok &= exact;
    std::printf("E4M3 existing fast path: %s\n", exact ? "bit-exact" : "FAIL");
    for (int p = 0; p < RT * NC; ++p) {
        double ss = 0;
        for (int j = 0; j < W; ++j) {
            const unsigned b = fp8[(size_t) p * W + j], e = (b >> 3) & 15, m = b & 7;
            const double v = e ? std::ldexp(1.0 + m / 8.0, (int) e - 7) : std::ldexp((double) m, -9);
            values[(size_t) p * W + j] = b & 128 ? -v : v;
            ss += v * v;
        }
        const double r = 1 / std::sqrt(ss / W + 0x1p-23);
        for (int j = 0; j < W; ++j)
            ref[(size_t) p * W + j] = values[(size_t) p * W + j] * r * norm[(p % NC) * W + j] * valid[p / NC];
    }
    ok &= compare("E4M3 vs double CPU", same, ref);
    cu(cudaGetLastError());
    cu(cudaFree(dr)); cu(cudaFree(dn)); cu(cudaFree(dv)); cu(cudaFree(out));
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    for (int type : {6, 8}) for (int width : {32, 64, 96, 128}) {
        const int result = run(type, width, bench);
        if (result) return result;
    }
    return 0;
}
