// tests/kernels/dequant_bf16_test.cpp - the device dequantizers against the artifact's validated CPU
// dequantizers (`basalt/artifact/dequant.hpp`), on one real tensor of every type the model uses.
//
//     dequant_bf16_test SHARD1.gguf [SHARD2.gguf]
//     dequant_bf16_test --mxfp8          (MXFP8, type 46: every E4M3 code under every UE8M0 scale byte, no file needed)
//     dequant_bf16_test --mxfp8 --bench  (type 46 next to Q8_0 at two dense shapes: us per call and GB/s)
//
// For each type: the first 4 rows of the first tensor of that type, FP32 path compared with a relative tolerance of
// 1e-6 (the products are the reference's, reordered at most), BF16 and FP16 paths within half an ulp of the CPU value
// (FP16: or half its smallest subnormal; values past FP16's range are not compared). Each path also prints its max
// abs and max rel difference (rel over the values in the output type's normal range). --mxfp8 also reads the rows
// from row offset 1. Without a GPU, --mxfp8 returns 77 (skipped).
#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

bool cpu_block(int type, const uint8_t* b, float* out) {
    using namespace basalt;
    switch (type) {
    case 2: dequantize_q4_0(b, out); return true;
    case 6: dequantize_q5_0(b, out); return true;
    case 7: dequantize_q5_1(b, out); return true;
    case 8: dequantize_q8_0(b, out); return true;
    case 11: dequantize_q3_K(b, out); return true;
    case 12: dequantize_q4_K(b, out); return true;
    case 13: dequantize_q5_K(b, out); return true;
    case 14: dequantize_q6_K(b, out); return true;
    case 20: dequantize_iq4_nl(b, out); return true;
    case 23: dequantize_iq4_xs(b, out); return true;
    case 42: dequantize_q2_0(b, out); return true;
    case 46: dequantize_mxfp8(b, out); return true;
    default: return false;
    }
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}

// The largest abs and rel difference of one path; rel only where |ref| is at least `rel_from`.
struct Diff {
    double abs = 0, rel = 0;
    void add(double got, double ref, double rel_from) {
        const double e = std::fabs(got - ref);
        abs = (std::max)(abs, e);
        if (std::fabs(ref) >= rel_from) rel = (std::max)(rel, e / std::fabs(ref));
    }
};

// Rows [r0, r0 + rows) of a tensor through the three device paths against the CPU dequantizer; prints a line,
// returns ok. `host` holds the whole tensor from row 0.
bool check(int type, const char* name, const uint8_t* host, int64_t r0, int64_t rows, int64_t cols, int be, int bb) {
    const int64_t row_bytes = cols / be * bb, all = r0 + rows;
    void* d_blocks = nullptr;
    uint16_t* d_16 = nullptr;
    float* d_f = nullptr;
    uint16_t* d_h = nullptr;
    cudaMalloc(&d_blocks, (size_t) (all * row_bytes));
    cudaMalloc(&d_f, (size_t) (rows * cols) * 4);
    cudaMalloc(&d_h, (size_t) (rows * cols) * 2);
    cudaMalloc(&d_16, (size_t) (rows * cols) * 2);
    cudaMemcpy(d_blocks, host, (size_t) (all * row_bytes), cudaMemcpyHostToDevice);
    basalt::kernels::dequant_f32(type, d_blocks, r0, rows, cols, d_f, nullptr);
    basalt::kernels::dequant_bf16(type, d_blocks, r0, rows, cols, d_h, nullptr);
    basalt::kernels::dequant_f16(type, d_blocks, r0, rows, cols, d_16, nullptr);
    std::vector<float> gf((size_t) (rows * cols));
    std::vector<uint16_t> gh((size_t) (rows * cols)), g16((size_t) (rows * cols));
    cudaMemcpy(gf.data(), d_f, gf.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gh.data(), d_h, gh.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(g16.data(), d_16, g16.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_blocks);
    cudaFree(d_f);
    cudaFree(d_h);
    cudaFree(d_16);
    std::vector<float> ref((size_t) (rows * cols));
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < cols / be; ++b)
            cpu_block(type, host + (r0 + r) * row_bytes + b * bb, ref.data() + r * cols + b * be);
    int64_t bad_f = 0, bad_h = 0, bad_16 = 0;
    Diff df, dh, d16;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double rv = ref[i];
        const double e = std::fabs((double) gf[i] - rv);
        if (e > 1e-6 * std::fabs(rv) + 1e-30) ++bad_f;
        df.add(gf[i], rv, 0x1p-126);
        const double hv = bf16_to_f32(gh[i]);
        if (std::fabs(hv - rv) > std::ldexp(std::fabs(rv), -8) + 1e-30) ++bad_h;
        dh.add(hv, rv, 0x1p-126);
        if (std::fabs(rv) <= 65504.0) {
            const double v16 = f16_to_f32(g16[i]);
            if (std::fabs(v16 - rv) > std::ldexp(std::fabs(rv), -11) + std::ldexp(1.0, -25)) ++bad_16;
            d16.add(v16, rv, 0x1p-14);
        }
    }
    const bool ok = bad_f == 0 && bad_h == 0 && bad_16 == 0;
    std::printf("type %2d  %-40s rows %lld+%lld x %lld:\n"
                "    f32  %-4s %lld off, max abs %.3e, max rel %.3e\n"
                "    bf16 %-4s %lld off, max abs %.3e, max rel %.3e\n"
                "    f16  %-4s %lld off, max abs %.3e, max rel %.3e\n",
                type, name, (long long) r0, (long long) rows, (long long) cols, bad_f ? "FAIL" : "ok",
                (long long) bad_f, df.abs, df.rel, bad_h ? "FAIL" : "ok", (long long) bad_h, dh.abs, dh.rel,
                bad_16 ? "FAIL" : "ok", (long long) bad_16, d16.abs, d16.rel);
    return ok;
}

// Random valid blocks of type 8 (Q8_0) or 46 (MXFP8): finite scales, no NaN codes.
std::vector<uint8_t> random_blocks(int type, int64_t rows, int64_t cols, std::mt19937& rng) {
    const int be = type == 46 ? 128 : 32, bb = type == 46 ? 132 : 34;
    std::vector<uint8_t> v((size_t) (rows * cols / be * bb));
    std::uniform_int_distribution<int> byte(0, 255), sc(110, 130);
    for (size_t o = 0; o < v.size(); o += (size_t) bb) {
        uint8_t* b = v.data() + o;
        if (type == 46) {
            for (int s = 0; s < 4; ++s) b[s] = (uint8_t) sc(rng);
            for (int j = 0; j < 128; ++j) {
                const uint8_t c = (uint8_t) byte(rng);
                b[4 + j] = (c & 0x7F) == 0x7F ? (uint8_t) (c ^ 1) : c;
            }
        } else {
            const __half d = __float2half(std::ldexp(1.0f + (float) byte(rng) / 256.0f, -10));
            std::memcpy(b, &d, 2);
            for (int j = 0; j < 32; ++j) b[2 + j] = (uint8_t) byte(rng);
        }
    }
    return v;
}

// dequant_f16 and dequant_bf16 of type 46 next to Q8_0 at two dense shapes; a markdown table on stdout.
int bench() {
    struct Shape { int64_t n, k; };
    const Shape shapes[] = {{8192, 2048}, {2048, 4096}};
    const int warmup = 3, reps = 20;
    std::mt19937 rng(46);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    std::printf("| type | N x K | path | us per call | GB/s |\n|---|---|---|---:|---:|\n");
    for (const Shape& s : shapes)
        for (int type : {8, 46}) {
            const std::vector<uint8_t> host = random_blocks(type, s.n, s.k, rng);
            void* d_blocks = nullptr;
            uint16_t* d_out = nullptr;
            cudaMalloc(&d_blocks, host.size());
            cudaMalloc(&d_out, (size_t) (s.n * s.k) * 2);
            cudaMemcpy(d_blocks, host.data(), host.size(), cudaMemcpyHostToDevice);
            for (int path = 0; path < 2; ++path) {
                auto run = [&] {
                    if (path == 0) basalt::kernels::dequant_f16(type, d_blocks, 0, s.n, s.k, d_out, nullptr);
                    else basalt::kernels::dequant_bf16(type, d_blocks, 0, s.n, s.k, d_out, nullptr);
                };
                for (int i = 0; i < warmup; ++i) run();
                cudaEventRecord(t0);
                for (int i = 0; i < reps; ++i) run();
                cudaEventRecord(t1);
                cudaEventSynchronize(t1);
                float ms = 0;
                cudaEventElapsedTime(&ms, t0, t1);
                const double us = 1e3 * ms / reps;
                const double bytes = (double) host.size() + 2.0 * (double) (s.n * s.k);
                std::printf("| %s | %lld x %lld | %s | %.1f | %.0f |\n", type == 46 ? "MXFP8 (46)" : "Q8_0 (8)",
                            (long long) s.n, (long long) s.k, path == 0 ? "dequant_f16" : "dequant_bf16", us,
                            bytes / (us * 1e3));
            }
            cudaFree(d_blocks);
            cudaFree(d_out);
        }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dequant_bf16_test: %s\n", cudaGetErrorString(e));
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: dequant_bf16_test SHARD.gguf [SHARD2.gguf] | --mxfp8 [--bench]\n");
        return 2;
    }
    if (std::string(argv[1]) == "--mxfp8") {
        int n_dev = 0;
        if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
            std::printf("dequant_bf16_test: no CUDA device, skipped\n");
            return 77;
        }
        if (argc > 2 && std::string(argv[2]) == "--bench") return bench();
        // row e: every scale byte e (0 as 2^-127, 0xFF as 0) over the 256 codes, two blocks a row; the two NaN codes
        // (0x7F, 0xFF) are written as 0 (the converter refuses them)
        const int64_t rows = 256, cols = 256;
        std::vector<uint8_t> blocks((size_t) rows * 2 * 132);
        for (int64_t r = 0; r < rows; ++r)
            for (int b = 0; b < 2; ++b) {
                uint8_t* blk = blocks.data() + (size_t) (r * 2 + b) * 132;
                for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) r;
                for (int j = 0; j < 128; ++j) {
                    const uint8_t c = (uint8_t) (b * 128 + j);
                    blk[4 + j] = (c & 0x7F) == 0x7F ? 0 : c;
                }
            }
        bool ok = check(46, "every code x every scale byte", blocks.data(), 0, rows, cols, 128, 132);
        ok = check(46, "the same from row offset 1", blocks.data(), 1, rows - 1, cols, 128, 132) && ok;
        std::printf("dequant_bf16_test: MXFP8 %s\n", ok ? "OK" : "FAILED");
        return ok ? 0 : 1;
    }
    std::map<int, bool> done;
    int fails = 0, checked = 0;
    for (int a = 1; a < argc; ++a) {
        basalt::GgufFile gguf(argv[a]);
        for (const auto& t : gguf.tensors()) {
            const int type = (int) t.type;
            if (done.count(type) || !basalt::kernels::dequant_bf16_supported(type) || t.shape.size() != 2) continue;
            int be = 0, bb = 0;
            if (!basalt::block_geometry(t.type, be, bb)) continue;
            const int64_t cols = (int64_t) t.shape[0];
            const int64_t rows = (std::min<int64_t>)(4, (int64_t) t.shape[1]);
            ++checked;
            done[type] = true;
            if (!check(type, t.name.c_str(), (const uint8_t*) gguf.tensor_data(t), 0, rows, cols, be, bb)) ++fails;
        }
    }
    std::printf("dequant_bf16_test: %d types checked, %s\n", checked, fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
