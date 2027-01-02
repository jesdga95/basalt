// Synthetic checks of the engine's NVFP4 paths: plane extraction (full and sliced), row decode, f16 dequant and the
// q8_1 GEMV, each against a host reference computed straight from the plane bytes per include/basalt/kernels/
// nvfp4_planes.hpp. No model, no pack: random codes and scales in the pack's layout.
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint32_t g_seed = 12345;
uint32_t rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}

const int kE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float ue4m3_ref(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 0) return (float) m * 0.001953125f;
    return std::ldexp(1.0f + (float) m * 0.125f, e - 7);
}

size_t scale_index_ref(int64_t row, int64_t group, int64_t K) {
    return ((row / 128) * (K / 64) + group / 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3);
}

// The pack's plane bytes for a rows x K matrix: codes row-major, then the UE4M3 scales in their tiles.
std::vector<uint8_t> make_planes(int rows, int K) {
    std::vector<uint8_t> planes((size_t) rows * K / 2 + (size_t) rows * K / 16);
    for (auto& b : planes) b = (uint8_t) rnd();
    return planes;
}

float ref_value(const std::vector<uint8_t>& planes, int rows, int K, int r, int c, float S) {
    const uint8_t byte = planes[(size_t) r * (K / 2) + c / 2];
    const int nib = (c % 2 == 0) ? (byte & 0xF) : (byte >> 4);
    const uint8_t sb = planes[(size_t) rows * K / 2 + scale_index_ref(r, c / 16, K)];
    return (float) kE2M1[nib] * ue4m3_ref(sb) * 0.5f * S;  // the stored scale carries the half
}

int g_fail = 0, g_checked = 0;
void check_close(const char* what, double got, double want, double tol) {
    ++g_checked;
    const double err = std::fabs(got - want);
    if (err > tol * std::max(1.0, std::fabs(want)) && err > 1e-6) {
        printf("FAIL %s: got %.9g want %.9g\n", what, got, want);
        ++g_fail;
    }
}

// One activation row quantized as k_quantize does: per 32 values d = amax/127, round(x/d), ds = half2(d, sum).
void quant_row(const float* x, int ncols, uint8_t* out) {
    for (int b = 0; b < ncols / 32; ++b) {
        uint8_t* blk = out + (size_t) b * 36;
        float amax = 0.f, sum = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f;
        const __half hd = __float2half(d);
        std::memcpy(blk, &hd, 2);
        const __half hs = __float2half(sum);  // unused by the dot kernels, kept faithful anyway
        std::memcpy(blk + 2, &hs, 2);
        for (int j = 0; j < 32; ++j) {
            const float xi = x[b * 32 + j];
            blk[4 + j] = (int8_t)(d == 0.f ? 0 : std::lrintf(xi / d));
        }
    }
}

void run_case(const char* name, int rows_total, int K, int row0, int rows_loc, int col0, int cols_loc) {
    if (rows_total % 128 || K % 64 || cols_loc % 64 || rows_loc <= 0 || cols_loc <= 0) return;
    const std::vector<uint8_t> planes = make_planes(rows_total, K);
    const float S = 0.0123f * (float)(1 + (rnd() & 7));
    gl::NVF4 w;
    gl::nvf4_load(planes.data(), rows_total, K, row0, col0, rows_loc, cols_loc, S, w, 0);

    // Row decode against the reference at the global positions. rowids index the slice's own rows.
    {
        std::vector<int> ids(rows_loc);
        for (int r = 0; r < rows_loc; ++r) ids[r] = r;
        std::vector<float> host_out((size_t) rows_loc * cols_loc);
        int* d_ids = nullptr;
        float* d_out = nullptr;
        cudaMalloc((void**)&d_ids, ids.size() * sizeof(int));
        cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice);
        cudaMalloc((void**)&d_out, host_out.size() * sizeof(float));
        gl::nvf4_rows(w, cols_loc, d_ids, rows_loc, d_out, 0);
        cudaMemcpy(host_out.data(), d_out, host_out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_ids);
        cudaFree(d_out);
        for (int r = 0; r < rows_loc; ++r)
            for (int c = 0; c < cols_loc; ++c)
                check_close((std::string(name) + "/rows").c_str(), host_out[(size_t) r * cols_loc + c],
                            ref_value(planes, rows_total, K, row0 + r, col0 + c, S), 1e-4);
    }
    // f16 dequant of the slice.
    {
        std::vector<__half> host_out((size_t) rows_loc * cols_loc);
        __half* d_dst = nullptr;
        cudaMalloc((void**)&d_dst, host_out.size() * sizeof(__half));
        gl::dequant_nvf4_f16(w, rows_loc, cols_loc, d_dst, 0);
        cudaMemcpy(host_out.data(), d_dst, host_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
        cudaFree(d_dst);
        for (int r = 0; r < rows_loc; ++r)
            for (int c = 0; c < cols_loc; ++c)
                check_close((std::string(name) + "/f16").c_str(), (float)host_out[(size_t) r * cols_loc + c],
                            ref_value(planes, rows_total, K, row0 + r, col0 + c, S), 2e-3);
    }
    // GEMV at a few window widths against quantized activations.
    const int nb = cols_loc / 32;
    for (int T = 1; T <= 16; ++T) {
        std::vector<float> x((size_t) T * cols_loc);
        for (auto& v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
        std::vector<uint8_t> q((size_t) T * nb * 36);
        for (int t = 0; t < T; ++t) quant_row(x.data() + (size_t) t * cols_loc, cols_loc, q.data() + (size_t) t * nb * 36);
        std::vector<float> out((size_t) T * rows_loc, -1e30f);
        gl::nvf4_gemv(w, rows_loc, cols_loc, q.data(), out.data(), rows_loc, T, 0);
        cudaDeviceSynchronize();  // the kernel writes straight into this host buffer; let it finish before reading
        for (int t = 0; t < T; ++t) {
            // reference: exact weights times the quantized activations the kernel sees
            std::vector<double> acc(rows_loc, 0.0);
            for (int r = 0; r < rows_loc; ++r) {
                double s = 0;
                for (int c = 0; c < cols_loc; ++c) {
                    const int b = c / 32, j = c % 32;
                    const uint8_t* blk = q.data() + ((size_t) t * nb + b) * 36;
                    __half hd;
                    std::memcpy(&hd, blk, 2);
                    s += (double)ref_value(planes, rows_total, K, row0 + r, col0 + c, S)
                       * (double)((int8_t)blk[4 + j]) * (double)__half2float(hd);
                }
                acc[r] = s;
            }
            for (int r = 0; r < rows_loc; ++r) {
                const double want = acc[r], got = out[(size_t) t * rows_loc + r];
                ++g_checked;
                if (std::fabs(got - want) > 1e-3 * std::max(1.0, std::fabs(want)) && std::fabs(got - want) > 1e-6) {
                    printf("FAIL %s gemvT%d: row %d got %.9g want %.9g\n", name, T, r, got, want);
                    ++g_fail;
                }
            }
        }
    }
    cudaDeviceSynchronize();
    printf("%s: done (%d rows x %d cols at +%d,%d)\n", name, rows_loc, cols_loc, row0, col0);
}

}  // namespace

int main() {
    cudaSetDevice(0);
    run_case("full", 256, 128, 0, 256, 0, 128);
    run_case("row-split", 256, 128, 128, 64, 0, 128);
    run_case("col-split", 256, 128, 0, 256, 64, 64);
    run_case("both", 384, 192, 128, 128, 64, 64);
    run_case("odd-rows", 128, 64, 0, 128, 0, 64);
    // Real decode sizes: >= 8192 rows take the multi-row-per-warp (R=2/4) kernel paths.
    run_case("big-T1", 16384, 128, 0, 16384, 0, 128);
    run_case("big-slice", 16384, 6656, 8192, 2048, 2048, 2048);
    printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "PASS", g_checked, g_fail);
    return g_fail ? 1 : 0;
}