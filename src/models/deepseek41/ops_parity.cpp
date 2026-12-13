// src/models/deepseek41/ops_parity.cpp - the layer loop's copy kernels across the bus: copy_rows (the routed experts'
// rows to mapped host memory and back) and copy_words (their ids), against the source bytes, with nothing written past
// the end, at the decode geometry (5120-wide rows, windows of 1 to 8 rows, 6 ids per row) and short counts. Prints
// microbench lines.
#include "basalt/kernels/elementwise.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace {

constexpr int kN = 5120, kMaxT = 8, kMaxWords = 64;

template <class T>
T* mapped(size_t n, T** dev) {
    T* h = nullptr;
    check(cudaHostAlloc((void**) &h, n * sizeof(T), cudaHostAllocPortable | cudaHostAllocMapped), "cudaHostAlloc");
    check(cudaHostGetDevicePointer((void**) dev, h, 0), "cudaHostGetDevicePointer");
    return h;
}

}  // namespace

int main() {
    dstest::Verdict v;
    cudaStream_t st;
    check(cudaStreamCreate(&st), "stream");
    float* dxh = nullptr;
    float* xh = mapped<float>((size_t) kMaxT * kN, &dxh);
    int32_t* dwh = nullptr;
    int32_t* wh = mapped<int32_t>(kMaxWords, &dwh);

    for (int T : {1, 2, 3, 5, 8}) {
        const std::vector<float> x = dstest::randn((size_t) T * kN, 7 + T);
        Dev<float> dx(x), back((size_t) kMaxT * kN);
        std::fill(xh, xh + (size_t) kMaxT * kN, -1.f);
        copy_rows(dx.p, dxh, T * kN, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(xh, x.data(), x.size() * sizeof(float)) == 0;
        const bool tail = std::all_of(xh + (size_t) T * kN, xh + (size_t) kMaxT * kN, [](float f) { return f == -1.f; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(float), st), "memset");
        copy_rows(dxh, back.p, T * kN, st);
        const std::vector<float> b = back.down();
        const bool same_back = std::memcmp(b.data(), x.data(), x.size() * sizeof(float)) == 0;
        std::printf("copy_rows T=%d: to host %s, past the end %s, back %s\n", T, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_rows moves the rows' bytes and nothing else");
    }

    std::mt19937 g(11);
    for (int n : {1, 3, 5, 6, 18, 30, 48}) {
        std::vector<int32_t> w((size_t) n);
        for (int32_t& e : w) e = (int32_t) (g() & 0x7fffffff);
        Dev<int32_t> dw(w), back(kMaxWords);
        std::fill(wh, wh + kMaxWords, -1);
        copy_words(dw.p, dwh, n, st);
        check(cudaStreamSynchronize(st), "sync");
        const bool same = std::memcmp(wh, w.data(), w.size() * sizeof(int32_t)) == 0;
        const bool tail = std::all_of(wh + n, wh + kMaxWords, [](int32_t e) { return e == -1; });
        check(cudaMemsetAsync(back.p, 0, back.n * sizeof(int32_t), st), "memset");
        copy_words(dwh, back.p, n, st);
        const std::vector<int32_t> b = back.down();
        const bool same_back = std::memcmp(b.data(), w.data(), w.size() * sizeof(int32_t)) == 0 &&
                               std::all_of(b.begin() + n, b.end(), [](int32_t e) { return e == 0; });
        std::printf("copy_words %3d: to host %s, past the end %s, back %s\n", n, same ? "same" : "DIFFER",
                    tail ? "untouched" : "WRITTEN", same_back ? "same" : "DIFFER");
        v.expect(same && tail && same_back, "copy_words moves the words and nothing else");
    }

    Dev<float> dx((size_t) kMaxT * kN);
    for (int T : {1, 3}) {
        char name[64];
        std::snprintf(name, sizeof name, "copy_rows T=%d to host", T);
        dstest::bench_line(name, dstest::bench_stream_us([&](void* s) { copy_rows(dx.p, dxh, T * kN, s); }),
                           (double) T * kN * 4);
    }
    Dev<int32_t> dw(kMaxWords);
    dstest::bench_line("copy_words 18 to host", dstest::bench_stream_us([&](void* s) { copy_words(dw.p, dwh, 18, s); }),
                       18.0 * 4);

    // weighted_sum_row_ptrs and weighted_sum_window: float4 aligned + unaligned fallback vs exact host fmaf sum.
    for (int width : {kN, kN - 1}) {
        constexpr int kRows = 8, kWinT = 5;
        const std::vector<float> rows = dstest::randn((size_t) kWinT * kRows * width, 41 + width);
        const std::vector<float> weights = dstest::randn((size_t) kWinT * kRows, 53 + width);
        const std::vector<float> add = dstest::randn((size_t) kWinT * width, 67 + width);
        Dev<float> d_rows(rows), d_w(weights), d_add(add), d_out((size_t) kWinT * width);

        RowPtrs rp{};
        for (int k = 0; k < kRows; ++k) rp.p[k] = d_rows.p + (size_t) k * width;
        weighted_sum_row_ptrs(rp, d_w.p, kRows, width, d_out.p, st, d_add.p);
        check(cudaStreamSynchronize(st), "wsum_ptrs");
        std::vector<float> got1 = d_out.down();
        std::vector<float> ref1((size_t) width, 0.f);
        for (int i = 0; i < width; ++i) {
            float s = 0.f;
            for (int k = 0; k < kRows; ++k) s = std::fmaf(weights[(size_t) k], rows[(size_t) k * width + i], s);
            ref1[(size_t) i] = s + add[(size_t) i];
        }
        bool ok1 = true;
        for (int i = 0; i < width; ++i)
            if (std::fabs(got1[(size_t) i] - ref1[(size_t) i]) > 1e-5f) ok1 = false;
        v.expect(ok1, "weighted_sum_row_ptrs matches host reference");

        WindowRowPtrs wrp{};
        for (int r = 0; r < kWinT * kRows; ++r) wrp.p[r] = d_rows.p + (size_t) r * width;
        weighted_sum_window(wrp, d_w.p, kWinT, kRows, width, d_out.p, st, d_add.p);
        check(cudaStreamSynchronize(st), "wsum_window");
        std::vector<float> gotw = d_out.down();
        bool okw = true;
        for (int t = 0; t < kWinT; ++t) {
            for (int i = 0; i < width; ++i) {
                float s = 0.f;
                for (int k = 0; k < kRows; ++k)
                    s = std::fmaf(weights[(size_t) (t * kRows + k)], rows[(size_t) (t * kRows + k) * width + i], s);
                if (std::fabs(gotw[(size_t) t * width + i] - (s + add[(size_t) t * width + i])) > 1e-5f) okw = false;
            }
        }
        std::printf("weighted_sum width=%d: ptrs=%s window=%s\n", width, ok1 ? "ok" : "FAIL", okw ? "ok" : "FAIL");
        v.expect(okw, "weighted_sum_window matches host reference");
    }

    // put_words_u32: small (<= 256) and wide (> 256) kernel-parameter uploads.
    for (int nw : {1, 159, 256, 400, 1500}) {
        std::vector<uint32_t> src((size_t) nw);
        for (int i = 0; i < nw; ++i) src[(size_t) i] = (uint32_t) (0x9e3779b9u * (uint32_t) (i + 1) ^ (uint32_t) nw);
        Dev<uint32_t> dst((size_t) nw);
        basalt::kernels::put_words_u32(src.data(), dst.p, nw, st);
        check(cudaStreamSynchronize(st), "put_words_u32");
        const std::vector<uint32_t> got = dst.down();
        const bool ok = std::memcmp(got.data(), src.data(), src.size() * sizeof(uint32_t)) == 0;
        std::printf("put_words_u32 %4d: %s\n", nw, ok ? "ok" : "FAIL");
        v.expect(ok, "put_words_u32 uploads exact words");
    }

    cudaFreeHost(xh);
    cudaFreeHost(wh);
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
