// src/models/deepseek41/proj_edit_parity.cu - the projection edit's kernel against the double-precision host
// reference (proj_edit_apply_cpu) over the row counts, ranks and scales the edit runs at, on an orthonormal basis
// as a real edit carries: the kernel's float accumulation stays within 1e-5 of the reference, and a 0 scale is a
// bit-exact no-op. No device: exit 77 (the test skips).
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/proj_edit.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

/// `rank` orthonormal directions over `n` dims (one re-orthogonalization pass, as the edit's Q carries): the rows
/// of a random matrix, Gram-Schmidt'd against each other.
std::vector<float> orthonormal_basis(int rank, int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> b((size_t) rank * (size_t) n);
    for (float& v : b) v = nd(rng);
    for (int pass = 0; pass < 2; ++pass)
        for (int k = 0; k < rank; ++k) {
            float* row = b.data() + (size_t) k * (size_t) n;
            for (int j = 0; j < k; ++j) {
                const float* prev = b.data() + (size_t) j * (size_t) n;
                double dot = 0.0;
                for (int d = 0; d < n; ++d) dot += (double) row[d] * (double) prev[d];
                for (int d = 0; d < n; ++d) row[d] -= (float) dot * prev[d];
            }
            double norm = 0.0;
            for (int d = 0; d < n; ++d) norm += (double) row[d] * (double) row[d];
            norm = std::sqrt(norm);
            for (int d = 0; d < n; ++d) row[d] = (float) ((double) row[d] / norm);
        }
    return b;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) return 77;
    dstest::Verdict v;
    cudaStream_t st;
    dstest::check(cudaStreamCreate(&st), "stream");
    std::mt19937 rng(41);
    std::normal_distribution<float> nd(0.f, 1.f);

    constexpr int kEmbd = 5120;
    const int rows_list[] = {1, 6, 37};
    const int rank_list[] = {1, 2, 8};
    const float scale_list[] = {0.0f, 1.0f, 1.9288542f};
    for (int rank : rank_list) {
        const std::vector<float> basis = orthonormal_basis(rank, kEmbd, 7 + (uint32_t) rank);
        const dstest::Dev<float> db(basis);
        for (int rows : rows_list) {
            for (float scale : scale_list) {
                std::vector<float> y((size_t) rows * (size_t) kEmbd);
                for (float& x : y) x = nd(rng);
                std::vector<float> ref = y;
                proj_edit_apply_cpu(ref.data(), basis.data(), rows, kEmbd, rank, scale);
                const dstest::Dev<float> dy(y);
                proj_edit_apply(dy.p, db.p, rows, kEmbd, rank, scale, st);
                dstest::check(cudaStreamSynchronize(st), "sync");
                dstest::check(cudaGetLastError(), "launch");
                const std::vector<float> got = dy.down();
                if (scale == 0.0f) {   // a 0 scale never launches: the rows stay bit for bit
                    v.expect(got == y, "scale 0 is a bit-exact no-op");
                    continue;
                }
                double max_abs = 0.0, max_rel = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double err = std::fabs((double) got[i] - (double) ref[i]);
                    max_abs = std::fmax(max_abs, err);
                    const double denom = std::fmax(std::fabs((double) ref[i]), 1e-6);
                    max_rel = std::fmax(max_rel, err / denom);
                }
                v.expect(max_abs < 1e-5, "the kernel stays within 1e-5 of the double reference");
                std::printf("rows %2d rank %d scale %.7g: max abs err %.3g  max rel err %.3g\n",
                            rows, rank, (double) scale, max_abs, max_rel);
            }
        }
        // a row's output must not depend on the window width or the row's place in it: each row run alone gives the
        // rows it gives inside a wide window, bit for bit (one block per row, no width-dependent state)
        for (float scale : {1.0f, 1.9288542f}) {
            std::vector<float> y((size_t) 37 * kEmbd);
            for (float& x : y) x = nd(rng);
            const dstest::Dev<float> dy(y);
            proj_edit_apply(dy.p, db.p, 37, kEmbd, rank, scale, st);
            dstest::check(cudaStreamSynchronize(st), "sync");
            dstest::check(cudaGetLastError(), "launch");
            const std::vector<float> got = dy.down();
            for (int pos : {0, 36}) {
                const float* src = y.data() + (size_t) pos * kEmbd;
                const std::vector<float> row1(src, src + kEmbd);
                const dstest::Dev<float> d1(row1);
                proj_edit_apply(d1.p, db.p, 1, kEmbd, rank, scale, st);
                dstest::check(cudaStreamSynchronize(st), "sync");
                dstest::check(cudaGetLastError(), "launch");
                const std::vector<float> got1 = d1.down();
                const std::vector<float> in_wide(got.begin() + (size_t) pos * kEmbd,
                                                 got.begin() + ((size_t) pos + 1) * kEmbd);
                v.expect(got1 == in_wide, "a row's output is the same alone and inside the wide window, bit for bit");
            }
        }
    }
    // microbench: rank 2 over 5120 dims (decode T=1, 6; prefill T=37, 256). Minimum traffic is one read + one write
    // of y (2 * T * n_embd * 4 B) plus one read of Q (rank * n_embd * 4 B).
    {
        constexpr int kBenchRank = 2, kWarm = 50, kIters = 500;
        const std::vector<float> basis = orthonormal_basis(kBenchRank, kEmbd, 99);
        const dstest::Dev<float> db(basis);
        cudaEvent_t ev0, ev1;
        dstest::check(cudaEventCreate(&ev0), "ev0");
        dstest::check(cudaEventCreate(&ev1), "ev1");
        for (int rows : {1, 6, 37, 256}) {
            std::vector<float> y((size_t) rows * kEmbd);
            for (float& x : y) x = nd(rng);
            const dstest::Dev<float> dy(y);
            for (int i = 0; i < kWarm; ++i) proj_edit_apply(dy.p, db.p, rows, kEmbd, kBenchRank, 1.0f, st);
            dstest::check(cudaEventRecord(ev0, st), "rec0");
            for (int i = 0; i < kIters; ++i) proj_edit_apply(dy.p, db.p, rows, kEmbd, kBenchRank, 1.0f, st);
            dstest::check(cudaEventRecord(ev1, st), "rec1");
            dstest::check(cudaEventSynchronize(ev1), "sync");
            float ms = 0.0f;
            dstest::check(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double us = (double) ms * 1e3 / kIters;
            const double bytes = (2.0 * (double) rows + (double) kBenchRank) * (double) kEmbd * 4.0;
            const double gbs = bytes / (us * 1e3);
            std::printf("bench proj_edit rank=%d n=%d T=%-3d  %6.2f us/call  %6.1f GB/s (%.2f MB moved)\n",
                        kBenchRank, kEmbd, rows, us, gbs, bytes / 1e6);
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
    cudaStreamDestroy(st);
    std::printf(v.failures ? "FAILED\n" : "PASS\n");
    return v.failures ? 1 : 0;
}
