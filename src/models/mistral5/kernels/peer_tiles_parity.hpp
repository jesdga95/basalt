// src/models/mistral5/kernels/peer_tiles_parity.hpp - exercise both sides locally, independently of peer access.
#pragma once

#include "basalt/kernels/native_mmvq.hpp"
#include "kernel_test.hpp"
#include "peer_tiles.hpp"

namespace basalt::models::mistral5::kernel_test {

// Use dyadic scales so preserving the row order and values can be checked against exact FP64 sums.
// Every row has independent nonzero positions in all 96 scale groups.
inline void test_peer_product(void (*expect)(bool, const char*)) {
    constexpr int k = 3072, n = 18432, take = 4608, stride = k / 128 * 132, qb = k / 32 * 36;
    int device;
    asym::check(cudaGetDevice(&device), "projection test device");
    int coop = 0;
    asym::check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, device), "projection test capability");
    if (!coop) return;
    Rng rng(303);
    std::vector<uint8_t> w(n * stride), tile(take * stride);
    std::vector<float> x(4 * k);
    std::vector<double> cpu(4 * n);
    for (auto& f : x) f = (rng.next() & 1) ? 127.f : -127.f;
    for (int i = 0; i < n; ++i) {
        for (int u = 0; u < k / 32; ++u) {
            uint8_t* b = w.data() + i * stride + 132 * (u / 4);
            const int c = rng.next() % 32, e = (int) (rng.next() % 3) - 1;
            const bool minus = (rng.next() & 1) != 0;
            b[u % 4] = (uint8_t) (127 + e);
            b[4 + (u % 4) * 32 + c] = minus ? 0xb8 : 0x38;
            for (int r = 0; r < 4; ++r)
                cpu[r * n + i] += std::ldexp(minus ? -1.0 : 1.0, e) * x[r * k + u * 32 + c];
            if (i < n - take) continue;
            uint8_t* dst = tile.data() + ((i - (n - take)) / 16) * 16 * stride;
            const int row = i % 16;
            dst[k * 16 + u * 16 + 2 * (row % 8) + row / 8] = b[u % 4];
            dst[u * 512 + 64 * (row % 8) + 16 * (c % 16 / 4) + 8 * (row / 8) + 4 * (c / 16) + c % 4] =
                b[4 + (u % 4) * 32 + c];
        }
    }
    auto *weights = dev(w), *suffix = dev(tile);
    auto *src = dev(x), *ref = zeros<float>(4 * n), *y = zeros<float>(4 * n), *far = zeros<float>(4 * take);
    auto *q = zeros<uint8_t>(4 * qb), *copy = zeros<uint8_t>(4 * qb);
    cudaStream_t stream{};
    asym::check(cudaStreamCreate(&stream), "projection test stream");
    kernels::native_quantize_q8_1(src, q, k, 4, stream);
    for (int rows = 1; rows <= 4; ++rows) {
        auto full = [&] { kernels::native_mxfp8_mmvq(weights, q, ref, k, n, rows, stream); };
        full();
        ck("full projection");
        const auto all = host(ref, rows * n);
        for (int cut : {2048, 2560, 3072, 3584, 4096, take}) {
            auto near_call = [&] { asym::four_grid(weights, q, y, n - cut, n, rows, stream); };
            auto far_call = [&] { asym::helper_grid(q, copy, suffix + (take - cut) * stride, far, cut, rows, stream); };
            near_call();
            far_call();
            ck("split projection");
            auto joined = host(y, rows * n);
            auto tail = host(far, rows * cut);
            for (int r = 0; r < rows; ++r)
                std::copy_n(tail.data() + r * cut, cut, joined.data() + (r + 1) * n - cut);
            expect(std::memcmp(joined.data(), all.data(), all.size() * sizeof(float)) == 0, "peer product vs full");
            std::vector<double> want(cpu.begin(), cpu.begin() + rows * n);
            expect(rel_err(joined, want, 1e-2) == 0., "peer product vs FP64");
            if (cut == take) {
                report_error("peer product", joined, want);
                const double base = time_us(full), a = time_us(near_call), b = time_us(far_call);
                std::printf("bench projection T%d full %.3f us, main %.3f us, helper %.3f us, %.1f/%.1f logical GB/s\n",
                            rows, base, a, b, (n - cut) * stride / (a * 1000.), cut * stride / (b * 1000.));
            }
        }
    }
    cudaStreamDestroy(stream);
    for (auto* p : {weights, suffix, q, copy}) cudaFree(p);
    for (auto* p : {src, ref, y, far}) cudaFree(p);
}

inline void test_peer_tiles(void (*expect)(bool, const char*)) {
    constexpr int width = 3072, hidden = 12288;
    constexpr size_t matrix = (size_t) width * hidden / 128 * 132;
    constexpr size_t qb = width / 32 * 36;
    // One signed unit weight in each row. Random columns exercise both halves of
    // every output pair. Exact Q8 inputs make the independent reference simple.
    Rng rng(98);
    std::vector<uint8_t> up(matrix), down(matrix), tiny(matrix / 4);
    std::vector<int> input(hidden), output(width), sign(hidden), direction(width);
    const auto init = [&](std::vector<uint8_t>& w, int cols, std::vector<int>& idx, std::vector<int>& sg) {
        for (size_t j = 0; j < w.size(); j += 132) std::memset(w.data() + j, 127, 4);
        for (size_t i = 0; i < idx.size(); ++i) {
            const int c = idx[i] = (int) (rng.next() % cols);
            sg[i] = (rng.next() & 1) ? 1 : -1;
            w[(i * (cols / 128) + c / 128) * 132 + 4 + c % 128] = sg[i] > 0 ? 0x38 : 0xb8;
        }
    };
    init(up, width, input, sign);
    init(down, hidden, output, direction);
    auto* a = dev(up);
    auto* b = dev(down);
    auto* scratch = zeros<uint8_t>(matrix + 64);
    bool paired = false;
    expect(kernels::native_mxfp8_pairs(b, hidden, scratch, matrix + 64, paired) && paired, "paired down layout");
    cudaFree(scratch);
    asym::compact_up(up.data(), tiny.data());
    auto* small_a = dev(tiny);
    down = host(b, matrix);
    asym::compact_down(down.data(), tiny.data());
    auto* small_b = dev(tiny);
    std::vector<float> x(4 * width);
    for (auto& f : x) f = (rng.next() & 1) ? 127.f : -127.f;
    float* src = dev(x);
    uint8_t *q = zeros<uint8_t>(4 * qb), *work = zeros<uint8_t>(16 * qb), *work2 = zeros<uint8_t>(4 * qb);
    float *ref = zeros<float>(4 * width), *y = zeros<float>(4 * width), *odd = zeros<float>(4 * width);
    float* far = zeros<float>(4 * width);
    cudaStream_t stream{};
    expect(cudaStreamCreate(&stream) == cudaSuccess, "create MLP test stream");
    kernels::native_quantize_q8_1(src, q, width, 4, stream);
    for (int rows = 1; rows <= 4; ++rows) {
        auto full = [&] {
            kernels::native_mxfp8_mmvq_relu2_q8_1(a, q, work, width, hidden, rows, 1.f, stream);
            kernels::native_mxfp8_paired_mmvq(b, work, ref, hidden, rows, stream);
        };
        auto near_call = [&] { asym::branch_near(a, b, q, work, y, odd, rows, 1.f, stream); };
        auto far_call = [&] { asym::branch_far(small_a, small_b, q, work2, far, rows, 1.f, stream); };
        full();
        near_call();
        far_call();
        asym::branch_finish(y, odd, far, rows, stream);
        ck("split MLP");
        const auto got = host(y, rows * width), base = host(ref, rows * width);
        expect(std::memcmp(got.data(), base.data(), got.size() * sizeof(float)) == 0, "MLP split bits vs paired product");
        std::vector<double> cpu(rows * width);
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < width; ++j) {
                const int h = output[j];
                // tanh(127) rounds to 1. The nearest half to 1/127 is 129/16384.
                const bool on = sign[h] * x[r * width + input[h]] > 0;
                cpu[r * width + j] = on ? direction[j] * 127. * (129. / 16384.) : 0.;
            }
        }
        report_error("split MLP", got, cpu);
        expect(rel_err(got, cpu, 1e-2) == 0., "MLP split vs exact sparse reference");
        const double whole = time_us(full), near_us = time_us(near_call), far_us = time_us(far_call);
        std::printf("bench split MLP T%d paired %.3f us, main %.3f us, helper %.3f us, %.1f/%.1f effective GB/s (logical weights)\n",
                    rows, whole, near_us, far_us, 1.5 * matrix / (near_us * 1000.), 0.5 * matrix / (far_us * 1000.));
    }
    cudaStreamDestroy(stream);
    for (auto* p : {a, b, small_a, small_b, q, work, work2}) cudaFree(p);
    for (auto* p : {src, ref, y, odd, far}) cudaFree(p);
}
}  // namespace basalt::models::mistral5::kernel_test
