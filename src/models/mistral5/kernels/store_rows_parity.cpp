// src/models/mistral5/kernels/store_rows_parity.cpp - a batch window's cache stores (kv_store_rows, idx_prepare_rows) against the
// per-row launches they replace: every row stored bit for bit as its own kv_store and idx_prepare call stores it, in packed caches and
// in caches with a cell stride, and one microbench line of one launch each against a launch a row.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// A batch window's rows into their own sessions' caches (kv_store_rows, idx_prepare_rows): each row stored as its own call of
// kv_store and idx_prepare stores it, bit for bit, in packed caches and in caches with a cell stride; and what one launch of each
// saves against a launch a row.
void test_store_rows(KvFmt fmt, bool strided) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int R = 64, NC = 8, ih = 4, D = kSdsaHeadDim, PC = 64;   // rows, caches (sessions), indexer heads, positions a cache
    const int64_t ld = 2 * D + 32, ld_kw = kIdxDim + ih;
    SdsaCache c;
    c.fmt = fmt;
    c.cs = strided ? 1024 : 0;
    const size_t kvs = (size_t) kv_stride(c), ixs = (size_t) idx_stride(c);
    const size_t kv_bytes = (size_t) NC * PC * kvs, ix_bytes = (size_t) NC * PC * ixs;
    // row r goes to cache r % NC, at a position no other row of that cache has
    std::vector<int32_t> pos(R);
    std::vector<size_t> kv_off(R), ix_off(R);
    for (int r = 0; r < R; ++r) {
        pos[r] = (r / NC) * 7 + (r % NC);
        kv_off[r] = (size_t) (r % NC) * PC * kvs;
        ix_off[r] = (size_t) (r % NC) * PC * ixs;
    }
    auto kv = rnd((size_t) R * ld, -3, 3, 71), kw = rnd((size_t) R * ld_kw, -2, 2, 72), kn = rnd(kIdxDim, 0.5f, 1.5f, 73),
         kb = rnd(kIdxDim, -0.1f, 0.1f, 74), iq = rnd((size_t) R * ih * kIdxDim, -2, 2, 75);
    float *d_kv = dev(kv), *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
    int32_t* d_pos = dev(pos);
    uint8_t *ref_kv = zeros<uint8_t>(kv_bytes), *ref_ix = zeros<uint8_t>(ix_bytes);
    uint8_t *got_kv = zeros<uint8_t>(kv_bytes), *got_ix = zeros<uint8_t>(ix_bytes);
    float *ref_qf = zeros<float>((size_t) R * ih * kIdxDim), *ref_qw = zeros<float>((size_t) R * ih);
    float *got_qf = zeros<float>((size_t) R * ih * kIdxDim), *got_qw = zeros<float>((size_t) R * ih);
    const float hs = 0.125f;
    for (int r = 0; r < R; ++r) {   // the replaced calls: one launch a row, the row's own cache
        SdsaCache one = c;
        one.kv = ref_kv + kv_off[r];
        one.idx = ref_ix + ix_off[r];
        kv_store(d_kv + (size_t) r * ld, d_kv + (size_t) r * ld + D, ld, d_pos + r, 1, one, nullptr);
        idx_prepare(d_iq + (size_t) r * ih * kIdxDim, d_kw + (size_t) r * ld_kw, ld_kw, d_kn, d_kb, 1e-6f, d_pos + r, 1, ih, hs, one,
                    ref_qf + (size_t) r * ih * kIdxDim, ref_qw + (size_t) r * ih, nullptr);
    }
    std::vector<const uint8_t*> tab_kv(R), tab_ix(R);
    for (int r = 0; r < R; ++r) {
        tab_kv[r] = got_kv + kv_off[r];
        tab_ix[r] = got_ix + ix_off[r];
    }
    const uint8_t* const* d_tkv = dev(tab_kv);
    const uint8_t* const* d_tix = dev(tab_ix);
    kv_store_rows(d_kv, d_kv + D, ld, d_pos, R, d_tkv, c, nullptr);
    idx_prepare_rows(d_iq, d_kw, ld_kw, d_kn, d_kb, 1e-6f, d_pos, R, ih, hs, d_tix, c, got_qf, got_qw, nullptr);
    const auto a = host(ref_kv, kv_bytes), b = host(got_kv, kv_bytes), ai = host(ref_ix, ix_bytes), bi = host(got_ix, ix_bytes);
    const auto aq = host(ref_qf, (size_t) R * ih * kIdxDim), bq = host(got_qf, (size_t) R * ih * kIdxDim);
    const auto aw = host(ref_qw, (size_t) R * ih), bw = host(got_qw, (size_t) R * ih);
    const bool same = a == b && ai == bi && std::memcmp(aq.data(), bq.data(), aq.size() * 4) == 0 &&
                      std::memcmp(aw.data(), bw.data(), aw.size() * 4) == 0;
    bool filled = false;   // the reference wrote something: an all-zero match proves nothing
    for (uint8_t x : a) filled = filled || x != 0;
    std::printf("kv_store_rows, idx_prepare_rows %s%s: %d rows into %d caches, bitwise the launches a row: %s\n", tag,
                strided ? " (cell stride)" : "", R, NC, same ? "yes" : "NO");
    expect(same && filled, "kv_store_rows and idx_prepare_rows are bitwise the launches a row");
    if (!strided && fmt == KvFmt::Fp8) {
        const double per_row = time_us([&] {
            for (int r = 0; r < R; ++r) {
                SdsaCache one = c;
                one.kv = ref_kv + kv_off[r];
                one.idx = ref_ix + ix_off[r];
                kv_store(d_kv + (size_t) r * ld, d_kv + (size_t) r * ld + D, ld, d_pos + r, 1, one, nullptr);
                idx_prepare(d_iq + (size_t) r * ih * kIdxDim, d_kw + (size_t) r * ld_kw, ld_kw, d_kn, d_kb, 1e-6f, d_pos + r, 1, ih,
                            hs, one, ref_qf + (size_t) r * ih * kIdxDim, ref_qw + (size_t) r * ih, nullptr);
            }
        });
        const double once = time_us([&] {
            kv_store_rows(d_kv, d_kv + D, ld, d_pos, R, d_tkv, c, nullptr);
            idx_prepare_rows(d_iq, d_kw, ld_kw, d_kn, d_kb, 1e-6f, d_pos, R, ih, hs, d_tix, c, got_qf, got_qw, nullptr);
        });
        std::printf("bench kv_store + idx_prepare of %d rows in %d caches: a launch a row %.1f us, one launch each %.1f us\n", R, NC,
                    per_row, once);
    }
    for (void* q : {(void*) d_kv, (void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_pos, (void*) ref_kv,
                    (void*) ref_ix, (void*) got_kv, (void*) got_ix, (void*) ref_qf, (void*) ref_qw, (void*) got_qf, (void*) got_qw,
                    (void*) d_tkv, (void*) d_tix})
        cudaFree(q);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_store_rows_parity: no GPU\n");
        return 1;
    }
    try {
        test_store_rows(KvFmt::Fp8, false);
        test_store_rows(KvFmt::Fp8, true);
        test_store_rows(KvFmt::Int8, false);
        test_store_rows(KvFmt::Int8, true);
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_store_rows_parity: %d failed\n" : "mistral5_store_rows_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
