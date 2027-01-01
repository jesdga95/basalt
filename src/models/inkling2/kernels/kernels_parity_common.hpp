// src/models/inkling2/kernels/kernels_parity_common.hpp - what the files of the Inkling 2 kernels parity test
// share: the generator every random input is drawn from, the failure count, the copies between host and device,
// the report and timing lines, the KV cache row writers, the doorbell host thread, and the tests that have a file
// of their own.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/clock.hpp"
#include "../cpu_expert_drain.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace inkling2_kernels_parity_detail {

using namespace basalt::models::inkling2;

constexpr int E = kWidth;
inline std::mt19937 rng(23);
inline int failures = 0;

inline std::vector<float> randn(size_t n, float s = 1.f, float mean = 0.f) {
    std::normal_distribution<float> d(mean, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
inline std::vector<float> fixed_values(size_t n, float scale, uint32_t state) {
    std::vector<float> v(n);
    for (float& x : v) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        x = ((float) (state >> 8) * (1.f / 16777216.f) * 2.f - 1.f) * scale;
    }
    return v;
}
// Exact bytes, no slack: a read past the end of a tensor runs into the guard band that
// `compute-sanitizer --tool memcheck --padding 65536` puts after every allocation, and faults there. The slack
// this used to add was as wide as one `uint4` load, so it hid exactly the 16-byte over-reads the guard band is
// there to catch.
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T));
    basalt::core::device_copy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    basalt::core::device_copy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
// Device memory of `n` bytes filled with 0xa5: what a kernel leaves unwritten shows.
inline uint8_t* poisoned(size_t n) {
    uint8_t* p = nullptr;
    cudaMalloc(&p, n);
    cudaMemset(p, 0xa5, n);
    return p;
}
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, n * sizeof(T));
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}

inline void report(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    double max_abs = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    const double rel = max_abs / std::max(max_ref, 1e-30);
    const bool ok = rel <= tol && std::isfinite(max_abs);
    std::printf("%-34s max abs %.3e  max rel %.3e  %s\n", what, max_abs, rel, ok ? "ok" : "FAIL");
    failures += !ok;
}
inline void same_bits(const char* what, const void* a, const void* b, size_t bytes) {
    const bool ok = std::memcmp(a, b, bytes) == 0;
    std::printf("%-34s %s\n", what, ok ? "bitwise" : "FAIL");
    failures += !ok;
}
// An FNV-1a hash of a result's bytes: a change meant to keep the bits keeps it.
inline uint64_t print_hash(const char* what, const std::vector<uint8_t>& b) {
    uint64_t h = 1469598103934665603ull;
    for (uint8_t x : b) h = (h ^ x) * 1099511628211ull;
    std::printf("  %s hash %016llx\n", what, (unsigned long long) h);
    return h;
}
// microseconds a call, averaged over `n` calls after one warm-up
inline double time_us(const std::function<void()>& f, int n = 50) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}
inline double h2d(uint16_t h) {
    __half_raw r;
    r.x = h;
    return (double) __half2float(__half(r));
}
inline uint16_t f2h(float f) { return __half_raw(__float2half(f)).x; }
inline double tanhd(double x) { return std::tanh(x); }
// The cache formats: fp16, E4M3 codes (fp8), INT8 codes with an fp16 scale per 64 channels (int8), NVFP4 E2M1 codes with
// an E4M3 scale per 16 channels (nvfp4).
enum Kv { kF16, kE4M3, kI8, kNvfp4 };
const Kv kAllKv[] = {kF16, kE4M3, kI8, kNvfp4};
inline size_t kv_bytes(Kv kv) { return (size_t) kv_cache_row_bytes(kv == kE4M3, kv == kI8, kv == kNvfp4); }
inline const char* kv_tag(Kv kv) { return kv == kE4M3 ? ", E4M3" : kv == kI8 ? ", INT8" : kv == kNvfp4 ? ", NVFP4" : ""; }
inline void kv_set(Kv kv, AttnPrep& a) { a.fp8 = kv == kE4M3; a.int8 = kv == kI8; a.nvfp4 = kv == kNvfp4; }
inline void kv_set(Kv kv, AttnArgs& a) { a.fp8 = kv == kE4M3; a.int8 = kv == kI8; a.nvfp4 = kv == kNvfp4; }
// The first padding byte of a row (INT8: past its two fp16 scales; NVFP4: past its eight E4M3 scales); 0: no padding.
inline size_t kv_pad_start(Kv kv) { return kv == kI8 ? kHeadDim + 4 : kv == kNvfp4 ? kHeadDim / 2 + kHeadDim / 16 : 0; }
// Host copies of kv_fp4.cuh's conversions: the nearest E4M3/E2M1 codes and their values, and the normalized 128-point
// transform the nvfp4 keys and queries are turned by (prep.cuh's butterfly sequence, in fp64).
inline uint32_t e4m3_code(float v) { return (uint32_t) __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3); }
inline double e4m3_value(uint32_t q) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) q, __NV_E4M3))); }
inline uint32_t e2m1_code(double v) {
    const double a = std::fabs(v);
    uint32_t m;
    if (a <= 0.25) m = 0;
    else if (a < 0.75) m = 1;
    else if (a <= 1.25) m = 2;
    else if (a < 1.75) m = 3;
    else if (a <= 2.5) m = 4;
    else if (a < 3.5) m = 5;
    else if (a <= 5.0) m = 6;
    else m = 7;
    return m | (std::signbit(v) ? 8u : 0u);
}
inline double e2m1_value(uint32_t c) {
    static const double mag[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}
// One head row of kHeadDim values `x` written in format kv to `row` (kv_bytes(kv) bytes); `got` takes the values the row
// holds. INT8: each 64 channels' scale the fp16 rounding of their max |x| / 127, codes x / scale rounded to nearest even.
inline void put_row(Kv kv, const float* x, uint8_t* row, double* got) {
    if (kv == kNvfp4) {
        for (int grp = 0; grp < 8; ++grp) {
            float m = 0.f;
            for (int d = grp * 16; d < grp * 16 + 16; ++d) m = std::max(m, std::fabs(x[d]));
            const uint32_t sb = e4m3_code(std::max(m, 6.0f * 0.001953125f) / 6.0f);
            row[kHeadDim / 2 + grp] = (uint8_t) sb;
            const double s = e4m3_value(sb);
            for (int d = grp * 16; d < grp * 16 + 16; ++d) {
                const double scaled = std::min(std::max((double) x[d] / s, -6.0), 6.0);
                const uint32_t q = e2m1_code(scaled);
                if (d % 2 == 0) row[d / 2] = (uint8_t) ((row[d / 2] & 0xf0) | q);
                else row[d / 2] = (uint8_t) ((q << 4) | (row[d / 2] & 0x0f));
                got[d] = e2m1_value(q) * s;
            }
        }
        return;
    }
    if (kv == kI8) {
        for (int grp = 0; grp < 2; ++grp) {
            float m = 0.f;
            for (int d = grp * 64; d < grp * 64 + 64; ++d) m = std::max(m, std::fabs(x[d]));
            const uint16_t sh = f2h(m / 127.f);
            const float sc = (float) h2d(sh);
            std::memcpy(row + kHeadDim + 2 * grp, &sh, 2);
            for (int d = grp * 64; d < grp * 64 + 64; ++d) {
                const int q = sc > 0.f ? std::clamp((int) std::nearbyint(x[d] / sc), -127, 127) : 0;
                row[d] = (uint8_t) (int8_t) q;
                got[d] = (double) q * sc;
            }
        }
    } else {
        for (int d = 0; d < kHeadDim; ++d) {
            if (kv == kE4M3) {
                const __nv_fp8_e4m3 q(x[d]);
                row[d] = q.__x;
                got[d] = (double) (float) q;
            } else {
                const uint16_t h = f2h(x[d]);
                std::memcpy(row + 2 * d, &h, 2);
                got[d] = h2d(h);
            }
        }
    }
}
// `rows` head rows of N(0, s) values in format kv; `vals` (when set) the values they hold, kHeadDim a row.
inline std::vector<uint8_t> kv_rows(Kv kv, size_t rows, float s, std::vector<double>* vals = nullptr) {
    std::vector<uint8_t> b(rows * kv_bytes(kv), 0);
    std::vector<double> got(kHeadDim);
    if (vals) vals->resize(rows * kHeadDim);
    for (size_t i = 0; i < rows; ++i) {
        const std::vector<float> x = randn(kHeadDim, s);
        put_row(kv, x.data(), &b[i * kv_bytes(kv)], vals ? &(*vals)[i * kHeadDim] : got.data());
    }
    return b;
}
inline void check_q8(const char* what, const void* dq8, const std::vector<float>& x, int rows, int width) {
    const size_t nb = (size_t) rows * width / 32;
    std::vector<uint8_t> q = host(static_cast<const uint8_t*>(dq8), nb * 36);
    bool ok = true;
    for (size_t b = 0; b < nb && ok; ++b) {
        const float* v = &x[b * 32];
        float amax = 0.f, sum = 0.f;
        for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(v[i]));
            sum += v[i];
        }
        const float d = amax / 127.0f;
        uint16_t dh, sh;
        std::memcpy(&dh, &q[b * 36], 2);
        std::memcpy(&sh, &q[b * 36 + 2], 2);
        ok = dh == f2h(d) && std::fabs(h2d(sh) - (double) sum) <= 1e-3 * std::max(1.0, std::fabs((double) sum));
        for (int i = 0; i < 32 && ok; ++i) {
            const float t = amax == 0.f ? 0.f : std::max(-127.f, std::min(127.f, std::round(v[i] / d)));
            ok = (int8_t) q[b * 36 + 4 + i] == (int8_t) t;
        }
    }
    std::printf("%-34s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

// ---- attention preparation ---------------------------------------------------------------------------------------------

// The CPU reference of one row's convolution input at position p - j (window rows, else the ring, else 0).
inline double conv_input(const std::vector<float>& y, int ld, const std::vector<float>& ring, int width, const std::vector<int>& pos, int r, int j,
                  int c) {
    if (r - j >= 0) return y[(size_t) (r - j) * ld + c];
    const int p = pos[r] - j;
    if (p < 0) return 0.0;
    return ring[(size_t) (p % kConvRing) * width + c];
}

// A host thread serving the doorbell as cpu_experts.cpp does: a new rows publication is read (after `early_us`, a slow
// early consumer) into `q` as the pool's input and acknowledged; a raised bell is taken (cleared), its rows read again
// if their publication is not the one read, then after `delay_us` each pair whose expert is off the card gets row
// (input row * 0.5 + its expert + the replay) in `out`, then `done`. `copies` keeps every publication's read, by number.
struct BellServer {
    CpuBell* bell = nullptr;
    const float* x_m = nullptr;
    const int32_t* ids_m = nullptr;
    float* out = nullptr;
    const unsigned long long* tab = nullptr;   // host copy of the blob table
    int k = 0, delay_us = 0, early_us = 0, layer = -1, rows = -1;
    std::atomic<int> replay{0}, rings{0}, reread{0};
    std::atomic<bool> stop{false};
    std::vector<float> q = std::vector<float>((size_t) kDecodeRows * E);
    std::map<uint32_t, std::vector<float>> copies;
    std::mutex mu;
    std::thread t;
    void start() {
        t = std::thread([this] {
            std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done), raised(bell->rows),
                shape(bell->rows_shape), acked(bell->rows_ack), ring_rows(bell->ring_rows);
            uint32_t taken = 0;
            auto read_rows = [&](int n) { std::memcpy(q.data(), x_m, (size_t) n * E * sizeof(float)); };
            auto take_rows = [&] {
                const uint32_t n = raised.load(std::memory_order_acquire);
                if (!n || n == taken) return;
                const int r = (int) (shape.load(std::memory_order_relaxed) >> 16);
                if (early_us) std::this_thread::sleep_for(std::chrono::microseconds(early_us));
                read_rows(r);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    copies[n] = std::vector<float>(q.begin(), q.begin() + (size_t) r * E);
                }
                taken = n;
                acked.store(n, std::memory_order_release);
            };
            while (!stop.load(std::memory_order_relaxed)) {
                take_rows();
                const uint32_t w = ring.load(std::memory_order_acquire);
                if (!w) continue;
                const uint32_t visit = ticket.load(std::memory_order_relaxed), pub = ring_rows.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                take_rows();
                layer = (int) (w >> 8 & 0xffu);
                rows = (int) (w >> 16);
                if (pub == 0 || pub != taken) {
                    read_rows(rows);
                    reread.fetch_add(1);
                }
                if (delay_us) std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                for (int p = 0; p < rows * k; ++p)
                    if (!tab[ids_m[p]])
                        for (int c = 0; c < E; ++c)
                            out[(size_t) p * E + c] = q[(size_t) (p / k) * E + c] * 0.5f + (float) ids_m[p] + (float) replay.load();
                rings.fetch_add(1);
                fin.store(visit, std::memory_order_release);
            }
        });
    }
    void end() {
        stop.store(true);
        t.join();
    }
};

// After a stream's visits have run: the latest rows publication, acquired, and whether the host acknowledged it within a
// deadline (an all-card visit's stream can finish while the host still reads its rows), before the payload is checked or
// poisoned again.
inline bool rows_acked(CpuBell* bell) {
    const uint32_t pub = std::atomic_ref<uint32_t>(bell->rows).load(std::memory_order_acquire);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::atomic_ref<uint32_t>(bell->rows_ack).load(std::memory_order_acquire) != pub) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::yield();
    }
    return pub != 0;
}

// rows_acked, or the case stops: the test's host is joined (it may still own the buffer), the failure printed, and the
// process ends before anything reuses or frees the buffers.
inline void require_ack(CpuBell* bell, BellServer& sv, const char* where) {
    if (rows_acked(bell)) return;
    sv.end();
    std::printf("moe_cpu_ring + merge: doorbell FAIL (%s: rows not acknowledged)\n", where);
    std::fflush(stdout);
    std::_Exit(1);
}

// kernels_parity_decode.cpp
void test_experts();
void test_heat_fold();
void test_softcap();
void test_mix_norm();
void test_controllers();
void test_decode_prepare();
void test_attention_window();
void test_post_attn();
void test_expert_prefetch();
// kernels_parity_cpu_ring.cpp
void test_cpu_merge();
void test_cpu_ring();
void test_cpu_rows_reuse();
// kernels_parity_cpu_abort.cpp
void test_cpu_abort();
void time_cpu_handoff();
// kernels_parity_batch.cpp
void test_batch_window();
void test_attention_window_boundary();
void test_router_select_plan();
void test_l2_fill();
void bench_projection_l2();

}  // namespace inkling2_kernels_parity_detail

using namespace inkling2_kernels_parity_detail;
