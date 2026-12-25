// tests/models/dory2/kernels/bench.cpp - the Dory 2 launches' own cost at the model's shape: the median microseconds per
// call and the GB/s against the bytes each call must read and write.
#include "models/dory2/kernels/expand.hpp"
#include "models/dory2/kernels/gdp.hpp"
#include "models/dory2/kernels/kv_put.hpp"
#include "models/dory2/kernels/loop_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using basalt::models::dory2::GdpLanes;
using basalt::models::dory2::GdpShape;
using basalt::models::dory2::gdp_flush;
using basalt::models::dory2::gdp_front_lanes;
using basalt::models::dory2::gdp_scan_defer;
using basalt::models::dory2::kGdpLanes;
using basalt::models::dory2::gdp_close;
using basalt::models::dory2::gdp_front;
using basalt::models::dory2::gdp_scan;
using basalt::models::dory2::gdp_supported;
using basalt::models::dory2::add_rows;
using basalt::models::dory2::cond_affine;
using basalt::models::dory2::gated_add;
using basalt::models::dory2::loop_entry;
using basalt::models::dory2::loop_exit;
using basalt::models::dory2::mul_rows;
using basalt::models::dory2::relu_squared;

namespace {

float* d_alloc(size_t floats) {
    void* p = nullptr;
    const cudaError_t err = cudaMalloc(&p, floats * sizeof(float));
    if (err != cudaSuccess) {
        std::printf("FAIL: cudaMalloc %zu floats: %s\n", floats, cudaGetErrorString(err));
        std::exit(1);
    }
    cudaMemset(p, 0, floats * sizeof(float));
    return (float*) p;
}

/// Median over `reps` timed batches of `iters` calls each: the microseconds one call costs.
template <typename F>
double median_us_per_call(F f, int iters, int reps) {
    f();
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: the warm call: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> samples;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        samples.push_back((double) ms * 1000.0 / iters);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    if (cudaGetLastError() != cudaSuccess) {
        std::printf("FAIL: the timed calls\n");
        std::exit(1);
    }
    std::nth_element(samples.begin(), samples.begin() + samples.size() / 2, samples.end());
    return samples[samples.size() / 2];
}

void report(const char* name, const char* shape, double us, double bytes) {
    std::printf("%-12s %-30s %9.1f us/call %8.1f GB/s  (%.3f MiB moved)\n", name, shape, us,
                bytes / (us * 1000.0), bytes / (1024.0 * 1024.0));
}

// The loop conditioning kernels at the model's width, 1 and 128 rows.
void bench_loop_ops() {
    constexpr int n = 3072;
    constexpr int kRowsMax = 128;
    constexpr int kIters = 20, kReps = 11;
    const size_t N = n, total = (size_t) kRowsMax * N;
    float* x = d_alloc(total);
    float* y = d_alloc(total);
    float* z = d_alloc(total);
    float* u = d_alloc(total);
    float* vec0 = d_alloc(N);
    float* vec1 = d_alloc(N);
    float* vec2 = d_alloc(N);
    float* vec3 = d_alloc(N);
    for (int rows : {1, kRowsMax}) {
        const size_t R = (size_t) rows, row_bytes = R * N * 4;
        char shape[64];
        std::snprintf(shape, sizeof shape, "rows=%d n=%d", rows, n);
        report("cond_affine", shape,
               median_us_per_call([&] { cond_affine(x, vec0, vec1, rows, n, 0); }, kIters, kReps),
               row_bytes * 2 + N * 4 * 2);
        report("mul_rows", shape, median_us_per_call([&] { mul_rows(x, vec0, rows, n, 0); }, kIters, kReps),
               row_bytes * 2 + N * 4);
        report("relu_squared", shape, median_us_per_call([&] { relu_squared(x, rows, n, 0); }, kIters, kReps),
               row_bytes * 2);
        report("gated_add", shape,
               median_us_per_call([&] { gated_add(x, y, vec0, rows, n, 0); }, kIters, kReps),
               row_bytes * 3 + N * 4);
        report("add_rows", shape,
               median_us_per_call([&] { add_rows(x, y, z, rows, n, 0); }, kIters, kReps), row_bytes * 3);
        report("loop_entry", shape,
               median_us_per_call([&] { loop_entry(x, y, vec0, vec1, vec2, z, rows, n, 0); }, kIters, kReps),
               row_bytes * 3 + N * 4 * 3);
        report("loop_exit", shape,
               median_us_per_call([&] { loop_exit(u, x, y, vec0, vec3, rows, n, 0); }, kIters, kReps),
               row_bytes * 4 + N * 4 * 2);
    }
    for (float* p : {x, y, z, u, vec0, vec1, vec2, vec3}) cudaFree(p);
}

// The window GEMM (Store, one matrix a call) at Dory 2's shapes; a timed round reads 64 MB of weights (copies rotate).
namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

constexpr size_t kRoundBytes = size_t(64) << 20;
std::mt19937 rng(20261224u);

int copies_for(size_t bytes) { return (int) std::max<size_t>(1, (kRoundBytes + bytes - 1) / bytes); }

template <typename T>
std::vector<uint8_t*> upload_copies(const std::vector<T>& host, int copies) {
    std::vector<uint8_t*> d((size_t) copies);
    for (auto& p : d) {
        cudaMalloc(&p, host.size() * sizeof(T));
        cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    return d;
}

float* upload_floats(const std::vector<float>& host) {
    float* d = d_alloc(host.size());
    cudaMemcpy(d, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

/// The reason gemm would exit(1) on this call (its checks), or null.
const char* wgemm_refusal(wg::Format f, int64_t rows, int64_t K) {
    if (K % wg::k_chunk(f) != 0) return "K not a multiple of k_chunk";
    if (f == wg::Format::Nvfp4 && rows % 128 != 0) return "NVFP4 rows not a multiple of 128";
    return nullptr;
}

void bench_wgemm_shape(wg::Format fmt, int64_t rows, int64_t K, std::initializer_list<int> Ts) {
    const char* name = fmt == wg::Format::Nvfp4 ? "wgemm_nvfp4" : "wgemm_bf16";
    char shape[64];
    if (const char* why = wgemm_refusal(fmt, rows, K)) {
        std::printf("%-12s rows=%lld K=%lld REFUSED: %s\n", name, (long long) rows, (long long) K, why);
        std::fflush(stdout);
        return;
    }
    const size_t wb = fmt == wg::Format::Nvfp4 ? np::bytes(rows, K) : (size_t) rows * K * 2;
    const int copies = copies_for(wb);
    std::vector<uint8_t*> d_w;
    if (fmt == wg::Format::Nvfp4) {   // E2M1 codes, UE4M3 scales 0x30..0x3f after the codes (the planes' scale plane)
        std::vector<uint8_t> h(wb);
        for (auto& b : h) b = (uint8_t) rng();
        for (size_t i = (size_t) rows * K / 2; i < wb; ++i) h[i] = (uint8_t) (0x30 + (h[i] & 15));
        d_w = upload_copies(h, copies);
    } else {   // bf16 values of about 2^-7 with random signs and mantissas
        std::vector<uint16_t> h(wb / 2);
        for (auto& v : h) v = (uint16_t) ((rng() & 0x8000) | 0x3C00 | (rng() & 0x7F));
        d_w = upload_copies(h, copies);
    }
    constexpr int kMaxT = 128, kGroups = kMaxT / wg::kRows;
    std::vector<float> xs((size_t) kMaxT * K);
    for (auto& v : xs) v = (float) (rng() % 2000) / 1000.0f - 1.0f;
    float* d_x = upload_floats(xs);
    float* d_sc = upload_floats({0.03f});
    float* d_y = d_alloc((size_t) kMaxT * rows);
    void* act = nullptr;
    cudaMalloc(&act, kGroups * wg::act_bytes(K));
    wg::pack(d_x, K, K, kMaxT, act, nullptr);
    wg::Call proto;
    proto.fmt = fmt;
    proto.K = K;
    proto.n = 1;
    proto.epi = wg::Epilogue::Store;
    proto.m[0] = {d_w[0], rows, d_sc, d_y, rows};
    size_t p = 0, t = 0;
    wg::workspace_need(proto, p, t);
    wg::Workspace ws;
    ws.partial_floats = kGroups * p;
    ws.tickets_n = kGroups * t;
    cudaMalloc(&ws.partial, std::max<size_t>(1, ws.partial_floats) * sizeof(float));
    cudaMalloc(&ws.tickets, std::max<size_t>(1, ws.tickets_n) * sizeof(int32_t));
    cudaMemset(ws.tickets, 0, std::max<size_t>(1, ws.tickets_n) * sizeof(int32_t));
    basalt::kernels::PdlScope pdl(true);   // as a decode window launches them
    for (int T : Ts) {
        int calls = 0;
        auto run = [&] {
            wg::Call c = proto;
            c.m[0].w = d_w[(size_t) (calls++ % copies)];
            wg::gemm(c, act, T, ws, nullptr);
        };
        const double us = median_us_per_call(run, 2 * copies, 3);   // two rounds a batch, median of three
        std::snprintf(shape, sizeof shape, "T=%3d n_out=%lld K=%lld", T, (long long) rows, (long long) K);
        report(name, shape, us, (double) wb);
        std::fflush(stdout);
    }
    for (auto* q : d_w) cudaFree(q);
    cudaFree(d_x);
    cudaFree(d_sc);
    cudaFree(d_y);
    cudaFree(act);
    cudaFree(ws.partial);
    cudaFree(ws.tickets);
}

void bench_wgemm_pack() {
    constexpr int64_t K = 3072;
    float* x = d_alloc((size_t) 128 * K);
    void* act = nullptr;
    cudaMalloc(&act, 2 * wg::act_bytes(K));
    for (int T : {1, 128}) {
        const double us = median_us_per_call([&] { wg::pack(x, K, K, T, act, nullptr); }, 50, 5);
        char shape[64];
        std::snprintf(shape, sizeof shape, "T=%3d K=%lld", T, (long long) K);
        report("wgemm_pack", shape, us, (double) T * K * 6);   // fp32 in, bf16 out
        std::fflush(stdout);
    }
    cudaFree(x);
    cudaFree(act);
}

/// The fixed cost of a launch: the matrices of one bundle as single calls, then as one Call of n matrices (T = 1).
void bench_bundle(wg::Format fmt, std::vector<int64_t> R, int64_t K) {
    const int n = (int) R.size();
    std::vector<size_t> off((size_t) n), wb((size_t) n);
    size_t total = 0;
    for (int k = 0; k < n; ++k) {
        wb[(size_t) k] = fmt == wg::Format::Nvfp4 ? np::bytes(R[(size_t) k], K)
                                                  : (size_t) R[(size_t) k] * K + (size_t) R[(size_t) k] * (K / 32) * 2;
        off[(size_t) k] = total;
        total += wb[(size_t) k];
    }
    std::vector<uint8_t> h(total);
    for (int k = 0; k < n; ++k) {   // valid codes; NVFP4 scales 0x30..0x3f, MXFP8 scales bf16 1.0 after the codes
        uint8_t* p = h.data() + off[(size_t) k];
        const size_t codes = fmt == wg::Format::Nvfp4 ? (size_t) R[(size_t) k] * K / 2 : (size_t) R[(size_t) k] * K;
        for (size_t j = 0; j < wb[(size_t) k]; ++j) p[j] = (uint8_t) rng();
        for (size_t j = codes; j < wb[(size_t) k]; ++j) {
            if (fmt == wg::Format::Nvfp4) p[j] = (uint8_t) (0x30 + (p[j] & 15));
            else p[j] = (j - codes) % 2 == 0 ? 0x80 : 0x3F;
        }
        if (fmt == wg::Format::Mxfp8)
            for (size_t j = 0; j < codes; ++j) p[j] &= 0xBF;   // no E4M3 NaN (low seven bits 0x7F)
    }
    const int copies = copies_for(total);
    std::vector<uint8_t*> d_w = upload_copies(h, copies);
    std::vector<float> xs((size_t) K);
    for (auto& v : xs) v = (float) (rng() % 2000) / 1000.0f - 1.0f;
    float* d_x = upload_floats(xs);
    float* d_sc = upload_floats({0.03f});
    void* act = nullptr;
    cudaMalloc(&act, wg::act_bytes(K));
    wg::pack(d_x, K, K, 1, act, nullptr);
    std::vector<float*> d_y((size_t) n);
    for (int k = 0; k < n; ++k) d_y[(size_t) k] = d_alloc((size_t) R[(size_t) k]);
    auto matrix = [&](int k, const uint8_t* w) {
        return wg::Matrix{w, R[(size_t) k], d_sc, d_y[(size_t) k], R[(size_t) k]};
    };
    auto single = [&](int k, const uint8_t* w) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.n = 1;
        c.m[0] = matrix(k, w);
        return c;
    };
    wg::Call bundle;
    bundle.fmt = fmt;
    bundle.K = K;
    bundle.n = n;
    for (int k = 0; k < n; ++k) bundle.m[k] = matrix(k, d_w[0] + off[(size_t) k]);
    size_t p = 0, t = 0, sp = 0, st = 0;
    for (int k = 0; k < n; ++k) {
        size_t pk = 0, tk = 0;
        wg::workspace_need(single(k, d_w[0]), pk, tk);
        p = std::max(p, pk);
        t = std::max(t, tk);
    }
    sp = p;
    st = t;
    size_t pb = 0, tb = 0;
    wg::workspace_need(bundle, pb, tb);
    p = std::max(p, pb);
    t = std::max(t, tb);
    std::printf("  workspace: singles %zu floats %zu tickets, bundle %zu floats %zu tickets\n", sp, st, pb, tb);
    wg::Workspace ws;
    ws.partial_floats = p;
    ws.tickets_n = t;
    cudaMalloc(&ws.partial, std::max<size_t>(1, p) * sizeof(float));
    cudaMalloc(&ws.tickets, std::max<size_t>(1, t) * sizeof(int32_t));
    cudaMemset(ws.tickets, 0, std::max<size_t>(1, t) * sizeof(int32_t));
    basalt::kernels::PdlScope pdl(true);   // as a decode window launches them
    int round = 0;
    const double singles_us = median_us_per_call(
        [&] {
            const uint8_t* base = d_w[(size_t) (round++ % copies)];
            for (int k = 0; k < n; ++k) wg::gemm(single(k, base + off[(size_t) k]), act, 1, ws, nullptr);
        },
        2 * copies, 3);
    const double bundle_us = median_us_per_call(
        [&] {
            const uint8_t* base = d_w[(size_t) (round++ % copies)];
            wg::Call c = bundle;
            for (int k = 0; k < n; ++k) c.m[k] = matrix(k, base + off[(size_t) k]);
            wg::gemm(c, act, 1, ws, nullptr);
        },
        2 * copies, 3);
    std::string shape;
    for (int64_t r : R) shape += std::to_string((long long) r) + " ";
    std::printf("%-12s n=%d rows= %sK=%lld singles=%.2f us bundle=%.2f us saved_per_launch=%.2f us\n",
                fmt == wg::Format::Nvfp4 ? "nvfp4_bundle" : "mxfp8_bundle", n, shape.c_str(), (long long) K, singles_us,
                bundle_us, (singles_us - bundle_us) / (n - 1));
    std::fflush(stdout);
    for (auto* q : d_w) cudaFree(q);
    for (auto* q : d_y) cudaFree(q);
    cudaFree(d_x);
    cudaFree(d_sc);
    cudaFree(act);
    cudaFree(ws.partial);
    cudaFree(ws.tickets);
}

void bench_bundles() {
    bench_bundle(wg::Format::Nvfp4, {3072, 1536, 512}, 3072);
    bench_bundle(wg::Format::Nvfp4, {3072, 1536}, 3072);
    bench_bundle(wg::Format::Mxfp8, {3072, 1024, 1024}, 3072);
    bench_bundle(wg::Format::Nvfp4, {3072, 512}, 3072);
    bench_bundle(wg::Format::Nvfp4, {1536, 512}, 3072);
    bench_bundle(wg::Format::Mxfp8, {3072, 1024}, 3072);
}

void bench_wgemm() {
    const int64_t nv[][2] = {{3072, 3072}, {9216, 3072}, {12288, 3072}, {3072, 12288}, {3072, 256}};
    for (const auto& s : nv) bench_wgemm_shape(wg::Format::Nvfp4, s[0], s[1], {1, 16, 64, 128});
    for (const auto& s : nv) bench_wgemm_shape(wg::Format::Bf16, s[0], s[1], {1, 16, 64, 128});
    const int64_t bf1[][2] = {{96, 3072}, {288, 3072}, {256, 3072}, {131072, 3072}};
    for (const auto& s : bf1) bench_wgemm_shape(wg::Format::Bf16, s[0], s[1], {1});
    bench_wgemm_pack();
}

// The GDP scan with the state held in bf16: the fp32 line's bytes, the state at 2 bytes a value.
void bench_gdp_scan_bf16(const GdpShape& s0) {
    GdpShape s = s0;
    s.bf16 = true;
    if (!gdp_supported(s)) {
        std::printf("FAIL: the bf16 shape is not supported\n");
        std::exit(1);
    }
    const size_t ch = (size_t) s.channels(), vd = (size_t) s.value_dim(), hv = (size_t) s.hv, m = (size_t) s.m;
    const size_t state = (size_t) s.state_floats();
    constexpr int kRowsMax = 256;
    constexpr int kIters = 20, kReps = 11;
    float* fronts = d_alloc(kRowsMax * ch);
    float* b = d_alloc(kRowsMax * m * hv);
    float* a = d_alloc(kRowsMax * hv);
    float* alog = d_alloc(hv);
    float* dt = d_alloc(hv);
    float* o = d_alloc(kRowsMax * vd);
    float* st = d_alloc(state);
    for (int rows : {1, kRowsMax}) {
        const size_t R = (size_t) rows;
        char shape[64];
        std::snprintf(shape, sizeof shape, "rows=%d bf16", rows);
        // Bytes as gdp_scan's line: fronts, b, a, the two vectors, the state read and written, o.
        const double bytes = R * ch * 4 + R * m * hv * 4 + R * hv * 4 + 2 * hv * 4 + 2.0 * state * 4 + R * vd * 4;
        const double us = median_us_per_call(
            [&] { gdp_scan(st, fronts, b, a, alog, dt, o, rows, s, 0); }, kIters, kReps);
        report("gdp_scan", shape, us, bytes);
    }
    for (float* p : {fronts, b, a, alog, dt, o, st}) cudaFree(p);
}

// The many-chats path at 1, 8, 32 and 64 chats, one row each (a decode step): the front conv, the deferred scan with
// nothing pending, and the flush. Bytes: the front reads its row and conv, and reads and writes each chat's history;
// the deferred scan reads its row, b, a and the vectors and writes each chat's log and o; the flush reads each log
// and reads and writes each chat's state.
void bench_chats(const GdpShape& s0, bool bf16, int chats) {
    GdpShape s = s0;
    s.bf16 = bf16;
    if (!gdp_supported(s)) {
        std::printf("FAIL: the lanes' shape is not supported\n");
        std::exit(1);
    }
    const size_t ch = (size_t) s.channels(), vd = (size_t) s.value_dim(), hv = (size_t) s.hv, m = (size_t) s.m;
    const size_t C = (size_t) chats, state = (size_t) s.state_floats(), logf = (size_t) s.log_floats(),
                 hist = 3 * ch;
    constexpr int kSpan = kGdpLanes;
    constexpr int kIters = 20, kReps = 11;
    float* mixed = d_alloc(kSpan * ch);
    float* conv = d_alloc(ch * 4);
    float* fronts = d_alloc(kSpan * ch);
    float* b = d_alloc(kSpan * m * hv);
    float* a = d_alloc(kSpan * hv);
    float* alog = d_alloc(hv);
    float* dt = d_alloc(hv);
    float* o = d_alloc(kSpan * vd);
    int32_t* pending = nullptr;
    cudaMalloc(&pending, kSpan * sizeof(int32_t));
    cudaMemset(pending, 0, kSpan * sizeof(int32_t));

    GdpLanes lanes;
    lanes.n = chats;
    for (int l = 0; l < chats; ++l) {
        lanes.first[l] = l;
        lanes.rows[l] = 1;
        lanes.state[l] = d_alloc(state + hist);   // the state, then the conv history
        lanes.log[l] = d_alloc(logf);
        lanes.store |= uint64_t(1) << l;
    }
    const int64_t history_off = (int64_t) state;
    char shape[64];
    std::snprintf(shape, sizeof shape, "chats=%d rows=1 %s", chats, bf16 ? "bf16" : "fp32");

    const double front_bytes = C * ch * 4 * 2 + ch * 4 * 4 + C * hist * 4 * 2;
    report("chats_front", shape,
           median_us_per_call([&] { gdp_front_lanes(mixed, conv, history_off, lanes, fronts, s, 0); }, kIters, kReps),
           front_bytes);
    const double defer_bytes = C * ch * 4 + C * m * hv * 4 + C * hv * 4 + 2 * hv * 4 + C * logf * 4 + C * vd * 4;
    report("chats_defer", shape,
           median_us_per_call(
               [&] { gdp_scan_defer(lanes, pending, fronts, b, a, alog, dt, o, s, 0); }, kIters, kReps),
           defer_bytes);
    const double flush_bytes = C * logf * 4 + C * 2 * state * 4;
    report("chats_flush", shape, median_us_per_call([&] { gdp_flush(lanes, s, 0); }, kIters, kReps), flush_bytes);

    for (int l = 0; l < chats; ++l) {
        cudaFree(lanes.state[l]);
        cudaFree(lanes.log[l]);
    }
    for (float* p : {mixed, conv, fronts, b, a, alog, dt, o}) cudaFree(p);
    cudaFree(pending);
}

// The K/V write of one chat's rows into an fp16 cache, kvd = 512 values a row: 1, 64 and 256 rows. Bytes: k and v
// read as f32, written as f16; the position is read once.
void bench_kv_put() {
    constexpr int kvd = 512, kRowsMax = 256;
    constexpr int kIters = 20, kReps = 11;
    float* k = d_alloc((size_t) kRowsMax * kvd);
    float* v = d_alloc((size_t) kRowsMax * kvd);
    uint16_t* kc = nullptr;
    uint16_t* vc = nullptr;
    cudaMalloc(&kc, (size_t) kRowsMax * kvd * sizeof(uint16_t));
    cudaMalloc(&vc, (size_t) kRowsMax * kvd * sizeof(uint16_t));
    int32_t* pos0 = nullptr;
    cudaMalloc(&pos0, sizeof(int32_t));
    cudaMemset(pos0, 0, sizeof(int32_t));
    for (int rows : {1, 64, kRowsMax}) {
        const size_t R = (size_t) rows;
        basalt::models::dory2::KvLanes lanes;
        lanes.n = 1;
        lanes.first[0] = 0;
        lanes.rows[0] = rows;
        lanes.k[0] = kc;
        lanes.v[0] = vc;
        char shape[64];
        std::snprintf(shape, sizeof shape, "rows=%d kvd=%d", rows, kvd);
        const double us = median_us_per_call(
            [&] { basalt::models::dory2::kv_put_lanes(k, v, kvd, lanes, pos0, 0); }, kIters, kReps);
        report("kv_put", shape, us, R * kvd * (4 * 2 + 2 * 2) + 4.0);
    }
    cudaFree(k);
    cudaFree(v);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(pos0);
}

// The scale of a row block in place (the attention's output scale): 1 and 256 rows of 3072 values. Bytes: y read and
// written, the scale read once.
void bench_scale_rows() {
    constexpr int64_t n = 3072;
    constexpr int kRowsMax = 256;
    constexpr int kIters = 20, kReps = 11;
    float* y = d_alloc((size_t) kRowsMax * n);
    float* scale = d_alloc(1);
    for (int rows : {1, kRowsMax}) {
        const size_t R = (size_t) rows;
        char shape[64];
        std::snprintf(shape, sizeof shape, "rows=%d n=%lld", rows, (long long) n);
        const double us = median_us_per_call(
            [&] { basalt::models::dory2::scale_rows(y, n, n, rows, scale, 0); }, kIters, kReps);
        report("scale_rows", shape, us, R * n * 4 * 2 + 4.0);
    }
    cudaFree(y);
    cudaFree(scale);
}

// The weight blocks expanded to bf16 (NVFP4 36 bytes a 64 values, MXFP8 132 bytes a 128), and the MXFP8 planes
// (the codes, then a scale byte per 32). Bytes: the blocks read, the output written (the planes' codes and scales).
void bench_expand_and_planes() {
    constexpr int64_t rows = 3072, K = 3072;
    constexpr int kNvfp4 = 40, kMxfp8 = 46;   // the ggml types
    constexpr int kIters = 20, kReps = 11;
    const size_t nv_bytes = (size_t) rows * (K / 64) * 36, mx_bytes = (size_t) rows * (K / 128) * 132;
    const size_t out_bytes = (size_t) rows * K * sizeof(uint16_t);
    void* nv = nullptr;
    void* mx = nullptr;
    void* planes = nullptr;
    uint16_t* out = nullptr;
    int32_t* inexact = nullptr;
    cudaMalloc(&nv, nv_bytes);
    cudaMalloc(&mx, mx_bytes);
    cudaMalloc(&planes, (size_t) rows * K + (size_t) rows * (K / 32));
    cudaMalloc(&out, out_bytes);
    cudaMalloc(&inexact, sizeof(int32_t));
    cudaMemset(nv, 0, nv_bytes);
    cudaMemset(mx, 0, mx_bytes);
    cudaMemset(inexact, 0, sizeof(int32_t));
    char shape[64];
    std::snprintf(shape, sizeof shape, "rows=%lld K=%lld", (long long) rows, (long long) K);
    report("expand_nvfp4", shape,
           median_us_per_call(
               [&] { basalt::models::dory2::expand_bf16(kNvfp4, nv, rows, K, out, inexact, 0); }, kIters, kReps),
           nv_bytes + out_bytes + 4.0);
    report("expand_mxfp8", shape,
           median_us_per_call(
               [&] { basalt::models::dory2::expand_bf16(kMxfp8, mx, rows, K, out, inexact, 0); }, kIters, kReps),
           mx_bytes + out_bytes + 4.0);
    report("mxfp8_planes", shape,
           median_us_per_call([&] { wg::mxfp8_planes(mx, rows, K, planes, inexact, nullptr); }, kIters, kReps),
           mx_bytes + (double) rows * K * (1 + 1.0 / 32));
    cudaFree(nv);
    cudaFree(mx);
    cudaFree(planes);
    cudaFree(out);
    cudaFree(inexact);
}

}  // namespace

int main() {
    int n_gpus = 0;
    if (cudaGetDeviceCount(&n_gpus) != cudaSuccess) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    bool have_device = false;
    for (int d = 0; d < n_gpus; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) != cudaSuccess) continue;
        if (prop.major == 12) {
            if (cudaSetDevice(d) != cudaSuccess) continue;
            have_device = true;
            break;
        }
    }
    if (!have_device) {
        std::printf("SKIP: no sm_120 device\n");
        return 77;
    }

    const GdpShape s{96, 8, 64, 32, 3};
    if (!gdp_supported(s)) {
        std::printf("FAIL: the real shape is not supported\n");
        return 1;
    }
    const size_t ch = (size_t) s.channels(), vd = (size_t) s.value_dim(), hv = (size_t) s.hv, m = (size_t) s.m,
                 state = (size_t) s.hv * s.v * s.k;
    std::printf("GDP bench: hv=%d hk=%d k=%d v=%d m=%d channels=%zu value_dim=%zu state=%zu floats\n", s.hv, s.hk,
                s.k, s.v, s.m, ch, vd, state);

    const int kRows[] = {1, 256};
    constexpr int kIters = 20, kReps = 11;
    float* mixed = d_alloc(256 * ch);
    float* conv = d_alloc(ch * 4);
    float* hist = d_alloc(ch * 3);
    float* fronts = d_alloc(256 * ch);
    float* st = d_alloc(state);
    float* b = d_alloc(256 * m * hv);
    float* a = d_alloc(256 * hv);
    float* alog = d_alloc(hv);
    float* dt = d_alloc(hv);
    float* o = d_alloc(256 * vd);
    float* z = d_alloc(256 * vd);
    float* w = d_alloc(vd);
    float* y = d_alloc(256 * vd);

    for (int rows : kRows) {
        const size_t R = (size_t) rows;
        char shape[64];
        std::snprintf(shape, sizeof shape, "rows=%d", rows);

        const double front_bytes = R * ch * 4 * 2 + ch * 4 * 4 + ch * 3 * 4 * 2;
        const double front_us = median_us_per_call(
            [&] { gdp_front(mixed, conv, hist, fronts, rows, s, 0); }, kIters, kReps);
        report("gdp_front", shape, front_us, front_bytes);

        const double scan_bytes = R * ch * 4 + R * m * hv * 4 + R * hv * 4 + 2 * hv * 4 + 2.0 * state * 4 + R * vd * 4;
        const double scan_us = median_us_per_call(
            [&] { gdp_scan(st, fronts, b, a, alog, dt, o, rows, s, 0); }, kIters, kReps);
        report("gdp_scan", shape, scan_us, scan_bytes);

        const double close_bytes = R * vd * 4 * 3 + vd * 4 + R * vd * 4;
        const double close_us = median_us_per_call(
            [&] { gdp_close(o, z, w, y, rows, 1e-5f, s, 0); }, kIters, kReps);
        report("gdp_close", shape, close_us, close_bytes);
    }
    bench_gdp_scan_bf16(s);
    for (int chats : {1, 8, 32, 64})
        for (bool bf16 : {false, true}) bench_chats(s, bf16, chats);

    for (float* p : {mixed, conv, hist, fronts, st, b, a, alog, dt, o, z, w, y}) cudaFree(p);
    bench_loop_ops();
    bench_scale_rows();
    bench_kv_put();
    bench_expand_and_planes();
    bench_bundles();
    bench_wgemm();
    return 0;
}
