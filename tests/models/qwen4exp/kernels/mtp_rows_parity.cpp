// tests/models/qwen4exp/kernels/mtp_rows_parity.cpp - the MTP draft layer's kernels that a batch draft runs over several
// slots' rows at once give each row the bits it gets alone: native_mmvq (Q8_0, 1..8 columns, and the streamed one-column
// read), the W8A8 head's subset rows, the grouped resident experts, and the head's greedy pick with its probability.
// Synthetic weights at Qwen4-35B-A3B's MTP widths.  Exits 77 without a CUDA device.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace k = basalt::kernels;
constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0


namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
T* dev(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)), "memset");
    return (T*) p;
}

template <class T>
void put(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "put"); }

template <class T>
std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return h;
}

// weight bytes below 0x3C: every fp16 / fp32 scale they form is finite
std::vector<uint8_t> weight_bytes(size_t n, std::mt19937& rng) {
    std::vector<uint8_t> b(n);
    std::uniform_int_distribution<int> d(0, 0x3B);
    for (auto& x : b) x = (uint8_t) d(rng);
    return b;
}

std::vector<float> normal(size_t n, std::mt19937& rng, float sd = 1.0f) {
    std::vector<float> v(n);
    std::normal_distribution<float> d(0.0f, sd);
    for (auto& x : v) x = d(rng);
    return v;
}

void verdict(const char* name, bool ok, const char* detail = "") {
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", name, *detail ? ": " : "", detail);
    if (!ok) ++g_fail;
}

// native_mmvq Q8_0 at ncols 1..8 against each column alone, and the streamed one-column read
void mmvq_rows(int n_in, int n_out, cudaStream_t s, std::mt19937& rng) {
    const size_t wbytes = (size_t) n_out * (size_t) (n_in / 32) * 34;
    uint8_t* w = dev<uint8_t>(wbytes);
    put(w, weight_bytes(wbytes, rng));
    const std::vector<float> x = normal((size_t) n_in * 8, rng);
    float* dx = dev<float>(x.size());
    put(dx, x);
    uint8_t* xq = dev<uint8_t>(k::native_q8_1_bytes(n_in, 8));
    uint8_t* xq1 = dev<uint8_t>(k::native_q8_1_bytes(n_in, 1));
    float* y = dev<float>((size_t) n_out * 8);
    float* y1 = dev<float>((size_t) n_out);
    std::vector<std::vector<float>> alone(8);
    bool stream_ok = true;
    for (int j = 0; j < 8; ++j) {
        k::native_quantize_q8_1(dx + (size_t) j * n_in, xq1, n_in, 1, s);
        k::native_mmvq(kQ8_0, w, xq1, y1, n_in, n_out, 1, s);
        alone[j] = get(y1, n_out);
        k::native_q8_0_mmvq_stream(w, xq1, y1, n_in, n_out, s);
        stream_ok = stream_ok && get(y1, n_out) == alone[j];
    }
    bool cols_ok = true;
    int bad_c = 0, bad_j = 0;
    for (int c = 2; c <= 8; ++c) {
        k::native_quantize_q8_1(dx, xq, n_in, c, s);
        k::native_mmvq(kQ8_0, w, xq, y, n_in, n_out, c, s);
        const std::vector<float> h = get(y, (size_t) n_out * c);
        for (int j = 0; j < c && cols_ok; ++j)
            if (std::memcmp(h.data() + (size_t) j * n_out, alone[j].data(), (size_t) n_out * 4) != 0) { cols_ok = false; bad_c = c; bad_j = j; }
    }
    char d[96], name[96];
    std::snprintf(name, sizeof name, "native_mmvq Q8_0 %d x %d: ncols 2..8 == each column alone", n_out, n_in);
    if (!cols_ok) std::snprintf(d, sizeof d, "ncols %d column %d differs", bad_c, bad_j);
    verdict(name, cols_ok, cols_ok ? "" : d);
    std::snprintf(name, sizeof name, "native_q8_0_mmvq_stream %d x %d == native_mmvq one column", n_out, n_in);
    verdict(name, stream_ok);
    cudaFree(w); cudaFree(dx); cudaFree(xq); cudaFree(xq1); cudaFree(y); cudaFree(y1);
}

// the W8A8 head over a subset of rows: ncols 1..8 against each column alone, one q8_1 key buffer for every width (the
// drafter keys its plane on one buffer)
void w8a8_rows(int n_in, int n_out, int n_rows, cudaStream_t s, std::mt19937& rng) {
    const size_t pb = k::w8a8_plane_bytes(n_out, n_in);
    uint8_t* plane = dev<uint8_t>(pb);
    put(plane, weight_bytes(pb, rng));
    std::vector<int32_t> ids((size_t) n_rows);
    std::uniform_int_distribution<int> r(0, n_out - 1);
    for (auto& v : ids) v = r(rng);
    ids[3] = -1;   // a context row without a token scores row 0
    int32_t* dids = dev<int32_t>(ids.size());
    put(dids, ids);
    const std::vector<float> x = normal((size_t) n_in * 8, rng);
    float* dx = dev<float>(x.size());
    put(dx, x);
    uint8_t* key = dev<uint8_t>(k::native_q8_1_bytes(n_in, 8));
    float* y = dev<float>((size_t) n_rows * 8);
    std::vector<std::vector<float>> alone(8);
    for (int j = 0; j < 8; ++j) {
        k::w8a8_quantize(dx + (size_t) j * n_in, key, n_in, 1, s);
        k::w8a8_head_rows(plane, n_in, n_out, dids, n_rows, key, 1, y, s);
        alone[j] = get(y, n_rows);
    }
    bool ok = true;
    int bad_c = 0, bad_j = 0;
    for (int c = 2; c <= 8 && ok; ++c) {
        k::w8a8_quantize(dx, key, n_in, c, s);
        k::w8a8_head_rows(plane, n_in, n_out, dids, n_rows, key, c, y, s);
        const std::vector<float> h = get(y, (size_t) n_rows * c);
        for (int j = 0; j < c && ok; ++j)
            if (std::memcmp(h.data() + (size_t) j * n_rows, alone[j].data(), (size_t) n_rows * 4) != 0) { ok = false; bad_c = c; bad_j = j; }
    }
    char name[128], d[64];
    std::snprintf(name, sizeof name, "w8a8_head_rows %d of %d x %d: ncols 2..8 == each column alone", n_rows, n_out, n_in);
    std::snprintf(d, sizeof d, "ncols %d column %d differs", bad_c, bad_j);
    verdict(name, ok, ok ? "" : d);
    cudaFree(plane); cudaFree(dids); cudaFree(dx); cudaFree(key); cudaFree(y);
}

// the weighted RMS norm over T rows against each row alone
void norm_rows(int n_cols, int T, cudaStream_t s, std::mt19937& rng) {
    const std::vector<float> x = normal((size_t) T * n_cols, rng), w = normal((size_t) n_cols, rng);
    float* dx = dev<float>(x.size());
    float* dw = dev<float>(w.size());
    float* y = dev<float>(x.size());
    put(dx, x);
    put(dw, w);
    k::native_qsa_rms_norm_weighted(dx, dw, y, n_cols, T, 1e-6f, s);
    const std::vector<float> all = get(y, x.size());
    bool ok = true;
    for (int t = 0; t < T && ok; ++t) {
        k::native_qsa_rms_norm_weighted(dx + (size_t) t * n_cols, dw, y, n_cols, 1, 1e-6f, s);
        ok = get(y, n_cols) == std::vector<float>(all.begin() + (size_t) t * n_cols, all.begin() + (size_t) (t + 1) * n_cols);
    }
    char name[96];
    std::snprintf(name, sizeof name, "native_qsa_rms_norm_weighted %d rows of %d: each row == the row alone", T, n_cols);
    verdict(name, ok);
    cudaFree(dx); cudaFree(dw); cudaFree(y);
}

// the resident experts grouped over T rows (moe_group_resident + moe_grouped_s2) against each row's experts alone
void moe_rows(int n_embd, int n_ff, int n_expert, int K, int T, cudaStream_t s, std::mt19937& rng) {
    const int64_t blob = (int64_t) basalt::kernels::cpu::q2_blob_bytes(n_embd, n_ff);
    uint8_t* experts = dev<uint8_t>((size_t) blob * (size_t) n_expert);
    put(experts, weight_bytes((size_t) blob * (size_t) n_expert, rng));
    std::vector<int32_t> ids((size_t) T * K);
    std::vector<int> perm((size_t) n_expert);
    std::iota(perm.begin(), perm.end(), 0);
    for (int t = 0; t < T; ++t) {
        std::shuffle(perm.begin(), perm.end(), rng);
        // rows share experts as real rows do: half the picks from a small common set
        for (int j = 0; j < K; ++j) ids[(size_t) t * K + j] = j < K / 2 ? (int32_t) ((t + j * 7) % 16) : perm[(size_t) j];
        std::sort(ids.begin() + (size_t) t * K, ids.begin() + (size_t) (t + 1) * K);
        ids.erase(std::unique(ids.begin() + (size_t) t * K, ids.begin() + (size_t) (t + 1) * K), ids.begin() + (size_t) (t + 1) * K);
        while ((int) ids.size() < (t + 1) * K) {   // refill duplicates with experts the row does not have
            const int32_t c = perm[(size_t) (ids.size() % (size_t) n_expert)];
            if (std::find(ids.begin() + (size_t) t * K, ids.end(), c) == ids.end()) ids.push_back(c);
            else std::shuffle(perm.begin(), perm.end(), rng);
        }
        ids.resize((size_t) T * K);
    }
    const std::vector<float> x = normal((size_t) T * n_embd, rng);
    float* dx = dev<float>(x.size());
    put(dx, x);
    const int64_t cap = (int64_t) T * K;
    int32_t* dids = dev<int32_t>((size_t) cap);
    unsigned long long* gptr = dev<unsigned long long>((size_t) cap);
    int32_t* gstart = dev<int32_t>((size_t) cap + 1);
    int32_t* counts = dev<int32_t>(4);
    int32_t* edst = dev<int32_t>((size_t) cap);
    int32_t* etok = dev<int32_t>((size_t) cap);
    uint8_t* xq = dev<uint8_t>((size_t) T * (size_t) (n_embd / 32) * 34);
    float* xs = dev<float>((size_t) T * (size_t) (n_embd / 32));
    uint8_t* scr = dev<uint8_t>(k::moe_hit_grouped_scratch_bytes(cap, n_embd, n_ff));
    float* out = dev<float>((size_t) cap * n_embd);
    auto run = [&](const int32_t* h_ids, const float* d_x, int rows) {
        ck(cudaMemcpy(dids, h_ids, (size_t) rows * K * 4, cudaMemcpyHostToDevice), "ids");
        k::moe_group_resident(dids, rows * K, K, experts, blob, gptr, gstart, counts, edst, etok, s);
        k::quantize_q8_0_scaled(d_x, xq, xs, (int64_t) rows * n_embd, s);
        k::moe_grouped_s2(gptr, gstart, counts, edst, etok, (int64_t) rows * K, (int64_t) rows * K, xq, xs, scr, out, s);
        return get(out, (size_t) rows * K * n_embd);
    };
    const std::vector<float> all = run(ids.data(), dx, T);
    bool ok = true;
    int bad_t = 0;
    for (int t = 0; t < T && ok; ++t) {
        const std::vector<float> one = run(ids.data() + (size_t) t * K, dx + (size_t) t * n_embd, 1);
        if (std::memcmp(one.data(), all.data() + (size_t) t * K * n_embd, (size_t) K * n_embd * 4) != 0) { ok = false; bad_t = t; }
    }
    char name[128], d[48];
    std::snprintf(name, sizeof name, "moe_grouped_s2 resident, %d rows x top-%d of %d (ff %d): each row == the row alone", T, K, n_expert, n_ff);
    std::snprintf(d, sizeof d, "row %d differs", bad_t);
    verdict(name, ok, ok ? "" : d);
    cudaFree(experts); cudaFree(dx); cudaFree(dids); cudaFree(gptr); cudaFree(gstart); cudaFree(counts); cudaFree(edst);
    cudaFree(etok); cudaFree(xq); cudaFree(xs); cudaFree(scr); cudaFree(out);
}

// the head's greedy pick, its probability and the id map over T rows against each row alone
void pick_rows(int nv, int T, cudaStream_t s, std::mt19937& rng) {
    const std::vector<float> lg = normal((size_t) T * nv, rng, 3.0f);
    float* dl = dev<float>(lg.size());
    put(dl, lg);
    std::vector<int32_t> map((size_t) nv);
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), rng);
    int32_t* dmap = dev<int32_t>(map.size());
    put(dmap, map);
    int* out = dev<int>((size_t) T);
    float* pr = dev<float>((size_t) T);
    if (!k::sample_greedy_top_prob(dl, T, nv, dmap, out, pr, s)) {
        std::printf("skip sample_greedy_top_prob: no thread-block clusters on this device\n");
        cudaFree(dl); cudaFree(dmap); cudaFree(out); cudaFree(pr);
        return;
    }
    const std::vector<int> ids = get(out, (size_t) T);
    const std::vector<float> ps = get(pr, (size_t) T);
    bool ok = true;
    int bad = 0;
    for (int t = 0; t < T && ok; ++t) {
        (void) k::sample_greedy_top_prob(dl + (size_t) t * nv, 1, nv, dmap, out, pr, s);
        const int id1 = get(out, 1)[0];
        const float p1 = get(pr, 1)[0];
        if (id1 != ids[(size_t) t] || std::memcmp(&p1, &ps[(size_t) t], 4) != 0) { ok = false; bad = t; }
    }
    char name[96], d[48];
    std::snprintf(name, sizeof name, "sample_greedy_top_prob %d rows of %d: each row == the row alone", T, nv);
    std::snprintf(d, sizeof d, "row %d differs", bad);
    verdict(name, ok, ok ? "" : d);
    cudaFree(dl); cudaFree(dmap); cudaFree(out); cudaFree(pr);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(1234);
    // the draft layer's Q8_0 projections at Qwen4-35B-A3B's widths: q (16 heads x 2 x 256), k/v (2 x 256), o, fc_*
    mmvq_rows(2048, 8192, s, rng);
    mmvq_rows(2048, 512, s, rng);
    mmvq_rows(4096, 2048, s, rng);
    mmvq_rows(2048, 2048, s, rng);
    // the draft head: the int8 main head's tier-0 subset (base rows and context rows) of the whole vocabulary
    w8a8_rows(2048, 248320, 40794, s, rng);
    // the norms over the embedding rows and over hc x n_embd hidden rows
    norm_rows(2048, 8, s, rng);
    norm_rows(4 * 2048, 8, s, rng);
    // the draft layer's routed experts: 256, top 8, width 512, over 8 and 32 rows
    moe_rows(2048, 512, 256, 8, 8, s, rng);
    moe_rows(2048, 512, 256, 8, 32, s, rng);
    pick_rows(40794, 8, s, rng);
    ck(cudaStreamSynchronize(s), "sync");
    std::printf("%s: %d failed\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
