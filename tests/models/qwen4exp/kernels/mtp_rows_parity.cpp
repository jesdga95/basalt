// tests/models/qwen4exp/kernels/mtp_rows_parity.cpp - the MTP draft layer's kernels that a batch draft runs over several
// slots' rows at once give each row the bits it gets alone: native_mmvq (Q8_0, 1..8 columns, and the streamed one-column
// read), the q8_1 quantization, both embedding gathers, the W8A8 head's subset rows, the grouped resident experts, the
// head's greedy pick with its probability (and its fallback), and the input branches' sum over the hc streams.  The
// chain's stop decision with the draft cap (mtp_chain_keep, read through the conditional handle its two kernels set)
// against the host's rule and cap and against the same kernel at cap 0.
// Synthetic weights at Qwen4-35B-A3B's MTP widths.  Exits 77 without a CUDA device.
#include "basalt/core/draft_cum.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
    k::i8p_pack(plane, n_in, n_out, s);   // the int8 rows as the bit planes the head reads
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
        k::i8p_head_rows(plane, n_in, n_out, dids, n_rows, key, 1, y, s);
        alone[j] = get(y, n_rows);
    }
    bool ok = true;
    int bad_c = 0, bad_j = 0;
    for (int c = 2; c <= 8 && ok; ++c) {
        k::w8a8_quantize(dx, key, n_in, c, s);
        k::i8p_head_rows(plane, n_in, n_out, dids, n_rows, key, c, y, s);
        const std::vector<float> h = get(y, (size_t) n_rows * c);
        for (int j = 0; j < c && ok; ++j)
            if (std::memcmp(h.data() + (size_t) j * n_rows, alone[j].data(), (size_t) n_rows * 4) != 0) { ok = false; bad_c = c; bad_j = j; }
    }
    char name[128], d[64];
    std::snprintf(name, sizeof name, "i8p_head_rows %d of %d x %d: ncols 2..8 == each column alone", n_rows, n_out, n_in);
    std::snprintf(d, sizeof d, "ncols %d column %d differs", bad_c, bad_j);
    verdict(name, ok, ok ? "" : d);
    cudaFree(plane); cudaFree(dids); cudaFree(dx); cudaFree(key); cudaFree(y);
}

// the q8_1 quantization of 2..8 columns against each column alone (the bytes the projections read)
void quant_rows(int n_in, cudaStream_t s, std::mt19937& rng) {
    const std::vector<float> x = normal((size_t) n_in * 8, rng);
    float* dx = dev<float>(x.size());
    put(dx, x);
    const size_t cb = k::native_q8_1_bytes(n_in, 1);
    uint8_t* xq = dev<uint8_t>(cb * 8);
    std::vector<std::vector<uint8_t>> alone(8);
    for (int j = 0; j < 8; ++j) {
        k::native_quantize_q8_1(dx + (size_t) j * n_in, xq, n_in, 1, s);
        alone[j] = get(xq, cb);
    }
    bool ok = true;
    for (int c = 2; c <= 8 && ok; ++c) {
        k::native_quantize_q8_1(dx, xq, n_in, c, s);
        const std::vector<uint8_t> h = get(xq, cb * c);
        for (int j = 0; j < c && ok; ++j) ok = std::memcmp(h.data() + (size_t) j * cb, alone[j].data(), cb) == 0;
    }
    char name[96];
    std::snprintf(name, sizeof name, "native_quantize_q8_1 %d: ncols 2..8 == each column alone", n_in);
    verdict(name, ok);
    cudaFree(dx); cudaFree(xq);
}

// the hidden and embedding branches' sum broadcast over the hc streams, T rows against each row alone
void broadcast_rows(int n_embd, int hc, int T, cudaStream_t s, std::mt19937& rng) {
    const std::vector<float> h = normal((size_t) T * hc * n_embd, rng), e = normal((size_t) T * n_embd, rng);
    float* dh = dev<float>(h.size());
    float* de = dev<float>(e.size());
    float* R = dev<float>(h.size());
    put(dh, h);
    put(de, e);
    k::add_streams_broadcast(dh, de, R, n_embd, hc, T, s);
    const std::vector<float> all = get(R, h.size());
    const size_t row = (size_t) hc * n_embd;
    bool ok = true;
    for (int t = 0; t < T && ok; ++t) {
        k::add_streams_broadcast(dh + (size_t) t * row, de + (size_t) t * n_embd, R, n_embd, hc, 1, s);
        ok = get(R, row) == std::vector<float>(all.begin() + (size_t) t * row, all.begin() + (size_t) (t + 1) * row);
    }
    char name[96];
    std::snprintf(name, sizeof name, "add_streams_broadcast %d rows of %d x %d: each row == the row alone", T, hc, n_embd);
    verdict(name, ok);
    cudaFree(dh); cudaFree(de); cudaFree(R);
}

// token ids for a gather test: repeats, gaps, both sides of `split`, and the table's last row
std::vector<int32_t> gather_ids(int n, int n_rows, int split, std::mt19937& rng) {
    std::vector<int32_t> ids;
    std::uniform_int_distribution<int> lo(0, split - 1), hi(split, n_rows - 1);
    for (int i = 0; (int) ids.size() < n; ++i) {
        const int32_t t = (i % 2) ? hi(rng) : lo(rng);
        ids.push_back(t);
        if (i % 5 == 0 && (int) ids.size() < n) ids.push_back(t);   // a repeat
    }
    ids[(size_t) n / 2] = n_rows - 1;
    return ids;
}

// the GGUF embedding's rows (Q8_0, a device table and its hot first rows) for T ids at once against each id alone
void embed_rows(int n_embd, int n_rows, int n_hot, int T, cudaStream_t s, std::mt19937& rng) {
    const size_t row = k::iq_row_bytes(kQ8_0, n_embd);
    uint8_t* table = dev<uint8_t>(row * (size_t) n_rows);
    put(table, weight_bytes(row * (size_t) n_rows, rng));
    uint8_t* hot = dev<uint8_t>(row * (size_t) n_hot);
    ck(cudaMemcpy(hot, table, row * (size_t) n_hot, cudaMemcpyDeviceToDevice), "hot");
    const std::vector<int32_t> ids = gather_ids(T, n_rows, n_hot, rng);
    int32_t* dids = dev<int32_t>(ids.size());
    put(dids, ids);
    float* y = dev<float>((size_t) T * n_embd);
    k::iq_embed_rows(kQ8_0, table, row, dids, T, n_embd, y, s, hot, n_hot);
    const std::vector<float> all = get(y, (size_t) T * n_embd);
    bool ok = true;
    for (int t = 0; t < T && ok; ++t) {
        k::iq_embed_rows(kQ8_0, table, row, dids + t, 1, n_embd, y, s, hot, n_hot);
        ok = get(y, (size_t) n_embd) == std::vector<float>(all.begin() + (size_t) t * n_embd, all.begin() + (size_t) (t + 1) * n_embd);
    }
    char name[112];
    std::snprintf(name, sizeof name, "iq_embed_rows Q8_0 %d ids of %d rows (%d hot): each row == the id alone", T, n_rows, n_hot);
    verdict(name, ok);
    cudaFree(table); cudaFree(hot); cudaFree(dids); cudaFree(y);
}

// the S2/S4/S8 embedding's rows for T ids at once against each id alone (with and without group offsets)
void code_embed_rows(int n_embd, int n_rows, int code_bits, int group, bool offsets, int T, cudaStream_t s, std::mt19937& rng) {
    const uint64_t row_codes = (uint64_t) n_embd / (8 / code_bits), row_groups = (uint64_t) n_embd / group;
    uint8_t* codes = dev<uint8_t>(row_codes * (size_t) n_rows);
    put(codes, weight_bytes(row_codes * (size_t) n_rows, rng));
    float* sc = dev<float>(row_groups * (size_t) n_rows);
    put(sc, normal(row_groups * (size_t) n_rows, rng, 0.05f));
    float* of = offsets ? dev<float>(row_groups * (size_t) n_rows) : nullptr;
    if (of) put(of, normal(row_groups * (size_t) n_rows, rng, 0.05f));
    const std::vector<int32_t> ids = gather_ids(T, n_rows, n_rows / 2, rng);
    int32_t* dids = dev<int32_t>(ids.size());
    put(dids, ids);
    float* y = dev<float>((size_t) T * n_embd);
    const int bias = 1 << (code_bits - 1);
    k::embedding_gather_dev(codes, sc, of, dids, T, n_embd, code_bits, bias, group, row_codes, row_groups, y, s);
    const std::vector<float> all = get(y, (size_t) T * n_embd);
    bool ok = true;
    for (int t = 0; t < T && ok; ++t) {
        k::embedding_gather_dev(codes, sc, of, dids + t, 1, n_embd, code_bits, bias, group, row_codes, row_groups, y, s);
        ok = get(y, (size_t) n_embd) == std::vector<float>(all.begin() + (size_t) t * n_embd, all.begin() + (size_t) (t + 1) * n_embd);
    }
    char name[112];
    std::snprintf(name, sizeof name, "embedding_gather_dev S%d group %d%s, %d ids: each row == the id alone", code_bits, group,
                  offsets ? " offsets" : "", T);
    verdict(name, ok);
    cudaFree(codes); cudaFree(sc); if (of) cudaFree(of); cudaFree(dids); cudaFree(y);
}

// the pick's fallback (greedy sample_tokens, the pick's probability, the subset map) over T rows against each row alone,
// on logits with tied maxima and masked (-inf) rows
void fallback_pick_rows(int nv, int T, cudaStream_t s, std::mt19937& rng) {
    std::vector<float> lg = normal((size_t) T * nv, rng, 3.0f);
    const float ninf = -std::numeric_limits<float>::infinity();
    std::uniform_int_distribution<int> col(0, nv - 1);
    for (int t = 0; t < T; ++t) {
        float* r = lg.data() + (size_t) t * nv;
        for (int i = 0; i < nv / 16; ++i) r[col(rng)] = ninf;   // masked holes
        const float top = *std::max_element(r, r + nv) + 1.0f;
        r[col(rng)] = top;   // a tie at the maximum
        r[col(rng)] = top;
        if (t == 0) r[0] = r[nv - 1] = top + 1.0f;   // a tie at the ends
    }
    float* dl = dev<float>(lg.size());
    put(dl, lg);
    std::vector<int32_t> map((size_t) nv);
    std::iota(map.begin(), map.end(), 0);
    std::shuffle(map.begin(), map.end(), rng);
    int32_t* dmap = dev<int32_t>(map.size());
    put(dmap, map);
    int* out = dev<int>((size_t) T);
    float* pr = dev<float>((size_t) T);
    k::SamplerParams sp;
    sp.greedy = true;
    sp.temperature = 0.0f;
    auto pick = [&](const float* l, int rows) {
        k::sample_tokens(l, rows, nv, nullptr, 0, sp, out, s);
        k::row_top_prob(l, rows, nv, out, pr, s);
        k::map_ids(out, dmap, rows, s);
    };
    pick(dl, T);
    const std::vector<int> ids = get(out, (size_t) T);
    const std::vector<float> ps = get(pr, (size_t) T);
    bool ok = true;
    int bad = 0;
    for (int t = 0; t < T && ok; ++t) {
        pick(dl + (size_t) t * nv, 1);
        const int id1 = get(out, 1)[0];
        const float p1 = get(pr, 1)[0];
        if (id1 != ids[(size_t) t] || std::memcmp(&p1, &ps[(size_t) t], 4) != 0) { ok = false; bad = t; }
    }
    char name[112], d[48];
    std::snprintf(name, sizeof name, "greedy sample_tokens + row_top_prob + map_ids %d rows of %d (ties, holes): each row == the row alone", T, nv);
    std::snprintf(d, sizeof d, "row %d differs", bad);
    verdict(name, ok, ok ? "" : d);
    cudaFree(dl); cudaFree(dmap); cudaFree(out); cudaFree(pr);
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
    // each row's K distinct experts, the first half from a small set every row draws on (an expert several rows share),
    // the rest from all of them
    std::vector<int32_t> ids;
    std::uniform_int_distribution<int> any(0, n_expert - 1), common(0, 5);
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> row;
        while ((int) row.size() < K) {
            const int32_t e = (int) row.size() < K / 2 ? common(rng) : any(rng);
            if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
        }
        ids.insert(ids.end(), row.begin(), row.end());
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

// The device buffers the chain-stop kernels read and write, as the drafter lays them out: th_bits is the threshold,
// the DraftRule, then the draft cap; the step end writes its probability into the history it reads (out_p == hist).
struct ChainBufs {
    static constexpr int kRows = 64;   // the rows the pick indexes
    int32_t *ids, *row, *th, *tok, *out, *flag, *ftok;
    float *probs, *hist, *fp;
};

// A graph that runs the kernel under test (mtp_draft_cond, or mtp_step_end with one handle) at draft j, then an IF
// node on its handle whose body is a step end without handles writing ids[row] to flag[0]: after a launch, flag[0] is
// set exactly when the kernel kept the chain.  Null when the build has no conditional graph nodes.
cudaGraphExec_t keep_graph(bool step_end, int j, const ChainBufs& b, cudaStream_t s) {
    cudaGraph_t top = nullptr;
    cudaGraphConditionalHandle h{};
    ck(cudaGraphCreate(&top, 0), "graph");
    ck(cudaGraphConditionalHandleCreate(&h, top, 0, cudaGraphCondAssignDefault), "handle");   // 0 at every launch
    const unsigned long long hv = (unsigned long long) h;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    const bool rec = step_end ? k::mtp_step_end(b.ids, b.row, b.tok, b.out, j, b.probs, b.hist, &hv, 1, b.th, b.hist, s)
                              : k::mtp_draft_cond(&hv, 1, b.probs, b.row, b.th, s, b.hist, j);
    cudaGraph_t g0 = nullptr;
    ck(cudaStreamEndCapture(s, &g0), "end capture");
    if (!rec) {
        if (g0) cudaGraphDestroy(g0);
        cudaGraphDestroy(top);
        return nullptr;
    }
    cudaGraphNode_t first = nullptr;
    ck(cudaGraphAddChildGraphNode(&first, top, nullptr, 0, g0), "child");
    cudaGraphDestroy(g0);
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h;
    np.conditional.type = cudaGraphCondTypeIf;
    np.conditional.size = 1;
    cudaGraphNode_t node = nullptr;
    ck(cudaGraphAddNode(&node, top, &first, nullptr, 1, &np), "conditional");
    ck(cudaStreamBeginCaptureToGraph(s, np.conditional.phGraph_out[0], nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
       "body capture");
    (void) k::mtp_step_end(b.ids, b.row, b.ftok, b.flag, 0, b.probs, b.fp, nullptr, 0, b.th, b.hist, s);
    cudaGraph_t body = nullptr;
    ck(cudaStreamEndCapture(s, &body), "body end");
    cudaGraphExec_t exec = nullptr;
    ck(cudaGraphInstantiate(&exec, top, 0), "instantiate");
    cudaGraphDestroy(top);
    return exec;
}

// One launch with draft cap `cap`: the decision, and the step end's token, mapped output and probability at j.
struct ChainRun { bool keep; int32_t tok, out; float p; };
ChainRun chain_launch(cudaGraphExec_t g, const ChainBufs& b, int cap, int j, cudaStream_t s) {
    ck(cudaMemcpyAsync(b.th + 1 + basalt::core::kDraftRuleWords, &cap, 4, cudaMemcpyHostToDevice, s), "cap");
    ck(cudaMemsetAsync(b.flag, 0xFF, 4, s), "flag");
    ck(cudaMemsetAsync(b.tok, 0xFF, 4, s), "tok");
    ck(cudaMemsetAsync(b.out, 0xFF, (size_t) basalt::core::kDraftRuleMax * 4, s), "out");
    ck(cudaGraphLaunch(g, s), "launch");
    ChainRun r{};
    int32_t flag = -1;
    ck(cudaMemcpyAsync(&flag, b.flag, 4, cudaMemcpyDeviceToHost, s), "flag back");
    ck(cudaMemcpyAsync(&r.tok, b.tok, 4, cudaMemcpyDeviceToHost, s), "tok back");
    ck(cudaMemcpyAsync(&r.out, b.out + j, 4, cudaMemcpyDeviceToHost, s), "out back");
    ck(cudaMemcpyAsync(&r.p, b.hist + j, 4, cudaMemcpyDeviceToHost, s), "p back");
    ck(cudaStreamSynchronize(s), "chain sync");
    r.keep = flag >= 0;
    return r;
}

// The host's decision after draft j, as MtpDrafter::draft_rows bounds its wait loop: step j + 1 runs while it is
// under the cap and the rule (DraftRule when on, else draft_keep on the MTP bins) keeps draft j.
bool host_chain_keep(const float* pr, int j, float th, const basalt::core::DraftRule& r, int cap) {
    namespace dc = basalt::core;
    if (cap > 0 && j + 1 >= cap) return false;
    return r.on > 0.5f ? dc::draft_rule_keep(pr, j, r) : dc::draft_keep(dc::DraftCumTable::Mtp, pr, j, th);
}

// A draft's probability: uniform, high (the top bins), a bin edge or the float beside one, or upper-middle.
float draft_prob(std::mt19937& rng) {
    static constexpr float kEdges[] = {0.30f, 0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.99f};
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    switch (std::uniform_int_distribution<int>(0, 3)(rng)) {
        case 0: return u(rng);
        case 1: return 0.95f + 0.05f * u(rng);
        case 2: {
            const float e = kEdges[std::uniform_int_distribution<int>(0, 6)(rng)];
            const int side = std::uniform_int_distribution<int>(-1, 1)(rng);
            return side == 0 ? e : std::nextafter(e, side < 0 ? 0.0f : 1.0f);
        }
        default: return 0.6f + 0.4f * u(rng);
    }
}

// mtp_chain_keep with the draft cap, through both kernels that set the chain's conditional handle, at every draft
// j a chain can end at, over random probability histories with the cumulative rule (thresholds including the product
// itself and the float above it) and with DraftRule (random survival and convex round costs).  Each history runs at
// caps 0 (none), 1..kVerifySegMaxT and one above every j; each decision is compared with the host's and with the same
// launch at cap 0 (the kernel's arithmetic without the cap), and the step end's token and probability with the pick.
void chain_keep_cap(cudaStream_t s, std::mt19937& rng) {
    namespace dc = basalt::core;
    constexpr int kSteps = dc::kDraftRuleMax - 1;   // draft j of a chain ends at j < kSteps
    constexpr int kHist = 128;                       // histories per rule, kernel and j
    constexpr int kW = 2 + dc::kDraftRuleWords;      // threshold, rule, cap
    ChainBufs b{};
    b.ids = dev<int32_t>(ChainBufs::kRows); b.row = dev<int32_t>(1); b.th = dev<int32_t>(kW);
    b.tok = dev<int32_t>(1); b.out = dev<int32_t>(dc::kDraftRuleMax); b.flag = dev<int32_t>(1); b.ftok = dev<int32_t>(1);
    b.probs = dev<float>(ChainBufs::kRows); b.hist = dev<float>(dc::kDraftRuleMax); b.fp = dev<float>(1);
    const auto free_bufs = [&] {
        cudaFree(b.ids); cudaFree(b.row); cudaFree(b.th); cudaFree(b.tok); cudaFree(b.out); cudaFree(b.flag);
        cudaFree(b.ftok); cudaFree(b.probs); cudaFree(b.hist); cudaFree(b.fp);
    };
    std::vector<int> caps;
    for (int c = 0; c <= k::kVerifySegMaxT; ++c) caps.push_back(c);
    caps.push_back(dc::kDraftRuleMax);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::uniform_int_distribution<int32_t> tok_d(0, 248319), row_d(0, ChainBufs::kRows - 1);
    for (int rule_on = 0; rule_on < 2; ++rule_on) {
        for (int se = 0; se < 2; ++se) {
            long n = 0, bad_cpu = 0, bad_prev = 0, kept = 0, kept_capped = 0, cut = 0, ties = 0, bad_tok = 0;
            double p_abs = 0.0, p_rel = 0.0, p_abs_prev = 0.0, p_rel_prev = 0.0;
            int first_j = -1, first_cap = -1;
            for (int j = 0; j < kSteps; ++j) {
                const cudaGraphExec_t g = keep_graph(se != 0, j, b, s);
                if (!g) {
                    std::printf("skip mtp_chain_keep with the draft cap: no conditional graph nodes in this build\n");
                    free_bufs();
                    return;
                }
                for (int hi = 0; hi < kHist; ++hi) {
                    float pr[dc::kDraftRuleMax] = {};
                    for (int i = 0; i <= j; ++i) pr[i] = draft_prob(rng);
                    dc::DraftRule r{};
                    r.on = rule_on ? 1.0f : 0.0f;   // off: its other fields are set and must be ignored
                    const bool sure = u(rng) < 0.5f;   // high measured survival: longer chains
                    for (int i = 0; i < dc::kDraftRuleMax; ++i) r.hist[i] = sure ? 0.7f + 0.28f * u(rng) : 0.05f + 0.9f * u(rng);
                    const float a = 10.0f + 30.0f * u(rng), slope = 0.05f + 8.0f * u(rng), gamma = 0.8f + 0.8f * u(rng);
                    r.cost[0] = 5.0f + 25.0f * u(rng);
                    for (int t = 1; t < dc::kDraftRuleMax + 2; ++t) r.cost[t] = a + slope * std::pow((float) t, gamma);
                    float c = 1.0f;   // draft_keep's product, in its order
                    for (int i = 0; i <= j; ++i) c = c * dc::draft_cum_acc(dc::DraftCumTable::Mtp, pr[i]);
                    float th;
                    const int pick = std::uniform_int_distribution<int>(0, 7)(rng);
                    const bool tie = !rule_on && pick >= 6;
                    if (pick == 0) th = dc::kDraftCumBase0;
                    else if (pick == 1) th = 0.25f;
                    else if (pick == 2) th = 0.525f;
                    else if (pick == 6) th = c;                        // kept: the product equals the threshold
                    else if (pick == 7) th = std::nextafter(c, 2.0f);  // stopped: the threshold one float above
                    else th = 0.005f + 0.9f * u(rng);
                    ties += tie ? (long) caps.size() : 0;
                    std::vector<int32_t> blk(kW, 0);
                    std::memcpy(&blk[0], &th, 4);
                    std::memcpy(&blk[1], &r, sizeof r);
                    std::vector<float> hist(dc::kDraftRuleMax, 0.0f), probs(ChainBufs::kRows);
                    for (int i = 0; i < j; ++i) hist[i] = pr[i];
                    for (auto& v : probs) v = u(rng);
                    std::vector<int32_t> ids(ChainBufs::kRows);
                    for (auto& v : ids) v = tok_d(rng);
                    const int32_t row = row_d(rng);
                    probs[row] = pr[j];
                    put(b.th, blk); put(b.hist, hist); put(b.probs, probs); put(b.ids, ids); put(b.row, std::vector<int32_t>{row});
                    const ChainRun r0 = chain_launch(g, b, 0, j, s);
                    for (const int cap : caps) {
                        const ChainRun rc = cap == 0 ? r0 : chain_launch(g, b, cap, j, s);
                        const bool cpu = host_chain_keep(pr, j, th, r, cap);
                        const bool prev = r0.keep && (cap == 0 || j + 1 < cap);
                        ++n;
                        kept += rc.keep;
                        kept_capped += rc.keep && cap > 0;
                        cut += r0.keep && !rc.keep;
                        if ((rc.keep != cpu || rc.keep != prev) && first_j < 0) { first_j = j; first_cap = cap; }
                        bad_cpu += rc.keep != cpu;
                        bad_prev += rc.keep != prev;
                        if (se) {
                            bad_tok += rc.tok != ids[row] || rc.out != ids[row] || rc.tok != r0.tok;
                            const double ea = std::fabs((double) rc.p - (double) pr[j]);
                            const double eb = std::fabs((double) rc.p - (double) r0.p);
                            p_abs = std::max(p_abs, ea);
                            p_rel = std::max(p_rel, ea / std::max(std::fabs((double) pr[j]), 1e-30));
                            p_abs_prev = std::max(p_abs_prev, eb);
                            p_rel_prev = std::max(p_rel_prev, eb / std::max(std::fabs((double) r0.p), 1e-30));
                        }
                    }
                }
                cudaGraphExecDestroy(g);
            }
            const bool ok = bad_cpu == 0 && bad_prev == 0 && bad_tok == 0 && p_abs == 0.0 && p_abs_prev == 0.0 &&
                            kept_capped > 0 && kept < n && cut > 0;
            char name[160], d[384];
            std::snprintf(name, sizeof name, "mtp_chain_keep with the draft cap (%s, %s): == the host rule + cap, == cap 0 below the cap",
                          rule_on ? "DraftRule" : "cumulative rule", se ? "mtp_step_end" : "mtp_draft_cond");
            int o = std::snprintf(d, sizeof d, "%ld decisions (j 0..%d, caps 0..%d and %d), %ld differ from the host, %ld from cap 0; "
                                  "%ld kept (%ld under a cap), %ld cut by the cap, %ld at the threshold",
                                  n, kSteps - 1, k::kVerifySegMaxT, dc::kDraftRuleMax, bad_cpu, bad_prev, kept, kept_capped,
                                  cut, ties);
            if (se)
                o += std::snprintf(d + o, sizeof d - (size_t) o, "; token %ld differ, probability max abs %g rel %g vs the pick, "
                                   "abs %g rel %g vs cap 0", bad_tok, p_abs, p_rel, p_abs_prev, p_rel_prev);
            if (first_j >= 0) std::snprintf(d + o, sizeof d - (size_t) o, "; first at j %d cap %d", first_j, first_cap);
            verdict(name, ok, d);
        }
    }
    free_bufs();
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
    // the kernels built per shape (the experts' widths) run Qwen4-35B-A3B's
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    // the draft layer's Q8_0 projections at Qwen4-35B-A3B's widths: q (16 heads x 2 x 256), k/v (2 x 256), o, fc_*
    mmvq_rows(2048, 8192, s, rng);
    mmvq_rows(2048, 512, s, rng);
    mmvq_rows(4096, 2048, s, rng);
    mmvq_rows(2048, 2048, s, rng);
    // the draft head: the int8 main head's tier-0 subset (base rows and context rows) of the whole vocabulary
    w8a8_rows(2048, 248320, 40794, s, rng);
    w8a8_rows(2048, 248320, 106568, s, rng);   // tier 1: every subset row
    // the norms over the embedding rows and over hc x n_embd hidden rows
    norm_rows(2048, 8, s, rng);
    norm_rows(4 * 2048, 8, s, rng);
    // the draft layer's routed experts: 256, top 8, width 512, over 2..8 rows (a pass plans at most 128 picks)
    for (int T = 2; T <= 8; ++T) moe_rows(2048, 512, 256, 8, T, s, rng);
    pick_rows(40794, 8, s, rng);
    pick_rows(106568, 8, s, rng);
    // the slot pass's quantizations (embedding and hidden width, the attention output's) and the branches' sum
    quant_rows(2048, s, rng);
    quant_rows(4096, s, rng);
    broadcast_rows(2048, 4, 64, s, rng);
    // the slot pass's embedding rows: the GGUF table the pack ships (Q8_0, hot first rows) and the S-code table
    embed_rows(2048, 12288, 8192, 64, s, rng);
    code_embed_rows(2048, 4096, 4, 32, false, 64, s, rng);
    code_embed_rows(2048, 4096, 2, 64, true, 64, s, rng);
    // the head pick's fallback at both tier widths
    fallback_pick_rows(40794, 8, s, rng);
    fallback_pick_rows(106568, 8, s, rng);
    // the draft chain's stop decision with the draft cap
    chain_keep_cap(s, rng);
    ck(cudaStreamSynchronize(s), "sync");
    std::printf("%s: %d failed\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
