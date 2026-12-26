// src/models/hy4flash/kernels/kernels_parity_mla.cpp - the Hy4-flash kernels parity test's attention checks: the MLA
// preparation and attention with a sink over each cache type, the query launch, the sparse layer at a long context,
// a chunk of rows over compressed caches, and the attention kernels' microbench.
#include "kernels_parity_common.hpp"

#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::hy4flash;

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_f16(float f) { return __half_as_ushort(__float2half_rn(f)); }
float from_f16(uint16_t b) { return __half2float(__ushort_as_half(b)); }

// a reference for the attention of one row over `cells` of a cache (given as floats)
std::vector<double> ref_attend(const std::vector<float>& qcur, const std::vector<float>& cache, const std::vector<int>& cells, int h,
                               const MlaArgs& a, float sink) {
    const int W = a.rank + a.rope, n = (int) cells.size();
    std::vector<double> s(n);
    double m = sink;
    for (int j = 0; j < n; ++j) {
        double d = 0;
        for (int c = 0; c < W; ++c) d += (double) qcur[(size_t) h * W + c] * cache[(size_t) cells[j] * W + c];
        s[j] = d * a.scale;
        m = std::max(m, s[j]);
    }
    double den = std::exp(sink - m);
    for (int j = 0; j < n; ++j) { s[j] = std::exp(s[j] - m); den += s[j]; }
    std::vector<double> o(a.rank);
    for (int c = 0; c < a.rank; ++c) {
        double acc = 0;
        for (int j = 0; j < n; ++j) acc += s[j] * cache[(size_t) cells[j] * W + c];
        o[c] = acc / den;
    }
    return o;
}

}  // namespace

namespace hy4flash_kernels_parity_detail {

void test_mla() {
    // 1: three rows at pos0, a window ring; 2: the rows over explicit cell lists; both with fp32 and BF16 caches
    for (auto [heads, base_f, ring] : {std::tuple<int, float, int>{32, 1e7f, 0}, {64, 1e4f, 700}}) {
        MlaArgs a;
        a.heads = heads;
        a.rope_base = base_f;
        const int W = a.rank + a.rope, Q = a.nope + a.rope, T = 12, pos0 = 650, cap = ring ? ring : 1000;
        std::vector<float> q = randn((size_t) T * heads * Q), qabs = randn((size_t) T * heads * a.rank, 0.3f), kvraw = randn((size_t) T * W),
                           norm = randn(a.rank, 0.2f), sinks = randn(heads, 1.f), cache0 = randn((size_t) cap * W, 0.5f);
        for (auto& v : norm) v += 1.f;
        for (int bf = 0; bf < 2; ++bf) {
            float *dq = dev(q), *dqa = dev(qabs), *dkv = dev(kvraw), *dn = dev(norm), *ds = dev(sinks);
            float *dqcur = devf((size_t) T * heads * W), *dlat = devf((size_t) T * heads * a.rank);
            std::vector<float> cache = cache0;
            std::vector<uint16_t> cbf(cache.size());
            for (size_t i = 0; i < cache.size(); ++i) cbf[i] = to_f16(cache[i]);
            float* dc32 = dev(cache);
            uint16_t* dc16 = dev(cbf);
            if (bf) mla_prepare(dq, dqa, dkv, dn, a, pos0, T, ring, dqcur, dc16, nullptr);
            else mla_prepare(dq, dqa, dkv, dn, a, pos0, T, ring, dqcur, dc32, nullptr);
            std::vector<float> qcur = host(dqcur, (size_t) T * heads * W);
            std::vector<float> rows32 = bf ? std::vector<float>() : host(dc32, cache.size());
            if (bf) {
                std::vector<uint16_t> r = host(dc16, cbf.size());
                rows32.resize(r.size());
                for (size_t i = 0; i < r.size(); ++i) rows32[i] = from_f16(r[i]);
            }
            // references: query rows and cache rows
            std::vector<double> rq((size_t) T * heads * W);
            bool rows_ok = true;
            for (int t = 0; t < T; ++t) {
                const int pos = pos0 + t;
                auto rot = [&](const float* p, double* o) {
                    for (int i = 0; i < a.rope / 2; ++i) {
                        const double th = pos * std::pow((double) base_f, -2.0 * i / a.rope);
                        o[2 * i] = p[2 * i] * std::cos(th) - p[2 * i + 1] * std::sin(th);
                        o[2 * i + 1] = p[2 * i] * std::sin(th) + p[2 * i + 1] * std::cos(th);
                    }
                };
                for (int h = 0; h < heads; ++h) {
                    for (int c = 0; c < a.rank; ++c) rq[((size_t) t * heads + h) * W + c] = qabs[((size_t) t * heads + h) * a.rank + c];
                    rot(&q[((size_t) t * heads + h) * Q + a.nope], &rq[((size_t) t * heads + h) * W + a.rank]);
                }
                double ss = 0;
                for (int c = 0; c < a.rank; ++c) ss += (double) kvraw[(size_t) t * W + c] * kvraw[(size_t) t * W + c];
                const double rs = 1.0 / std::sqrt(ss / a.rank + a.rms_eps);
                std::vector<double> row(W);
                for (int c = 0; c < a.rank; ++c) row[c] = kvraw[(size_t) t * W + c] * rs * norm[c];
                rot(&kvraw[(size_t) t * W + a.rank], &row[a.rank]);
                const size_t cell = ring ? pos % ring : pos;
                for (int c = 0; c < W; ++c) {
                    const double got = rows32[cell * W + c];
                    rows_ok = rows_ok && std::fabs(got - row[c]) <= (bf ? 6e-5 + 1e-3 * std::fabs(row[c]) : 6e-5 + 3e-5 * std::fabs(row[c]));   // the rotation's angle is fp32
                }
            }
            std::vector<float> qcur_ref(rq.begin(), rq.end());
            report(bf ? "mla_prepare query (fp16 run)" : "mla_prepare query", qcur, rq, 3e-5);
            std::printf("%-30s %s\n", bf ? "mla_prepare rows (fp16)" : "mla_prepare rows", rows_ok ? "ok" : "FAIL");
            failures += !rows_ok;
            // attention: row t over the last (up to) 512 positions, or over a given list
            std::vector<int32_t> firsts(T), counts(T), cells_list;
            const int stride = 1100;
            cells_list.assign((size_t) T * stride, 0);
            const int max_cells = 1100;
            void* work = nullptr;
            cudaMalloc(&work, mla_attend_work_bytes(heads, max_cells, T));
            cudaMemset(work, 0, mla_attend_work_bytes(heads, max_cells, T));
            std::vector<int32_t> fill(T, 0);
            for (int use_cells = 0; use_cells < 3; ++use_cells) {   // spans, cell lists, lists with some rows filled (spans from 0)
                std::vector<std::vector<int>> lists(T);
                for (int t = 0; t < T; ++t) {
                    const int pos = pos0 + t;
                    if (!use_cells) {
                        const int first = ring ? std::max(0, pos + 1 - 512) : 0;
                        firsts[t] = first;
                        counts[t] = pos + 1 - first;
                        for (int j = 0; j < counts[t]; ++j) lists[t].push_back(ring ? (first + j) % ring : first + j);
                    } else {   // every 3rd cell of the cap: a selection
                        firsts[t] = 0;
                        fill[t] = 0;
                        if (use_cells == 2 && t % 4 == 1) {   // a filled row: cells 0..pos, its list ignored
                            counts[t] = fill[t] = pos + 1;
                            for (int j = 0; j < counts[t]; ++j) lists[t].push_back(j);
                            for (int j = 0; j < stride; ++j) cells_list[(size_t) t * stride + j] = cap - 1;
                            continue;
                        }
                        for (int c = t % 3; c < cap && (int) lists[t].size() < 900 + t; c += 3) lists[t].push_back(c);
                        counts[t] = (int) lists[t].size();
                        for (int j = 0; j < counts[t]; ++j) cells_list[(size_t) t * stride + j] = lists[t][j];
                    }
                }
                int32_t *df = dev(firsts), *dcnt = dev(counts), *dcl = dev(cells_list), *dfill = dev(fill);
                RowSpans rs;
                rs.firsts = df;
                rs.counts = dcnt;
                rs.cells = use_cells ? dcl : nullptr;
                rs.cells_stride = stride;
                rs.fill = use_cells == 2 ? dfill : nullptr;
                const int rg = use_cells ? 0 : ring;
                std::vector<double> ref;
                for (int t = 0; t < T; ++t)
                    for (int h = 0; h < heads; ++h) {
                        std::vector<float> qrow(qcur.begin() + (size_t) t * heads * W, qcur.begin() + (size_t) (t + 1) * heads * W);
                        std::vector<double> o = ref_attend(qrow, rows32, lists[t], h, a, sinks[h]);
                        ref.insert(ref.end(), o.begin(), o.end());
                    }
                const char* mode = use_cells == 0 ? ", spans" : use_cells == 1 ? ", cell lists" : ", lists + filled";
                // all T rows: a BF16 chunk (more than 8 rows) takes the tensor-core kernel (fp16 query and probabilities), fp32 two
                // launches of the chunked kernel; then a window of the first 6 rows
                if (bf) mla_attend(dqcur, dc16, rs, T, ds, a, rg, max_cells, work, dlat, nullptr);
                else mla_attend(dqcur, dc32, rs, T, ds, a, rg, max_cells, work, dlat, nullptr);
                std::vector<float> got = host(dlat, (size_t) T * heads * a.rank);
                char name[96];
                std::snprintf(name, sizeof name, "mla_attend %d heads%s%s", heads, mode, bf ? ", fp16 chunk" : "");
                report(name, got, ref, bf ? 1e-3 : 1e-4);
                if (bf) std::printf("%-30s %016llx\n", "  output hash", (unsigned long long) fnv(got));
                const int TW = 6;
                if (bf) mla_attend(dqcur, dc16, rs, TW, ds, a, rg, max_cells, work, dlat, nullptr);
                else mla_attend(dqcur, dc32, rs, TW, ds, a, rg, max_cells, work, dlat, nullptr);
                std::vector<float> win = host(dlat, (size_t) TW * heads * a.rank);
                std::snprintf(name, sizeof name, "  window of %d%s", TW, bf ? " (fp16)" : "");
                report(name, win, std::vector<double>(ref.begin(), ref.begin() + win.size()), 1e-5);
                if (!bf) {   // the chunked kernel's rows in the window are the T-row call's
                    const bool same = std::memcmp(win.data(), got.data(), win.size() * 4) == 0;
                    std::printf("%-30s %s\n", "  window width", same ? "bitwise" : "FAIL");
                    failures += !same;
                }
                {   // row independence: row 1 alone against row 1 of the window
                    float* d1 = devf((size_t) heads * a.rank);
                    RowSpans r1 = rs;
                    r1.firsts = df + 1;
                    r1.counts = dcnt + 1;
                    r1.cells = use_cells ? dcl + stride : nullptr;
                    r1.fill = use_cells == 2 ? dfill + 1 : nullptr;
                    if (bf) mla_attend(dqcur + (size_t) heads * W, dc16, r1, 1, ds, a, rg, max_cells, work, d1, nullptr);
                    else mla_attend(dqcur + (size_t) heads * W, dc32, r1, 1, ds, a, rg, max_cells, work, d1, nullptr);
                    const bool same = std::memcmp(host(d1, (size_t) heads * a.rank).data(), win.data() + (size_t) heads * a.rank, (size_t) heads * a.rank * 4) == 0;
                    std::printf("%-30s %s\n", "  row independence", same ? "bitwise" : "FAIL");
                    failures += !same;
                    cudaFree(d1);
                }
            }
            cudaFree(work);
        }
    }
}

static double e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp((double) m, -9);
    return (b & 0x80) ? -v : v;
}

static uint8_t e4m3_rn(double x) {
    uint8_t best = 0;
    double bd = 1e300;
    for (int b = 0; b < 127; ++b) {
        const double d = std::fabs(std::fabs(x) - e4m3((uint8_t) b));
        if (d < bd || (d == bd && (b & 1) == 0)) { bd = d; best = (uint8_t) b; }
    }
    return (uint8_t) (best | (std::signbit(x) ? 0x80 : 0));
}

void test_fp8() {
    MlaArgs a;
    a.heads = 32;
    const int W = a.rank + a.rope, Q = a.nope + a.rope, T = 3, pos0 = 100, cap = 400;
    std::vector<float> q = randn((size_t) T * a.heads * Q), qabs = randn((size_t) T * a.heads * a.rank, 0.3f), kvraw = randn((size_t) T * W, 2.f),
                       norm = randn(a.rank, 0.5f), sinks = randn(a.heads);
    for (auto& v : norm) v += 1.f;
    for (int c = 0; c < 128; ++c) norm[(size_t) c] *= 1e-5f;   // a group under the scale's floor
    float *dq = dev(q), *dqa = dev(qabs), *dkv = dev(kvraw), *dn = dev(norm), *ds = dev(sinks);
    float *dqcur = devf((size_t) T * a.heads * W), *dlat = devf((size_t) T * a.heads * a.rank);
    uint8_t* dc = nullptr;
    cudaMalloc(&dc, (size_t) cap * kFp8RowBytes);
    cudaMemset(dc, 0, (size_t) cap * kFp8RowBytes);
    mla_prepare(dq, dqa, dkv, dn, a, pos0, T, 0, dqcur, dc, nullptr);
    std::vector<uint8_t> rows = host(dc, (size_t) cap * kFp8RowBytes);
    // decoded rows (what the attention reads) and a check of the rows against the fp32 preparation
    std::vector<float> dec((size_t) cap * W, 0.f);
    bool ok = true;
    for (int t = 0; t < T; ++t) {
        const uint8_t* row = &rows[(size_t) (pos0 + t) * kFp8RowBytes];
        double ss = 0;
        for (int c = 0; c < a.rank; ++c) ss += (double) kvraw[(size_t) t * W + c] * kvraw[(size_t) t * W + c];
        const double rs = 1.0 / std::sqrt(ss / a.rank + a.rms_eps);
        const float* scales = reinterpret_cast<const float*>(row + 512);
        for (int g = 0; g < 4; ++g) {
            // vLLM's rule over the BF16 latent: scale 2^ceil(log2(max(amax / 448, 1e-4))), codes E4M3(v / scale) to nearest even
            std::vector<double> v(128);
            double amax = 0;
            for (int c = 0; c < 128; ++c) {
                const int k = g * 128 + c;
                v[(size_t) c] = from_bf16(to_bf16((float) (kvraw[(size_t) t * W + k] * rs * norm[k])));
                amax = std::max(amax, std::fabs(v[(size_t) c]));
            }
            int e;
            const double fr = std::frexp(std::max(amax / 448.0, 1e-4), &e);
            const double scale = std::ldexp(1.0, fr == 0.5 ? e - 1 : e);
            ok = ok && scales[g] == (float) scale;
            for (int c = 0; c < 128; ++c) {
                const int k = g * 128 + c;
                ok = ok && row[k] == e4m3_rn(v[(size_t) c] / scale);
                const double got = e4m3(row[k]) * scales[g];
                dec[(size_t) (pos0 + t) * W + k] = (float) got;
                ok = ok && from_bf16(to_bf16((float) got)) == (float) got;   // decodes to a BF16 value
            }
        }
        for (int c = 0; c < a.rope; ++c) {
            uint16_t b;
            std::memcpy(&b, row + 528 + 2 * c, 2);
            dec[(size_t) (pos0 + t) * W + a.rank + c] = from_bf16(b);
        }
    }
    std::printf("%-30s %s\n", "mla_prepare fp8 rows", ok ? "ok" : "FAIL");
    failures += !ok;
    // attention over the decoded rows of the three written positions and some earlier (zero) ones
    std::vector<int32_t> firsts = {pos0, pos0, pos0}, counts = {1, 2, 3};
    int32_t *df = dev(firsts), *dcnt = dev(counts);
    RowSpans rs;
    rs.firsts = df;
    rs.counts = dcnt;
    void* work = nullptr;
    cudaMalloc(&work, mla_attend_work_bytes(a.heads, cap, T));
    cudaMemset(work, 0, mla_attend_work_bytes(a.heads, cap, T));
    mla_attend(dqcur, dc, rs, T, ds, a, 0, cap, work, dlat, nullptr);
    std::vector<float> got = host(dlat, (size_t) T * a.heads * a.rank), qcur = host(dqcur, (size_t) T * a.heads * W);
    std::vector<double> ref;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < a.heads; ++h) {
            std::vector<float> qrow(qcur.begin() + (size_t) t * a.heads * W, qcur.begin() + (size_t) (t + 1) * a.heads * W);
            std::vector<int> cl;
            for (int j = 0; j <= t; ++j) cl.push_back(pos0 + j);
            std::vector<double> o = ref_attend(qrow, dec, cl, h, a, sinks[h]);
            ref.insert(ref.end(), o.begin(), o.end());
        }
    report("mla_attend (fp8 cache)", got, ref, 1e-4);
}

// mla_query (the k_b product, the query rows and the cache rows of a window in one launch) against q8_0_heads_gemv then
// mla_prepare: the same bits, for each cache type, both head counts, 1 and 6 rows.
void test_query() {
    for (auto [heads, base_f, ring] : {std::tuple<int, float, int>{32, 1e7f, 0}, {64, 1e4f, 700}}) {
        MlaArgs a;
        a.heads = heads;
        a.rope_base = base_f;
        const int W = a.rank + a.rope, Q = a.nope + a.rope, pos0 = 650, cap = 1000;
        Q8 kb = make_q8(heads * a.rank, a.nope);
        uint8_t* dkb = dev(kb.bytes);
        for (int T : {1, 6}) {
            std::vector<float> q = randn((size_t) T * heads * Q), kvraw = randn((size_t) T * W), norm = randn(a.rank, 0.2f);
            for (auto& v : norm) v += 1.f;
            std::vector<int32_t> pos(T);
            for (int t = 0; t < T; ++t) pos[t] = pos0 + 3 * t;   // positions from device memory, not consecutive
            float *dq = dev(q), *dkv = dev(kvraw), *dn = dev(norm), *dqa = devf((size_t) T * heads * a.rank);
            float *qc1 = devf((size_t) T * heads * W), *qc2 = devf((size_t) T * heads * W);
            int32_t* dpos = dev(pos);
            for (KvRow format : {KvRow::F32, KvRow::Fp16, KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4}) {
                a.row = format;
                const int ty = format == KvRow::F32 ? 0 : format == KvRow::Fp16 ? 1 : 2;
                const size_t rb = kv_row_bytes(format);
                uint8_t *c1 = nullptr, *c2 = nullptr;
                cudaMalloc(&c1, cap * rb);
                cudaMalloc(&c2, cap * rb);
                cudaMemset(c1, 0, cap * rb);
                cudaMemset(c2, 0, cap * rb);
                q8_0_heads_gemv(dkb, dq, Q, heads * Q, heads, a.rank, a.nope, T, dqa, nullptr);
                for (int t = 0; t < T; ++t) {   // mla_prepare takes consecutive positions: a row at a time
                    const size_t qo = (size_t) t * heads;
                    if (ty == 0) mla_prepare(dq + qo * Q, dqa + qo * a.rank, dkv + (size_t) t * W, dn, a, pos[t], 1, ring, qc1 + qo * W, (float*) c1, nullptr);
                    if (ty == 1) mla_prepare(dq + qo * Q, dqa + qo * a.rank, dkv + (size_t) t * W, dn, a, pos[t], 1, ring, qc1 + qo * W, (uint16_t*) c1, nullptr);
                    if (ty == 2) mla_prepare(dq + qo * Q, dqa + qo * a.rank, dkv + (size_t) t * W, dn, a, pos[t], 1, ring, qc1 + qo * W, c1, nullptr);
                }
                if (ty == 0) mla_query(dkb, dq, dkv, dn, a, dpos, T, ring, qc2, (float*) c2, nullptr);
                if (ty == 1) mla_query(dkb, dq, dkv, dn, a, dpos, T, ring, qc2, (uint16_t*) c2, nullptr);
                if (ty == 2) mla_query(dkb, dq, dkv, dn, a, dpos, T, ring, qc2, c2, nullptr);
                const bool sq = host(qc1, (size_t) T * heads * W) == host(qc2, (size_t) T * heads * W);
                const bool sc = host(c1, cap * rb) == host(c2, cap * rb);
                char name[96];
                std::snprintf(name, sizeof name, "mla_query %d heads, %d rows, %s", heads, T, kv_row_name(format));
                std::printf("%-30s query %s, rows %s\n", name, sq ? "bitwise" : "FAIL", sc ? "bitwise" : "FAIL");
                failures += !sq + !sc;
                cudaFree(c1);
                cudaFree(c2);
            }
        }
    }
}

// The sparse layer at a long context: 2,048 selected cells (and the group's tail) of a 20,000-cell fp16 cache, rows of 6 with
// differing counts (one of a single cell), and the row's independence of the window.
void test_mla_long() {
    MlaArgs a;
    a.heads = 32;
    const int W = a.rank + a.rope, T = 6, cap = 20000, stride = 2056;
    std::vector<float> qcur = randn((size_t) T * a.heads * W, 0.3f), sinks = randn(a.heads), cache = randn((size_t) cap * W, 0.5f);
    std::vector<uint16_t> cbf(cache.size());
    for (size_t i = 0; i < cache.size(); ++i) {
        cbf[i] = to_f16(cache[i]);
        cache[i] = from_f16(cbf[i]);
    }
    std::vector<int32_t> firsts(T, 0), counts(T), cells((size_t) T * stride);
    std::vector<std::vector<int>> lists(T);
    std::mt19937 r(5);
    for (int t = 0; t < T; ++t) {
        const int n = t == 3 ? 1 : 2044 + t % 4 + 1;
        std::vector<int> all(cap - 8);
        for (int i = 0; i < cap - 8; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), r);
        std::sort(all.begin(), all.begin() + n);
        for (int j = 0; j < n; ++j) {
            lists[t].push_back(all[j]);
            cells[(size_t) t * stride + j] = all[j];
        }
        counts[t] = n;
    }
    float *dq = dev(qcur), *ds = dev(sinks), *dlat = devf((size_t) T * a.heads * a.rank), *d1 = devf((size_t) a.heads * a.rank);
    uint16_t* dc = dev(cbf);
    int32_t *df = dev(firsts), *dcnt = dev(counts), *dcl = dev(cells);
    void* work = nullptr;
    cudaMalloc(&work, mla_attend_work_bytes(a.heads, stride, T));
    cudaMemset(work, 0, mla_attend_work_bytes(a.heads, stride, T));
    RowSpans rs;
    rs.firsts = df;
    rs.counts = dcnt;
    rs.cells = dcl;
    rs.cells_stride = stride;
    mla_attend(dq, dc, rs, T, ds, a, 0, stride, work, dlat, nullptr);
    std::vector<float> got = host(dlat, (size_t) T * a.heads * a.rank);
    std::vector<double> ref;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < a.heads; ++h) {
            std::vector<float> qrow(qcur.begin() + (size_t) t * a.heads * W, qcur.begin() + (size_t) (t + 1) * a.heads * W);
            std::vector<double> o = ref_attend(qrow, cache, lists[t], h, a, sinks[h]);
            ref.insert(ref.end(), o.begin(), o.end());
        }
    report("mla_attend 2,048 selected", got, ref, 1e-5);
    // Reuse the first row's counter with alternating chunk counts, then verify the entire window.
    for (int rep = 0; rep < 4; ++rep) {
        RowSpans row = rs;
        const int t = rep % T;
        row.counts += t;
        row.firsts += t;
        row.cells += (size_t) t * stride;
        mla_attend(dq + (size_t) t * a.heads * W, dc, row, 1, ds, a, 0, stride, work, d1, nullptr);
    }
    cudaMemset(dlat, 0xff, got.size() * sizeof(float));
    mla_attend(dq, dc, rs, T, ds, a, 0, stride, work, dlat, nullptr);
    const bool replay = std::memcmp(host(dlat, got.size()).data(), got.data(), got.size() * sizeof(float)) == 0;
    std::printf("%-30s %s\n", "  chunk counter reuse", replay ? "bitwise" : "FAIL");
    failures += !replay;
    RowSpans r1 = rs;
    r1.firsts = df + 4;
    r1.counts = dcnt + 4;
    r1.cells = dcl + (size_t) 4 * stride;
    mla_attend(dq + (size_t) 4 * a.heads * W, dc, r1, 1, ds, a, 0, stride, work, d1, nullptr);
    const bool same = std::memcmp(host(d1, (size_t) a.heads * a.rank).data(), got.data() + (size_t) 4 * a.heads * a.rank, (size_t) a.heads * a.rank * 4) == 0;
    std::printf("%-30s %s\n", "  row independence", same ? "bitwise" : "FAIL");
    failures += !same;
    cudaFree(work);
}

// Microbench of a window's attention kernels at the model's geometry (the weights rotate through more than the L2 holds):
// time per call and bandwidth over the bytes each must read.
void bench_mla() {
    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const size_t pool = (size_t) 256 << 20;
    uint8_t* wp = nullptr;
    cudaMalloc(&wp, pool);
    cudaMemset(wp, 0x11, pool);
    auto timed = [&](int reps, auto&& fn) {
        fn(0);
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) fn(i);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / reps;
    };
    for (int heads : {32, 64}) {
        MlaArgs a;
        a.heads = heads;
        const int W = a.rank + a.rope, Q = a.nope + a.rope;
        const size_t kb = (size_t) heads * a.rank * (a.nope / 32) * 34, vb = (size_t) heads * 256 * (a.rank / 32) * 34;
        const int nkb = (int) (pool / kb), nvb = (int) (pool / vb);
        float *dq = dev(randn((size_t) 8 * heads * Q)), *dkv = dev(randn((size_t) 8 * W)), *dn = dev(randn(a.rank)),
              *qc = devf((size_t) 8 * heads * W), *lat = dev(randn((size_t) 8 * heads * a.rank)), *vo = devf((size_t) 8 * heads * 256);
        std::vector<int32_t> pos(8);
        for (int t = 0; t < 8; ++t) pos[t] = 100 + t;
        int32_t* dpos = dev(pos);
        uint16_t* cache = nullptr;
        cudaMalloc(&cache, (size_t) 4096 * W * 2);
        for (int T : {1, 2, 6}) {
            const double uq = timed(200, [&](int i) { mla_query(wp + (size_t) (i % nkb) * kb, dq, dkv, dn, a, dpos, T, 0, qc, cache, st); });
            const double uv = timed(200, [&](int i) { q8_0_heads_gemv(wp + (size_t) (i % nvb) * vb, lat, a.rank, heads * a.rank, heads, 256, a.rank, T, vo, st); });
            std::printf("bench: %d heads, %d rows: mla_query %.1f us (%.0f GB/s of k_b), v_b %.1f us (%.0f GB/s)\n", heads, T, uq, kb / uq / 1e3, uv,
                        vb / uv / 1e3);
        }
        cudaFree(cache);
    }
    // SWA uses an FP16 ring. Sparse attention visits the same n cells in a permuted order for each query.
    for (auto [heads, n, ring] : {std::tuple<int, int, int>{64, 512, 520}, {32, 2048, 0}, {32, 100, 0}}) {
        MlaArgs a;
        a.heads = heads;
        const int W = a.rank + a.rope, cap = ring ? ring : n, stride = 2056;
        const int rows = 256;
        float *qc = dev(randn((size_t) rows * heads * W, 0.3f)), *sk = dev(randn(heads)), *lat = devf((size_t) rows * heads * a.rank);
        std::vector<int32_t> firsts(rows), counts(rows, n), cl((size_t) rows * stride);
        for (int t = 0; t < rows; ++t) {
            firsts[t] = ring ? 7 : 0;
            for (int j = 0; j < stride; ++j) cl[(size_t) t * stride + j] = (j * 9 + t) % cap;
        }
        int32_t *df = dev(firsts), *dc = dev(counts), *dl = dev(cl);
        const int maxc = ring ? 512 : stride;
        void* work = nullptr;
        cudaMalloc(&work, mla_attend_work_bytes(heads, maxc, 8));
        cudaMemset(work, 0, mla_attend_work_bytes(heads, maxc, 8));
        RowSpans rs;
        rs.firsts = df;
        rs.counts = dc;
        if (!ring) {
            rs.cells = dl;
            rs.cells_stride = stride;
        }
        for (auto row : {KvRow::Fp16, KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4}) {
            if (ring && kv_packed(row)) continue;
            a.row = row;
            const size_t span = (size_t) cap * kv_row_bytes(row);
            const size_t ncopies = pool / span;
            for (int T : {1, 2, 6, rows}) {
                const double u = timed(T == rows ? 20 : 200, [&](int i) {
                    const uint8_t* cache = wp + (i % ncopies) * span;
                    if (kv_packed(row)) mla_attend(qc, cache, rs, T, sk, a, ring, maxc, work, lat, st);
                    else mla_attend(qc, (const uint16_t*) cache, rs, T, sk, a, ring, maxc, work, lat, st);
                });
                if (T == rows) {
                    const double flops = 2.0 * T * heads * n * (W + a.rank);
                    std::printf("bench: attend %s %d heads, %d cells, %d rows: %.2f us (%.1f TFLOP/s of QK and PV)\n",
                                kv_row_name(row), heads, n, T, u, flops / u / 1e6);
                    continue;
                }
                // Count unique cache bytes once across all heads and rows, excluding indices and workspace.
                const double bytes = (double) n * kv_row_bytes(row);
                std::printf("bench: attend %s %d heads, %d cells, %d rows: %.2f us (%.0f GB/s of the cells)\n",
                            kv_row_name(row), heads, n, T, u, bytes / u / 1e3);
            }
        }
        cudaFree(qc); cudaFree(sk); cudaFree(lat); cudaFree(df); cudaFree(dc); cudaFree(dl); cudaFree(work);
    }
    cudaFree(wp);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
}

// Decode independently on the CPU. For the first rows also check the encoder against
// the uncompressed preparation, so normalization roundoff cannot change a tie.
static bool check_latent(KvRow format, const uint8_t* row, float* dec, const float* raw) {
    constexpr float mag[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const int width = format == KvRow::Int8 ? 32 : 16;
    bool ok = true;
    for (int k = 0; k < 512; k += width) {
        float mx = 0;
        if (raw) for (int i = k; i < k + width; ++i) mx = std::max(mx, std::fabs(raw[i]));
        if (format == KvRow::Int8) {
            float scale;
            std::memcpy(&scale, row + 512 + 4 * (k / width), 4);
            if (raw) {
                const float expected = mx == 0 ? 1.f : mx / 127.f;
                ok &= std::fabs(scale - expected) <= 1e-6f * expected;
            }
            for (int i = k; i < k + width; ++i) {
                const int code = (int8_t) row[i];
                if (raw && scale > 0) ok &= code == std::nearbyint(raw[i] / scale);
                dec[i] = code * scale;
            }
        } else {
            const uint8_t b = row[256 + k / width];
            if (raw) ok &= b == e4m3_rn(std::max(mx, 6.f / 512) / 6);
            const float scale = (float) e4m3(b);
            for (int i = k; i < k + width; ++i) {
                const int code = (row[i / 2] >> (4 * (i & 1))) & 15;
                if (raw) {
                    int best = 0;
                    const auto distance = [&](int c) { return std::fabs(std::fabs(raw[i]) - mag[c] * scale); };
                    for (int c = 1; c < 8; ++c)
                        if (distance(c) < distance(best) || (distance(c) == distance(best) && !(c & 1))) best = c;
                    ok &= code == (best | (std::signbit(raw[i]) ? 8 : 0));
                }
                dec[i] = (code & 8 ? -scale : scale) * mag[code & 7];
            }
        }
    }
    return ok;
}

// A chunk of rows over compressed rows: against the plain reference over the decoded rows, against the window
// kernel row by row, and a row's output alone among 9 rows. Every decode window: against the reference, and the same bits
// as its rows alone.
static void test_cache_chunk(KvRow format, int heads = 32) {
    MlaArgs a;
    a.row = format;
    const char* name = kv_row_name(format);
    const int rb = kv_row_bytes(format);
    a.heads = heads;
    const int W = a.rank + a.rope, Q = a.nope + a.rope, N = 1200, T = 12, stride = 1300;
    std::vector<float> q = randn((size_t) N * a.heads * Q), qabs = randn((size_t) N * a.heads * a.rank, 0.3f), kvraw = randn((size_t) N * W, 2.f),
                       norm = randn(a.rank, 0.5f), sinks = randn(a.heads);
    for (auto& v : norm) v += 1.f;
    float *dq = dev(q), *dqa = dev(qabs), *dkv = dev(kvraw), *dn = dev(norm), *ds = dev(sinks);
    float *dqcur = devf((size_t) N * a.heads * W), *dlat = devf((size_t) T * a.heads * a.rank), *d1 = devf((size_t) 9 * a.heads * a.rank);
    void* work = nullptr;
    cudaMalloc(&work, mla_attend_work_bytes(a.heads, N, T));
    cudaMemset(work, 0, mla_attend_work_bytes(a.heads, N, T));
    uint8_t* dc = nullptr;
    cudaMalloc(&dc, (size_t) N * rb);
    std::vector<float> raw;
    if (format != KvRow::Fp8) {
        std::fill(kvraw.begin(), kvraw.begin() + 32, 0.f);
        cudaMemcpy(dkv, kvraw.data(), 32 * sizeof(float), cudaMemcpyHostToDevice);
        float* full = devf((size_t) T * W);
        mla_prepare(dq, dqa, dkv, dn, a, 0, T, 0, dqcur, full, nullptr);
        raw = host(full, (size_t) T * W);
        cudaFree(full);
    }
    mla_prepare(dq, dqa, dkv, dn, a, 0, N, 0, dqcur, dc, nullptr);
    std::vector<uint8_t> rows = host(dc, (size_t) N * rb);
    std::vector<float> dec((size_t) N * W), qcur = host(dqcur, (size_t) T * a.heads * W);
    bool ok = true;
    for (int n = 0; n < N; ++n) {
        const uint8_t* row = &rows[(size_t) n * rb];
        const float* ref = n < T && !raw.empty() ? raw.data() + (size_t) n * W : nullptr;
        if (format == KvRow::Fp8) {
            float sc[4];
            std::memcpy(sc, row + 512, sizeof sc);
            for (int c = 0; c < a.rank; ++c) dec[(size_t) n * W + c] = (float) (e4m3(row[c]) * sc[c >> 7]);
        } else {
            ok &= check_latent(format, row, dec.data() + (size_t) n * W, ref);
        }
        for (int c = 0; c < a.rope; ++c) {
            uint16_t b;
            std::memcpy(&b, row + rb - 2 * a.rope + 2 * c, 2);
            if (ref) ok &= b == to_bf16(ref[a.rank + c]);
            dec[(size_t) n * W + a.rank + c] = from_bf16(b);
        }
    }
    std::printf("mla_prepare %s rows: %s\n", name, ok ? "ok" : "FAIL");
    failures += !ok;
    for (int use_cells = 0; use_cells < 2; ++use_cells) {
        std::vector<int32_t> firsts(T), counts(T), cl((size_t) T * stride, 0);
        std::vector<std::vector<int>> lists(T);
        for (int t = 0; t < T; ++t) {
            firsts[t] = 0;
            if (use_cells)
                for (int c = t % 2; c < N && (int) lists[t].size() < 600 + 37 * t; c += 2) lists[t].push_back(c);
            else
                for (int c = 0; c < 1000 + 13 * t; ++c) lists[t].push_back(c);
            counts[t] = (int) lists[t].size();
            for (int j = 0; j < counts[t]; ++j) cl[(size_t) t * stride + j] = lists[t][j];
        }
        int32_t *df = dev(firsts), *dcnt = dev(counts), *dcl = dev(cl);
        RowSpans rs;
        rs.firsts = df;
        rs.counts = dcnt;
        rs.cells = use_cells ? dcl : nullptr;
        rs.cells_stride = stride;
        mla_attend(dqcur, dc, rs, T, ds, a, 0, N, work, dlat, nullptr);
        const std::vector<float> got = host(dlat, (size_t) T * a.heads * a.rank);
        std::vector<double> ref, win;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < a.heads; ++h) {
                std::vector<float> qrow(qcur.begin() + (size_t) t * a.heads * W, qcur.begin() + (size_t) (t + 1) * a.heads * W);
                std::vector<double> o = ref_attend(qrow, dec, lists[t], h, a, sinks[h]);
                ref.insert(ref.end(), o.begin(), o.end());
            }
            RowSpans r1;   // the window kernel: the row alone
            r1.firsts = df + t;
            r1.counts = dcnt + t;
            r1.cells = use_cells ? dcl + (size_t) t * stride : nullptr;
            r1.cells_stride = stride;
            mla_attend(dqcur + (size_t) t * a.heads * W, dc, r1, 1, ds, a, 0, N, work, d1, nullptr);
            const std::vector<float> w1 = host(d1, (size_t) a.heads * a.rank);
            win.insert(win.end(), w1.begin(), w1.end());
        }
        char label[64];
        std::snprintf(label, sizeof label, "mla_attend %s chunk, %s", name, use_cells ? "cells" : "spans");
        std::printf("%-30s %016llx\n", "  output hash", (unsigned long long) fnv(got));
        if (format == KvRow::Int8) {
            // The tensor cores should see the same values as the independently decoded cache rounded to FP16.
            std::vector<uint16_t> converted(dec.size());
            std::transform(dec.begin(), dec.end(), converted.begin(), to_f16);
            uint16_t* dh = dev(converted);
            MlaArgs half = a;
            half.row = KvRow::Fp16;
            mla_attend(dqcur, dh, rs, T, ds, half, 0, N, work, dlat, nullptr);
            const auto unpacked = host(dlat, got.size());
            const bool same = std::memcmp(got.data(), unpacked.data(), got.size() * sizeof(float)) == 0;
            std::printf("%-30s %s\n", "  CPU unpack to FP16", same ? "bitwise" : "FAIL");
            failures += !same;
            cudaFree(dh);
        }
        report(label, got, ref, 1e-3);
        if (format != KvRow::Fp8) {
            report("  window against CPU", std::vector<float>(win.begin(), win.end()), ref, 1e-4);
            const auto finite = [](double x) { return std::isfinite(x); };
            if (!std::all_of(got.begin(), got.end(), finite) || !std::all_of(win.begin(), win.end(), finite)) ++failures;
        }
        report("  against the window kernel", got, win, 1e-3);
        for (int width = 2; width <= kMaxWindow; ++width) {
            mla_attend(dqcur, dc, rs, width, ds, a, 0, N, work, dlat, nullptr);
            const std::vector<float> rw = host(dlat, (size_t) width * a.heads * a.rank);
            std::snprintf(label, sizeof label, "  window of %d against CPU", width);
            report(label, rw, std::vector<double>(ref.begin(), ref.begin() + (std::ptrdiff_t) rw.size()), 1e-4);
            const bool same = std::equal(rw.begin(), rw.end(), win.begin());
            std::printf("%-30s %s\n", "  window width", same ? "bitwise" : "FAIL");
            failures += !same;
        }
        {
            RowSpans r9 = rs;
            r9.firsts = df + 1;
            r9.counts = dcnt + 1;
            if (use_cells) r9.cells = dcl + stride;
            mla_attend(dqcur + (size_t) a.heads * W, dc, r9, 9, ds, a, 0, N, work, d1, nullptr);
            const bool same = std::memcmp(host(d1, (size_t) a.heads * a.rank).data(), got.data() + (size_t) a.heads * a.rank, (size_t) a.heads * a.rank * 4) == 0;
            std::printf("%-30s %s\n", "  row independence", same ? "bitwise" : "FAIL");
            failures += !same;
        }
        cudaFree(df); cudaFree(dcnt); cudaFree(dcl);
    }
    cudaFree(dq); cudaFree(dqa); cudaFree(dkv); cudaFree(dn); cudaFree(ds); cudaFree(dqcur); cudaFree(dlat); cudaFree(d1); cudaFree(dc); cudaFree(work);
}

void test_fp8_chunk() {
    test_cache_chunk(KvRow::Fp8);
    const auto saved = rng;
    test_cache_chunk(KvRow::Int8);
    rng = saved;
    test_cache_chunk(KvRow::Nvfp4);
    rng = saved;
    test_cache_chunk(KvRow::Int8, 16);   // one group of heads
    rng = saved;
}

}  // namespace hy4flash_kernels_parity_detail
