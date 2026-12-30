// tests/models/qwen4exp/kernels/head_topk_parity.cpp - the drafters' head top-k (kernels/head_topk.hpp) over the int8
// head held as bit planes (i8p_pack), synthetic rows and BF16 activations: every column's 16 rows and scores, on the
// sliced producers (1..24 columns) and the tensor-core tiles (32..128 columns, both K tilings), every row and a row list,
// plus the two-stage 2-bit tensor-core screen (screen_pack + run_screened).
//   --dump FILE writes every exact call's outputs in a fixed order; --compare FILE checks them bit for bit against a
//   dump (the head's arithmetic does not depend on how its rows are held).  --bench adds a cold microbench at the
//   41,344-row draft-vocabulary shape (7 columns).
//
//   build/head_topk_parity [--dump FILE | --compare FILE] [--bench]
#include "basalt/kernels/head_topk.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);      \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace ht = basalt::kernels::head_topk;
constexpr int K = ht::kHidden, R = 40960, CMAX = 128;

// the head as its kernels take it
void prepare_head(void* plane, int rows) { basalt::kernels::i8p_pack(plane, K, rows, nullptr); }

int fails = 0;

}  // namespace

int main(int argc, char** argv) {
    std::string dump, compare;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--compare" && i + 1 < argc) compare = argv[++i];
        else if (a == "--bench") bench = true;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("head_topk_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int8_t> codes((size_t) R * K);
    std::vector<float> scales(R);
    for (int r = 0; r < R; ++r) {
        const float spread = 10.0f + 30.0f * (float) (r % 7) / 6.0f;
        for (int k = 0; k < K; ++k)
            codes[(size_t) r * K + k] = (int8_t) std::max(-127, std::min(127, (int) std::lrint(nd(rng) * spread)));
        scales[r] = (0.5f + (float) (r % 13) / 13.0f) / 127.0f;
    }
    std::vector<__nv_bfloat16> xs((size_t) CMAX * K);
    std::vector<float> xf((size_t) CMAX * K);
    for (size_t i = 0; i < xs.size(); ++i) {
        xs[i] = __float2bfloat16(nd(rng));
        xf[i] = __bfloat162float(xs[i]);
    }
    const size_t codes_bytes = ((size_t) R * K + 15) & ~(size_t) 15;
    uint8_t* plane = nullptr;
    CK(cudaMalloc(&plane, codes_bytes + (size_t) R * 4));
    CK(cudaMemcpy(plane, codes.data(), codes.size(), cudaMemcpyHostToDevice));
    float* dscales = reinterpret_cast<float*>(plane + codes_bytes);
    CK(cudaMemcpy(dscales, scales.data(), scales.size() * 4, cudaMemcpyHostToDevice));
    prepare_head(plane, R);
    CK(cudaDeviceSynchronize());
    __nv_bfloat16* dx = nullptr;
    CK(cudaMalloc(&dx, xs.size() * 2));
    CK(cudaMemcpy(dx, xs.data(), xs.size() * 2, cudaMemcpyHostToDevice));
    // a row list: every third row and a few with no row, 128-aligned in length (the tile producers' rows)
    std::vector<int32_t> ids;
    for (int r = 0; r < R && ids.size() < 12800; r += 3) ids.push_back(ids.size() % 501 == 7 ? -1 : r);
    int32_t* dids = nullptr;
    CK(cudaMalloc(&dids, ids.size() * 4));
    CK(cudaMemcpy(dids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    void* scratch = nullptr;
    CK(cudaMalloc(&scratch, std::max(ht::scratch_bytes(R, CMAX), ht::screen_scratch_bytes(R, CMAX))));
    constexpr int stride = 2 + 2 * ht::kTop;
    float* out = nullptr;
    CK(cudaMalloc(&out, (size_t) CMAX * stride * 4));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::vector<float> record;
    double worst = 0;
    long checked = 0;
    for (bool listed : {false, true})
        for (int columns : {1, 3, 8, 9, 12, 16, 17, 24, 32, 48, 64, 96, 112, 128}) {
            const int64_t rows = listed ? (int64_t) ids.size() : R;
            CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
            ht::run(reinterpret_cast<const uint16_t*>(dx), columns, columns, columns, plane, dscales,
                    listed ? dids : nullptr, rows, out, stride, scratch, s);
            CK(cudaStreamSynchronize(s));
            std::vector<float> o((size_t) columns * stride);
            CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
            record.insert(record.end(), o.begin(), o.end());
            for (int c = 0; c < columns; ++c) {
                const float* e = o.data() + (size_t) c * stride;
                std::vector<int32_t> seen;
                for (int j = 0; j < ht::kTop; ++j) {
                    int32_t row;
                    std::memcpy(&row, &e[2 + 2 * j], 4);
                    const float sc = e[3 + 2 * j];
                    const bool in_range = row >= 0 && row < R && (!listed || row % 3 == 0);
                    bool dup = false;
                    for (int32_t v : seen) dup = dup || v == row;
                    seen.push_back(row);
                    if (!in_range || dup || (j > 0 && sc > e[1 + 2 * j])) {
                        ++fails;
                        std::printf("FAIL list: columns %d listed %d column %d entry %d row %d\n", columns, listed, c, j, row);
                        break;
                    }
                    double dot = 0;
                    for (int k = 0; k < K; ++k) dot += (double) codes[(size_t) row * K + k] * xf[(size_t) c * K + k];
                    dot *= scales[row];
                    const double err = std::fabs(dot - sc) / (std::fabs(dot) + 1e-3);
                    worst = std::max(worst, err);
                    ++checked;
                    if (err > 1e-3) {
                        ++fails;
                        std::printf("FAIL score: columns %d column %d row %d %.6g vs %.6g\n", columns, c, row, sc, dot);
                    }
                }
            }
        }
    std::printf("head_topk: %ld entries, worst relative score error against FP64 %.3g\n", checked, worst);
    // Screened two-stage top-k checks: incremental context packing across a non-32-aligned boundary, batch-size
    // invariance, planted top-16 agreement, >128 ties radix-select repeatability, and all-masked fallback.
    {
        const int64_t nlist = (int64_t) ids.size(), nbase = 12282, nctx = nlist - nbase;
        const size_t sb = ht::screen_bytes(nlist);
        void *sc_a = nullptr, *sc_b = nullptr;
        CK(cudaMalloc(&sc_a, sb));
        CK(cudaMalloc(&sc_b, sb));
        CK(cudaMemset(sc_a, 0, sb));
        CK(cudaMemset(sc_b, 0, sb));
        ht::screen_pack(plane, dscales, dids, 0, nlist, sc_a, nlist, s);
        ht::screen_pack(plane, dscales, dids, 0, nbase, sc_b, nlist, s);
        ht::screen_pack(plane, dscales, dids, nbase, nctx, sc_b, nlist, s);
        CK(cudaStreamSynchronize(s));
        std::vector<uint8_t> ha(sb), hb(sb);
        CK(cudaMemcpy(ha.data(), sc_a, sb, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), sc_b, sb, cudaMemcpyDeviceToHost));
        const bool pack_eq = std::memcmp(ha.data(), hb.data(), sb) == 0;
        if (!pack_eq) ++fails;

        // Batch invariance across kGroups=1 (7 cols), kGroups=2 (14 cols), kGroups=4 (28 cols) and chunking (35 cols).
        std::vector<float> o7((size_t) 7 * stride);
        CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
        ht::run_screened(reinterpret_cast<const uint16_t*>(dx), 7, 7, 7, sc_a, plane, dscales, dids, nlist, out, stride,
                         scratch, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(o7.data(), out, o7.size() * 4, cudaMemcpyDeviceToHost));
        record.insert(record.end(), o7.begin(), o7.end());
        int batch_diff = 0;
        for (int cols : {14, 28, 35}) {
            CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
            ht::run_screened(reinterpret_cast<const uint16_t*>(dx), cols, cols, cols, sc_a, plane, dscales, dids, nlist,
                             out, stride, scratch, s);
            CK(cudaStreamSynchronize(s));
            std::vector<float> oc((size_t) 7 * stride);
            CK(cudaMemcpy(oc.data(), out, oc.size() * 4, cudaMemcpyDeviceToHost));
            record.insert(record.end(), oc.begin(), oc.end());
            for (size_t i = 0; i < o7.size(); ++i) batch_diff += std::memcmp(&o7[i], &oc[i], 4) != 0;
        }
        if (batch_diff != 0) ++fails;

        // Planted peaks across 7 columns: verify screened top-1 matches exact top-1 and scores match FP64.
        std::vector<__nv_bfloat16> px((size_t) 7 * K);
        std::vector<float> pxf((size_t) 7 * K);
        for (int c = 0; c < 7; ++c) {
            std::vector<float> rowx(K);
            for (int k = 0; k < K; ++k) rowx[k] = 0.08f * nd(rng);
            for (int pl = 0; pl < 4; ++pl) {
                int pos;
                do { pos = (int) (rng() % (unsigned) nlist); } while (ids[(size_t) pos] < 0);
                const int wr = ids[(size_t) pos];
                double nn = 0;
                for (int k = 0; k < K; ++k) {
                    const double wv = (double) codes[(size_t) wr * K + k] * scales[wr];
                    nn += wv * wv;
                }
                const double alpha = (18.0 - 1.5 * pl) / std::max(nn, 1e-30);
                for (int k = 0; k < K; ++k)
                    rowx[k] += (float) (alpha * (double) codes[(size_t) wr * K + k] * scales[wr]);
            }
            for (int k = 0; k < K; ++k) {
                px[(size_t) c * K + k] = __float2bfloat16(rowx[k]);
                pxf[(size_t) c * K + k] = __bfloat162float(px[(size_t) c * K + k]);
            }
        }
        __nv_bfloat16* dpx = nullptr;
        CK(cudaMalloc(&dpx, px.size() * 2));
        CK(cudaMemcpy(dpx, px.data(), px.size() * 2, cudaMemcpyHostToDevice));
        float* out_ex = nullptr;
        CK(cudaMalloc(&out_ex, (size_t) 7 * stride * 4));
        ht::run(reinterpret_cast<const uint16_t*>(dpx), 7, 7, 7, plane, dscales, dids, nlist, out_ex, stride, scratch, s);
        ht::run_screened(reinterpret_cast<const uint16_t*>(dpx), 7, 7, 7, sc_a, plane, dscales, dids, nlist, out, stride,
                         scratch, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> oe((size_t) 7 * stride), os((size_t) 7 * stride);
        CK(cudaMemcpy(oe.data(), out_ex, oe.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(os.data(), out, os.size() * 4, cudaMemcpyDeviceToHost));
        record.insert(record.end(), os.begin(), os.end());
        int top1_miss = 0, top4_miss = 0;
        double sworst = 0;
        for (int c = 0; c < 7; ++c) {
            int32_t er0, sr0;
            std::memcpy(&er0, &oe[(size_t) c * stride + 2], 4);
            std::memcpy(&sr0, &os[(size_t) c * stride + 2], 4);
            top1_miss += er0 != sr0;
            for (int j = 0; j < 4; ++j) {
                int32_t er, sr;
                std::memcpy(&er, &oe[(size_t) c * stride + 2 + 2 * j], 4);
                std::memcpy(&sr, &os[(size_t) c * stride + 2 + 2 * j], 4);
                top4_miss += er != sr;
            }
            for (int j = 0; j < ht::kTop; ++j) {
                int32_t sr;
                std::memcpy(&sr, &os[(size_t) c * stride + 2 + 2 * j], 4);
                const float sc = os[(size_t) c * stride + 3 + 2 * j];
                if (sr < 0) continue;
                double dot = 0;
                for (int k = 0; k < K; ++k) dot += (double) codes[(size_t) sr * K + k] * pxf[(size_t) c * K + k];
                dot *= scales[sr];
                sworst = std::max(sworst, std::fabs(dot - sc) / (std::fabs(dot) + 1e-3));
            }
        }
        // >128 ties repeatability (zero activations force every candidate to tie at 0.0, exercising radix select).
        __nv_bfloat16* dzero = nullptr;
        CK(cudaMalloc(&dzero, (size_t) 35 * K * 2));
        CK(cudaMemset(dzero, 0, (size_t) 35 * K * 2));
        std::vector<float> z7((size_t) 7 * stride);
        CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
        ht::run_screened(reinterpret_cast<const uint16_t*>(dzero), 7, 7, 7, sc_a, plane, dscales, dids, nlist, out,
                         stride, scratch, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(z7.data(), out, z7.size() * 4, cudaMemcpyDeviceToHost));
        record.insert(record.end(), z7.begin(), z7.end());
        int tie_diff = 0;
        for (int cols : {7, 14, 35}) {
            CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
            ht::run_screened(reinterpret_cast<const uint16_t*>(dzero), cols, cols, cols, sc_a, plane, dscales, dids,
                             nlist, out, stride, scratch, s);
            CK(cudaStreamSynchronize(s));
            std::vector<float> zc((size_t) 7 * stride);
            CK(cudaMemcpy(zc.data(), out, zc.size() * 4, cudaMemcpyDeviceToHost));
            record.insert(record.end(), zc.begin(), zc.end());
            for (size_t i = 0; i < z7.size(); ++i) tie_diff += std::memcmp(&z7[i], &zc[i], 4) != 0;
        }
        cudaFree(dzero);
        // All-masked fallback.
        int32_t* dneg = nullptr;
        CK(cudaMalloc(&dneg, (size_t) nlist * 4));
        CK(cudaMemset(dneg, 0xff, (size_t) nlist * 4));
        ht::run_screened(reinterpret_cast<const uint16_t*>(dpx), 7, 7, 7, sc_a, plane, dscales, dneg, nlist, out, stride,
                         scratch, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(os.data(), out, os.size() * 4, cudaMemcpyDeviceToHost));
        record.insert(record.end(), os.begin(), os.end());
        int mask_bad = 0;
        for (int c = 0; c < 7; ++c)
            for (int j = 0; j < ht::kTop; ++j) {
                int32_t sr;
                std::memcpy(&sr, &os[(size_t) c * stride + 2 + 2 * j], 4);
                mask_bad += sr != -1;
            }
        std::printf("head_topk_screen: pack=%s batch_diff=%d tie_diff=%d planted top1_miss=%d/7 top4_miss=%d/28 max_rel=%.3g all_masked_bad=%d\n",
                    pack_eq ? "bitwise" : "DIFFERS", batch_diff, tie_diff, top1_miss, top4_miss, sworst, mask_bad);
        if (tie_diff != 0 || top1_miss != 0 || sworst > 1e-3 || mask_bad != 0) ++fails;
        cudaFree(dneg);
        cudaFree(out_ex);
        cudaFree(dpx);
        cudaFree(sc_a);
        cudaFree(sc_b);
    }

    if (!dump.empty()) {
        FILE* fp = std::fopen(dump.c_str(), "wb");
        if (fp == nullptr || std::fwrite(record.data(), 4, record.size(), fp) != record.size()) ++fails;
        if (fp != nullptr) std::fclose(fp);
        std::printf("dumped %zu values to %s\n", record.size(), dump.c_str());
    }
    if (!compare.empty()) {
        std::vector<float> ref(record.size());
        FILE* fp = std::fopen(compare.c_str(), "rb");
        const size_t got = fp != nullptr ? std::fread(ref.data(), 4, ref.size(), fp) : 0;
        if (fp != nullptr) std::fclose(fp);
        size_t differ = 0;
        for (size_t i = 0; i < record.size(); ++i) differ += i >= got || std::memcmp(&ref[i], &record[i], 4) != 0;
        std::printf("compare with %s: %zu of %zu values differ in bits\n", compare.c_str(), differ, record.size());
        if (got != record.size() || differ != 0) ++fails;
    }

    if (bench) {
        constexpr int64_t kBenchRows = 40960;
        std::vector<int32_t> bids((size_t) kBenchRows);
        for (int64_t i = 0; i < kBenchRows; ++i) bids[(size_t) i] = (int32_t) ((i * 7919) % R);
        int32_t* dbids = nullptr;
        CK(cudaMalloc(&dbids, (size_t) kBenchRows * 4));
        CK(cudaMemcpy(dbids, bids.data(), (size_t) kBenchRows * 4, cudaMemcpyHostToDevice));
        const size_t sb = ht::screen_bytes(kBenchRows);
        void *sc_b = nullptr, *flush = nullptr;
        CK(cudaMalloc(&sc_b, sb));
        CK(cudaMalloc(&flush, 512u << 20));
        CK(cudaMemset(sc_b, 0, sb));
        ht::screen_pack(plane, dscales, dbids, 0, kBenchRows, sc_b, kBenchRows, s);
        CK(cudaStreamSynchronize(s));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        for (int cols : {7, 14, 28}) {
            float tot[2] = {0.0f, 0.0f};
            const int reps = 40;
            for (int it = 0; it < reps + 4; ++it)
                for (int v = 0; v < 2; ++v) {
                    CK(cudaMemsetAsync(flush, it, 512u << 20, s));
                    CK(cudaEventRecord(e0, s));
                    if (v == 0)
                        ht::run(reinterpret_cast<const uint16_t*>(dx), cols, cols, cols, plane, dscales, dbids,
                                kBenchRows, out, stride, scratch, s);
                    else
                        ht::run_screened(reinterpret_cast<const uint16_t*>(dx), cols, cols, cols, sc_b, plane, dscales,
                                         dbids, kBenchRows, out, stride, scratch, s);
                    CK(cudaEventRecord(e1, s));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0.0f;
                    CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (it >= 4) tot[v] += ms;
                }
            const double u_ex = 1e3 * tot[0] / reps, u_sc = 1e3 * tot[1] / reps;
            std::printf("bench cold %lld rows x %2d cols: exact %.1f us (%.0f GB/s) | screened %.1f us (%.1f MB, %.0f GB/s) | %.2fx\n",
                        (long long) kBenchRows, cols, u_ex, (double) kBenchRows * K / 1e3 / u_ex,
                        u_sc, (double) sb / 1e6, (double) sb / 1e3 / u_sc, u_ex / u_sc);
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(flush); cudaFree(sc_b); cudaFree(dbids);
    }

    std::printf("head_topk_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
