// tests/models/qwen4exp/kernels/head_topk_parity.cpp - the drafters' head top-k (kernels/head_topk.hpp) over the int8
// head held as bit planes (i8p_pack), synthetic rows and BF16 activations: every column's 16 rows and scores, on the
// sliced producers (1..24 columns) and the tensor-core tiles (32..128 columns, both K tilings), every row and a row list.
//   --dump FILE writes every call's outputs in a fixed order; --compare FILE checks them bit for bit against a dump (the
//   head's arithmetic does not depend on how its rows are held).  Checked always: each column's list is ordered, its
//   rows are distinct and in range, and each score is within a float rounding of the column's exact FP64 dot.
//
//   build/head_topk_parity [--dump FILE | --compare FILE]
#include "basalt/kernels/head_topk.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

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
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--compare" && i + 1 < argc) compare = argv[++i];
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
    CK(cudaMalloc(&scratch, ht::scratch_bytes(R, CMAX)));
    constexpr int stride = 2 + 2 * ht::kTop;
    float* out = nullptr;
    CK(cudaMalloc(&out, (size_t) CMAX * stride * 4));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::vector<float> record;
    double worst = 0;
    long checked = 0;
    double worst_tail = 0;
    for (bool listed : {false, true})
        for (int columns : {1, 3, 8, 12, 16, 24, 32, 48, 64, 96, 112, 128}) {
            const int64_t rows = listed ? (int64_t) ids.size() : R;
            CK(cudaMemset(out, 0xff, (size_t) CMAX * stride * 4));
            ht::run(reinterpret_cast<const uint16_t*>(dx), columns, columns, columns, plane, dscales,
                    listed ? dids : nullptr, rows, out, stride, scratch, s);
            CK(cudaStreamSynchronize(s));
            std::vector<float> o((size_t) columns * stride);
            CK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
            record.insert(record.end(), o.begin(), o.end());
            ht::run(reinterpret_cast<const uint16_t*>(dx), columns, columns, columns, plane, dscales,
                    listed ? dids : nullptr, rows, out, stride, scratch, s, false);
            CK(cudaStreamSynchronize(s));
            std::vector<float> no_tail(o.size());
            CK(cudaMemcpy(no_tail.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
            for (int c = 0; c < columns; ++c) {
                const size_t i = (size_t) c * stride;
                if (!std::isnan(no_tail[i]) ||
                    std::memcmp(&no_tail[i + 1], &o[i + 1], (stride - 1) * sizeof(float))) {
                    std::fprintf(stderr, "tail-free head mismatch at column %d of %d\n", c, columns);
                    return 1;
                }
            }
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
                // Check cancellation-free online tail-LSE (o[0]) against FP64 reference on first column of representative shapes.
                if (c == 0 && (columns == 1 || columns == 8 || columns == 32)) {
                    std::vector<double> tail_vals;
                    tail_vals.reserve((size_t) rows);
                    double mx = -1e300;
                    for (int64_t p = 0; p < rows; ++p) {
                        const int32_t r = listed ? ids[(size_t) p] : (int32_t) p;
                        if (r < 0) continue;
                        bool in_top = false;
                        for (int32_t v : seen) in_top = in_top || v == r;
                        if (in_top) continue;
                        double dot = 0;
                        for (int k = 0; k < K; ++k) dot += (double) codes[(size_t) r * K + k] * xf[k];
                        dot *= scales[r];
                        tail_vals.push_back(dot);
                        mx = std::max(mx, dot);
                    }
                    double sm = 0;
                    for (double v : tail_vals) sm += std::exp(v - mx);
                    const double ref_lse = mx + std::log(sm);
                    const double terr = std::fabs((double) e[0] - ref_lse);
                    worst_tail = std::max(worst_tail, terr);
                    if (!std::isfinite(e[0]) || terr > 1e-3) {
                        ++fails;
                        std::printf("FAIL tail-LSE: columns %d listed %d got %.6g ref %.6g (err %.3g)\n",
                                    columns, listed, e[0], ref_lse, terr);
                    }
                }
            }
        }
    std::printf("head_topk: %ld entries, worst rel score err %.3g, worst tail-LSE abs err %.3g\n",
                checked, worst, worst_tail);
    // Verify lossless hi6 screening (rows >= 65536) matches unscreened R=40960 bitwise on top-16 IDs and scores (o[2..33]),
    // and emits quiet NaN in o[0]. Uses a 65536-entry id list holding [0..40959] followed by -1 padding.
    {
        constexpr int RP = 65536;
        std::vector<int32_t> id_pad(RP, -1);
        for (int r = 0; r < R; ++r) id_pad[(size_t) r] = r;
        int32_t* did_pad = nullptr;
        void* scr_pad = nullptr;
        CK(cudaMalloc(&did_pad, (size_t) RP * 4));
        CK(cudaMemcpy(did_pad, id_pad.data(), (size_t) RP * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&scr_pad, ht::scratch_bytes(RP, 24)));
        int hi6_bad = 0;
        for (int columns : {1, 7, 8, 12, 16, 24}) {
            std::vector<float> o_ref((size_t) columns * stride), o_hi6((size_t) columns * stride);
            ht::run(reinterpret_cast<const uint16_t*>(dx), columns, columns, columns, plane, dscales, nullptr, R, out, stride, scratch, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(o_ref.data(), out, o_ref.size() * 4, cudaMemcpyDeviceToHost));
            ht::run(reinterpret_cast<const uint16_t*>(dx), columns, columns, columns, plane, dscales, did_pad, RP, out, stride, scr_pad, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(o_hi6.data(), out, o_hi6.size() * 4, cudaMemcpyDeviceToHost));
            for (int c = 0; c < columns; ++c) {
                const float* a = o_ref.data() + (size_t) c * stride;
                const float* b = o_hi6.data() + (size_t) c * stride;
                if (!std::isnan(b[0]) || b[1] != 0.0f || std::memcmp(a + 2, b + 2, 2 * ht::kTop * 4) != 0) {
                    ++hi6_bad;
                    std::printf("FAIL hi6 parity: columns %d col %d o0=%.6g\n", columns, c, b[0]);
                }
            }
        }
        std::printf("head_topk hi6 screen (65536 padded vs 40960 exact): %d column mismatches\n", hi6_bad);
        if (hi6_bad) ++fails;
        cudaFree(did_pad);
        cudaFree(scr_pad);
    }
    // Check negative row scales under hi6 screening + empty tail (-INFINITY) when rows == kTop.
    {
        std::vector<float> neg_scales(R);
        for (int r = 0; r < R; ++r) neg_scales[(size_t) r] = (r % 5 == 0 ? -1.0f : 1.0f) * scales[(size_t) r];
        float* dneg = nullptr;
        CK(cudaMalloc(&dneg, (size_t) R * 4));
        CK(cudaMemcpy(dneg, neg_scales.data(), (size_t) R * 4, cudaMemcpyHostToDevice));
        constexpr int RP = 65536;
        std::vector<int32_t> id_pad(RP, -1);
        for (int r = 0; r < R; ++r) id_pad[(size_t) r] = r;
        int32_t* did_pad = nullptr;
        void* scr_pad = nullptr;
        CK(cudaMalloc(&did_pad, (size_t) RP * 4));
        CK(cudaMemcpy(did_pad, id_pad.data(), (size_t) RP * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&scr_pad, ht::scratch_bytes(RP, 8)));
        std::vector<float> o_ref(7 * stride), o_hi6(7 * stride);
        ht::run(reinterpret_cast<const uint16_t*>(dx), 7, 7, 7, plane, dneg, nullptr, R, out, stride, scratch, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(o_ref.data(), out, o_ref.size() * 4, cudaMemcpyDeviceToHost));
        ht::run(reinterpret_cast<const uint16_t*>(dx), 7, 7, 7, plane, dneg, did_pad, RP, out, stride, scr_pad, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(o_hi6.data(), out, o_hi6.size() * 4, cudaMemcpyDeviceToHost));
        int bad_neg = 0;
        for (int c = 0; c < 7; ++c)
            if (std::memcmp(o_ref.data() + c * stride + 2, o_hi6.data() + c * stride + 2, 2 * ht::kTop * 4) != 0) ++bad_neg;
        // Empty tail: 128-row list with only 16 valid entries -> o[0] must be -INFINITY.
        std::vector<int32_t> id16(128, -1);
        for (int i = 0; i < ht::kTop; ++i) id16[(size_t) i] = i * 17;
        int32_t* did16 = nullptr;
        CK(cudaMalloc(&did16, 128 * 4));
        CK(cudaMemcpy(did16, id16.data(), 128 * 4, cudaMemcpyHostToDevice));
        float o16[stride];
        ht::run(reinterpret_cast<const uint16_t*>(dx), 1, 1, 1, plane, dscales, did16, 128, out, stride, scratch, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(o16, out, sizeof o16, cudaMemcpyDeviceToHost));
        const bool empty_ok = std::isinf(o16[0]) && o16[0] < 0.0f;
        std::printf("head_topk edge checks: neg-scale hi6 bad=%d, empty-tail=%s (%.6g)\n",
                    bad_neg, empty_ok ? "ok" : "FAIL", o16[0]);
        if (bad_neg || !empty_ok) ++fails;
        cudaFree(dneg);
        cudaFree(did_pad);
        cudaFree(scr_pad);
        cudaFree(did16);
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
    std::printf("head_topk_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
