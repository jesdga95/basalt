// tests/models/qwen4exp/kernels/qsa_dec_attn_parity.cpp - qsa_dec_attn against qsa_decode_attn_batch (+ native_qsa_gate_apply), bitwise,
// on random NVFP4, INT8 and FP16 pools through a permuted page table with masked pages.
//   qsa_dec_attn_parity [iters]
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
uint16_t f16(float x) { __half h = __float2half(x); uint16_t b; std::memcpy(&b, &h, 2); return b; }

struct Pools {
    int8_t *kq = nullptr, *vq = nullptr;
    uint16_t *ks = nullptr, *vs = nullptr, *kp = nullptr, *vp = nullptr;
    int32_t* table = nullptr;
};
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, NH = (int) s.n_head, P = (int) s.page_size;
    const int max_cells = 40000, pages = max_cells / P, MAXQ = 8;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.002f, 0.05f);
    const size_t rows = (size_t) pages * H * P;
    Pools p;
    p.kq = dalloc<int8_t>(rows * D); p.vq = dalloc<int8_t>(rows * D);
    p.ks = dalloc<uint16_t>(rows * D / 64); p.vs = dalloc<uint16_t>(rows * D / 64);
    p.kp = dalloc<uint16_t>(rows * D); p.vp = dalloc<uint16_t>(rows * D);
    p.table = dalloc<int32_t>(pages);
    {
        std::vector<int8_t> c(rows * D);
        std::vector<uint16_t> sc(rows * D / 64), hp(rows * D);
        for (int which = 0; which < 2; ++which) {
            for (auto& x : c) x = (int8_t) ((int) (rng() % 255) - 127);
            for (auto& x : sc) x = f16(ud(rng));
            for (auto& x : hp) x = f16(nd(rng) * 0.7f);
            up(which ? p.vq : p.kq, c);
            up(which ? p.vs : p.ks, sc);
            up(which ? p.vp : p.kp, hp);
        }
    }
    const int q4_blocks = D / k::QK4_0;
    // NVFP4 (mode 6): the same 18-byte slots, two E4M3 group scales and E2M1 nibbles, laid down by the encoder the
    // append kernels use so the pools hold what a real run would.
    std::mt19937 fp4_rng(17);
    std::vector<k::block_q4_0> fp4[2];
    uint8_t* fp4_pool[2];
    for (int plane = 0; plane < 2; ++plane) {
        fp4[plane].resize(rows * q4_blocks);
        std::vector<float> vals(32);
        for (auto& b : fp4[plane]) {
            for (auto& x : vals) x = nd(fp4_rng) * (fp4_rng() % 16 == 0 ? 8.0f : 1.0f);
            nvfp4::block_from_values(vals.data(), b);
        }
        auto* pool = dalloc<k::block_q4_0>(fp4[plane].size());
        up(pool, fp4[plane]);
        fp4_pool[plane] = reinterpret_cast<uint8_t*>(pool);
    }
    auto dequant_fp4 = [&](int plane, size_t row, int d) {
        return nvfp4::value_of(fp4[plane][row * q4_blocks + d / k::QK4_0], d % k::QK4_0);
    };
    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = i;
    std::shuffle(table.begin(), table.end(), rng);
    float* q = dalloc<float>((size_t) MAXQ * NH * D);
    float* qfull = dalloc<float>((size_t) MAXQ * NH * 2 * D);
    {
        std::vector<float> h((size_t) MAXQ * NH * D), hf((size_t) MAXQ * NH * 2 * D);
        for (auto& x : h) x = nd(rng) * 2.0f;   // scores of a few units: many probabilities far below the max
        for (auto& x : hf) x = nd(rng) * 3.0f;
        up(q, h);
        up(qfull, hf);
    }
    int32_t* steps = dalloc<int32_t>((size_t) MAXQ * k::kStepCount);
    float* out_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_ref = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_new = dalloc<float>((size_t) MAXQ * NH * D);
    float* out_fm = dalloc<float>((size_t) MAXQ * NH * D);
    float* gated_fm = dalloc<float>((size_t) MAXQ * NH * D);
    const size_t q8b = k::native_q8_1_bytes(NH * D, MAXQ);
    uint8_t* xq_ref = dalloc<uint8_t>(q8b);
    uint8_t* xq_fm = dalloc<uint8_t>(q8b);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");

    auto pools_of = [&](int mode) {
        k::QsaAttnPools a;
        a.page_table = p.table;
        if (mode == 1) { a.k_q = p.kq; a.v_q = p.vq; a.k_scale = p.ks; a.v_scale = p.vs; }
        else if (mode == 6) { a.k_q4 = fp4_pool[0]; a.v_q4 = fp4_pool[1]; a.kv_fp4 = true; }
        else { a.k_pool = p.kp; a.v_pool = p.vp; }
        return a;
    };
    // one case: n_q queries of widths w[i] over cap; masked: some pages -1; ident: the identity selection
    auto run_case = [&](int mode, int cap, int n_q, const std::vector<int>& w, bool masked, bool ident, bool bench,
                        const char* label) {
        std::vector<int32_t> tb = table;
        if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
        up(p.table, tb);
        std::vector<int32_t> hs((size_t) n_q * k::kStepCount), hid((size_t) n_q * cap, 0);
        for (int i = 0; i < n_q; ++i) {
            const int n_kv = ident ? w[i] : std::min(max_cells, w[i] * 3 + 11);
            k::qsa_step_fill(hs.data() + i * k::kStepCount, n_kv - 1, s);
            hs[i * k::kStepCount + k::kStepWidth] = w[i];
            std::vector<int32_t> cells(n_kv);
            for (int c = 0; c < n_kv; ++c) cells[c] = c;
            if (!ident) { std::shuffle(cells.begin(), cells.end(), rng); cells.resize(w[i]); std::sort(cells.begin(), cells.end()); }
            for (int c = 0; c < w[i]; ++c) hid[(size_t) i * cap + c] = cells[c];
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        up(ids, hid);
        up(steps, hs);
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr_ref = dalloc<float>(sf * n_q);
        float* scr_new = dalloc<float>(sf * n_q);
        const k::QsaAttnPools a = pools_of(mode);
        k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
        k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
        k::native_quantize_q8_1(gated_ref, xq_ref, NH * D, (int) n_q, st);
        k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
        ck(cudaStreamSynchronize(st), "sync");
        {   // the merge writing the q8_1 rows too
            const size_t nn = (size_t) n_q * NH * D, nb = k::native_q8_1_bytes(NH * D, (int) n_q);
            const auto r0 = down(out_ref, nn), x0 = down(out_fm, nn), g0 = down(gated_ref, nn), g1 = down(gated_fm, nn);
            const auto q0 = down(xq_ref, nb), q1 = down(xq_fm, nb);
            size_t b0 = 0, b1 = 0, b2 = 0;
            for (size_t i = 0; i < nn; ++i) {
                b0 += std::memcmp(&r0[i], &x0[i], 4) != 0;
                b1 += std::memcmp(&g0[i], &g1[i], 4) != 0;
            }
            for (size_t i = 0; i < nb; ++i) b2 += q0[i] != q1[i];
            if (b0 || b1 || b2) ++g_fail;
            std::printf("%-34s merge + q8_1 rows: %s (attn %zu / gated %zu / q8_1 bytes %zu differ)\n", label,
                        b0 || b1 || b2 ? "FAIL" : "bitwise", b0, b1, b2);
        }
        const size_t n = (size_t) n_q * NH * D;
        const auto r = down(out_ref, n), x = down(out_new, n), gr = down(gated_ref, n), gx = down(gated_new, n);
        size_t bad = 0, gbad = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&r[i], &x[i], 4) != 0) { ++bad; maxd = std::max(maxd, (double) std::fabs(r[i] - x[i])); }
            if (std::memcmp(&gr[i], &gx[i], 4) != 0) ++gbad;
        }
        if (bad || gbad) ++g_fail;
        std::printf("%-34s mode %d cap %5d nq %d: %s (attn %zu / gated %zu of %zu differ, max |d| %.3g)\n", label, mode, cap,
                    n_q, bad || gbad ? "FAIL" : "bitwise", bad, gbad, n, maxd);
        if (mode == 6) {
            const auto hq = down(q, n);
            auto deq = [&](int plane, size_t row, int d) {
                return dequant_fp4(plane, row, d);
            };
            double max_ref = 0.0, max_error = 0.0, rel_l2 = 0.0, ref_l2 = 0.0;
            size_t batch_diff = 0;
            for (int i = 0; i < n_q; ++i) {
                const size_t query = (size_t) i * NH * D;
                k::qsa_dec_attn(q + query, a, ids + (size_t) i * cap, steps + (size_t) i * k::kStepCount, w[i],
                                s, scr_new, out_fm, 1, st);
                ck(cudaStreamSynchronize(st), "single query");
                const auto single = down(out_fm, (size_t) NH * D);
                for (size_t j = 0; j < single.size(); ++j)
                    batch_diff += std::memcmp(&single[j], &x[query + j], sizeof(float)) != 0;

                for (int head = 0; head < NH; ++head) {
                    const size_t offset = query + (size_t) head * D;
                    const int kvh = head / (NH / H);
                    std::vector<double> scores;
                    std::vector<size_t> selected;
                    for (int j = 0; j < w[i]; ++j) {
                        const int cell = hid[(size_t) i * cap + j], page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t row = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0.0;
                        for (int d = 0; d < D; ++d) dot += hq[offset + d] * deq(0, row, d);
                        scores.push_back(dot / std::sqrt((double) D));
                        selected.push_back(row);
                    }
                    std::vector<double> acc(D);
                    double sum = 0.0;
                    if (!scores.empty()) {
                        const double max_score = *std::max_element(scores.begin(), scores.end());
                        for (size_t j = 0; j < scores.size(); ++j) {
                            const double weight = std::exp(scores[j] - max_score);
                            sum += weight;
                            for (int d = 0; d < D; ++d) acc[d] += weight * deq(1, selected[j], d);
                        }
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = sum > 0.0 ? acc[d] / sum : 0.0;
                        const double error = ref - x[offset + d];
                        max_ref = std::max(max_ref, std::fabs(ref));
                        max_error = std::max(max_error, std::fabs(error));
                        ref_l2 += ref * ref;
                        rel_l2 += error * error;
                    }
                }
            }
            const bool ok = batch_diff == 0 && max_error <= 1e-5 * std::max(max_ref, 1e-6);
            if (!ok) ++g_fail;
            std::printf("   %s CPU: max abs %.3g | relative L2 %.3g | solo vs batched %zu differ | %s\n",
                        "NVFP4", max_error, std::sqrt(rel_l2 / std::max(ref_l2, 1e-30)), batch_diff,
                        ok ? "ok" : "FAIL");
        }
        if (bench) {
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            double bytes = 0;
            for (int i = 0; i < n_q; ++i)
                bytes += (double) w[i] * H * (mode == 1 ? (2.0 * D + 2.0 * (D / 64) * 2) :
                         mode == 6 ? 2.0 * k::kv_q4_bytes_per_head(D) : 4.0 * D) + 4.0 * w[i];
            float ms_ref = 0, ms_new = 0;
            for (int rep = 0; rep < 2; ++rep) {
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it) {
                    k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr_ref, out_ref, n_q, st);
                    k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH * n_q, D, st);
                }
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_ref, e0, e1);
                cudaEventRecord(e0, st);
                for (int it = 0; it < iters; ++it)
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_new, n_q, st, qfull, gated_new);
                cudaEventRecord(e1, st);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&ms_new, e0, e1);
            }
            float ms_fm = 0;
            cudaEventRecord(e0, st);
            for (int it = 0; it < iters; ++it)
                k::qsa_dec_attn(q, a, ids, steps, cap, s, scr_new, out_fm, n_q, st, qfull, gated_fm, xq_fm);
            cudaEventRecord(e1, st);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms_fm, e0, e1);
            std::printf("   bench: with the q8_1 rows %7.2f us\n", 1e3 * ms_fm / iters);
            const double ur = 1e3 * ms_ref / iters, un = 1e3 * ms_new / iters;
            std::printf("   bench: ref (attn+merge+gate) %7.2f us %6.1f GB/s | new %7.2f us %6.1f GB/s | %.2fx\n", ur,
                        bytes / ur / 1e3, un, bytes / un / 1e3, ur / un);
        }
        cudaFree(ids);
        cudaFree(scr_ref);
        cudaFree(scr_new);
    };
    const int cap = (int) k::qsa_selection_capacity(s);
    for (int mode = 1; mode >= 0; --mode) {
        run_case(mode, cap, 1, {1}, false, true, false, "first cell");
        run_case(mode, cap, 3, {63, 64, 65}, false, true, false, "chunk edges");
        run_case(mode, cap, 3, {1250, 1251, 1252}, false, true, true, "prose window (identity)");
        run_case(mode, cap, 2, {cap, cap}, false, false, true, "full selection");
        run_case(mode, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, false, "masked pages");
        run_case(mode, cap, 8, {cap, cap, cap, cap, cap, cap, cap, cap}, false, false, true, "T=8 full");
        run_case(mode, 4096, 1, {4096}, false, true, true, "draft window 4096");
        run_case(mode, 4096, 1, {1250}, false, true, true, "draft window, 1250 cells");
    }
    run_case(6, cap, 1, {1}, false, true, false, "first cell");
    run_case(6, cap, 3, {63, 64, 65}, false, true, true, "chunk edges");
    run_case(6, cap, 5, {cap, 1700, 900, 300, 2000}, true, false, true, "masked pages");
    run_case(6, cap, 8, {cap, cap, cap, cap, cap, cap, cap, cap}, false, false, true, "T=8 full");

    // ---- the draft layer's wide window (qsa_dec_attn takes tensor-core chunks of up to 256 cells there, not bitwise):
    // against the reference batch kernel and a double-precision CPU reference
    {
        const auto hkq = down(p.kq, (size_t) rows * D), hvq = down(p.vq, (size_t) rows * D);
        const auto hks = down(p.ks, (size_t) rows * D / 64), hvs = down(p.vs, (size_t) rows * D / 64);
        const auto hq = down(q, (size_t) NH * D);
        auto h2f = [](uint16_t b) { return (double) __half2float(__ushort_as_half(b)); };
        const int cap = 32768;
        const size_t sf = k::qsa_decode_attn_scratch_floats(cap, s);
        float* scr = dalloc<float>(sf);
        int32_t* ids = dalloc<int32_t>(cap);
        std::vector<int32_t> hid(cap);
        const k::QsaAttnPools a = pools_of(1);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        char* flush = nullptr;
        const size_t fn = 256u << 20;
        cudaMalloc(&flush, fn);
        for (int masked = 0; masked < 2; ++masked)
            for (const int w : {32768, 20000, 1250, 257, 64, 63, 1}) {
                std::vector<int32_t> tb = table;
                if (masked) for (int i = 0; i < pages; i += 7) tb[i] = -1;
                up(p.table, tb);
                // the drafter's window: the last w of a longer context, cells ascending
                const int n_kv = std::min(max_cells, w + 777), start = n_kv - w;
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), n_kv - 1, s);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = start + c;
                up(ids, hid);
                up(steps, hs);
                std::vector<float> out[2];
                k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, 1, st);
                ck(cudaStreamSynchronize(st), "sync");
                out[0] = down(out_ref, (size_t) NH * D);
                out[1] = down(out_new, (size_t) NH * D);
                // CPU double reference
                double max_ref = 0, e_old = 0, e_new = 0, e_vs_old = 0;
                for (int h = 0; h < NH; ++h) {
                    const int kvh = h / 12;
                    std::vector<double> sc;
                    std::vector<int> rowv;
                    for (int c = 0; c < w; ++c) {
                        const int cell = start + c;
                        const int page = tb[cell / P];
                        if (page < 0) continue;
                        const size_t r = ((size_t) page * H + kvh) * P + cell % P;
                        double dot = 0;
                        for (int d = 0; d < D; ++d)
                            dot += (double) hq[(size_t) h * D + d] * (double) hkq[r * D + d] * h2f(hks[r * (D / 64) + d / 64]);
                        sc.push_back(dot / 16.0);
                        rowv.push_back((int) r);
                    }
                    double mx = -1e300;
                    for (double x : sc) mx = std::max(mx, x);
                    double l = 0;
                    std::vector<double> acc(D, 0.0);
                    for (size_t i = 0; i < sc.size(); ++i) {
                        const double pw = std::exp(sc[i] - mx);
                        l += pw;
                        const size_t r = (size_t) rowv[i];
                        for (int d = 0; d < D; ++d) acc[d] += pw * (double) hvq[r * D + d] * h2f(hvs[r * (D / 64) + d / 64]);
                    }
                    for (int d = 0; d < D; ++d) {
                        const double ref = l > 0 ? acc[d] / l : 0.0;
                        max_ref = std::max(max_ref, std::fabs(ref));
                        e_old = std::max(e_old, std::fabs(ref - out[0][(size_t) h * D + d]));
                        e_new = std::max(e_new, std::fabs(ref - out[1][(size_t) h * D + d]));
                        e_vs_old = std::max(e_vs_old, (double) std::fabs(out[0][(size_t) h * D + d] - out[1][(size_t) h * D + d]));
                    }
                }
                // the same call again and again: the same bits every time
                size_t unstable = 0;
                for (int rep = 0; rep < 200; ++rep) {
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                    ck(cudaStreamSynchronize(st), "sync");
                    const auto again = down(out_ref, (size_t) NH * D);
                    if (std::memcmp(again.data(), out[1].data(), again.size() * 4) != 0) ++unstable;
                }
                if (unstable) std::printf("draft attention w=%d: %zu of 200 repeats differ\n", w, unstable);
                if (unstable) ++g_fail;
                const bool ok = e_new <= 4e-3 * std::max(max_ref, 1e-6);
                if (!ok) ++g_fail;
                std::printf("draft attention w=%5d%s: max|ref| %.3g | reference kernel err %.3g | tensor-core err %.3g (%.2g of max) | new vs old %.3g  %s\n",
                            w, masked ? " masked" : "       ", max_ref, e_old, e_new, e_new / std::max(max_ref, 1e-30), e_vs_old, ok ? "ok" : "FAIL");
            }
        // microbench: one row, window 32768 and 1250, keys warm / flushed
        {
            std::vector<int32_t> tb = table;
            up(p.table, tb);
            for (const int w : {32768, 1250}) {
                const int n_kv = w;
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), n_kv - 1, s);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = c;
                up(ids, hid);
                up(steps, hs);
                for (int on = 0; on < 2; ++on) {
                    for (int cold = 0; cold < 2; ++cold) {
                        double tot = 0;
                        const int it_n = cold ? 50 : iters;
                        auto call = [&] {
                            if (on) k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, 1, st, qfull, gated_new);
                            else {
                                k::qsa_decode_attn_batch(q, a, ids, steps, cap, s, scr, out_ref, 1, st);
                                k::native_qsa_gate_apply(out_ref, qfull, gated_ref, NH, D, st);
                            }
                        };
                        if (!cold) cudaEventRecord(e0, st);
                        for (int it = 0; it < it_n; ++it) {
                            if (cold) {
                                cudaMemsetAsync(flush, it, fn, st);
                                cudaEventRecord(e0, st);
                            }
                            call();
                            if (cold) {
                                cudaEventRecord(e1, st);
                                cudaEventSynchronize(e1);
                                float ms = 0;
                                cudaEventElapsedTime(&ms, e0, e1);
                                tot += ms;
                            }
                        }
                        if (!cold) {
                            cudaEventRecord(e1, st);
                            cudaEventSynchronize(e1);
                            float ms = 0;
                            cudaEventElapsedTime(&ms, e0, e1);
                            tot = ms;
                        }
                        std::printf("   bench draft window %5d, %-18s %s: %7.2f us/call\n", w, on ? "tensor cores" : "reference kernel",
                                    cold ? "cold (L2 flushed, event-timed)" : "warm (back to back)      ", tot / it_n * 1000.0);
                    }
                }
            }
        }
        cudaFree(flush);
    }
    // ---- NVFP4 draft layer wide window (mode 6, explicit draft_window, rotated and plain, kFlash G=12 and kA3b G=8)
    {
        namespace q4 = basalt::models::qwen4exp;
        const int saved_shape = q4::active_shape_index_ref();
        const int dcap = 32768;
        const size_t sf = k::qsa_decode_attn_scratch_floats(dcap, s);
        float* scr = dalloc<float>(sf);
        int32_t* ids = dalloc<int32_t>(dcap);
        std::vector<int32_t> hid(dcap);
        const k::QsaAttnPools a = pools_of(6);
        const auto hq = down(q, (size_t) NH * D);
        const auto hqf = down(qfull, (size_t) NH * 2 * D);
        std::vector<float> hqf_poison(hqf.size());
        for (size_t i = 0; i < hqf.size(); ++i) hqf_poison[i] = -hqf[i] - 3.0f;
        float* qfull_cand = dalloc<float>((size_t) NH * 2 * D);
        cudaStream_t st_prod = nullptr;
        ck(cudaStreamCreate(&st_prod), "st_prod");
        cudaEvent_t e0, e1, ev_gate, ev_poison;
        ck(cudaEventCreate(&e0), "e0");
        ck(cudaEventCreate(&e1), "e1");
        ck(cudaEventCreate(&ev_gate), "ev_gate");
        ck(cudaEventCreate(&ev_poison), "ev_poison");
        char* flush = nullptr;
        const size_t fn = 256u << 20;
        ck(cudaMalloc(&flush, fn), "malloc flush");
        auto fwht256_cpu = [](std::vector<double>& x) {
            for (int h = 1; h < 256; h <<= 1) {
                for (int i = 0; i < 256; i += 2 * h) {
                    for (int j = 0; j < h; ++j) {
                        const double u = x[i + j], v = x[i + j + h];
                        x[i + j] = u + v;
                        x[i + j + h] = u - v;
                    }
                }
            }
            for (int i = 0; i < 256; ++i) x[i] *= 0.0625;
        };
        struct ShapeCfg { const char* name; int idx; int nh; int g; };
        const ShapeCfg cfgs[] = {
            {"kFlash", q4::kFlashShape, q4::kFlash.heads, q4::kFlash.heads / H},
            {"kA3b",   q4::kA3bShape,   q4::kA3b.heads,   q4::kA3b.heads / H},
        };
        for (const auto& cfg : cfgs) {
            q4::active_shape_index_ref() = cfg.idx;
            k::QsaShapes scfg = s;
            scfg.n_head = cfg.nh;
            const size_t nhd = (size_t) cfg.nh * D;
            const size_t q8_bytes = k::native_q8_1_bytes(cfg.nh * D, 1);
            for (int rot = 0; rot < 2; ++rot)
                for (int masked = 0; masked < 4; ++masked) {   // 0: plain, 1: partial, 2: all-masked, 3: whole-chunk masked
                    const std::vector<int> widths = masked == 2
                        ? std::vector<int>{300, 64}
                        : masked == 3
                              ? std::vector<int>{768}
                              : (cfg.idx == q4::kFlashShape
                                     ? std::vector<int>{32768, 20000, 16321, 16320, 8192, 6081, 6080, 1250, 257, 256, 255, 129, 128, 127, 65, 64, 63, 33, 32, 31, 1, 0}
                                     : std::vector<int>{32768, 20000, 16321, 16320, 8192, 6081, 1250, 65, 64, 1, 0});
                    for (const int w : widths) {
                        std::vector<int32_t> tb = table;
                        if (masked == 1) for (int i = 0; i < pages; i += 7) tb[i] = -1;
                        if (masked == 2) for (int i = 0; i < pages; ++i) tb[i] = -1;
                        const int n_kv = w > 0 ? std::min(max_cells, w + 777) : 1, start = w > 0 ? n_kv - w : 0;
                        if (masked == 3) {   // chunk 0 [0..63] and chunk 2 [128..191] masked, chunk 1 [64..127] valid
                            for (int c = 0; c < w; ++c) {
                                if (c < 64 || (c >= 128 && c < 192)) tb[(start + c) / P] = -1;
                            }
                        }
                        up(p.table, tb);
                        std::vector<int32_t> hs(k::kStepCount);
                        k::qsa_step_fill(hs.data(), n_kv - 1, scfg);
                        hs[k::kStepWidth] = w;
                        for (int c = 0; c < w; ++c) hid[c] = start + c;
                        up(ids, hid);
                        up(steps, hs);
                        // Predecessor GPU path reads its own stable qfull (never written by st_prod)
                        k::qsa_decode_attn_batch(q, a, ids, steps, dcap, scfg, scr, out_ref, 1, st);
                        if (rot) k::fwht256_inplace_cuda(out_ref, cfg.nh, st);
                        k::native_qsa_gate_apply(out_ref, qfull, gated_ref, cfg.nh, D, st);
                        // Poison separate qfull_cand on st, then let delayed st_prod overwrite it before recording ev_gate
                        ck(cudaMemcpyAsync(qfull_cand, hqf_poison.data(), hqf.size() * 4, cudaMemcpyHostToDevice, st), "qf poison");
                        ck(cudaEventRecord(ev_poison, st), "rec poison");
                        ck(cudaStreamWaitEvent(st_prod, ev_poison, 0), "prod wait poison");
                        if (w == 1250 && masked == 0)
                            ck(cudaMemsetAsync(flush, (w + rot) & 255, 16u << 20, st_prod), "prod delay");
                        ck(cudaMemcpyAsync(qfull_cand, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice, st_prod), "qf prod");
                        ck(cudaEventRecord(ev_gate, st_prod), "rec gate");
                        k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_new, 1, st, qfull_cand, gated_new, xq_fm, (void*) ev_gate, rot != 0, true);
                        // Independent gate + q8_1 verification from candidate's own out_new using stable qfull
                        k::native_qsa_gate_apply(out_new, qfull, gated_fm, cfg.nh, D, st);
                        k::native_quantize_q8_1(gated_new, xq_ref, cfg.nh * D, 1, st);
                        ck(cudaStreamSynchronize(st), "sync nvfp4 draft");
                        const auto o_old = down(out_ref, nhd), o_new = down(out_new, nhd);
                        const auto g_old = down(gated_ref, nhd), g_new = down(gated_new, nhd), g_ind = down(gated_fm, nhd);
                        const auto q0 = down(xq_ref, q8_bytes), q1 = down(xq_fm, q8_bytes);
                        const bool gate_bit_ok = std::memcmp(g_ind.data(), g_new.data(), nhd * 4) == 0;
                        const bool xq_ok = std::memcmp(q0.data(), q1.data(), q8_bytes) == 0;
                        double max_ref = 0, max_gref = 0, e_new = 0, e_old = 0, e_gate = 0, max_h_rel = 0;
                        double l2_num = 0, l2_den = 0, l2_old_num = 0;
                        bool finite = true;
                        for (size_t i = 0; i < nhd; ++i)
                            finite = finite && std::isfinite(o_old[i]) && std::isfinite(o_new[i]) &&
                                     std::isfinite(g_old[i]) && std::isfinite(g_new[i]);
                        for (int h = 0; h < cfg.nh; ++h) {
                            const int kvh = h / cfg.g;
                            std::vector<double> sc;
                            std::vector<int> rowv;
                            sc.reserve(w); rowv.reserve(w);
                            double mx = -1e300;
                            for (int c = 0; c < w; ++c) {
                                const int cell = hid[c];
                                const int pg = tb[cell / P];
                                if (pg < 0) continue;
                                const int r = (pg * H + kvh) * P + (cell % P);
                                double dot = 0;
                                for (int d = 0; d < D; ++d) dot += (double) hq[(size_t) h * D + d] * dequant_fp4(0, r, d);
                                const double sv = dot / std::sqrt((double) D);
                                mx = std::max(mx, sv);
                                sc.push_back(sv); rowv.push_back(r);
                            }
                            std::vector<double> acc(D, 0.0);
                            double l = 0;
                            for (size_t i = 0; i < sc.size(); ++i) {
                                const double pw = std::exp(sc[i] - mx);
                                l += pw;
                                for (int d = 0; d < D; ++d) acc[d] += pw * dequant_fp4(1, rowv[i], d);
                            }
                            for (int d = 0; d < D; ++d) acc[d] = l > 0 ? acc[d] / l : 0.0;
                            if (rot) fwht256_cpu(acc);
                            double h_max = 0, h_err = 0;
                            for (int d = 0; d < D; ++d) {
                                const size_t idx = (size_t) h * D + d;
                                const double dn = std::fabs(acc[d] - o_new[idx]);
                                const double dold = std::fabs((double) o_old[idx] - o_new[idx]);
                                h_max = std::max(h_max, std::fabs(acc[d]));
                                h_err = std::max(h_err, dn);
                                max_ref = std::max(max_ref, std::fabs(acc[d]));
                                max_gref = std::max(max_gref, (double) std::fabs(g_old[idx]));
                                e_new = std::max(e_new, dn);
                                e_old = std::max(e_old, dold);
                                e_gate = std::max(e_gate, (double) std::fabs(g_old[idx] - g_new[idx]));
                                l2_num += dn * dn; l2_den += acc[d] * acc[d]; l2_old_num += dold * dold;
                            }
                            if (h_max > 1e-6) max_h_rel = std::max(max_h_rel, h_err / h_max);
                        }
                        const double rel_l2 = l2_den > 0 ? std::sqrt(l2_num / l2_den) : 0.0;
                        // PDL count + 200-repeat determinism under active PdlScope + optional null pointers
                        size_t unstable = 0;
                        bool pdl_ok = true, null_ok = true;
                        if (masked < 2 && (w == 32768 || w == 1250)) {
                            const long pdl_before = k::pdl_count();
                            {
                                k::PdlScope pdl_on(true);
                                k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_ref, 1, st, qfull, gated_ref, xq_ref, nullptr, rot != 0, true);
                                for (int rep = 0; rep < 200; ++rep) {
                                    k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_fm, 1, st, qfull, gated_fm, nullptr, nullptr, rot != 0, true);
                                    ck(cudaStreamSynchronize(st), "sync rep");
                                    const auto ag = down(out_fm, nhd), agg = down(gated_fm, nhd);
                                    if (std::memcmp(ag.data(), o_new.data(), nhd * 4) != 0 ||
                                        std::memcmp(agg.data(), g_new.data(), nhd * 4) != 0) ++unstable;
                                }
                            }
                            const long pdl_after = k::pdl_count();
                            const auto ap = down(out_ref, nhd), gp = down(gated_ref, nhd);
                            const auto qp = down(xq_ref, q8_bytes);
                            pdl_ok = (pdl_after > pdl_before) &&
                                     std::memcmp(ap.data(), o_new.data(), nhd * 4) == 0 &&
                                     std::memcmp(gp.data(), g_new.data(), nhd * 4) == 0 &&
                                     std::memcmp(qp.data(), q1.data(), q8_bytes) == 0;
                            // Optional null-pointer combinations (no gate / no xq) must leave attn bitwise identical
                            k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_fm, 1, st, nullptr, nullptr, nullptr, nullptr, rot != 0, true);
                            ck(cudaStreamSynchronize(st), "sync null");
                            const auto an = down(out_fm, nhd);
                            null_ok = std::memcmp(an.data(), o_new.data(), nhd * 4) == 0;
                        }
                        const bool zero_case = masked == 2 || w == 0;
                        const bool ok = finite && gate_bit_ok && xq_ok && pdl_ok && null_ok && unstable == 0 &&
                                        (zero_case ? (e_new == 0.0 && e_old == 0.0 && e_gate == 0.0)
                                                   : (e_new <= 4e-3 * std::max(max_ref, 1e-6) &&
                                                      e_old <= 4e-3 * std::max(max_ref, 1e-6) &&
                                                      e_gate <= 4e-3 * std::max(max_gref, 1e-6) &&
                                                      max_h_rel <= 6e-3 && rel_l2 <= 2e-3));
                        if (!ok) {
                            ++g_fail;
                            std::printf("FAIL nvfp4 draft %s rot=%d w=%d mask=%d: finite=%d gate_bit=%d xq=%d pdl=%d null=%d unstable=%zu e_new=%.3g e_old=%.3g e_gate=%.3g h_rel=%.3g l2=%.3g\n",
                                        cfg.name, rot, w, masked, finite, gate_bit_ok, xq_ok, pdl_ok, null_ok, unstable, e_new, e_old, e_gate, max_h_rel, rel_l2);
                        } else if (rot == 1 && (w == 32768 || w == 1250 || w == 0 || masked >= 2)) {
                            std::printf("nvfp4 draft %-6s rot=%d w=%5d mask=%d: max|ref| %.3g | cpu %.3g (l2 %.2g) | pred %.3g | gate_d %.3g (gate+q8 bitwise)  ok\n",
                                        cfg.name, rot, w, masked, max_ref, e_new, rel_l2, e_old, e_gate);
                        }
                    }
                }
            // Dispatch isolation & boundary checks
            up(p.table, table);
            if (cfg.idx == q4::kFlashShape) {
                // draft_window=false at cap=32768 n_q=1 MUST stay bitwise identical to qsa_decode_attn_batch (target isolation)
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), 1249, scfg); hs[k::kStepWidth] = 1250;
                for (int c = 0; c < 1250; ++c) hid[c] = c;
                up(ids, hid); up(steps, hs);
                k::qsa_decode_attn_batch(q, a, ids, steps, dcap, scfg, scr, out_ref, 1, st);
                k::fwht256_inplace_cuda(out_ref, cfg.nh, st);
                k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_new, 1, st, nullptr, nullptr, nullptr, nullptr, true, false);
                ck(cudaStreamSynchronize(st), "sync iso");
                const auto r0 = down(out_ref, nhd), r1 = down(out_new, nhd);
                const bool iso_ok = std::memcmp(r0.data(), r1.data(), nhd * 4) == 0;
                // n_q=2 at cap=32768 draft_window=true MUST NOT take single-row draft kernel
                const size_t sf2 = k::qsa_decode_attn_scratch_floats(dcap, scfg) * 2;
                float* scr2 = dalloc<float>(sf2);
                int32_t* ids2 = dalloc<int32_t>((size_t) dcap * 2);
                std::vector<int32_t> hid2((size_t) dcap * 2, 0);
                for (int r = 0; r < 2; ++r) for (int c = 0; c < 1250; ++c) hid2[(size_t) r * dcap + c] = c;
                std::vector<int32_t> hs2(k::kStepCount * 2);
                for (int r = 0; r < 2; ++r) { k::qsa_step_fill(&hs2[r * k::kStepCount], 1249, scfg); hs2[r * k::kStepCount + k::kStepWidth] = 1250; }
                up(ids2, hid2); up(steps, hs2);
                k::qsa_decode_attn_batch(q, a, ids2, steps, dcap, scfg, scr2, out_ref, 2, st);
                k::fwht256_inplace_cuda(out_ref, cfg.nh * 2, st);
                k::qsa_dec_attn(q, a, ids2, steps, dcap, scfg, scr2, out_new, 2, st, nullptr, nullptr, nullptr, nullptr, true, true);
                ck(cudaStreamSynchronize(st), "sync nq2");
                const auto m0 = down(out_ref, nhd * 2), m1 = down(out_new, nhd * 2);
                const bool nq2_ok = std::memcmp(m0.data(), m1.data(), nhd * 2 * 4) == 0;
                cudaFree(ids2); cudaFree(scr2);
                if (!iso_ok || !nq2_ok) ++g_fail;
                std::printf("nvfp4 draft kFlash isolation (draft=0: %s, n_q=2: %s)\n", iso_ok ? "ok (bitwise)" : "FAIL", nq2_ok ? "ok (bitwise)" : "FAIL");
            } else {
                // kA3b (G=8): cap=8192 with draft_window=true stays on verify_attn_nvfp4 (bitwise == draft_window=false);
                // cap=32768 draft_attn_chunk_nvfp4 stays close to verify_attn_nvfp4 (direct predecessor parity!)
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), 8191, scfg); hs[k::kStepWidth] = 8192;
                for (int c = 0; c < 8192; ++c) hid[c] = c;
                up(ids, hid); up(steps, hs);
                k::qsa_dec_attn(q, a, ids, steps, 8192, scfg, scr, out_ref, 1, st, qfull, gated_ref, nullptr, nullptr, true, false);
                k::qsa_dec_attn(q, a, ids, steps, 8192, scfg, scr, out_new, 1, st, qfull, gated_new, nullptr, nullptr, true, true);
                k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_fm,  1, st, qfull, gated_fm,  nullptr, nullptr, true, true);
                ck(cudaStreamSynchronize(st), "sync a3b pred");
                const auto v0 = down(out_ref, nhd), v1 = down(out_new, nhd), vd = down(out_fm, nhd);
                const bool cap8k_ok = std::memcmp(v0.data(), v1.data(), nhd * 4) == 0;
                double vmax = 0, vdiff = 0;
                for (size_t i = 0; i < nhd; ++i) { vmax = std::max(vmax, (double) std::fabs(v0[i])); vdiff = std::max(vdiff, (double) std::fabs(v0[i] - vd[i])); }
                const bool pred_ok = vdiff <= 4e-3 * std::max(vmax, 1e-6);
                if (!cap8k_ok || !pred_ok) ++g_fail;
                std::printf("nvfp4 draft kA3b   cap=8192 stays verify: %s | vs verify_attn_nvfp4 w=8192 err %.3g (%.2g of max) %s\n",
                            cap8k_ok ? "ok (bitwise)" : "FAIL", vdiff, vdiff / std::max(vmax, 1e-30), pred_ok ? "ok" : "FAIL");
            }
            // Multi-width CUDA graph capture + dynamic replay (1250 -> 20000 -> 0 -> 6081 -> 1250, exercises grow/empty/shrink & TPC 1/4/0/2/1)
            std::vector<int32_t> hs(k::kStepCount);
            k::qsa_step_fill(hs.data(), 1249, scfg); hs[k::kStepWidth] = 1250;
            for (int c = 0; c < 1250; ++c) hid[c] = c;
            up(ids, hid); up(steps, hs);
            cudaGraph_t gr = nullptr; cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "begin cap");
            {
                k::PdlScope pdl_on(true);
                k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_new, 1, st, qfull, gated_new, xq_fm, nullptr, true, true);
            }
            ck(cudaStreamEndCapture(st, &gr), "end cap");
            ck(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0), "inst cap");
            bool gok = true;
            for (const int rw : {1250, 20000, 0, 6081, 1250}) {
                k::qsa_step_fill(hs.data(), rw > 0 ? rw - 1 : 0, scfg); hs[k::kStepWidth] = rw;
                for (int c = 0; c < rw; ++c) hid[c] = c;
                up(ids, hid); up(steps, hs);
                ck(cudaGraphLaunch(ge, st), "launch cap");
                k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_ref, 1, st, qfull, gated_ref, xq_ref, nullptr, true, true);
                ck(cudaStreamSynchronize(st), "sync cap");
                const auto go = down(out_new, nhd), eo = down(out_ref, nhd);
                const auto gg = down(gated_new, nhd), eg = down(gated_ref, nhd);
                const auto gq = down(xq_fm, q8_bytes), eq = down(xq_ref, q8_bytes);
                gok = gok && std::memcmp(go.data(), eo.data(), nhd * 4) == 0 &&
                      std::memcmp(gg.data(), eg.data(), nhd * 4) == 0 &&
                      std::memcmp(gq.data(), eq.data(), q8_bytes) == 0;
            }
            if (!gok) ++g_fail;
            std::printf("nvfp4 draft %-6s graph replay 1250->20000->0->6081->1250: %s\n", cfg.name, gok ? "ok (bitwise)" : "FAIL");
            cudaGraphExecDestroy(ge); cudaGraphDestroy(gr);
        }
        // A poison-only control must disagree. Capture the producer fork separately so a missing
        // merge_after wait leaves an unjoined stream, independent of device speed or copy timing.
        {
            q4::active_shape_index_ref() = q4::kFlashShape;
            const size_t nhd = (size_t) NH * D;
            std::vector<int32_t> hs(k::kStepCount);
            k::qsa_step_fill(hs.data(), 1249, s); hs[k::kStepWidth] = 1250;
            for (int c = 0; c < 1250; ++c) hid[c] = c;
            up(p.table, table); up(ids, hid); up(steps, hs);
            ck(cudaMemcpyAsync(qfull_cand, hqf_poison.data(), hqf.size() * 4, cudaMemcpyHostToDevice, st), "neg poison");
            k::qsa_dec_attn(q, a, ids, steps, dcap, s, scr, out_new, 1, st, qfull_cand, gated_new, nullptr, nullptr, true, true);
            k::native_qsa_gate_apply(out_new, qfull, gated_fm, NH, D, st);
            ck(cudaStreamSynchronize(st), "neg sync st");
            const auto g_nowait = down(gated_new, nhd), g_stable = down(gated_fm, nhd);
            const bool poison_differs = std::memcmp(g_nowait.data(), g_stable.data(), nhd * 4) != 0;
            cudaGraph_t joined = nullptr;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "gate capture");
            ck(cudaEventRecord(ev_poison, st), "gate fork");
            ck(cudaStreamWaitEvent(st_prod, ev_poison, 0), "gate producer");
            ck(cudaMemcpyAsync(qfull_cand, qfull, hqf.size() * 4, cudaMemcpyDeviceToDevice, st_prod), "gate copy");
            ck(cudaEventRecord(ev_gate, st_prod), "gate ready");
            k::qsa_dec_attn(q, a, ids, steps, dcap, s, scr, out_new, 1, st, qfull_cand, gated_new, nullptr, ev_gate, true, true);
            ck(cudaStreamEndCapture(st, &joined), "merge_after must join producer");
            ck(cudaGraphDestroy(joined), "gate graph");
            if (!poison_differs) ++g_fail;
            std::printf("nvfp4 draft merge_after producer join and poison control: %s\n", poison_differs ? "ok" : "FAIL");
        }
        // Large-capacity test (cap=65600, w=65537 -> 257 active chunks > THREADS=256 in draft_merge) + extreme E4M3/E2M1 values
        {
            q4::active_shape_index_ref() = q4::kFlashShape;
            const int lcap = 65600, lw = 65537, lpages = lcap / P;
            std::vector<int32_t> ltb(lpages);
            for (int i = 0; i < lpages; ++i) ltb[i] = table[i % pages];   // valid remapped pages
            int32_t* dltb = dalloc<int32_t>(lpages); up(dltb, ltb);
            int32_t* lids = dalloc<int32_t>(lcap);
            std::vector<int32_t> hlid(lcap);
            for (int c = 0; c < lw; ++c) hlid[c] = c;
            up(lids, hlid);
            std::vector<int32_t> lhs(k::kStepCount);
            k::qsa_step_fill(lhs.data(), lw - 1, s); lhs[k::kStepWidth] = lw;
            up(steps, lhs);
            float* lscr = dalloc<float>(k::qsa_decode_attn_scratch_floats(lcap, s));
            k::QsaAttnPools la = a; la.page_table = dltb;
            k::qsa_decode_attn_batch(q, la, lids, steps, lcap, s, lscr, out_ref, 1, st);
            k::fwht256_inplace_cuda(out_ref, NH, st);
            k::qsa_dec_attn(q, la, lids, steps, lcap, s, lscr, out_new, 1, st, qfull, gated_new, xq_fm, nullptr, true, true);
            k::native_qsa_gate_apply(out_new, qfull, gated_fm, NH, D, st);
            ck(cudaStreamSynchronize(st), "sync 65537");
            const auto o0 = down(out_ref, (size_t) NH * D), o1 = down(out_new, (size_t) NH * D);
            const auto g0 = down(gated_fm, (size_t) NH * D), g1 = down(gated_new, (size_t) NH * D);
            double lmax = 0, lerr = 0; bool fin = true;
            for (size_t i = 0; i < o0.size(); ++i) { fin = fin && std::isfinite(o1[i]); lmax = std::max(lmax, (double) std::fabs(o0[i])); lerr = std::max(lerr, (double) std::fabs(o0[i] - o1[i])); }
            const bool lok = fin && std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0 && lerr <= 4e-3 * std::max(lmax, 1e-6);
            if (!lok) ++g_fail;
            std::printf("nvfp4 draft kFlash cap=%d w=%d (257 chunks): err %.3g (%.2g of max) %s\n", lcap, lw, lerr, lerr / std::max(lmax, 1e-30), lok ? "ok" : "FAIL");
            cudaFree(lscr); cudaFree(lids); cudaFree(dltb);
        }
        {   // Synthetic extreme finite E4M3 scales (max 448.0 = 0x7e, min subnormal 2^-9 = 0x01) + signed-zero E2M1 (0x8)
            q4::active_shape_index_ref() = q4::kFlashShape;
            const int epages = 256, erows = epages * H * P;
            std::vector<k::block_q4_0> ek((size_t) erows * (D / k::QK4_0)), ev((size_t) erows * (D / k::QK4_0));
            for (size_t i = 0; i < ek.size(); ++i) {
                ek[i].d = (uint16_t) ((i % 3 == 0 ? 0x01u : (i % 3 == 1 ? 0x38u : 0x58u)) | ((i % 2 ? 0x38u : 0x01u) << 8));
                ev[i].d = (uint16_t) ((i % 4 == 0 ? 0x7eu : 0x01u) | ((i % 4 == 1 ? 0x7eu : 0x38u) << 8));
                for (int j = 0; j < 16; ++j) {
                    ek[i].qs[j] = (uint8_t) (i % 5 == 0 ? 0x88u : (0x01u | (0x09u << 4)));
                    ev[i].qs[j] = (uint8_t) (i % 5 == 0 ? 0x88u : (0x07u | (0x0fu << 4)));
                }
            }
            auto* dek = dalloc<k::block_q4_0>(ek.size()); up(dek, ek);
            auto* dev = dalloc<k::block_q4_0>(ev.size()); up(dev, ev);
            std::vector<int32_t> etb(epages); for (int i = 0; i < epages; ++i) etb[i] = i;
            int32_t* detb = dalloc<int32_t>(epages); up(detb, etb);
            k::QsaAttnPools ea{}; ea.k_q4 = reinterpret_cast<uint8_t*>(dek); ea.v_q4 = reinterpret_cast<uint8_t*>(dev); ea.kv_fp4 = true; ea.page_table = detb;
            const int ew = 256;
            std::vector<int32_t> ehs(k::kStepCount); k::qsa_step_fill(ehs.data(), ew - 1, s); ehs[k::kStepWidth] = ew;
            for (int c = 0; c < ew; ++c) hid[c] = c;
            up(ids, hid); up(steps, ehs);
            k::qsa_decode_attn_batch(q, ea, ids, steps, dcap, s, scr, out_ref, 1, st);
            k::fwht256_inplace_cuda(out_ref, NH, st);
            k::qsa_dec_attn(q, ea, ids, steps, dcap, s, scr, out_new, 1, st, nullptr, nullptr, nullptr, nullptr, true, true);
            ck(cudaStreamSynchronize(st), "sync extreme");
            const auto o0 = down(out_ref, (size_t) NH * D), o1 = down(out_new, (size_t) NH * D);
            double emax = 0, eerr = 0; bool fin = true;
            for (size_t i = 0; i < o0.size(); ++i) { fin = fin && std::isfinite(o1[i]); emax = std::max(emax, (double) std::fabs(o0[i])); eerr = std::max(eerr, (double) std::fabs(o0[i] - o1[i])); }
            const bool eok = fin && eerr <= 4e-3 * std::max(emax, 1e-6);
            if (!eok) ++g_fail;
            std::printf("nvfp4 draft kFlash extreme E4M3/E2M1 scales: max %.3g | err %.3g (%.2g of max) %s\n", emax, eerr, eerr / std::max(emax, 1e-30), eok ? "ok" : "FAIL");
            cudaFree(detb); cudaFree(dev); cudaFree(dek);
        }
        q4::active_shape_index_ref() = saved_shape;
        // microbench NVFP4 draft window 32768 and 1250 (warm and cold L2) on kFlash and kA3b against previous fused dispatch
        up(p.table, table);
        for (const auto& cfg : cfgs) {
            q4::active_shape_index_ref() = cfg.idx;
            k::QsaShapes scfg = s;
            scfg.n_head = cfg.nh;
            for (const int w : {32768, 1250}) {
                std::vector<int32_t> hs(k::kStepCount);
                k::qsa_step_fill(hs.data(), w - 1, scfg);
                hs[k::kStepWidth] = w;
                for (int c = 0; c < w; ++c) hid[c] = c;
                up(ids, hid);
                up(steps, hs);
                const char* labels[3] = {"prev fused dispatch", "unfused reference", "new draft tc"};
                for (int mode = 0; mode < 3; ++mode) {
                    for (int cold = 0; cold < 2; ++cold) {
                        double tot = 0;
                        const int it_n = cold ? 50 : iters;
                        auto call = [&] {
                            if (mode == 2) k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_new, 1, st, qfull, gated_new, nullptr, nullptr, true, true);
                            else if (mode == 0) k::qsa_dec_attn(q, a, ids, steps, dcap, scfg, scr, out_new, 1, st, qfull, gated_new, nullptr, nullptr, true, false);
                            else {
                                k::qsa_decode_attn_batch(q, a, ids, steps, dcap, scfg, scr, out_ref, 1, st);
                                k::fwht256_inplace_cuda(out_ref, cfg.nh, st);
                                k::native_qsa_gate_apply(out_ref, qfull, gated_ref, cfg.nh, D, st);
                            }
                        };
                        for (int i = 0; i < 5; ++i) call();
                        ck(cudaStreamSynchronize(st), "warmup");
                        if (!cold) cudaEventRecord(e0, st);
                        for (int it = 0; it < it_n; ++it) {
                            if (cold) {
                                cudaMemsetAsync(flush, it, fn, st);
                                cudaEventRecord(e0, st);
                            }
                            call();
                            if (cold) {
                                cudaEventRecord(e1, st);
                                cudaEventSynchronize(e1);
                                float ms = 0;
                                cudaEventElapsedTime(&ms, e0, e1);
                                tot += ms;
                            }
                        }
                        if (!cold) {
                            cudaEventRecord(e1, st);
                            cudaEventSynchronize(e1);
                            float ms = 0;
                            cudaEventElapsedTime(&ms, e0, e1);
                            tot = ms;
                        }
                        std::printf("   bench %-6s %5d, %-19s %s: %7.2f us/call\n", cfg.name, w, labels[mode],
                                    cold ? "cold (L2 flushed)" : "warm (back-to-back)", tot / it_n * 1000.0);
                    }
                }
            }
        }
        q4::active_shape_index_ref() = saved_shape;
        ck(cudaStreamSynchronize(st_prod), "final sync prod");
        cudaFree(flush);
        cudaFree(qfull_cand);
        cudaEventDestroy(ev_poison);
        cudaEventDestroy(ev_gate);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(st_prod);
        cudaFree(scr);
        cudaFree(ids);
    }
    {   // microbench: the verify window at long context - 3 rows each selecting cap cells as random 4-cell blocks out of
        // the pools (a block's rows are contiguous), the pools' lines evicted before every call
        up(p.table, table);
        const int n_q = 3, n_kv = max_cells;
        std::vector<int32_t> hs((size_t) n_q * k::kStepCount), hid((size_t) n_q * cap, 0);
        for (int i = 0; i < n_q; ++i) {
            k::qsa_step_fill(hs.data() + i * k::kStepCount, n_kv - 1 - i, s);
            hs[i * k::kStepCount + k::kStepWidth] = cap;
            std::vector<int32_t> blocks(n_kv / 4);
            for (int b = 0; b < (int) blocks.size(); ++b) blocks[b] = b;
            std::shuffle(blocks.begin(), blocks.end(), rng);
            blocks.resize((cap + 3) / 4);
            std::sort(blocks.begin(), blocks.end());
            for (int c = 0; c < cap; ++c) hid[(size_t) i * cap + c] = blocks[c / 4] * 4 + c % 4;
        }
        int32_t* ids = dalloc<int32_t>((size_t) n_q * cap);
        up(ids, hid);
        up(steps, hs);
        float* scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cap, s) * n_q);
        const size_t fn = 256u << 20;
        char* flush = dalloc<char>(fn);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int mode = 1; mode >= 0; --mode) {
            const k::QsaAttnPools a = pools_of(mode);
            for (int cold = 0; cold < 2; ++cold) {
                double tot = 0;
                for (int it = 0; it < iters; ++it) {
                    if (cold) cudaMemsetAsync(flush, it, fn, st);
                    cudaEventRecord(e0, st);
                    k::qsa_dec_attn(q, a, ids, steps, cap, s, scr, out_new, n_q, st, qfull, gated_new, xq_fm);
                    cudaEventRecord(e1, st);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot += ms;
                }
                std::printf("   bench verify window 3 x %d cells in blocks, mode %d, pools %-6s: %7.2f us/call (chunk + merge)\n", cap,
                            mode, cold ? "cold" : "warm", tot / iters * 1000.0);
            }
        }
    }
    std::printf("%s\n", g_fail ? "qsa_dec_attn_parity: FAIL" : "qsa_dec_attn_parity: OK");
    return g_fail ? 1 : 0;
}
