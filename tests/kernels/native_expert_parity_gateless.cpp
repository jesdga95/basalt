// tests/kernels/native_expert_parity_gateless.cpp - a gateless squared-ReLU expert (no gate rows: h = relu(c tanh(u /
// c))^2) in MXFP4 at a 768-wide latent and 4,096 inner values, three ways: the float reference over ggml's dequantized
// rows, the CPU tier (native_fmt_gateless) and the GPU's grouped kernel (native_expert_gateless). Each differs from the
// reference by its activation rounding only; each token's rows are the same bits alone and beside the others.
#include "native_expert_parity.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "../../src/kernels/cpu/sectors/async.hpp"

#include <numeric>

namespace native_expert_parity_test {

int check_gateless(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr float cap = 16.f;
    const int t39 = GGML_TYPE_MXFP4;
    int failures = 0;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("gateless: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    if (L.bytes != f.bytes || L.down_off != f.down_off) {
        std::printf("gateless: the GPU layout (%zu, down at %zu) and the CPU's (%zu, down at %zu) disagree\n", L.bytes,
                    L.down_off, f.bytes, f.down_off);
        return 1;
    }
    // the blob: random rows quantized by ggml, [up GF x GH | down GH x GF]
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<uint8_t> blob(f.bytes);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<float> U((size_t) GF * GH), D((size_t) GH * GF), row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
        tf->to_float(blob.data() + r * f.up_row, U.data() + r * GH, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
        tf->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * GF, GF);
    }
    std::normal_distribution<float> xd(0.f, 8.f);   // wide enough that the cap bites on some rows
    std::vector<float> x((size_t) NT * GH);
    for (auto& v : x) v = xd(rng);
    // (a) the float reference
    std::vector<float> ref((size_t) NT * GH), got_c((size_t) NT * GH), got_g((size_t) NT * GH);
    std::vector<double> full(ref.size());
    int capped = 0;
    for (int k = 0; k < NT; ++k) {
        std::vector<double> h((size_t) GF);
        for (int64_t r = 0; r < GF; ++r) {
            double u = 0;
            for (int64_t i = 0; i < GH; ++i) u += (double) U[r * GH + i] * x[k * GH + i];
            capped += std::fabs(u) > cap;
            const double v = std::max(cap * std::tanh(u / cap), 0.0);
            h[r] = v * v;
        }
        for (int64_t r = 0; r < GH; ++r) {
            double o = 0;
            for (int64_t i = 0; i < GF; ++i) o += (double) D[r * GF + i] * h[i];
            full[k * GH + r] = o;
            ref[k * GH + r] = (float) o;
        }
    }
    // (b) the CPU tier
    {
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>(GF));
        const void* a[NT];
        float* fp[NT];
        const void* hp[NT];
        float* op[NT];
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_act(f, x.data() + k * GH, act[k].data());
            a[k] = act[k].data();
            fp[k] = ff[k].data();
        }
        // Apply the original clamp to the same rounded projection. Include a split across an odd row.
        cpu::NativeFmt up;
        if (!cpu::native_fmt(t39, t39, GF, GH, up, err) || up.d_row != f.up_row) return 1;
        up.down_off = f.up_off;
        std::vector<float> raw(GF);
        float* rp[1] = {raw.data()};
        for (int n = 1; n <= NT; ++n) {
            cpu::native_gu_rows(f, blob.data(), a, n, fp, 0, 211);
            cpu::native_gu_rows(f, blob.data(), a, n, fp, 211, (int) GF);
            for (int k = 0; k < n; ++k) {
                cpu::native_down_rows(up, blob.data(), a + k, 1, rp, 0, (int) GF);
                for (float& u : raw) {
                    const float v = std::max(cap * std::tanh(u / cap), 0.f);
                    u = v * v;
                }
                if (std::memcmp(fp[k], raw.data(), GF * sizeof(float))) ++failures;
            }
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 400; ++i) cpu::native_gu_rows(f, blob.data(), a, n, fp, 0, (int) GF);
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 400;
            std::printf("bench gateless CPU up T%d %.3f us %.2f GB/s\n", n, us, f.down_off / us / 1000.);
        }
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_h(f, ff[k].data(), hq[k].data());
            hp[k] = hq[k].data();
            op[k] = got_c.data() + k * GH;
        }
        cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) GH);
        std::vector<float> one((size_t) GH);
        size_t differ = 0;
        for (int k = 0; k < NT; ++k) {
            const void* h1[1] = {hp[k]};
            float* o1[1] = {one.data()};
            cpu::native_down_rows(f, blob.data(), h1, 1, o1, 0, (int) GH);
            differ += std::memcmp(one.data(), got_c.data() + k * GH, GH * 4) != 0;
        }
        const double r = rel(got_c, ref);
        std::printf("gateless mxfp4 cpu: rel %.2e vs float (%d of %lld inner values past the cap); a token alone: %s\n", r,
                    capped, (long long) (NT * GF), differ ? "MISMATCH" : "bitwise equal");
        if (r > 2e-2 || differ) ++failures;
    }
    // (c) the GPU: one group holding the NT entries, then each entry alone
    {
        constexpr int group = 8;
        void *dblob, *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dblob, blob.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NT * GH / 32 * 36);
        constexpr int cap = 16;   // the larger groups below and the fused/unfused comparison at up to 13 entries
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(cap, GF));
        cudaMalloc((void**) &dout, (size_t) cap * GH * 4);
        cudaMalloc((void**) &dptr, 8);
        cudaMalloc((void**) &dstart, 8);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, cap * 4);
        cudaMalloc((void**) &dtok, cap * 4);
        cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        const unsigned long long p = (unsigned long long) dblob;
        const int32_t st[2] = {0, NT}, one = 1, idx[NT] = {0, 1, 2};
        cudaMemcpy(dptr, &p, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, idx, NT * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, idx, NT * 4, cudaMemcpyHostToDevice);
        basalt::kernels::quantize_q8_1_rows((const float*) dx, NT, GH, dxq, s);
        basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, NT, dxq, dscr, dout, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got_g.data(), dout, got_g.size() * 4, cudaMemcpyDeviceToHost);
        bool same = true;
        std::vector<float> alone((size_t) GH);
        for (int k = 0; k < NT; ++k) {
            const int32_t w1[2] = {0, 1};
            cudaMemcpy(dstart, w1, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, idx + k, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, idx, 4, cudaMemcpyHostToDevice);
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, 1, dxq, dscr, dout, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(alone.data(), dout, GH * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(alone.data(), got_g.data() + k * GH, GH * 4) == 0;
        }
        // Reuse the same tokens in a larger group. Every tile and partial tail
        // must produce the bits of a token run alone, including in destination order.
        int32_t tok[group], dst[group];
        std::vector<float> many((size_t) group * GH);
        for (int n = 2; n <= group; ++n) {
            for (int i = 0; i < n; ++i) {
                tok[i] = i % NT;
                dst[i] = n - 1 - i;
            }
            const int32_t span[2] = {0, n};
            cudaMemcpy(dstart, span, sizeof(span), cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, tok, n * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, dst, n * 4, cudaMemcpyHostToDevice);
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, n, dxq, dscr, dout, s);
            if (cudaStreamSynchronize(s) != cudaSuccess ||
                cudaMemcpy(many.data(), dout, n * GH * 4, cudaMemcpyDeviceToHost) != cudaSuccess) ++failures;
            for (int i = 0; i < n; ++i)
                if (std::memcmp(&many[dst[i] * GH], &got_g[tok[i] * GH], GH * 4) != 0) ++failures;
        }
        double max_abs = 0., max_rel = 0.;
        size_t worst = 0;
        for (size_t i = 0; i < full.size(); ++i) {
            const double err = std::abs(got_g[i] - full[i]);
            max_abs = std::max(max_abs, err);
            if (full[i] != 0. && err / std::abs(full[i]) > max_rel) {
                max_rel = err / std::abs(full[i]);
                worst = i;
            }
        }
        std::printf("gateless mxfp4 gpu vs FP64: max abs %.3e, max relative %.3e (%.6g vs %.6g)\n",
                    max_abs, max_rel, got_g[worst], full[worst]);
        const double r = rel(got_g, ref);
        std::printf("gateless mxfp4 gpu: rel %.2e vs float, %.2e vs the CPU; a token alone: %s\n", r, rel(got_g, got_c),
                    same ? "bitwise equal" : "MISMATCH");
        if (r > 2e-2 || !same || cudaGetLastError() != cudaSuccess) ++failures;
        // the fused up + squared ReLU + q8_1 kernel against the gate/up kernel then the squared ReLU: the same bits at every entry
        // count (one entry, two and more each have their own sums), and each entry the CPU tier's row to rounding
        {
            bool eq = true;
            double worst = 0, worst_abs = 0;
            std::vector<float> on((size_t) 16 * GH), off((size_t) 16 * GH);
            for (int n = 1; n <= 13; ++n) {
                int32_t ent[16], iden[16];
                const int32_t st2[2] = {0, n};
                for (int k = 0; k < 16; ++k) iden[k] = k, ent[k] = k % NT;
                cudaMemcpy(dstart, st2, 8, cudaMemcpyHostToDevice);
                cudaMemcpy(ddst, iden, 16 * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(dtok, ent, 16 * 4, cudaMemcpyHostToDevice);
                for (const bool fused : {true, false}) {
                    const bool prev = basalt::kernels::native_grouped_set_relu2_fused(fused);
                    basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, n, dxq, dscr, dout, s);
                    cudaStreamSynchronize(s);
                    basalt::kernels::native_grouped_set_relu2_fused(prev);
                    cudaMemcpy((fused ? on : off).data(), dout, (size_t) n * GH * 4, cudaMemcpyDeviceToHost);
                }
                eq = eq && std::memcmp(on.data(), off.data(), (size_t) n * GH * 4) == 0;
                std::vector<float> got(on.begin(), on.begin() + (size_t) n * GH), want((size_t) n * GH);
                for (int k = 0; k < n; ++k) std::copy_n(got_c.begin() + (size_t) ent[k] * GH, GH, want.begin() + (size_t) k * GH);
                worst = std::max(worst, rel(got, want));
                for (size_t i = 0; i < got.size(); ++i) worst_abs = std::max(worst_abs, (double) std::fabs(got[i] - want[i]));
            }
            std::printf("gateless mxfp4 gpu: the fused up + squared ReLU kernel vs the two kernels at 1..13 entries: %s; worst vs the CPU: %.2e relative, %.2e absolute\n",
                        eq ? "bitwise equal" : "MISMATCH", worst, worst_abs);
            if (!eq || worst > 2e-2 || cudaGetLastError() != cudaSuccess) ++failures;
            const int32_t w1[2] = {0, 1};   // back to one token, as the microbench below expects
            cudaMemcpy(dstart, w1, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, idx, 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, idx, 4, cudaMemcpyHostToDevice);
        }
        // microbench: one window token through the expert
        const int32_t single[2] = {0, 1};
        cudaMemcpy(dstart, single, sizeof(single), cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, idx, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, idx, 4, cudaMemcpyHostToDevice);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i)
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, 1, dxq, dscr, dout, s);
        cudaStreamSynchronize(s);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        std::printf("bench gateless mxfp4 expert 768x4096, one token: %.1f us (%.0f GB/s)\n", us, blob.size() / us / 1e3);
        for (void* q : {dblob, dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
            cudaFree(q);
    }
    return failures;
}

// The gate/up half of the gateless MXFP4 expert (768 latent, 4,096 inner) over G groups of n entries, as a second card runs a decode
// or batch window's share (--gu): us a call (gate/up + squared ReLU alone, and all phases) over rotating cold blobs with the fused
// up + squared ReLU kernel off and on, and whether the rows are the same bits.
int bench_gu(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NB = 64, NBASE = 4, NCALL = 16, kMaxG = 144, kTok = 64;
    const int t39 = GGML_TYPE_MXFP4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("gu bench: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, 16.f);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, 16.f);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 0.05f);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<std::vector<uint8_t>> base(NBASE, std::vector<uint8_t>(f.bytes));
    std::vector<float> row((size_t) std::max(GH, GF));
    for (auto& blob : base) {
        for (int64_t r = 0; r < GF; ++r) {
            for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
        }
        for (int64_t r = 0; r < GH; ++r) {
            for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
        }
    }
    std::vector<unsigned long long> ptrs(NB);
    for (int b = 0; b < NB; ++b) {
        void* p = nullptr;
        cudaMalloc(&p, f.bytes);
        cudaMemcpy(p, base[b % NBASE].data(), f.bytes, cudaMemcpyHostToDevice);
        ptrs[b] = (unsigned long long) p;
    }
    std::normal_distribution<float> xd(0.f, 4.f);
    std::vector<float> x((size_t) kTok * GH);
    for (auto& v : x) v = xd(rng);
    float *dx, *dout;
    void *dxq, *dscr;
    unsigned long long* dptr;
    int32_t *dstart, *dn, *ddst, *dtok;
    const int64_t cap_e = 10 * kTok;
    cudaMalloc((void**) &dx, x.size() * 4);
    cudaMalloc(&dxq, (size_t) kTok * GH / 32 * 36);
    cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(L, cap_e));
    cudaMalloc((void**) &dout, (size_t) cap_e * GH * 4);
    cudaMalloc((void**) &dptr, (size_t) NCALL * kMaxG * 8);
    cudaMalloc((void**) &dstart, (kMaxG + 2) * 4);
    cudaMalloc((void**) &dn, 4);
    cudaMalloc((void**) &ddst, cap_e * 4);
    cudaMalloc((void**) &dtok, cap_e * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    basalt::kernels::quantize_q8_1_rows(dx, kTok, GH, dxq, s);
    cudaStreamSynchronize(s);
    int failures = 0;
    const int variants[] = {0, 1};
    std::printf("gateless mxfp4 768x4096, G groups of n entries over R window rows, us a call (cold blobs): gate/up+relu2 | all\n"
                "   R   G n | grid |    fused off: gu    all |    fused on: gu    all | same bits\n");
    struct Case { int rows, groups, n; std::vector<int> gys; };
    const Case cases[] = {{1, 1, 1, {3}}, {1, 4, 1, {3}}, {1, 8, 1, {3}}, {4, 4, 1, {9}}, {4, 8, 2, {9}}, {4, 12, 3, {9}},
                          {32, 90, 2, {65}}, {64, 135, 3, {129}}};
    for (const Case& c : cases) {
        const int G = c.groups, n = c.n, pairs = 10 * c.rows;
        if (G * n > pairs || n > c.rows || G > kMaxG) continue;
        std::vector<unsigned long long> plan((size_t) NCALL * kMaxG, 0);
        for (int i = 0; i < NCALL; ++i)
            for (int g = 0; g < G; ++g) plan[(size_t) i * kMaxG + g] = ptrs[(i * G + g) % NB];
        std::vector<int32_t> st(kMaxG + 2, 0), tok(cap_e, 0), dst(cap_e, 0);
        for (int g = 0; g <= G; ++g) st[g] = g * n;
        for (int e = 0; e < G * n; ++e) tok[e] = e % n, dst[e] = e;
        cudaMemcpy(dptr, plan.data(), plan.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), cap_e * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), cap_e * 4, cudaMemcpyHostToDevice);
        for (const int gy_i : c.gys) {
        const int64_t gy = gy_i;
        auto call = [&](int i) {
            basalt::kernels::native_expert_grouped(L, dptr + (size_t) i * kMaxG, dstart, dn, ddst, dtok, pairs, pairs, dxq, dscr, dout, s, gy);
        };
        auto timed = [&](int phase) {
            basalt::kernels::native_expert_set_mode(-1, phase);
            cudaGraph_t g;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            for (int i = 0; i < NCALL; ++i) call(i);
            cudaStreamEndCapture(s, &g);
            cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            std::vector<double> ts;
            for (int rep = 0; rep < 7; ++rep) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                cudaEventRecord(e0, s);
                for (int k = 0; k < 2; ++k) cudaGraphLaunch(ge, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms * 1000.0 / (2 * NCALL));
                cudaEventDestroy(e0), cudaEventDestroy(e1);
            }
            cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
            basalt::kernels::native_expert_set_mode(-1, 0);
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        std::printf("  %2d %3d %d | %3lld |", c.rows, G, n, (long long) gy);
        std::vector<float> ref((size_t) G * n * GH), cur(ref.size());
        std::string bits;
        for (int v : variants) {
            basalt::kernels::native_grouped_set_relu2_fused(v == 1);
            const double t1 = timed(1), t0 = timed(0);
            cudaMemset(dout, 0, (size_t) cap_e * GH * 4);
            call(0);
            cudaStreamSynchronize(s);
            cudaMemcpy(cur.data(), dout, cur.size() * 4, cudaMemcpyDeviceToHost);
            if (v == 0) ref = cur;
            const bool same = std::memcmp(ref.data(), cur.data(), ref.size() * 4) == 0 && cudaGetLastError() == cudaSuccess;
            if (!same) ++failures;
            bits = same ? " equal" : " DIFFER";
            std::printf(" %7.1f %6.1f |", t1, t0);
        }
        basalt::kernels::native_grouped_set_relu2_fused(true);
        std::printf("%s\n", bits.c_str());
        }
    }
    for (unsigned long long p : ptrs) cudaFree((void*) p);
    for (void* q : {(void*) dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
        cudaFree(q);
    return failures;
}


// ---- the column-major sparse W_down (NativeExpertLayout::colmajor_down) against the row-major kernels ----
namespace {

namespace bk = basalt::kernels;

// NB gateless MXFP4 experts at GH x GF on the card twice: as packed (row-major down) and with the down rows permuted
// into the column-major layout. Up row r's first block is -1/32 each, so a token whose first 32 values are b gets
// u = -b + N(0, 1) from the rest: b sets the ReLU2 sparsity (0.9: ~82% zero, 100: all zero, -6: dense).
struct SpExperts {
    int64_t GH = 0, GF = 0;
    cpu::NativeFmt f;
    bk::NativeExpertLayout L, Lc;
    std::vector<std::vector<float>> D;   // dequantized down rows [GH][GF] per expert
    std::vector<unsigned long long> rm, cm;
    bool ok = false;
    SpExperts(int64_t gh, int64_t gf, int nb, int nbase, int seed) : GH(gh), GF(gf) {
        const int t39 = GGML_TYPE_MXFP4;
        std::string err;
        if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) { std::printf("down colmajor: %s\n", err.c_str()); return; }
        cpu::native_fmt_gateless(f, 16.f);
        L = bk::native_expert_layout(t39, t39, GH, GF);
        bk::native_expert_gateless(L, 16.f);
        Lc = L;
        Lc.colmajor_down = true;
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.f, 1.f);
        const auto* tf = ggml_get_type_traits((ggml_type) t39);
        std::vector<float> row((size_t) std::max(GH, GF));
        const float su = 1.0f / std::sqrt((float) (GH - 32));
        for (int b = 0; b < nb; ++b) {
            void *p = nullptr, *q = nullptr;
            cudaMalloc(&p, f.bytes);
            cudaMalloc(&q, f.bytes);
            rm.push_back((unsigned long long) p);
            cm.push_back((unsigned long long) q);
        }
        for (int b = 0; b < nbase; ++b) {
            std::vector<uint8_t> blob(f.bytes, 0);
            for (int64_t r = 0; r < GF; ++r) {
                for (int64_t i = 0; i < GH; ++i) row[i] = i < 32 ? -1.0f / 32 : su * nd(rng);
                tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
            }
            D.emplace_back((size_t) GH * GF);
            for (int64_t r = 0; r < GH; ++r) {
                for (int64_t i = 0; i < GF; ++i) row[i] = 0.02f * nd(rng);
                tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
                tf->to_float(blob.data() + f.down_off + r * f.d_row, D.back().data() + r * GF, GF);
            }
            std::vector<uint8_t> blob_c = blob;
            const std::vector<uint8_t> dc = permute_down_colmajor_ref(blob.data() + f.down_off, (int) GH, (int) GF);
            std::memcpy(blob_c.data() + f.down_off, dc.data(), dc.size());
            if (b == 0 && cpu::mxfp4_sparse_down_fits((int) GH, (int) GF)) {   // the CPU tier's permute
                std::vector<uint8_t> cpu_c(blob.begin() + (long) f.down_off, blob.begin() + (long) f.down_off + (long) dc.size());
                cpu::mxfp4_permute_down_colmajor(cpu_c.data(), (int) GH, (int) GF);
                if (cpu_c != dc) { std::printf("down colmajor: the test's permute and the CPU tier's disagree\n"); return; }
            }
            for (int k = b; k < nb; k += nbase) {
                cudaMemcpy((void*) rm[k], blob.data(), f.bytes, cudaMemcpyHostToDevice);
                cudaMemcpy((void*) cm[k], blob_c.data(), f.bytes, cudaMemcpyHostToDevice);
            }
        }
        ok = true;
    }
    ~SpExperts() {
        for (auto p : rm) cudaFree((void*) p);
        for (auto p : cm) cudaFree((void*) p);
    }
};

// The device side of one grouped call: G groups (n[g] entries each, group g on expert g % nb), entry e reading token
// tok[e] and writing row e.
struct SpCall {
    int64_t GH, GF, cap_g, cap_e;
    float *dx = nullptr, *dout = nullptr;
    void *dxq = nullptr, *dscr = nullptr;
    unsigned long long* dptr = nullptr;
    int32_t *dstart = nullptr, *dn = nullptr, *ddst = nullptr, *dtok = nullptr;
    int G = 0, E = 0;
    SpCall(int64_t gh, int64_t gf, int64_t cg, int64_t ce, int ntok) : GH(gh), GF(gf), cap_g(cg), cap_e(ce) {
        cudaMalloc((void**) &dx, (size_t) ntok * GH * 4);
        cudaMalloc(&dxq, (size_t) ntok * GH / 32 * 36);
        cudaMalloc(&dscr, bk::native_expert_scratch_bytes(cap_e, GF));
        cudaMalloc((void**) &dout, (size_t) cap_e * GH * 4);
        cudaMalloc((void**) &dptr, (size_t) cap_g * 8 * 2);
        cudaMalloc((void**) &dstart, (cap_g + 1) * 4);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, cap_e * 4);
        cudaMalloc((void**) &dtok, cap_e * 4);
    }
    ~SpCall() {
        for (void* q : {(void*) dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
            cudaFree(q);
    }
    void tokens(const std::vector<float>& x, cudaStream_t s) {
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        bk::quantize_q8_1_rows(dx, (int64_t) (x.size() / GH), GH, dxq, s);
    }
    // The canonical and transformed expert tables are at dptr and dptr + cap_g.
    void plan(const SpExperts& X, const std::vector<int>& n, const std::vector<int32_t>& tok) {
        G = (int) n.size();
        std::vector<unsigned long long> p((size_t) 2 * cap_g, 0);
        std::vector<int32_t> st(G + 1, 0), dst;
        for (int g = 0; g < G; ++g) {
            p[g] = X.rm[g % X.rm.size()];
            p[cap_g + g] = X.cm[g % X.cm.size()];
            st[g + 1] = st[g] + n[g];
        }
        E = st[G];
        for (int e = 0; e < E; ++e) dst.push_back(e);
        cudaMemcpy(dptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &G, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), E * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), E * 4, cudaMemcpyHostToDevice);
    }
    void call(const bk::NativeExpertLayout& L, cudaStream_t s) {
        const auto* table = dptr + (L.colmajor_down || L.down_sectors ? cap_g : 0);
        bk::native_expert_grouped(L, table, dstart, dn, ddst, dtok, cap_g, cap_e, dxq, dscr, dout, s);
    }
    std::vector<float> out() const {
        std::vector<float> o((size_t) E * GH);
        cudaDeviceSynchronize();
        cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost);
        return o;
    }
    size_t fa() const { return ((size_t) cap_e * GF * 4 + 255) & ~(size_t) 255; }
    std::vector<uint8_t> hq() const {   // the entries' q8_1 rows, [E][GF / 32] blocks
        std::vector<uint8_t> h((size_t) E * GF / 32 * 36);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), (uint8_t*) dscr + 3 * fa(), h.size(), cudaMemcpyDeviceToHost);
        return h;
    }
};

// Entry e's rows in FP64 from its q8_1 row and expert ex's dequantized down rows (the exact product of what the kernels
// read); also the share of the entry's codes that are not zero.
std::vector<double> sp_ref(const SpExperts& X, int ex, const uint8_t* hq_row, double& density) {
    std::vector<std::pair<int, double>> nz;
    for (int64_t c = 0; c < X.GF; ++c) {
        const uint8_t* b = hq_row + (c / 32) * 36;
        uint16_t dh;
        std::memcpy(&dh, b, 2);
        const int q = (int8_t) b[4 + c % 32];
        if (q) nz.emplace_back((int) c, (double) ggml_fp16_to_fp32(dh) * q);
    }
    density = (double) nz.size() / X.GF;
    std::vector<double> o((size_t) X.GH, 0.0);
    const std::vector<float>& D = X.D[ex];
    for (int64_t r = 0; r < X.GH; ++r) {
        double a = 0;
        for (const auto& [c, v] : nz) a += (double) D[(size_t) r * X.GF + c] * v;
        o[r] = a;
    }
    return o;
}

std::vector<float> sp_tokens(int ntok, int64_t GH, const std::vector<float>& bias, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) ntok * GH);
    for (int t = 0; t < ntok; ++t)
        for (int64_t i = 0; i < GH; ++i) x[(size_t) t * GH + i] = i < 32 ? bias[t % bias.size()] : nd(rng);
    return x;
}

// After the column-major checks, reuse those allocations for three private resident experts.
int check_down_sectors(const SpExperts& X, cudaStream_t s) {
    using namespace cpu::sectors;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return 1;
    if (prop.major != 12 || prop.minor != 0 || prop.sharedMemPerBlockOptin < kParity) return 0;
    auto L = X.L;
    L.down_sectors = true;
    uint8_t* planes[3];
    for (int g = 0; g < 3; ++g) {
        auto* dst = reinterpret_cast<uint8_t*>(X.cm[g]);
        if (cudaMemcpy(dst, reinterpret_cast<void*>(X.rm[g]), L.bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) return 1;
        planes[g] = dst + L.down_off;
    }
    bool valid = false;
    if (!bk::resident_mxfp4(planes, 3, false, valid) || !valid) return 1;
    std::vector<uint8_t> original(kPlane), got(kPlane);
    const auto* src = reinterpret_cast<uint8_t*>(X.rm[0]) + L.down_off;
    if (cudaMemcpy(original.data(), src, kPlane, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    if constexpr (basalt::platform::kX86) {
        if (cpu::cpu_avx512_ok()) {
            auto packed = original;
            if (!arrange(packed.data()) || packed != got) return 1;
        }
    }
    revert(got.data());
    if (got != original) return 1;

    // Ten routes per token select the paired lookup through width three. Exercise full
    // triples and partial tails, with sparse, zero and dense rows scattered in reverse.
    std::vector<float> prior[3][32];
    double worst_abs = 0, worst_rel = 0, worst_scaled = 0;
    for (int rows : {1, 2, 3, 4, 8, 16, 32}) {
        SpCall C(X.GH, X.GF, 10 * rows, 10 * rows, rows);
        C.tokens(sp_tokens(rows, X.GH, {0.9f, 100.f, -6.f, 0.5f}, 11), s);
        const std::vector<int> n = {rows, std::max(1, rows - 1), 1};
        std::vector<int32_t> tok, dst;
        for (int count : n)   // same seeded tokens, different positions as the window grows
            for (int i = count - 1; i >= 0; --i) tok.push_back(i);
        C.plan(X, n, tok);
        for (int i = C.E - 1; i >= 0; --i) dst.push_back(i);
        const size_t bytes = (size_t) C.E * X.GH * sizeof(float);
        if (cudaMemcpy(C.ddst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
        std::vector<float> expected((size_t) C.E * X.GH), actual(expected.size());
        C.call(X.L, s);
        if (cudaStreamSynchronize(s) != cudaSuccess ||
            cudaMemcpy(expected.data(), C.dout, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
        const auto hq = C.hq();
        for (bool chain : {true, false}) {
            if (cudaMemsetAsync(C.dout, 0xff, bytes, s) != cudaSuccess) return 1;
            const bool prev = bk::native_grouped_set_dependents(chain);
            C.call(L, s);
            bk::native_grouped_set_dependents(prev);
            if (cudaStreamSynchronize(s) != cudaSuccess ||
                cudaMemcpy(actual.data(), C.dout, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
            if (std::memcmp(expected.data(), actual.data(), bytes)) {
                std::printf("down sectors: mismatch at %d rows, chained=%d, max abs %.3e\n", rows, chain, maxabs(expected, actual));
                return 1;
            }
        }
        for (int g = 0, e = 0; g < C.G; ++g) {
            for (int j = 0; j < n[g]; ++j, ++e) {
                const float* y = actual.data() + (size_t) dst[e] * X.GH;
                auto& first = prior[g][tok[e]];
                if (first.empty()) first.assign(y, y + X.GH);
                else if (std::memcmp(first.data(), y, X.GH * sizeof(float))) {
                    std::printf("down sectors: expert %d token %d changed at %d rows, position %d\n", g, tok[e], rows, j);
                    return 1;
                }
                double density = 0, peak = 0;
                const auto ref = sp_ref(X, g, hq.data() + (size_t) e * X.GF / 32 * 36, density);
                for (double v : ref) peak = std::max(peak, std::fabs(v));
                for (int64_t i = 0; i < X.GH; ++i) {
                    const double d = std::fabs(y[i] - ref[i]);
                    if (!std::isfinite(d) || (peak == 0 && d != 0)) return 1;
                    worst_abs = std::max(worst_abs, d);
                    if (ref[i] != 0) worst_rel = std::max(worst_rel, d / std::fabs(ref[i]));
                    if (peak != 0) worst_scaled = std::max(worst_scaled, d / peak);
                }
            }
        }
        if (rows == 2 || rows == 3) {
            // Replay DOWN alone on the same resident q8_1 rows. Count each expert's weights once per call.
            constexpr int calls = 32, replays = 8;
            const int phase = bk::native_expert_phase();
            bk::native_expert_set_mode(-1, 2);
            auto time_down = [&](const bk::NativeExpertLayout& layout) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                cudaEvent_t start = nullptr, end = nullptr;
                if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
                for (int i = 0; i < calls; ++i) C.call(layout, s);
                float ms = 0;
                bool ok = cudaStreamEndCapture(s, &graph) == cudaSuccess &&
                          cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess &&
                          cudaEventCreate(&start) == cudaSuccess && cudaEventCreate(&end) == cudaSuccess &&
                          cudaGraphLaunch(exec, s) == cudaSuccess && cudaEventRecord(start, s) == cudaSuccess;
                for (int i = 0; ok && i < replays; ++i) ok = cudaGraphLaunch(exec, s) == cudaSuccess;
                ok = ok && cudaEventRecord(end, s) == cudaSuccess && cudaEventSynchronize(end) == cudaSuccess &&
                     cudaEventElapsedTime(&ms, start, end) == cudaSuccess;
                if (start) cudaEventDestroy(start);
                if (end) cudaEventDestroy(end);
                if (exec) cudaGraphExecDestroy(exec);
                if (graph) cudaGraphDestroy(graph);
                if (ok) {
                    const double us = ms * 1000.0 / (calls * replays);
                    std::printf("warm DOWN %d rows, %d experts, %d entries, %s: %.3f us/call, %.1f logical GB/s\n",
                                rows, C.G, C.E, layout.down_sectors ? "sectors" : "row-major", us, C.G * kPlane / (1000.0 * us));
                }
                return ok;
            };
            const bool ok = time_down(X.L) && time_down(L);
            bk::native_expert_set_mode(-1, phase);
            if (!ok) return 1;
        }
    }
    std::printf("down sectors vs row-major max abs 0, relative 0, vs FP64 max abs %.3e, relative (nonzero) %.3e, "
                "relative to row peak %.3e\n", worst_abs, worst_rel, worst_scaled);
    if (worst_scaled > 1e-5) return 1;
    if (!bk::resident_mxfp4(planes, 3, true, valid) ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess || got != original) return 1;
    // An unsupported final scale must signal rejection and survive rollback byte for byte.
    original[kPlane - 17] = 171;
    if (cudaMemset(planes[0] + kPlane - 17, 171, 1) != cudaSuccess ||
        !bk::resident_mxfp4(planes, 1, false, valid) || valid || !bk::resident_mxfp4(planes, 1, true, valid) ||
        cudaMemcpy(got.data(), planes[0], kPlane, cudaMemcpyDeviceToHost) != cudaSuccess || got != original) return 1;
    std::printf("down sectors 768x4096: bitwise equal to row-major at 1, 2, 3, 4, 8, 16 and 32 rows, rollback exact\n");
    return 0;
}

}  // namespace

// colmajor_down against the row-major kernels and an FP64 product of the same q8_1 rows: the full grouped call over
// G = 1, 12, 24, 35 groups of 1..12 entries, sparse, all-zero, dense and mixed tokens, chained (PDL) and plain, eager and
// through a CUDA graph; then the down kernel alone on crafted rows (one active column at 0, 31, the last).
int check_down_colmajor(cudaStream_t s) {
    int failures = 0;
    const int nlist[] = {1, 2, 3, 4, 5, 8, 12};
    // Mistral 5 Nano's latent, a narrow one, and Flash's 1536-wide latent of 7168 inner values
    for (const auto& [GH, GF] : {std::pair<int64_t, int64_t>{768, 4096}, {192, 4096}, {1536, 7168}}) {
        SpExperts X(GH, GF, 8, 8, 21 + (int) GH);
        if (!X.ok) return failures + 1;
        constexpr int kTok = 48;
        const int64_t cap_g = 40, cap_e = 40 * 12;
        SpCall C(GH, GF, cap_g, cap_e, kTok);
        struct Kind { const char* name; std::vector<float> bias; };
        const Kind kinds[] = {{"sparse", {0.9f}}, {"zero", {100.f}}, {"dense", {-6.f}}, {"mixed", {0.9f, 100.f, -6.f, 0.5f}}};
        double worst_abs = 0, worst_rel = 0, worst_ref = 0, dens_sum = 0, kind_abs[4] = {}, kind_max[4] = {};
        int dens_n = 0;
        bool bits_ok = true, zero_ok = true, det_ok = true, hq_ok = true, chain_ok = true, alone_ok = true;
        for (const Kind& k : kinds) {
            const int ki = (int) (&k - kinds);
            C.tokens(sp_tokens(kTok, GH, k.bias, 7), s);
            for (const int G : {1, 12, 24, 35}) {
                std::vector<int> n;
                std::vector<int32_t> tok;
                for (int g = 0; g < G; ++g) n.push_back(nlist[(g + G) % 7]);
                if (G == 1) n = {12};
                for (int g = 0, e = 0; g < G; ++g)
                    for (int i = 0; i < n[g]; ++i, ++e) tok.push_back((e * 7 + g) % kTok);
                C.plan(X, n, tok);
                std::vector<float> ref_out, cm_out[2];
                std::vector<uint8_t> hq_rm, hq_cm;
                for (const bool chain : {true, false}) {
                    const bool prev = bk::native_grouped_set_dependents(chain);
                    if (chain) {
                        C.call(X.L, s);
                        ref_out = C.out();
                        hq_rm = C.hq();
                    }
                    C.call(X.Lc, s);
                    cm_out[chain] = C.out();
                    if (chain) hq_cm = C.hq();
                    C.call(X.Lc, s);   // again: the same bits
                    det_ok = det_ok && C.out() == cm_out[chain];
                    bk::native_grouped_set_dependents(prev);
                }
                chain_ok = chain_ok && std::memcmp(cm_out[0].data(), cm_out[1].data(), cm_out[0].size() * 4) == 0;
                hq_ok = hq_ok && hq_rm == hq_cm;
                const std::vector<float>& got = cm_out[1];
                double scale = 1e-30;
                for (float v : ref_out) scale = std::max(scale, (double) std::fabs(v));
                for (size_t i = 0; i < got.size(); ++i) {
                    const double d = std::fabs((double) got[i] - ref_out[i]);
                    worst_abs = std::max(worst_abs, d);
                    kind_abs[ki] = std::max(kind_abs[ki], d);
                    kind_max[ki] = std::max(kind_max[ki], std::fabs((double) ref_out[i]));
                    worst_rel = std::max(worst_rel, d / scale);
                    if (std::isnan(got[i]) || (k.bias[0] == 100.f && got[i] != 0.0f)) zero_ok = false;
                }
                for (int e = 0; e < std::min(C.E, 6); ++e) {   // FP64 over the rows the kernels read
                    int g = 0;
                    for (int acc = n[0]; acc <= e; acc += n[++g]) {}
                    double dens = 0;
                    const std::vector<double> r = sp_ref(X, g % 8, hq_cm.data() + (size_t) e * GF / 32 * 36, dens);
                    dens_sum += dens, ++dens_n;
                    double sc = 1e-30;
                    for (double v : r) sc = std::max(sc, std::fabs(v));
                    for (int64_t i = 0; i < GH; ++i)
                        worst_ref = std::max(worst_ref, std::fabs(got[(size_t) e * GH + i] - r[i]) / (sc > 1e-20 ? sc : 1.0));
                }
                if (G == 1) {   // an entry alone: the same bits as beside the other eleven
                    std::vector<int32_t> one = {tok[5]};
                    C.plan(X, {1}, one);
                    C.call(X.Lc, s);
                    const std::vector<float> a = C.out();
                    alone_ok = alone_ok && std::memcmp(a.data(), got.data() + 5 * GH, GH * 4) == 0;
                }
            }
        }
        // a CUDA graph of the chained and plain call, replayed: the eager bits
        for (const bool chain : {true, false}) {
            const bool prev = bk::native_grouped_set_dependents(chain);
            std::vector<int> n;
            std::vector<int32_t> tok;
            for (int g = 0; g < 35; ++g) n.push_back(nlist[g % 7]);
            for (int e = 0; e < 35 * 12; ++e) tok.push_back(e % kTok);
            tok.resize(std::accumulate(n.begin(), n.end(), 0));
            C.tokens(sp_tokens(kTok, GH, {0.9f, -1.f}, 9), s);
            C.plan(X, n, tok);
            C.call(X.Lc, s);
            const std::vector<float> eager = C.out();
            cudaMemset(C.dout, 0, (size_t) C.E * GH * 4);
            cudaGraph_t gph;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            C.call(X.Lc, s);
            cudaStreamEndCapture(s, &gph);
            cudaGraphInstantiate(&ge, gph, nullptr, nullptr, 0);
            for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            bits_ok = bits_ok && C.out() == eager;
            cudaGraphExecDestroy(ge), cudaGraphDestroy(gph);
            bk::native_grouped_set_dependents(prev);
        }
        const bool err = cudaGetLastError() != cudaSuccess;
        std::printf("down colmajor %lldx%lld: max abs vs row-major (largest output) by kind: sparse %.2e (%.3g), zero %.2e, "
                    "dense %.2e (%.3g), mixed %.2e (%.3g)\n", (long long) GH, (long long) GF, kind_abs[0], kind_max[0],
                    kind_abs[1], kind_abs[2], kind_max[2], kind_abs[3], kind_max[3]);
        std::printf("down colmajor %lldx%lld: vs row-major max abs %.2e (%.2e of the largest output), vs FP64 %.2e; codes "
                    "nonzero %.1f%%; q8_1 rows %s; all-zero rows %s; reruns %s; chained = plain %s; alone %s; graph %s\n",
                    (long long) GH, (long long) GF, worst_abs, worst_rel, worst_ref, 100.0 * dens_sum / std::max(dens_n, 1),
                    hq_ok ? "equal" : "DIFFER", zero_ok ? "exactly 0" : "NOT ZERO", det_ok ? "bitwise equal" : "DIFFER",
                    chain_ok ? "bitwise" : "DIFFER", alone_ok ? "bitwise equal" : "DIFFER", bits_ok ? "bitwise equal" : "DIFFER");
        if (worst_rel > 1e-5 || worst_ref > 1e-5 || !hq_ok || !zero_ok || !det_ok || !chain_ok || !alone_ok || !bits_ok || err)
            ++failures;

        // the down kernel alone (phase 2) on crafted q8_1 rows and masks: one active column, none, and random codes
        {
            const int ng = (int) (GF / 32);
            const int ne = 12;
            std::vector<int> n = {1, 2, 3, 4, 2};   // 12 entries
            std::vector<int32_t> tok(ne, 0);
            C.plan(X, n, tok);
            std::mt19937 rng(3);
            std::uniform_int_distribution<int> qd(-127, 127);
            std::uniform_real_distribution<float> ud(0.f, 1.f);
            double worst = 0, worst_r = 0;
            bool single_ok = true;
            for (const int col : {0, 31, (int) GF - 1, -1, -2}) {   // -1: no column, -2: random 18% codes
                std::vector<uint8_t> hq((size_t) ne * ng * 36, 0);
                std::vector<uint32_t> mask((size_t) ne * ng, 0);
                for (int e = 0; e < ne; ++e)
                    for (int cg = 0; cg < ng; ++cg) {
                        uint8_t* b = hq.data() + ((size_t) e * ng + cg) * 36;
                        const uint16_t dh = 0x2266;   // ~0.0125
                        std::memcpy(b, &dh, 2);
                        for (int c = 0; c < 32; ++c) {
                            int q = 0;
                            if (col == -2) q = ud(rng) < 0.18f ? qd(rng) : 0;
                            else if (col >= 0 && cg * 32 + c == col) q = (e % 2) ? -127 : 127;
                            b[4 + c] = (uint8_t) (int8_t) q;
                            if (q) mask[(size_t) e * ng + cg] |= 1u << c;
                        }
                    }
                cudaMemcpy((uint8_t*) C.dscr + 3 * C.fa(), hq.data(), hq.size(), cudaMemcpyHostToDevice);
                cudaMemcpy((uint8_t*) C.dscr + 2 * C.fa(), mask.data(), mask.size() * 4, cudaMemcpyHostToDevice);
                bk::native_expert_set_mode(-1, 2);
                C.call(X.L, s);
                const std::vector<float> a = C.out();
                C.call(X.Lc, s);
                const std::vector<float> b = C.out();
                bk::native_expert_set_mode(-1, 0);
                for (int e = 0, g = 0, acc = n[0]; e < ne; ++e) {
                    if (e >= acc) acc += n[++g];
                    double dens = 0;
                    const std::vector<double> r = sp_ref(X, g % 8, hq.data() + (size_t) e * ng * 36, dens);
                    for (int64_t i = 0; i < GH; ++i) {
                        const double gv = b[(size_t) e * GH + i];
                        worst = std::max(worst, std::fabs(gv - a[(size_t) e * GH + i]));
                        worst_r = std::max(worst_r, std::fabs(gv - r[i]));
                        if (col == -1 && gv != 0.0) single_ok = false;
                        if (col >= 0 && gv != (float) r[i]) single_ok = false;   // one product: exact
                    }
                }
            }
            std::printf("down colmajor %lldx%lld alone on crafted rows (one column at 0, 31, %lld; none; random 18%%): max abs "
                        "%.2e vs row-major, %.2e vs FP64; one column and none %s\n", (long long) GH, (long long) GF,
                        (long long) GF - 1, worst, worst_r, single_ok ? "exact" : "NOT EXACT");
            if (worst > 1e-5 || worst_r > 1e-5 || !single_ok || cudaGetLastError() != cudaSuccess) ++failures;
        }
        if (GH == 768) failures += check_down_sectors(X, s);
    }
    return failures;
}

// The column-major sparse W_down against the row-major down kernels at 768 x 4096 (--down-sparse): us a call (the down
// alone, and gate/up + ReLU2 + down) over 64 rotating cold experts, tokens at ~82% ReLU2 zeros, for a decode window's
// shapes: G groups of n entries.
int bench_down_sparse(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NB = 64, NCALL = 16, kTok = 64;
    SpExperts X(GH, GF, NB, 4, 31);
    if (!X.ok) return 1;
    int failures = 0;
    struct Case { const char* name; std::vector<int> n; };
    std::vector<Case> cases = {{"G=15 n=1 (decode)", std::vector<int>(15, 1)},
                               {"G=18 12x1 4x2 2x3", {}},
                               {"G=18 10x1 4x2 2x3 1x4 1x6", {}},
                               {"G=16 n=2", std::vector<int>(16, 2)},
                               {"G=16 n=4", std::vector<int>(16, 4)}};
    for (int i = 0; i < 18; ++i) cases[1].n.push_back(i < 12 ? 1 : (i < 16 ? 2 : 3));
    for (int i = 0; i < 18; ++i) cases[2].n.push_back(i < 10 ? 1 : (i < 14 ? 2 : (i < 16 ? 3 : (i < 17 ? 4 : 6))));
    const int64_t cap_g = 24, cap_e = 96;
    SpCall C(GH, GF, cap_g * NCALL, cap_e, kTok);
    C.tokens(sp_tokens(kTok, GH, {0.9f}, 5), s);
    std::printf("gateless mxfp4 768x4096 W_down, row-major vs column-major sparse, us a call (cold experts; codes nonzero: "
                "measured over the call's entries)\n"
                "  case                          | nonzero | down: row-major  sparse  speedup | all: row-major  sparse  speedup\n");
    for (const Case& c : cases) {
        const int G = (int) c.n.size();
        std::vector<int32_t> tok;
        for (int g = 0, e = 0; g < G; ++g)
            for (int i = 0; i < c.n[g]; ++i, ++e) tok.push_back((e * 5 + g) % kTok);
        // NCALL plans, each on its own G experts (rm table at [i * G], cm at cap_g * NCALL + i * G)
        std::vector<unsigned long long> p((size_t) 2 * cap_g * NCALL, 0);
        for (int i = 0; i < NCALL; ++i)
            for (int g = 0; g < G; ++g) {
                p[(size_t) i * G + g] = X.rm[(i * G + g) % NB];
                p[(size_t) cap_g * NCALL + i * G + g] = X.cm[(i * G + g) % NB];
            }
        C.plan(X, c.n, tok);
        cudaMemcpy(C.dptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice);
        auto call = [&](const bk::NativeExpertLayout& L, int i) {
            bk::native_expert_grouped(L, C.dptr + (L.colmajor_down ? cap_g * NCALL : 0) + (size_t) i * G, C.dstart, C.dn,
                                      C.ddst, C.dtok, G, cap_e, C.dxq, C.dscr, C.dout, s);
        };
        auto timed = [&](const bk::NativeExpertLayout& L, int phase) {
            call(L, 0);   // the q8_1 rows and masks the down-only calls read
            cudaStreamSynchronize(s);
            bk::native_expert_set_mode(-1, phase);
            cudaGraph_t g;
            cudaGraphExec_t ge;
            cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            for (int i = 0; i < NCALL; ++i) call(L, i);
            cudaStreamEndCapture(s, &g);
            cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0);
            cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            std::vector<double> ts;
            for (int rep = 0; rep < 9; ++rep) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                cudaEventRecord(e0, s);
                for (int k = 0; k < 3; ++k) cudaGraphLaunch(ge, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                ts.push_back(ms * 1000.0 / (3 * NCALL));
                cudaEventDestroy(e0), cudaEventDestroy(e1);
            }
            cudaGraphExecDestroy(ge), cudaGraphDestroy(g);
            bk::native_expert_set_mode(-1, 0);
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        const double d_rm = timed(X.L, 2), d_cm = timed(X.Lc, 2), a_rm = timed(X.L, 0), a_cm = timed(X.Lc, 0);
        call(X.L, 0);
        const std::vector<float> o_rm = C.out();
        const std::vector<uint8_t> hq = C.hq();
        call(X.Lc, 0);
        const std::vector<float> o_cm = C.out();
        size_t nz = 0;
        for (int e = 0; e < C.E; ++e)
            for (int64_t i = 0; i < GF; ++i) nz += hq[((size_t) e * GF / 32 + i / 32) * 36 + 4 + i % 32] != 0;
        double scale = 1e-30, worst = 0;
        for (size_t i = 0; i < o_rm.size(); ++i) {
            scale = std::max(scale, (double) std::fabs(o_rm[i]));
            worst = std::max(worst, (double) std::fabs(o_rm[i] - o_cm[i]));
        }
        const bool ok = worst / scale <= 1e-5 && cudaGetLastError() == cudaSuccess;
        if (!ok) ++failures;
        std::printf("  %-29s | %6.1f%% | %8.1f %8.1f %6.2fx | %8.1f %8.1f %6.2fx%s\n", c.name, 100.0 * nz / ((double) C.E * GF),
                    d_rm, d_cm, d_rm / d_cm, a_rm, a_cm, a_rm / a_cm, ok ? "" : "  OUTPUTS DIFFER");
    }
    return failures;
}
}  // namespace native_expert_parity_test
