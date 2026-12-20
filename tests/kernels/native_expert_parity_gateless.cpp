// tests/kernels/native_expert_parity_gateless.cpp - a gateless squared-ReLU expert (no gate rows: h = relu(c tanh(u /
// c))^2) in MXFP4 at a 768-wide latent and 4,096 inner values, three ways: the float reference over ggml's dequantized
// rows, the CPU tier (native_fmt_gateless) and the GPU's grouped kernel (native_expert_gateless). Each differs from the
// reference by its activation rounding only; each token's rows are the same bits alone and beside the others.
#include "native_expert_parity.hpp"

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
        cpu::native_gu_rows(f, blob.data(), a, NT, fp, 0, (int) GF);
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
        constexpr int cap = 16;   // covers both group (8) and the 1..13-entry overlap comparison below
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
        // the gate/up kernel that overlaps a warp's two row pairs against the one it replaced: the same bits at every entry count (one entry,
        // up to four and more each have their own sums), and each entry the CPU tier's row to rounding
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
                for (const bool overlap : {true, false}) {
                    const bool prev = basalt::kernels::native_grouped_set_gu_overlap(overlap);
                    basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, n, dxq, dscr, dout, s);
                    cudaStreamSynchronize(s);
                    basalt::kernels::native_grouped_set_gu_overlap(prev);
                    cudaMemcpy((overlap ? on : off).data(), dout, (size_t) n * GH * 4, cudaMemcpyDeviceToHost);
                }
                eq = eq && std::memcmp(on.data(), off.data(), (size_t) n * GH * 4) == 0;
                std::vector<float> got(on.begin(), on.begin() + (size_t) n * GH), want((size_t) n * GH);
                for (int k = 0; k < n; ++k) std::copy_n(got_c.begin() + (size_t) ent[k] * GH, GH, want.begin() + (size_t) k * GH);
                worst = std::max(worst, rel(got, want));
                for (size_t i = 0; i < got.size(); ++i) worst_abs = std::max(worst_abs, (double) std::fabs(got[i] - want[i]));
            }
            std::printf("gateless mxfp4 gpu: the overlapping gate/up kernel vs the one it replaced at 1..13 entries: %s; worst vs the CPU: %.2e relative, %.2e absolute\n",
                        eq ? "bitwise equal" : "MISMATCH", worst, worst_abs);
            if (!eq || worst > 2e-2 || cudaGetLastError() != cudaSuccess) ++failures;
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

}  // namespace native_expert_parity_test
