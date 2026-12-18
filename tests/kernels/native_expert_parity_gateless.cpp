// tests/kernels/native_expert_parity_gateless.cpp - a gateless squared-ReLU expert (no gate rows: h = relu(c tanh(u /
// c))^2) in MXFP4 at a 768-wide latent and 4,096 inner values, three ways: the float reference over ggml's dequantized
// rows, the CPU tier (native_fmt_gateless) and the GPU's grouped kernel (native_expert_gateless). Each differs from the
// reference by its activation rounding only; each token's rows are the same bits alone and beside the others.
#include "native_expert_parity.hpp"

namespace native_expert_parity_test {

// The grouped kernel on many groups, as a window has them: 12 experts with weights of their own, ten of them a token's,
// for 1 to 64 tokens. Each plan runs on the kernels the build picks and on the generic ones, which must give the same
// bits, and is compared with the CPU tier, which differs by activation rounding only.
static int check_gateless_groups(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NE = 12, K = 10;
    constexpr float cap = 16.f;
    const int t39 = GGML_TYPE_MXFP4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("gateless groups: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    const size_t stride = (L.bytes + 255) / 256 * 256;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 0.05f), xd(0.f, 8.f);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<std::vector<uint8_t>> blobs(NE, std::vector<uint8_t>(f.bytes));
    std::vector<float> row((size_t) std::max(GH, GF));
    uint8_t* dblob = nullptr;
    cudaMalloc((void**) &dblob, stride * NE);
    for (int b = 0; b < NE; ++b) {
        for (int64_t r = 0; r < GF; ++r) {
            for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blobs[b].data() + r * f.up_row, GH);
        }
        for (int64_t r = 0; r < GH; ++r) {
            for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
            tf->from_float_ref(row.data(), blobs[b].data() + f.down_off + r * f.d_row, GF);
        }
        cudaMemcpy(dblob + stride * b, blobs[b].data(), blobs[b].size(), cudaMemcpyHostToDevice);
    }
    int failures = 0;
    for (int n : {1, 8, 16, 32, 64}) {
        const int pairs = n * K;
        std::vector<float> x((size_t) n * GH);
        for (auto& v : x) v = xd(rng);
        std::vector<std::vector<int>> by(NE);   // an expert's pairs, token * K + slot
        for (int t = 0; t < n; ++t) {
            int perm[NE];
            for (int i = 0; i < NE; ++i) perm[i] = i;
            for (int k = 0; k < K; ++k) {
                std::swap(perm[k], perm[k + (int) (rng() % (uint32_t) (NE - k))]);
                by[perm[k]].push_back(t * K + k);
            }
        }
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start{0}, dst, tok;
        std::vector<int> expert;
        for (int e = 0; e < NE; ++e) {
            if (by[e].empty()) continue;
            ptr.push_back((unsigned long long) (dblob + stride * e));
            expert.push_back(e);
            for (int p : by[e]) {
                tok.push_back(p / K);
                dst.push_back(p);
            }
            start.push_back((int32_t) tok.size());
        }
        const int32_t ng = (int32_t) ptr.size();
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) n * GH / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(L, pairs));
        cudaMalloc((void**) &dout, (size_t) pairs * GH * 4);
        cudaMalloc((void**) &dptr, NE * 8);
        cudaMalloc((void**) &dstart, (NE + 1) * 4);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, pairs * 4);
        cudaMalloc((void**) &dtok, pairs * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
        basalt::kernels::quantize_q8_1_rows((const float*) dx, n, GH, dxq, s);
        const auto run = [&] {
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, NE, pairs, dxq, dscr, dout, s);
        };
        std::vector<float> got((size_t) pairs * GH), gen(got.size());
        run();
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        basalt::kernels::iq_set_old_kernels(true);
        run();
        cudaStreamSynchronize(s);
        basalt::kernels::iq_set_old_kernels(false);
        cudaMemcpy(gen.data(), dout, gen.size() * 4, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(got.data(), gen.data(), got.size() * 4) == 0;
        // the CPU tier, an expert's tokens together
        std::vector<float> ref(got.size());
        for (size_t g = 0; g < expert.size(); ++g) {
            const std::vector<int>& ps = by[expert[g]];
            for (size_t c0 = 0; c0 < ps.size(); c0 += 8) {
                const int nt = (int) std::min<size_t>(8, ps.size() - c0);
                std::vector<std::vector<uint8_t>> act(nt, std::vector<uint8_t>(cpu::kNativeActBytes)),
                    hq(nt, std::vector<uint8_t>(cpu::kNativeHBytes));
                std::vector<std::vector<float>> ff(nt, std::vector<float>(GF));
                std::vector<const void*> a(nt), h(nt);
                std::vector<float*> fp(nt), op(nt);
                for (int k = 0; k < nt; ++k) {
                    const int p = ps[c0 + k];
                    cpu::native_quant_act(f, x.data() + (size_t) (p / K) * GH, act[k].data());
                    a[k] = act[k].data();
                    fp[k] = ff[k].data();
                    op[k] = ref.data() + (size_t) p * GH;
                }
                cpu::native_gu_rows(f, blobs[expert[g]].data(), a.data(), nt, fp.data(), 0, (int) GF);
                for (int k = 0; k < nt; ++k) {
                    cpu::native_quant_h(f, ff[k].data(), hq[k].data());
                    h[k] = hq[k].data();
                }
                cpu::native_down_rows(f, blobs[expert[g]].data(), h.data(), nt, op.data(), 0, (int) GH);
            }
        }
        const double r = rel(got, ref);
        // the plain CPU reference: ggml's dequantized rows and doubles throughout, on the float activations (so it differs from the
        // kernels by their activation rounding only)
        std::vector<double> ref64(got.size());
        {
            std::vector<float> U((size_t) GF * GH), D((size_t) GH * GF);
            std::vector<double> h((size_t) GF);
            for (int e : expert) {
                for (int64_t q = 0; q < GF; ++q) tf->to_float(blobs[e].data() + q * f.up_row, U.data() + q * GH, GH);
                for (int64_t q = 0; q < GH; ++q) tf->to_float(blobs[e].data() + f.down_off + q * f.d_row, D.data() + q * GF, GF);
                for (int p : by[e]) {
                    const float* xt = x.data() + (size_t) (p / K) * GH;
                    for (int64_t q = 0; q < GF; ++q) {
                        double u = 0;
                        for (int64_t i = 0; i < GH; ++i) u += (double) U[q * GH + i] * xt[i];
                        const double v = std::max((double) cap * std::tanh(u / cap), 0.0);
                        h[q] = v * v;
                    }
                    for (int64_t q = 0; q < GH; ++q) {
                        double o = 0;
                        for (int64_t i = 0; i < GF; ++i) o += (double) D[q * GF + i] * h[i];
                        ref64[(size_t) p * GH + q] = o;
                    }
                }
            }
        }
        double abs64 = 0, sum_d = 0, sum_r = 0, mag64 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - ref64[i]);
            abs64 = std::max(abs64, d);
            mag64 = std::max(mag64, std::fabs(ref64[i]));
            sum_d += d;
            sum_r += std::fabs(ref64[i]);
        }
        const double r64 = sum_d / (sum_r + 1e-30);
        // microbench: the plan on the generic kernels (G) and on the build's (N), in the order G N N G
        float us[4];
        for (int i = 0; i < 4; ++i) {
            basalt::kernels::iq_set_old_kernels(i == 0 || i == 3);
            for (int w = 0; w < 3; ++w) run();
            cudaStreamSynchronize(s);
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0);
            cudaEventCreate(&t1);
            cudaEventRecord(t0, s);
            for (int w = 0; w < 20; ++w) run();
            cudaEventRecord(t1, s);
            cudaEventSynchronize(t1);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            us[i] = ms * 1e3f / 20;
            cudaEventDestroy(t0);
            cudaEventDestroy(t1);
        }
        basalt::kernels::iq_set_old_kernels(false);
        const float g_us = (us[0] + us[3]) / 2, n_us = (us[1] + us[2]) / 2;
        std::printf("gateless mxfp4 groups, %2d tokens (%2d groups, %3d entries): %s the generic kernels, rel %.2e vs the CPU tier;"
                    " bench G N N G %.1f %.1f %.1f %.1f us, %+.1f%% (%.0f GB/s)\n",
                    n, (int) ng, pairs, same ? "bitwise equal to" : "MISMATCH against", r, us[0], us[1], us[2], us[3],
                    100.0 * (n_us / g_us - 1.0), ng * (double) L.bytes / n_us / 1e3);
        std::printf("    max abs / rel (rel = sum |diff| / sum |reference|): vs the generic kernels %.2e / %.2e; vs the CPU tier %.2e / %.2e;"
                    " vs the double CPU reference %.2e / %.2e (max abs over the largest value %.2e)\n",
                    maxabs(got, gen), rel(got, gen), maxabs(got, ref), r, abs64, r64, abs64 / (mag64 + 1e-30));
        if (!same || r > 2e-2 || r64 > 2e-2 || cudaGetLastError() != cudaSuccess) ++failures;
        for (void* q : {dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok}) cudaFree(q);
    }
    // The same token at other places and in other widths: one expert's group of W entries holds a probe token (the first row of
    // xp) at the places `probes` and other tokens elsewhere. The probe's rows must be the bits it has alone, on the build's kernels
    // and on the generic ones, wherever it sits and however wide the group is (the staged kernel works a group in tiles of entries,
    // so the edges of a tile and a tile that is not full are where a token's rows could change). A token twice in a group too.
    {
        constexpr int MAXW = 64;
        std::vector<float> xp((size_t) (MAXW + 1) * GH);
        for (auto& v : xp) v = xd(rng);
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dx, xp.size() * 4);
        cudaMalloc(&dxq, (size_t) (MAXW + 1) * GH / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(L, MAXW));
        cudaMalloc((void**) &dout, (size_t) MAXW * GH * 4);
        cudaMalloc((void**) &dptr, 8);
        cudaMalloc((void**) &dstart, 8);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, MAXW * 4);
        cudaMalloc((void**) &dtok, MAXW * 4);
        cudaMemcpy(dx, xp.data(), xp.size() * 4, cudaMemcpyHostToDevice);
        basalt::kernels::quantize_q8_1_rows((const float*) dx, MAXW + 1, GH, dxq, s);
        const unsigned long long p0 = (unsigned long long) (dblob + stride * 3);
        const int32_t one = 1;
        cudaMemcpy(dptr, &p0, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice);
        const auto run = [&](int W, const std::vector<int>& probes, bool generic, std::vector<float>& out) {
            std::vector<int32_t> tk(W), ds(W);
            for (int i = 0; i < W; ++i) {
                tk[i] = 1 + i;
                ds[i] = i;
            }
            for (int p : probes) tk[p] = 0;
            const int32_t st[2] = {0, W};
            cudaMemcpy(dstart, st, 8, cudaMemcpyHostToDevice);
            cudaMemcpy(dtok, tk.data(), W * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddst, ds.data(), W * 4, cudaMemcpyHostToDevice);
            basalt::kernels::iq_set_old_kernels(generic);
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, W, dxq, dscr, dout, s);
            cudaStreamSynchronize(s);
            basalt::kernels::iq_set_old_kernels(false);
            out.resize((size_t) W * GH);
            cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost);
        };
        std::vector<float> alone, o;
        run(1, {0}, false, alone);
        alone.resize((size_t) GH);
        int rows = 0, bad = 0, groups = 0;
        double worst = 0;
        for (int W : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64}) {
            std::vector<std::vector<int>> sets;
            for (int p : {0, 1, W / 2, W - 1}) {   // the first, second, middle and last place
                bool seen = p >= W;
                for (const auto& v : sets) seen = seen || v[0] == p;
                if (!seen) sets.push_back({p});
            }
            if (W >= 2) sets.push_back({0, W - 1});   // the same token twice in the group
            for (const auto& pr : sets) {
                for (bool generic : {false, true}) {
                    run(W, pr, generic, o);
                    ++groups;
                    for (int p : pr) {
                        ++rows;
                        if (std::memcmp(o.data() + (size_t) p * GH, alone.data(), GH * 4) == 0) continue;
                        ++bad;
                        for (int64_t i = 0; i < GH; ++i) worst = std::max(worst, std::fabs((double) o[(size_t) p * GH + i] - alone[i]));
                    }
                }
            }
        }
        std::printf("gateless mxfp4 same token at other places and widths: %d of %d probe rows (%d groups of 1 to %d entries, on the build's and the generic"
                    " kernels) are not the bits it has alone, max abs difference %.2e: %s\n",
                    bad, rows, groups, MAXW, worst, bad ? "MISMATCH" : "bitwise equal");
        if (bad || cudaGetLastError() != cudaSuccess) ++failures;
        for (void* q : {dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok}) cudaFree(q);
    }
    cudaFree(dblob);
    return failures;
}

// A decode's shape: the tokens' ten experts drawn from a pool of 360, so a window of 64 tokens has about 300 groups of 2.1
// entries on average (the groups check above has 12 groups of about 53). Every group has its own copy of the weights, so the
// weights are read from memory as in a model. The build's kernels against the generic ones, bit for bit, and the plan's time.
static int check_gateless_spread(cudaStream_t s) {
    constexpr int64_t GH = 768, GF = 4096;
    constexpr int NP = 360, K = 10;
    constexpr float cap = 16.f;
    const int t39 = GGML_TYPE_MXFP4;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(t39, t39, GH, GF, f, err)) {
        std::printf("gateless spread: %s\n", err.c_str());
        return 1;
    }
    cpu::native_fmt_gateless(f, cap);
    auto L = basalt::kernels::native_expert_layout(t39, t39, GH, GF);
    basalt::kernels::native_expert_gateless(L, cap);
    const size_t stride = (L.bytes + 255) / 256 * 256;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 0.05f), xd(0.f, 8.f);
    const auto* tf = ggml_get_type_traits((ggml_type) t39);
    std::vector<uint8_t> blob(f.bytes);
    std::vector<float> row((size_t) std::max(GH, GF));
    for (int64_t r = 0; r < GF; ++r) {
        for (int64_t i = 0; i < GH; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + r * f.up_row, GH);
    }
    for (int64_t r = 0; r < GH; ++r) {
        for (int64_t i = 0; i < GF; ++i) row[i] = nd(rng);
        tf->from_float_ref(row.data(), blob.data() + f.down_off + r * f.d_row, GF);
    }
    uint8_t* dblob = nullptr;
    if (cudaMalloc((void**) &dblob, stride * NP) != cudaSuccess) {
        std::printf("gateless spread: no room for %d experts\n", NP);
        (void) cudaGetLastError();
        return 0;
    }
    for (int b = 0; b < NP; ++b) cudaMemcpy(dblob + stride * b, blob.data(), blob.size(), cudaMemcpyHostToDevice);
    int failures = 0;
    for (int n : {1, 2, 4, 8, 16, 32, 64}) {
        const int pairs = n * K;
        std::vector<float> x((size_t) n * GH);
        for (auto& v : x) v = xd(rng);
        std::vector<std::vector<int>> by(NP);
        for (int t = 0; t < n; ++t) {
            std::vector<int> perm(NP);
            for (int i = 0; i < NP; ++i) perm[i] = i;
            for (int k = 0; k < K; ++k) {
                std::swap(perm[k], perm[k + (int) (rng() % (uint32_t) (NP - k))]);
                by[perm[k]].push_back(t * K + k);
            }
        }
        std::vector<unsigned long long> ptr;
        std::vector<int32_t> start{0}, dst, tok;
        for (int e = 0; e < NP; ++e) {
            if (by[e].empty()) continue;
            ptr.push_back((unsigned long long) (dblob + stride * e));
            for (int p : by[e]) {
                tok.push_back(p / K);
                dst.push_back(p);
            }
            start.push_back((int32_t) tok.size());
        }
        const int32_t ng = (int32_t) ptr.size();
        void *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) n * GH / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(L, pairs));
        cudaMalloc((void**) &dout, (size_t) pairs * GH * 4);
        cudaMalloc((void**) &dptr, NP * 8);
        cudaMalloc((void**) &dstart, (NP + 1) * 4);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, pairs * 4);
        cudaMalloc((void**) &dtok, pairs * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
        basalt::kernels::quantize_q8_1_rows((const float*) dx, n, GH, dxq, s);
        const auto run = [&] {
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, ng, pairs, dxq, dscr, dout, s);
        };
        std::vector<float> got((size_t) pairs * GH), gen(got.size());
        run();
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
        basalt::kernels::iq_set_old_kernels(true);
        run();
        cudaStreamSynchronize(s);
        basalt::kernels::iq_set_old_kernels(false);
        cudaMemcpy(gen.data(), dout, gen.size() * 4, cudaMemcpyDeviceToHost);
        const bool same = std::memcmp(got.data(), gen.data(), got.size() * 4) == 0;
        float us[4];
        for (int i = 0; i < 4; ++i) {
            basalt::kernels::iq_set_old_kernels(i == 0 || i == 3);
            for (int w = 0; w < 3; ++w) run();
            cudaStreamSynchronize(s);
            cudaEvent_t t0, t1;
            cudaEventCreate(&t0);
            cudaEventCreate(&t1);
            cudaEventRecord(t0, s);
            for (int w = 0; w < 20; ++w) run();
            cudaEventRecord(t1, s);
            cudaEventSynchronize(t1);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            us[i] = ms * 1e3f / 20;
            cudaEventDestroy(t0);
            cudaEventDestroy(t1);
        }
        basalt::kernels::iq_set_old_kernels(false);
        const float g_us = (us[0] + us[3]) / 2, n_us = (us[1] + us[2]) / 2;
        std::printf("gateless mxfp4 spread, %2d tokens (%3d groups, %3d entries, %.1f a group): %s the generic kernels;"
                    " bench G N N G %.1f %.1f %.1f %.1f us, %+.1f%% (%.0f GB/s)\n",
                    n, (int) ng, pairs, (double) pairs / ng, same ? "bitwise equal to" : "MISMATCH against", us[0], us[1],
                    us[2], us[3], 100.0 * (n_us / g_us - 1.0), ng * (double) L.bytes / n_us / 1e3);
        if (!same || cudaGetLastError() != cudaSuccess) ++failures;
        for (void* q : {dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok}) cudaFree(q);
    }
    cudaFree(dblob);
    return failures;
}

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
        void *dblob, *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dblob, blob.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NT * GH / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(NT, GF));
        cudaMalloc((void**) &dout, (size_t) NT * GH * 4);
        cudaMalloc((void**) &dptr, 8);
        cudaMalloc((void**) &dstart, 8);
        cudaMalloc((void**) &dn, 4);
        cudaMalloc((void**) &ddst, NT * 4);
        cudaMalloc((void**) &dtok, NT * 4);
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
        const double r = rel(got_g, ref);
        std::printf("gateless mxfp4 gpu: rel %.2e vs float, %.2e vs the CPU; a token alone: %s\n", r, rel(got_g, got_c),
                    same ? "bitwise equal" : "MISMATCH");
        if (r > 2e-2 || !same || cudaGetLastError() != cudaSuccess) ++failures;
        // microbench: one window token through the expert
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i)
            basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, 1, dxq, dscr, dout, s);
        cudaStreamSynchronize(s);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        std::printf("bench gateless mxfp4 expert 768x4096, one token: %.1f us (%.0f GB/s)\n", us, blob.size() / us / 1e3);
        for (void* q : {dblob, dx, dxq, dscr, (void*) dout, (void*) dptr, (void*) dstart, (void*) dn, (void*) ddst, (void*) dtok})
            cudaFree(q);
    }
    // the groups on the dependent launches (the build's default where the device takes them) and on the plain ones
    for (const bool dep : {true, false}) {
        const bool prev = basalt::kernels::native_grouped_set_dependents(dep);
        std::printf("gateless mxfp4 groups, dependent launches %s\n", dep ? "on" : "off");
        failures += check_gateless_groups(s);
        failures += check_gateless_spread(s);
        basalt::kernels::native_grouped_set_dependents(prev);
    }
    return failures;
}

}  // namespace native_expert_parity_test
