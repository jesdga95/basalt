#include "native_expert_parity.hpp"

#include <fstream>
#include <sstream>
#include <random>

namespace native_expert_parity_test {

// The three ways and the dequantizers for one expert blob; returns the number of failed checks.
int check_blob(const cpu::NativeFmt& f, const std::vector<uint8_t>& blob, int seed, const std::string& label,
               cudaStream_t s) {
    int failures = 0;
    const int64_t H = f.n_embd, FF = f.n_ff;   // the layer's own shape, not the file's default
    const float limit = f.swiglu_limit;

    // (a) the float reference
    float scales[4] = {1.f, 1.f, 1.f, 0.f};
    if (f.gu_type == GGML_TYPE_NVFP4 || f.d_type == GGML_TYPE_NVFP4) {
        if (f.tail != sizeof(scales)) return 1;
        std::memcpy(scales, blob.data() + blob.size() - sizeof(scales), sizeof(scales));
        if (f.gu_type != GGML_TYPE_NVFP4) scales[0] = scales[1] = 1.f;
        if (f.d_type != GGML_TYPE_NVFP4) scales[2] = 1.f;
    }
    const auto* tg = ggml_get_type_traits((ggml_type) f.gu_type);
    const auto* td = ggml_get_type_traits((ggml_type) f.d_type);
    std::vector<float> G((size_t) FF * H), U((size_t) FF * H), D((size_t) H * FF);
    for (int64_t r = 0; r < FF; ++r) {
        tg->to_float(blob.data() + r * f.gu_row, G.data() + r * H, H);
        tg->to_float(blob.data() + f.up_off + r * f.gu_row, U.data() + r * H, H);
    }
    for (int64_t r = 0; r < H; ++r) td->to_float(blob.data() + f.down_off + r * f.d_row, D.data() + r * FF, FF);
    std::mt19937 rng(11 + seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    if (limit > 0.f) {   // scale x so the limit bites: token 0's median |gate| lands on it
        std::vector<double> gmag((size_t) FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0.0;
            for (int64_t i = 0; i < H; ++i) g += (double) G[(size_t) r * H + i] * x[i];
            gmag[(size_t) r] = std::fabs(g);
        }
        std::nth_element(gmag.begin(), gmag.begin() + FF / 2, gmag.end());
        const double med = gmag[(size_t) (FF / 2)];
        if (med > 0.0) {
            const double k = (double) limit / med;
            for (auto& v : x) v = (float) ((double) v * k);
        }
    }
    // Two references when a limit is in play: the clamped one (what both paths must produce) and the same expert
    // without the clamp. Only comparing to the clamped one leaves "clamped a different way" and "never clamped"
    // looking alike, because a layer whose gates straddle the limit doubles its output range either way.
    std::vector<float> ref((size_t) NT * H), ref0((size_t) NT * H), got_c((size_t) NT * H), got_g((size_t) NT * H);
    for (int k = 0; k < NT; ++k) {
        std::vector<float> h(FF), h0(FF);
        for (int64_t r = 0; r < FF; ++r) {
            double g = 0, u = 0;
            for (int64_t i = 0; i < H; ++i) { g += (double) G[r * H + i] * x[k * H + i]; u += (double) U[r * H + i] * x[k * H + i]; }
            g *= scales[0];
            u *= scales[1];
            h0[r] = (float) (g / (1.0 + std::exp(-g)) * u);
            if (limit > 0.f) {   // native_expert_grouped_clamped: gate capped above, up clamped to +-limit
                g = (std::min)(g, (double) limit);
                u = std::clamp(u, (double) -limit, (double) limit);
            }
            h[r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        for (int64_t r = 0; r < H; ++r) {
            double o = 0, o0 = 0;
            for (int64_t i = 0; i < FF; ++i) {
                o += (double) D[r * FF + i] * h[i];
                o0 += (double) D[r * FF + i] * h0[i];
            }
            ref[k * H + r] = (float) (o * scales[2]);
            ref0[k * H + r] = (float) (o0 * scales[2]);
        }
    }
    // (b) the CPU
    {
        std::vector<std::vector<uint8_t>> act(NT, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq(NT, std::vector<uint8_t>(cpu::kNativeHBytes));
        std::vector<std::vector<float>> ff(NT, std::vector<float>(FF));
        const void* a[NT];
        float* ffp[NT];
        const void* hp[NT];
        float* op[NT];
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_act(f, x.data() + k * H, act[k].data());
            a[k] = act[k].data();
            ffp[k] = ff[k].data();
        }
        cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
        // either multi-token kernel: IQ4_XS has an AVX-2 one and no AVX-512 one, so the gate cannot be
        // iq512_supported alone - that would leave the format untested on every CPU.
        if (cpu::iq512_supported(f.gu_type) || cpu::iq256_supported(f.gu_type)) {
            // ggml's own vec_dot, same Q8_K activations: the reference for both multi-token kernels
            // (float-order differences only)
            const auto* tc = ggml_get_type_traits_cpu((ggml_type) f.gu_type);
            std::vector<float> gref((size_t) NT * FF);
            for (int k = 0; k < NT; ++k)
                for (int64_t r = 0; r < FF; ++r)
                    tc->vec_dot((int) H, &gref[k * FF + r], 0, blob.data() + r * f.gu_row, 0, a[k], 0, 1);
            double usg = 0.0;
            {   // ggml single-token throughput, the weights cache-resident (compute bound)
                const int it = 50;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i)
                    for (int64_t r = 0; r < FF; ++r) {
                        float gg, uu;
                        tc->vec_dot((int) H, &gg, 0, blob.data() + r * f.gu_row, 0, a[0], 0, 1);
                        tc->vec_dot((int) H, &uu, 0, blob.data() + f.up_off + r * f.gu_row, 0, a[0], 0, 1);
                    }
                auto t1 = std::chrono::steady_clock::now();
                usg = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
            }
            // one multi-token kernel: parity against ggml's vec_dot, then one-token and NT-token throughput
            auto check = [&](const char* tag, bool is512) {
                std::vector<float> g((size_t) NT * FF);
                float* gp[NT];
                for (int k = 0; k < NT; ++k) gp[k] = g.data() + k * FF;
                (is512 ? cpu::iq512_rows : cpu::iq256_rows)(f.gu_type, blob.data(), f.gu_row, (int) H, a, NT, gp, 0, (int) FF);
                const double rg = rel(g, gref);
                std::printf("          %s %s gate rows vs ggml vec_dot: rel %.2e\n",
                            ggml_type_name((ggml_type) f.gu_type), tag, rg);
                if (rg > 1e-5) {   // ggml's own vec_dot is the reference: above 1e-5 it is a real mismatch,
                    std::printf("          %s %s gate rows MISMATCH (rel %.2e > 1e-5)\n",
                                ggml_type_name((ggml_type) f.gu_type), tag, rg);   // not rounding
                    ++failures;
                }
                // The throughput timing runs the plain-SwiGLU kernels; they must write a scratch of their own, not
                // ffp: ffp holds native_gu_rows' clamped output when the layer is limited, and overwriting it there
                // would measure the unclamped expert as the CPU path.
                std::vector<std::vector<float>> bench(NT, std::vector<float>(FF));
                std::vector<float*> bp(NT);
                for (int k = 0; k < NT; ++k) bp[k] = bench[k].data();
                const int it = 50;
                const auto gu = is512 ? cpu::iq512_gu_rows : cpu::iq256_gu_rows;
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) gu(f.gu_type, blob.data(), f.gu_row, f.up_off, (int) H, a, 1, bp.data(), 0, (int) FF);
                auto t1 = std::chrono::steady_clock::now();
                for (int i = 0; i < it; ++i) gu(f.gu_type, blob.data(), f.gu_row, f.up_off, (int) H, a, NT, bp.data(), 0, (int) FF);
                auto t2 = std::chrono::steady_clock::now();
                const double us1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
                const double usn = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
                std::printf("          gate+up one token one thread: %s %.0f us (%.2f GB/s), ggml %.0f us (%.2f GB/s)\n",
                            tag, us1, 2.0 * f.up_off / us1 / 1e3, usg, 2.0 * f.up_off / usg / 1e3);
                std::printf("          gate+up %d tokens one thread: %s %.0f us vs ggml %d x %.0f us\n", NT, tag, usn, NT, usg);
            };
            // guarded: the binary runs on AVX-2 CPUs too, and IQ4_XS has no AVX-512 kernel (an empty switch)
            if (cpu::cpu_avx512_ok() && cpu::iq512_supported(f.gu_type)) check("avx512", true);
            if (cpu::cpu_avx2_ok() && cpu::iq256_supported(f.gu_type)) check("avx2", false);   // no AVX2: ggml-cpu only
        }
        for (int k = 0; k < NT; ++k) {
            cpu::native_quant_h(f, ff[k].data(), hq[k].data());
            hp[k] = hq[k].data();
            op[k] = got_c.data() + k * H;
        }
        cpu::native_down_rows(f, blob.data(), hp, NT, op, 0, (int) H);
        {   // a token's rows must not depend on how many tokens share the call - each token alone (nt = 1)
            // against its row of the NT-token call above, bit for bit, gate/up and down
            size_t gu_diff = 0, dn_diff = 0;
            std::vector<float> one_ff(FF), one_out(H);
            // the NT-token gate/up rows again: the throughput loops above overwrote ff with other kernels' rows
            for (int k = 0; k < NT; ++k) ffp[k] = ff[k].data();
            cpu::native_gu_rows(f, blob.data(), a, NT, ffp, 0, (int) FF);
            for (int k = 0; k < NT; ++k) {
                const void* a1[1] = {a[k]};
                float* f1[1] = {one_ff.data()};
                cpu::native_gu_rows(f, blob.data(), a1, 1, f1, 0, (int) FF);
                for (int64_t r = 0; r < FF; ++r) gu_diff += std::memcmp(&one_ff[r], &ff[k][r], 4) != 0;
                const void* h1[1] = {hp[k]};
                float* o1[1] = {one_out.data()};
                cpu::native_down_rows(f, blob.data(), h1, 1, o1, 0, (int) H);
                for (int64_t r = 0; r < H; ++r) dn_diff += std::memcmp(&one_out[r], &got_c[k * H + r], 4) != 0;
            }
            std::printf("          width invariance (1 vs %d tokens): gate/up %zu, down %zu rows differ\n", NT,
                        gu_diff, dn_diff);
            if (gu_diff || dn_diff) ++failures;
        }
        // UD-Q4_K_XL's formats: the multi-token AVX2 kernels (kq_avx2.cpp) against ggml-cpu's vec_dot per token,
        // BIT FOR BIT, for 1..8 tokens; then the time of 4 tokens (a verify window) both ways
        for (int role = 0; role < 2; ++role) {
            const int type = role == 0 ? f.gu_type : f.d_type;
            if (!cpu::cpu_avx2_ok() || !cpu::kq256_supported(type) || (role == 0 && type != 12)) continue;
            const int n = role == 0 ? (int) H : (int) FF, rows = role == 0 ? (int) FF : (int) H;
            const size_t rb = role == 0 ? f.gu_row : f.d_row;
            const uint8_t* w = blob.data() + (role == 0 ? 0 : f.down_off);
            const auto* tc = ggml_get_type_traits_cpu((ggml_type) type);
            const ggml_type at = tc->vec_dot_type;
            std::vector<std::vector<uint8_t>> acts(8, std::vector<uint8_t>(ggml_row_size(at, n)));
            std::mt19937 arng(77 + seed);
            std::normal_distribution<float> and_(0.f, 1.f);
            std::vector<float> xs((size_t) n);
            const void* ap[8];
            for (int t = 0; t < 8; ++t) {
                for (auto& v : xs) v = and_(arng);
                ggml_get_type_traits_cpu(at)->from_float(xs.data(), acts[t].data(), n);
                ap[t] = acts[t].data();
            }
            std::vector<float> ref((size_t) 8 * rows), got((size_t) 8 * rows);
            for (int t = 0; t < 8; ++t)
                for (int r = 0; r < rows; ++r) tc->vec_dot(n, &ref[(size_t) t * rows + r], 0, w + (size_t) r * rb, 0, ap[t], 0, 1);
            size_t differ = 0, down_dispatch_diff = 0;
            const bool q5_down = role == 1 && type == GGML_TYPE_Q5_1;
            for (int nt = 1; nt <= 8; ++nt) {
                float* op[8];
                for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * rows;
                cpu::kq256_rows(type, w, rb, n, ap, nt, op, 0, rows);
                for (int t = 0; t < nt; ++t)
                    differ += std::memcmp(op[t], ref.data() + (size_t) t * rows, (size_t) rows * sizeof(float)) != 0;
                if (q5_down) {
                    // The expert pool writes a row range. Check the dispatch and the untouched part of the output.
                    constexpr float untouched = -123.f;
                    const int first = 7, end = rows - 9;
                    std::fill(got.begin(), got.end(), untouched);
                    cpu::native_down_rows(f, blob.data(), ap, nt, op, first, end);
                    for (int t = 0; t < 8; ++t)
                        for (int r = 0; r < rows; ++r) {
                            const size_t index = (size_t) t * rows + r;
                            const float want = t < nt && r >= first && r < end ? ref[index] : untouched;
                            down_dispatch_diff += std::memcmp(&got[index], &want, sizeof(float)) != 0;
                        }
                }
            }
            if (q5_down) {
                std::printf("          Q5_1 down dispatch vs ggml at 1..8 tokens, partial rows: %zu values differ\n",
                            down_dispatch_diff);
                if (down_dispatch_diff) ++failures;
            }
            const int it = 30;
            float* op4[4] = {got.data(), got.data() + rows, got.data() + 2 * rows, got.data() + 3 * rows};
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i) cpu::kq256_rows(type, w, rb, n, ap, 4, op4, 0, rows);
            auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i)
                for (int r = 0; r < rows; ++r)
                    for (int t = 0; t < 4; ++t) tc->vec_dot(n, op4[t] + r, 0, w + (size_t) r * rb, 0, ap[t], 0, 1);
            auto t2 = std::chrono::steady_clock::now();
            const double us_k = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
            const double us_g = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
            std::printf("          %s %s rows, AVX2 multi-token vs ggml vec_dot: %zu of 36 token-sets differ in any bit; "
                        "4 tokens one thread %.0f us vs ggml %.0f us (%.2fx)\n", ggml_type_name((ggml_type) type),
                        role == 0 ? "gate" : "down", differ, us_k, us_g, us_g / us_k);
            if (differ) ++failures;
        }
        if (cpu::q2_native_kernels(f.d_type)) {
            // (b2) the GGUF-layout Q2_0 kernel the pool uses for Q2_0 down projections - the AVX-512 one
            // where the CPU has it, the AVX-2 one (q2_avx2.cpp) where it does not.  Calling the AVX-512
            // kernel unconditionally faults on a Zen 2/3 CPU.
            std::vector<cpu::ActQ> a2(NT);
            const cpu::ActQ* ap[NT];
            std::vector<float> alt((size_t) NT * H);
            float* altp[NT];
            for (int k = 0; k < NT; ++k) {
                cpu::act_quant_any(ff[k].data(), (int) FF, a2[k]);   // gated: AVX-512 or AVX-2 per CPU
                ap[k] = &a2[k];
                altp[k] = alt.data() + k * H;
            }
            cpu::q2_rows_any(blob.data() + f.down_off, f.d_row, (int) (FF / 64), ap, NT, altp, 0, (int) H);
            std::printf("          q2_0 %s down vs ggml down: rel %.2e\n",
                        cpu::cpu_avx512_ok() ? "AVX-512" : "AVX-2", rel(alt, got_c));
        }
        if (f.d_type == 20 && cpu::cpu_avx2_ok()) {
            // (b3) the IQ4_NL multi-token AVX-2 kernel the pool uses for IQ4_NL down projections,
            // against ggml-cpu's single-token vec_dot on the SAME Q8_0 activations (h), plus timing.
            std::vector<float> alt((size_t) NT * H), refd((size_t) NT * H);
            float* altp[NT];
            for (int k = 0; k < NT; ++k) altp[k] = alt.data() + k * H;
            cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, hp, NT, altp, 0, (int) H);
            const auto* tdc = ggml_get_type_traits_cpu((ggml_type) f.d_type);
            for (int k = 0; k < NT; ++k)
                for (int64_t r = 0; r < H; ++r)
                    tdc->vec_dot((int) FF, refd.data() + k * H + r, 0,
                                 blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[k], 0, 1);
            const double rdn = rel(alt, refd);
            std::printf("          iq4_nl AVX-2 multi-token down vs ggml down: rel %.2e\n", rdn);
            if (rdn > 1e-5) {   // same reasoning as the gate/up rows above
                std::printf("          iq4_nl down MISMATCH (rel %.2e > 1e-5)\n", rdn);
                ++failures;
            }
            const int it = 50;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i)
                cpu::iq4nl256_down_rows(blob.data() + f.down_off, f.d_row, (int) FF, hp, NT, altp, 0, (int) H);
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < it; ++i)
                for (int k = 0; k < NT; ++k)
                    for (int64_t r = 0; r < H; ++r)
                        tdc->vec_dot((int) FF, refd.data() + k * H + r, 0,
                                    blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[k], 0, 1);
            const auto t2 = std::chrono::steady_clock::now();
            const double usn = std::chrono::duration<double, std::micro>(t1 - t0).count() / it;
            const double usg = std::chrono::duration<double, std::micro>(t2 - t1).count() / it;
            std::printf("          down %d tokens one thread: avx2 %.0f us (%.2f GB/s) vs ggml %.0f us (%.2f GB/s)\n",
                        NT, usn, (double) (f.bytes - f.down_off) / usn / 1e3, usg,
                        (double) (f.bytes - f.down_off) / usg / 1e3);
        }
    }
    // (c) the GPU: one group holding the NT entries
    {
        const auto L = basalt::kernels::native_expert_layout(f.gu_type, f.d_type, H, FF, limit);
        if (L.bytes != blob.size()) return 1;
        void *dblob, *dx, *dxq, *dscr;
        float* dout;
        unsigned long long* dptr;
        int32_t *dstart, *dn, *ddst, *dtok;
        cudaMalloc(&dblob, blob.size());
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dxq, (size_t) NT * H / 32 * 36);
        cudaMalloc(&dscr, basalt::kernels::native_expert_scratch_bytes(NT, FF));
        cudaMalloc((void**) &dout, (size_t) NT * H * 4);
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
        auto gpu_run = [&](float* out, int width) {   // the limited layer goes through the clamped kernel, as the model does
            if (limit > 0.f) basalt::kernels::native_expert_grouped_clamped(L, limit, dptr, dstart, dn, ddst, dtok, 1, width, dxq, dscr, out, s);
            else             basalt::kernels::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, width, dxq, dscr, out, s);
        };
        basalt::kernels::quantize_q8_1_rows((const float*) dx, NT, H, dxq, s);
        gpu_run(dout, NT);
        cudaStreamSynchronize(s);
        cudaMemcpy(got_g.data(), dout, got_g.size() * 4, cudaMemcpyDeviceToHost);
        {   // the kernels that decode a weight part once for the NT entries, bitwise vs the per-entry ones (
            // the formats without a decode-once split take the per-entry kernels either way)
            std::vector<float> old_g(got_g.size());
            const bool was = basalt::kernels::iq_old_kernels();
            basalt::kernels::iq_set_old_kernels(!was);
            gpu_run(dout, NT);
            basalt::kernels::iq_set_old_kernels(was);
            cudaStreamSynchronize(s);
            cudaMemcpy(old_g.data(), dout, old_g.size() * 4, cudaMemcpyDeviceToHost);
            const bool same = std::memcmp(old_g.data(), got_g.data(), got_g.size() * 4) == 0;
            std::printf("          gpu decode-once vs per-entry kernels: %s\n", same ? "bitwise equal" : "MISMATCH");
            if (!same) ++failures;
        }
        if (f.tail && f.gu_type != f.d_type) {
            // Compare each row in isolation and in reverse routing order with its original batch position.
            std::vector<float> actual(got_g.size());
            auto check_order = [&](const int32_t* tokens, int width) {
                cudaMemcpy(dstart + 1, &width, sizeof(width), cudaMemcpyHostToDevice);
                cudaMemcpy(dtok, tokens, width * sizeof(*tokens), cudaMemcpyHostToDevice);
                cudaMemsetAsync(dout, 0, got_g.size() * sizeof(float), s);
                gpu_run(dout, width);
                cudaStreamSynchronize(s);
                cudaMemcpy(actual.data(), dout, width * H * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < width; ++r)
                    if (std::memcmp(actual.data() + r * H, got_g.data() + tokens[r] * H, H * sizeof(float))) return false;
                return true;
            };
            const int32_t reversed[NT] = {2, 1, 0};
            bool same = check_order(reversed, NT);
            for (int i = 0; i < NT; ++i) same &= check_order(idx + i, 1);
            std::printf("          gpu single rows and reversed routing: %s\n", same ? "bitwise equal" : "MISMATCH");
            if (!same) ++failures;
        }
        {   // (d) the GPU dequantizers (prompt path: iq_dequant_f32/_f16; embedding: iq_embed_rows) against to_float
            float* dq = nullptr;
            uint16_t* dh = nullptr;
            int32_t* dtk = nullptr;
            cudaMalloc((void**) &dq, (size_t) FF * H * 4);
            cudaMalloc((void**) &dh, (size_t) FF * H * 2);
            cudaMalloc((void**) &dtk, (size_t) FF * 4);
            std::vector<float> got_dq((size_t) FF * H);
            std::vector<uint16_t> got_h((size_t) FF * H);
            std::vector<int32_t> tk((size_t) FF);
            for (int64_t r = 0; r < FF; ++r) tk[(size_t) r] = (int32_t) (FF - 1 - r);   // rows in reverse order
            cudaMemcpy(dtk, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice);
            double dq_err = 0.0;
            size_t differ = 0, h_differ = 0;
            const struct { const uint8_t* src; int type; const std::vector<float>* want; } mats[3] = {
                {(const uint8_t*) dblob, f.gu_type, &G}, {(const uint8_t*) dblob + f.up_off, f.gu_type, &U},
                {(const uint8_t*) dblob + f.down_off, f.d_type, &D}};
            for (const auto& m : mats) {
                basalt::kernels::iq_dequant_f32(m.type, m.src, FF * H, dq, s);
                basalt::kernels::iq_dequant_f16(m.type, m.src, FF * H, dh, s);
                cudaStreamSynchronize(s);
                cudaMemcpy(got_dq.data(), dq, got_dq.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(got_h.data(), dh, got_h.size() * 2, cudaMemcpyDeviceToHost);
                dq_err = (std::max)(dq_err, rel(got_dq, *m.want));
                for (size_t i = 0; i < got_dq.size(); ++i) {
                    differ += std::memcmp(&got_dq[i], &(*m.want)[i], 4) != 0;
                    h_differ += got_h[i] != ggml_fp32_to_fp16(got_dq[i]);
                }
            }
            // the gate matrix as an embedding table of FF rows of H values
            basalt::kernels::iq_embed_rows(f.gu_type, dblob, f.gu_row, dtk, FF, H, dq, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got_dq.data(), dq, got_dq.size() * 4, cudaMemcpyDeviceToHost);
            size_t emb_differ = 0;
            for (int64_t r = 0; r < FF; ++r)
                emb_differ += std::memcmp(got_dq.data() + r * H, G.data() + (FF - 1 - r) * H, (size_t) H * 4) != 0;
            cudaFree(dq); cudaFree(dh); cudaFree(dtk);
            std::printf("          GPU dequant vs ggml to_float: rel %.2e, %zu of %lld values differ in any bit; fp16 of "
                        "it: %zu differ; embedding rows: %zu of %lld differ\n", dq_err, differ, (long long) (3 * FF * H),
                        h_differ, emb_differ, (long long) FF);
            // exact where there is one product (Q8_0), a rounding at most elsewhere (fused multiply-adds)
            const bool exact = f.gu_type == 8 && f.d_type == 8;
            if (!(dq_err < 1e-6) || h_differ || (exact && (differ || emb_differ))) ++failures;
        }
        cudaFree(dblob); cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout); cudaFree(dptr);
        cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
    }
    const double ec = rel(got_c, ref), eg = rel(got_g, ref), ecg = rel(got_c, got_g);
    const double ec0 = rel(got_c, ref0), eg0 = rel(got_g, ref0);
    double ref_max = 0.0, ref0_max = 0.0, cpu_max = 0.0, gpu_max = 0.0, cpu_abs_max = 0.0, gpu_abs_max = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ref_max = (std::max)(ref_max, std::fabs((double) ref[i]));
        ref0_max = (std::max)(ref0_max, std::fabs((double) ref0[i]));
        cpu_max = (std::max)(cpu_max, std::fabs((double) got_c[i] - ref[i]));
        gpu_max = (std::max)(gpu_max, std::fabs((double) got_g[i] - ref[i]));
        cpu_abs_max = (std::max)(cpu_abs_max, std::fabs((double) got_c[i]));
        gpu_abs_max = (std::max)(gpu_abs_max, std::fabs((double) got_g[i]));
    }
    const bool ok = ec < 3e-2 && eg < 3e-2 && std::isfinite(ec) && std::isfinite(eg);
    const std::string mode = limit > 0.f ? "clamp " + std::to_string((int) limit) : "no clamp";
    std::printf("%-9s %-8s/%-7s blob %8zu H %4ld FF %4ld %-11s cpu rel %.2e rel0 %.2e  gpu rel %.2e rel0 %.2e  "
                "cpu-gpu %.2e  maxabs ref %.3g ref0 %.3g cpu %.3g gpu %.3g  %s\n",
                label.c_str(), ggml_type_name((ggml_type) f.gu_type), ggml_type_name((ggml_type) f.d_type),
                f.bytes, (long) H, (long) FF, mode.c_str(),
                ec, ec0, eg, eg0, ecg, ref_max, ref0_max, cpu_abs_max, gpu_abs_max, ok ? "ok" : "FAIL");
    std::printf("          max abs difference: cpu vs clamped ref %.3g, gpu vs clamped ref %.3g\n", cpu_max, gpu_max);
    return failures + (ok ? 0 : 1);
}

int type_of(std::string name) {
    for (auto& c : name) c = (char) std::tolower((unsigned char) c);
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n == nullptr) continue;
        std::string m(n);
        for (auto& c : m) c = (char) std::tolower((unsigned char) c);
        if (m == name) return t;
    }
    return -1;
}

// Random weights in the blob layout.  A format ggml writes (the legacy and K formats) gets rows of different magnitudes
// quantized by ggml.  This ggml reads but never writes the i-quants ("the i-quant formats are read, never written"), so
// ggml_quantize_chunk leaves an iq destination untouched; random code bytes with a finite block scale decode to ordinary
// weights there, and the reference below dequantizes the very same bytes.  Random bytes would not do for the K formats:
// their second fp16 (dmin, or d at the block's end) lands on a NaN or infinity in a few percent of the blocks.  IQ1_M's
// scale is packed in with its codes, so nothing is stamped over its block.
std::vector<uint8_t> synthetic_blob(const cpu::NativeFmt& f, int seed) {
    std::vector<uint8_t> blob(f.bytes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int64_t H = f.n_embd, FF = f.n_ff;
    // The layout check_blob reads: gate rows at the head and up rows at up_off, FF of them H wide at gu_row, then
    // H down rows of n_ffk columns at d_row (an MXFP8 down's rows run past n_ff).  Each row is quantized into its
    // own stride, so a format whose rows are wider than the columns it holds still fills them.
    auto fill = [&](uint8_t* dst, size_t bytes, int type, int64_t rows, int64_t cols, size_t row_bytes,
                    uint16_t scale_bits) {
        if ((size_t) rows * row_bytes != bytes) {   // writing it out anyway would walk off the blob
            std::fprintf(stderr, "synthetic_blob: %lld rows of %zu bytes make %zu, the region is %zu\n",
                         (long long) rows, row_bytes, (size_t) rows * row_bytes, bytes);
            std::exit(2);
        }
        if (ggml_get_type_traits((ggml_type) type)->from_float_ref != nullptr) {
            std::vector<float> w((size_t) cols);
            for (int64_t r = 0; r < rows; ++r) {
                const float scale = 0.02f * (0.5f + (float) (r % 7) / 7.0f);
                for (auto& v : w) v = scale * nd(rng);
                ggml_quantize_chunk((ggml_type) type, w.data(), dst + (size_t) r * row_bytes, 0, 1, cols);
            }
            return;
        }
        for (size_t o = 0; o < bytes; ++o) dst[o] = (uint8_t) byte(rng);
        if (type == GGML_TYPE_IQ1_M) return;   // its scale is packed in with its codes, not an fp16 at the head
        const size_t bs = ggml_type_size((ggml_type) type);
        for (size_t o = 0; o + bs <= bytes; o += bs) std::memcpy(dst + o, &scale_bits, 2);   // the block's fp16 scale
    };
    if (!f.relu2_cap) fill(blob.data(), f.up_off, f.gu_type, FF, H, f.gu_row, (uint16_t) 0x2C00);
    fill(blob.data() + f.up_off, f.down_off - f.up_off, f.gu_type, FF, H, f.gu_row, (uint16_t) 0x2A00);
    fill(blob.data() + f.down_off, f.bytes - f.tail - f.down_off, f.d_type, H, f.n_ffk, f.d_row, (uint16_t) 0x2800);
    if (f.tail == cpu::kNvfp4Tail) {
        // Distinct non-unit scales catch a swapped offset or a scale applied to Q8_0.
        const float scales[4] = {0.5f, 1.5f, 0.75f, 0.f};
        std::memcpy(blob.data() + f.bytes - f.tail, scales, sizeof(scales));
    }
    return blob;
}


bool read_pack_expert_layout(const std::string& path, PackExpertLayout& L) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint64_t base = 0;
    char magic[8] = {};
    in.read(magic, 8);
    if (std::memcmp(magic, "BASALTMF", 8) != 0) return false;
    uint32_t ver = 0, n = 0;
    in.read((char*) &ver, 4);
    in.read((char*) &n, 4);
    for (uint32_t i = 0; i < n; ++i) {
        char ent[128];
        in.seekg(64 + (std::streamoff) i * 128);
        in.read(ent, 128);
        uint64_t off, size;
        std::memcpy(&off, ent + 64, 8);
        std::memcpy(&size, ent + 72, 8);
        if (std::strncmp(ent, "experts", 64) == 0) base = off;
        if (std::strncmp(ent, "experts.layout", 64) == 0) {
            std::string text(size, '\0');
            in.seekg((std::streamoff) off);
            in.read(text.data(), (std::streamsize) size);
            const size_t at = text.find("(n_expert ");
            if (at != std::string::npos) L.n_expert = std::strtoull(text.c_str() + at + 10, nullptr, 10);
            std::istringstream rows(text);
            std::string row;
            while (std::getline(rows, row)) {
                if (!row.empty() && row[0] == '#') continue;
                unsigned l, gu, dn;
                unsigned long long o, b;
                if (std::sscanf(row.c_str(), "%u %u %u %llu %llu", &l, &gu, &dn, &o, &b) == 5)
                    L.layers[(int) l] = PackExpertLayout::Layer{gu, dn, base + o, b};
            }
        }
    }
    L.base = base;
    return !L.layers.empty();
}

bool read_pack_expert(const std::string& path, int layer, int e, const cpu::NativeFmt& f, std::vector<uint8_t>& out) {
    PackExpertLayout L;
    PackExpertLayout::Layer ly;
    if (read_pack_expert_layout(path, L) && L.find(layer, ly) && ly.blob == f.bytes) {
        out.assign(ly.blob, 0);
        std::ifstream in(path, std::ios::binary);
        in.seekg((std::streamoff) (ly.offset + (uint64_t) e * ly.blob));
        in.read((char*) out.data(), (std::streamsize) ly.blob);
        return (size_t) in.gcount() == ly.blob;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint64_t base = 0, n_expert = 512;
    char magic[8] = {};
    in.read(magic, 8);
    if (std::memcmp(magic, "BASALTMF", 8) == 0) {   // header (64 B) then 128-byte entries: name[64], off, size, ...
        uint32_t ver = 0, n = 0;
        in.read((char*) &ver, 4);
        in.read((char*) &n, 4);
        for (uint32_t i = 0; i < n; ++i) {
            char ent[128];
            in.seekg(64 + (std::streamoff) i * 128);
            in.read(ent, 128);
            uint64_t off, size;
            std::memcpy(&off, ent + 64, 8);
            std::memcpy(&size, ent + 72, 8);
            if (std::strncmp(ent, "experts", 64) == 0) base = off;
            if (std::strncmp(ent, "experts.layout", 64) == 0) {
                std::string text(size, '\0');
                in.seekg((std::streamoff) off);
                in.read(text.data(), (std::streamsize) size);
                const size_t at = text.find("(n_expert ");
                if (at != std::string::npos) n_expert = std::strtoull(text.c_str() + at + 10, nullptr, 10);
            }
        }
        if (base == 0) return false;
    }
    out.assign(f.bytes, 0);
    in.clear();
    in.seekg((std::streamoff) (base + ((uint64_t) layer * n_expert + (uint64_t) e) * f.bytes));
    in.read((char*) out.data(), (std::streamsize) f.bytes);
    return (size_t) in.gcount() == f.bytes;
}

// The Q5_1 min term.  Activations x = d * (q + 0.45) round to q, so each q8_1 block's sum of the ORIGINAL values
// (`ds.y`, what llama.cpp CUDA multiplies the min by) exceeds d * sum(q) by 0.45 * 32 * d.  The GPU dot must take
// the quantized sum, as ggml-cpu's vec_dot does: equal to ggml-cpu on the same blocks with s = d * sum(q), and far
// from the ds.y variant.  Weights with large mins make the difference visible.
int check_q5_1_min(cudaStream_t s) {
    constexpr int n = 640, rows = 64;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> qd(-100, 100);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> w((size_t) rows * n), x(n);
    for (auto& v : w) v = 0.3f + 0.05f * nd(rng);        // positive weights: a large min per block
    const float d = 0.01f;
    for (auto& v : x) v = d * ((float) qd(rng) + 0.45f);
    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q5_1, n);
    std::vector<uint8_t> wq((size_t) rows * row_bytes);
    ggml_quantize_chunk(GGML_TYPE_Q5_1, w.data(), wq.data(), 0, rows, n);
    // the GPU: its own q8_1 quantizer, then iq_mmvq on Q5_1
    void *dw, *dx, *dxq;
    float* dy;
    cudaMalloc(&dw, wq.size());
    cudaMalloc(&dx, n * 4);
    cudaMalloc(&dxq, (size_t) n / 32 * 36);
    cudaMalloc((void**) &dy, rows * 4);
    cudaMemcpy(dw, wq.data(), wq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice);
    basalt::kernels::quantize_q8_1_rows((const float*) dx, 1, n, dxq, s);
    basalt::kernels::iq_mmvq(GGML_TYPE_Q5_1, dw, dxq, dy, n, rows, 1, s);
    cudaStreamSynchronize(s);
    std::vector<float> gpu(rows);
    std::vector<uint8_t> xq((size_t) n / 32 * 36);
    cudaMemcpy(gpu.data(), dy, rows * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(xq.data(), dxq, xq.size(), cudaMemcpyDeviceToHost);
    cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    // ggml-cpu on the GPU's own blocks: once with s = d * sum(q) (the quantized sum), once with s = ds.y as stored
    struct Q81 { ggml_fp16_t d, s; int8_t qs[32]; };   // ggml's block_q8_1: {d, s} halves, 32 codes
    static_assert(sizeof(Q81) == 36, "block_q8_1 layout");
    auto* blocks = (Q81*) xq.data();
    std::vector<Q81> qsum(blocks, blocks + n / 32);
    double shift = 0.0;
    for (auto& b : qsum) {
        int sq = 0;
        for (int i = 0; i < 32; ++i) sq += b.qs[i];
        const float dd = ggml_fp16_to_fp32(b.d);
        shift = (std::max)(shift, (double) std::fabs(ggml_fp16_to_fp32(b.s) - dd * sq));
        b.s = ggml_fp32_to_fp16(dd * (float) sq);
    }
    const auto* tc = ggml_get_type_traits_cpu(GGML_TYPE_Q5_1);
    std::vector<float> want(rows), stored(rows);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = wq.data() + (size_t) r * row_bytes;
        tc->vec_dot(n, &want[r], 0, row, 0, qsum.data(), 0, 1);
        tc->vec_dot(n, &stored[r], 0, row, 0, blocks, 0, 1);
    }
    const double e_q = rel(gpu, want), e_s = rel(gpu, stored);
    // the quantized sum goes through fp16 in ggml-cpu's block (s is a half), so 1e-3 rather than bitwise
    const bool ok = e_q < 1e-3 && e_s > 10 * e_q && shift > 0.0;
    std::printf("q5_1 min   row 0: GPU %.6g, ggml-cpu (quantized sum) %.6g, (stored sum) %.6g\n", gpu[0], want[0],
                stored[0]);
    std::printf("q5_1 min   GPU vs ggml-cpu with s = d*sum(q): rel %.2e; vs s = sum(x) (llama.cpp CUDA's): rel %.2e "
                "(largest per-block sum shift %.3g)  %s\n", e_q, e_s, shift, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
// the BF16 token embedding - iq_embed_rows and iq_dequant_f32 on a random BF16 table against
// the exact widening (bits << 16), every bit; rows gathered out of order, with repeats
int check_bf16_embd(cudaStream_t s) {
    constexpr int kBf16 = 30;
    const int64_t H = 2560, V = 61, NT = 97;
    int failures = 0;
    if (!basalt::kernels::embed_type_supported(kBf16) || basalt::kernels::iq_supported(kBf16) ||
        basalt::kernels::iq_row_bytes(kBf16, H) != (size_t) H * 2) {
        std::printf("bf16 embedding: type support / row bytes wrong\n");
        return 1;
    }
    std::mt19937 rng(290);
    std::vector<uint16_t> table((size_t) (V * H));
    for (auto& v : table) {   // any bit pattern but NaN (a NaN's payload is not what the test is about)
        do v = (uint16_t) (rng() & 0xffff); while ((v & 0x7f80) == 0x7f80 && (v & 0x7f));
    }
    std::vector<int32_t> tok((size_t) NT);
    for (auto& t : tok) t = (int32_t) (rng() % V);
    void* dt = nullptr;
    int32_t* dtok = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dt, table.size() * 2);
    cudaMalloc((void**) &dtok, tok.size() * 4);
    const int64_t out_rows = NT > V ? NT : V;   // the gathered rows (NT) and the whole table (V) share the buffer
    cudaMalloc((void**) &dout, (size_t) (out_rows * H) * 4);
    cudaMemcpy(dt, table.data(), table.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    auto widen = [](uint16_t b) { const uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
    std::vector<float> got((size_t) (out_rows * H));
    basalt::kernels::iq_embed_rows(kBf16, dt, (size_t) H * 2, dtok, NT, H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, (size_t) (NT * H) * 4, cudaMemcpyDeviceToHost);
    size_t rows_differ = 0;
    for (int64_t r = 0; r < NT; ++r)
        for (int64_t d = 0; d < H; ++d) {
            const float want = widen(table[(size_t) (tok[(size_t) r] * H + d)]);
            if (std::memcmp(&got[(size_t) (r * H + d)], &want, 4) != 0) { ++rows_differ; break; }
        }
    basalt::kernels::iq_dequant_f32(kBf16, dt, V * H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, table.size() * 4, cudaMemcpyDeviceToHost);
    size_t values_differ = 0;
    for (size_t i = 0; i < table.size(); ++i) {
        const float want = widen(table[i]);
        values_differ += std::memcmp(&got[i], &want, 4) != 0;
    }
    cudaFree(dt); cudaFree(dtok); cudaFree(dout);
    std::printf("bf16 embedding: %lld gathered rows, %zu differ; dequant of %lld values, %zu differ in any bit\n",
                (long long) NT, rows_differ, (long long) (V * H), values_differ);
    if (rows_differ || values_differ) ++failures;
    return failures;
}

// the Q6_K token embedding - iq_embed_rows and iq_dequant_f32 on random blocks against ggml's dequantize_row_q6_K
int check_q6k_embd(cudaStream_t s) {
    constexpr int kQ6K = 14;
    const int64_t H = 2560, V = 61, NT = 97;
    if (!basalt::kernels::embed_type_supported(kQ6K) ||
        basalt::kernels::iq_row_bytes(kQ6K, H) != (size_t) (H / 256) * 210) {
        std::printf("q6_K embedding: type support / row bytes wrong\n");
        return 1;
    }
    const size_t rb = basalt::kernels::iq_row_bytes(kQ6K, H);
    std::mt19937 rng(614);
    std::vector<uint8_t> table(V * rb);
    for (auto& b : table) b = (uint8_t) (rng() & 0xff);
    for (size_t blk = 0; blk < table.size() / 210; ++blk) {   // d (the last two bytes of a block): a finite half
        const ggml_fp16_t d = ggml_fp32_to_fp16(((float) (rng() % 2000) - 1000.0f) / 4096.0f);
        std::memcpy(&table[blk * 210 + 208], &d, 2);
    }
    std::vector<float> ref((size_t) (V * H));
    const auto* tg = ggml_get_type_traits(GGML_TYPE_Q6_K);
    tg->to_float(table.data(), ref.data(), V * H);
    std::vector<int32_t> tok((size_t) NT);
    for (auto& t : tok) t = (int32_t) (rng() % V);
    void* dt = nullptr;
    int32_t* dtok = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dt, table.size());
    cudaMalloc((void**) &dtok, tok.size() * 4);
    cudaMalloc((void**) &dout, (size_t) ((NT > V ? NT : V) * H) * 4);
    cudaMemcpy(dt, table.data(), table.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
    std::vector<float> got((size_t) ((NT > V ? NT : V) * H));
    basalt::kernels::iq_embed_rows(kQ6K, dt, rb, dtok, NT, H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, (size_t) (NT * H) * 4, cudaMemcpyDeviceToHost);
    size_t gather_differ = 0;
    double max_diff = 0.0;
    for (int64_t r = 0; r < NT; ++r)
        for (int64_t d = 0; d < H; ++d) {
            const float a = got[(size_t) (r * H + d)], b = ref[(size_t) (tok[(size_t) r] * H + d)];
            gather_differ += std::memcmp(&a, &b, 4) != 0;
            max_diff = (std::max)(max_diff, (double) std::fabs(a - b));
        }
    basalt::kernels::iq_dequant_f32(kQ6K, dt, V * H, dout, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(got.data(), dout, ref.size() * 4, cudaMemcpyDeviceToHost);
    size_t flat_differ = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        flat_differ += std::memcmp(&got[i], &ref[i], 4) != 0;
        max_diff = (std::max)(max_diff, (double) std::fabs(got[i] - ref[i]));
    }
    cudaFree(dt); cudaFree(dtok); cudaFree(dout);
    std::printf("q6_K embedding: %lld gathered rows, %zu values differ; dequant of %lld values, %zu differ; max abs diff %.3g\n",
                (long long) NT, gather_differ, (long long) (V * H), flat_differ, max_diff);
    return gather_differ || flat_differ ? 1 : 0;
}

}  // namespace native_expert_parity_test
