#include "gqa_attn_parity.hpp"
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/pdl.hpp"

namespace gqa_attn_parity_test {

void nvfp4_qk_prepare_checks(std::normal_distribution<float>& nd, int& fails) {
    // ---- attn_qk_prepare into an NVFP4 cache: the queries and keys turned by the Hadamard transform, the keys' and values'
    // codes and scales by the write rule; the BF16 form writes the same cells bit for bit
    {
        std::mt19937 wr(11);   // its own draws, so the checks after it see the same inputs as before it
        const int T = 3;
        const int64_t cell0 = 10;
        const size_t cellv = (size_t) (cell0 + T) * NKV * HD;
        std::vector<float> qf((size_t) T * NH * 2 * HD), k((size_t) T * NKV * HD), v(k.size()), qn(HD), kn(HD);
        // bf16-representable inputs, so the two forms read the same values
        const auto bfr = [](float x) { return f32_from_bf16(bf16_from_f32(x)); };
        for (auto& x : qf) x = bfr(nd(wr));
        for (auto& x : k) x = bfr(nd(wr));
        for (auto& x : v) x = bfr(nd(wr));
        for (auto& x : qn) x = 1.0f + 0.1f * nd(wr);
        for (auto& x : kn) x = 1.0f + 0.1f * nd(wr);
        const std::vector<int32_t> pos = {5, 5, 5, 6, 9, 11, 7, 7, 7};
        basalt::kernels::RopeSpec rope;
        rope.rot = ROT;
        rope.theta = 1e7f;
        for (int i = 0; i < ROT / 2; ++i) rope.axis[i] = (int8_t) (i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);
        float *d_qf = dev<float>(qf.size()), *d_k = dev<float>(k.size()), *d_v = dev<float>(v.size()), *d_qn = dev<float>(HD),
              *d_kn = dev<float>(HD), *d_qo = dev<float>((size_t) T * NH * HD);
        int32_t* d_pos = dev<int32_t>(pos.size());
        ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_qn, qn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_kn, kn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
        const basalt::kernels::KvInt8 f4 = alloc4(cellv), b4 = alloc4(cellv);
        for (const auto& f : {f4, b4}) {
            ck(cudaMemset(f.k, 0, cellv / 2), "memset");
            ck(cudaMemset(f.v, 0, cellv / 2), "memset");
            ck(cudaMemset(f.ks, 0, cellv / 16), "memset");
            ck(cudaMemset(f.vs, 0, cellv / 16), "memset");
        }
        basalt::kernels::attn_qk_prepare(d_qf, d_k, d_v, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, nullptr, nullptr, cell0,
                                         nullptr, 256, true, 0, nullptr, f4);
        std::vector<float> qo((size_t) T * NH * HD);
        std::vector<uint8_t> kc4(cellv / 2), vc4(cellv / 2), ks4(cellv / 16), vs4(cellv / 16);
        ck(cudaMemcpy(qo.data(), d_qo, qo.size() * 4, cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(kc4.data(), f4.k, kc4.size(), cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(vc4.data(), f4.v, vc4.size(), cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(ks4.data(), f4.ks, ks4.size(), cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(vs4.data(), f4.vs, vs4.size(), cudaMemcpyDeviceToHost), "copy");
        std::vector<double> inv_freq(ROT / 2);
        for (int i = 0; i < ROT / 2; ++i) inv_freq[(size_t) i] = std::pow(1e7, -2.0 * i / ROT);
        Err eq;
        size_t k_scale_off = 0, k_code_off = 0, k_far = 0, v_diff = 0;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < NH + NKV; ++j) {
                const bool isq = j < NH;
                const float* x = isq ? &qf[((size_t) t * NH + j) * 2 * HD] : &k[((size_t) t * NKV + (j - NH)) * HD];
                const float* w = isq ? qn.data() : kn.data();
                double ss = 0;
                for (int i = 0; i < HD; ++i) ss += (double) x[i] * x[i];
                const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
                std::vector<double> y(HD), r(HD), h(HD);
                for (int i = 0; i < HD; ++i) y[(size_t) i] = x[i] * inv * w[i];
                r = y;
                for (int i = 0; i < ROT / 2; ++i) {
                    const double f = inv_freq[(size_t) i] * pos[(size_t) t * 3 + rope.axis[i]];
                    r[(size_t) i] = y[(size_t) i] * std::cos(f) - y[(size_t) i + ROT / 2] * std::sin(f);
                    r[(size_t) i + ROT / 2] = y[(size_t) i + ROT / 2] * std::cos(f) + y[(size_t) i] * std::sin(f);
                }
                hadamard256(r.data(), h.data());
                if (isq) {
                    for (int i = 0; i < HD; ++i) eq.add(qo[((size_t) t * NH + j) * HD + i], h[(size_t) i]);
                    continue;
                }
                // the kernel rounds its own fp32 key, which can sit across a rounding edge from the double reference: the
                // codes are counted against the rule and held to the bound the format allows
                const size_t row = ((size_t) cell0 + t) * NKV + (size_t) (j - NH);
                for (int gi = 0; gi < HD / 16; ++gi) {
                    float amax = 0;
                    for (int i = 0; i < 16; ++i) amax = std::max(amax, (float) std::fabs(h[(size_t) gi * 16 + i]));
                    const uint8_t want = e4m3_code(std::max(amax, 6.0f * 0.001953125f) / 6.0f), got = ks4[row * 16 + (size_t) gi];
                    k_scale_off += want != got;
                    const float s = e4m3_value(got);
                    for (int i = 0; i < 16; ++i) {
                        const size_t d = (size_t) gi * 16 + i;
                        const uint8_t c = code_at(kc4, row * HD + d);
                        k_code_off += c != e2m1_code(std::min(std::max((float) h[d] / s, -6.0f), 6.0f));
                        const double a = std::fabs(h[d]) / s, half = a < 2 ? 0.25 : a < 4 ? 0.5 : 1.0;
                        if (std::fabs(e2m1_value(c) * s - h[d]) > (std::max(half, a - 6.0) + 1e-4) * s) ++k_far;
                    }
                }
            }
        // values: no transform, so the rule on the same fp32 inputs, bit for bit
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < NKV; ++j) {
                const float* x0 = &v[((size_t) t * NKV + j) * HD];
                const std::vector<float> x(x0, x0 + HD);
                std::vector<uint8_t> c, sc;
                std::vector<uint16_t> dq;
                quant4(x, c, sc, dq);
                const size_t row = ((size_t) cell0 + t) * NKV + (size_t) j;
                v_diff += std::memcmp(c.data(), &vc4[row * HD / 2], HD / 2) != 0;
                v_diff += std::memcmp(sc.data(), &vs4[row * HD / 16], HD / 16) != 0;
            }
        std::printf("attn_qk_prepare (nvfp4 cache): q (Hadamard-turned) max abs %.3g rel %.3g; k: %zu of %d scales and %zu of %d "
                    "codes off the rule on the double reference, %zu codes past the format's bound; v rows off the rule: %zu\n",
                    eq.abs, eq.rel, k_scale_off, T * NKV * HD / 16, k_code_off, T * NKV * HD, k_far, v_diff);
        if (eq.abs > 1e-3 || k_far || v_diff) ++fails;
        // a row's turned queries, codes and scales are its own: every window [s, s + w) of the rows, written into a fresh
        // cache from cell s (not the full launch's cells), gives each row the full launch's bits, alone, first or last
        {
            const basalt::kernels::KvInt8 w4 = alloc4(cellv);
            float* d_qw = dev<float>((size_t) T * NH * HD);
            const size_t qrow = (size_t) NH * HD, crow = (size_t) NKV * HD;
            std::vector<float> qw((size_t) T * NH * HD);
            std::vector<uint8_t> kw(cellv / 2), vw(cellv / 2), ksw(cellv / 16), vsw(cellv / 16);
            bool rows_same = true;
            int windows = 0;
            for (int s = 0; s < T; ++s)
                for (int w = 1; s + w <= T; ++w) {
                    if (s == 0 && w == T) continue;   // the full launch itself
                    ck(cudaMemset(w4.k, 0xab, cellv / 2), "memset");   // a cell the launch left unwritten cannot match
                    ck(cudaMemset(w4.v, 0xab, cellv / 2), "memset");
                    ck(cudaMemset(w4.ks, 0xab, cellv / 16), "memset");
                    ck(cudaMemset(w4.vs, 0xab, cellv / 16), "memset");
                    basalt::kernels::attn_qk_prepare(d_qf + (size_t) s * NH * 2 * HD, d_k + (size_t) s * crow, d_v + (size_t) s * crow,
                                                     d_qn, d_kn, 1e-6f, rope, d_pos + (size_t) s * 3, w, NH, NKV, d_qw, nullptr,
                                                     nullptr, s, nullptr, 256, true, 0, nullptr, w4);
                    ck(cudaMemcpy(qw.data(), d_qw, (size_t) w * qrow * 4, cudaMemcpyDeviceToHost), "copy");
                    ck(cudaMemcpy(kw.data(), w4.k, kw.size(), cudaMemcpyDeviceToHost), "copy");
                    ck(cudaMemcpy(vw.data(), w4.v, vw.size(), cudaMemcpyDeviceToHost), "copy");
                    ck(cudaMemcpy(ksw.data(), w4.ks, ksw.size(), cudaMemcpyDeviceToHost), "copy");
                    ck(cudaMemcpy(vsw.data(), w4.vs, vsw.size(), cudaMemcpyDeviceToHost), "copy");
                    const size_t at = (size_t) s * crow, full = ((size_t) cell0 + s) * crow, n = (size_t) w * crow;
                    rows_same = rows_same && std::memcmp(qw.data(), &qo[(size_t) s * qrow], (size_t) w * qrow * 4) == 0 &&
                                std::memcmp(&kw[at / 2], &kc4[full / 2], n / 2) == 0 &&
                                std::memcmp(&vw[at / 2], &vc4[full / 2], n / 2) == 0 &&
                                std::memcmp(&ksw[at / 16], &ks4[full / 16], n / 16) == 0 &&
                                std::memcmp(&vsw[at / 16], &vs4[full / 16], n / 16) == 0;
                    ++windows;
                }
            std::printf("attn_qk_prepare (nvfp4 cache): each row's q, codes and scales bitwise the full launch's in %d windows "
                        "of 1-%d rows at other cells: %s\n", windows, T - 1, rows_same ? "yes" : "NO");
            if (!rows_same) ++fails;
            free4(w4);
            cudaFree(d_qw);
        }
        // the BF16 form on the same values
        std::vector<uint16_t> qb(qf.size()), kb(k.size()), vb(v.size());
        for (size_t i = 0; i < qf.size(); ++i) qb[i] = bf16_from_f32(qf[i]);
        for (size_t i = 0; i < k.size(); ++i) kb[i] = bf16_from_f32(k[i]);
        for (size_t i = 0; i < v.size(); ++i) vb[i] = bf16_from_f32(v[i]);
        uint16_t *d_qb = dev<uint16_t>(qb.size()), *d_kb = dev<uint16_t>(kb.size()), *d_vb = dev<uint16_t>(vb.size()),
                 *d_qob = dev<uint16_t>((size_t) T * NH * HD);
        ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_kb, kb.data(), kb.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_vb, vb.data(), vb.size() * 2, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::attn_qk_prepare_bf16(d_qb, d_kb, d_vb, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qob, cell0, nullptr, b4,
                                              nullptr, nullptr);
        std::vector<uint8_t> a(cellv / 2 + cellv / 16), bb(a.size());
        bool same = true;
        for (int t = 0; t < 2; ++t) {
            ck(cudaMemcpy(a.data(), t ? f4.v : f4.k, cellv / 2, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(a.data() + cellv / 2, t ? f4.vs : f4.ks, cellv / 16, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(bb.data(), t ? b4.v : b4.k, cellv / 2, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(bb.data() + cellv / 2, t ? b4.vs : b4.ks, cellv / 16, cudaMemcpyDeviceToHost), "copy");
            same = same && a == bb;
        }
        std::printf("attn_qk_prepare_bf16 (nvfp4 cache): the same codes and scales as the fp32 form: %s\n", same ? "yes" : "NO");
        if (!same) ++fails;
        free4(f4);
        free4(b4);
        cudaFree(d_qf); cudaFree(d_k); cudaFree(d_v); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_qo); cudaFree(d_pos);
        cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_qob);
    }
}

void nvfp4_to_int8_checks(int& fails, int argc, char** argv) {
    // ---- an NVFP4 cache's int8 copy (kv4_to_int8): random codes and scales, every code and scale bit for bit the int8
    // write rule on the decoded values
    {
        std::mt19937 fr(5);
        const int64_t cells = 1000;
        const size_t n = (size_t) cells * NKV * HD;
        std::vector<uint8_t> c4[2] = {std::vector<uint8_t>(n / 2), std::vector<uint8_t>(n / 2)};
        std::vector<uint8_t> s4[2] = {std::vector<uint8_t>(n / 16), std::vector<uint8_t>(n / 16)};
        for (int t = 0; t < 2; ++t) {
            for (auto& x : c4[t]) x = (uint8_t) fr();
            for (auto& x : s4[t]) x = (uint8_t) (fr() % 0x7f);   // finite E4M3, sign clear, subnormals and zero included
        }
        const auto e4m3 = [](uint8_t b) {
            const int e = (b >> 3) & 15, m = b & 7;
            return e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
        };
        static const float e2m1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        basalt::kernels::KvInt8 f4, o8;
        f4.fp4 = true;
        ck(cudaMalloc(&f4.k, n / 2), "malloc");
        ck(cudaMalloc(&f4.v, n / 2), "malloc");
        ck(cudaMalloc(&f4.ks, n / 16), "malloc");
        ck(cudaMalloc(&f4.vs, n / 16), "malloc");
        ck(cudaMalloc(&o8.k, n), "malloc");
        ck(cudaMalloc(&o8.v, n), "malloc");
        ck(cudaMalloc(&o8.ks, n / 64 * 2), "malloc");
        ck(cudaMalloc(&o8.vs, n / 64 * 2), "malloc");
        ck(cudaMemcpy(f4.k, c4[0].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.v, c4[1].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.ks, s4[0].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.vs, s4[1].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::kv4_to_int8(f4, o8, cells, NKV, nullptr);
        std::vector<int8_t> g8(n);
        std::vector<uint16_t> gs(n / 64);
        size_t bad = 0;
        for (int t = 0; t < 2; ++t) {
            ck(cudaMemcpy(g8.data(), t ? o8.v : o8.k, n, cudaMemcpyDeviceToHost), "copy");
            ck(cudaMemcpy(gs.data(), t ? o8.vs : o8.ks, n / 64 * 2, cudaMemcpyDeviceToHost), "copy");
            for (size_t g = 0; g < n / 64; ++g) {
                float x[64], amax = 0;
                for (int i = 0; i < 64; ++i) {
                    const size_t at = g * 64 + i;
                    const uint8_t nib = (uint8_t) ((c4[t][at / 2] >> (4 * (at & 1))) & 15);
                    x[i] = (nib & 8 ? -1.0f : 1.0f) * e2m1[nib & 7] * e4m3(s4[t][at / 16]);
                    amax = std::max(amax, std::fabs(x[i]));
                }
                const uint16_t h = basalt::kernels::f16_from_f32(amax / 127.0f);
                const float sc = h2f(h);
                bad += gs[g] != h;
                for (int i = 0; i < 64; ++i) {
                    const float r = sc > 0 ? std::max(-127.0f, std::min(127.0f, std::nearbyint(x[i] / sc))) : 0.0f;
                    bad += g8[g * 64 + i] != (int8_t) r;
                }
            }
        }
        std::printf("kv4_to_int8: %zu of %zu codes and scales differ from the int8 rule on the decoded values\n", bad,
                    2 * (n + n / 64));
        if (bad) ++fails;
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {   // a 172K-cell layer's copy
            const int64_t big = 172 * 1024;
            basalt::kernels::KvInt8 b4, b8;
            b4.fp4 = true;
            const size_t nb = (size_t) big * NKV * HD;
            cudaMalloc(&b4.k, nb / 2); cudaMalloc(&b4.v, nb / 2); cudaMalloc(&b4.ks, nb / 16); cudaMalloc(&b4.vs, nb / 16);
            cudaMalloc(&b8.k, nb); cudaMalloc(&b8.v, nb); cudaMalloc(&b8.ks, nb / 32); cudaMalloc(&b8.vs, nb / 32);
            cudaMemset(b4.k, 0x35, nb / 2); cudaMemset(b4.v, 0x35, nb / 2); cudaMemset(b4.ks, 0x30, nb / 16); cudaMemset(b4.vs, 0x30, nb / 16);
            basalt::kernels::kv4_to_int8(b4, b8, big, NKV, nullptr);
            cudaEvent_t a2, b2;
            cudaEventCreate(&a2);
            cudaEventCreate(&b2);
            cudaEventRecord(a2);
            for (int i = 0; i < 10; ++i) basalt::kernels::kv4_to_int8(b4, b8, big, NKV, nullptr);
            cudaEventRecord(b2);
            cudaEventSynchronize(b2);
            float ms2 = 0;
            cudaEventElapsedTime(&ms2, a2, b2);
            const double bytes2 = (double) nb * 2 * (0.5 + 1.0 / 16 + 1.0 + 1.0 / 32);
            std::printf("bench: kv4_to_int8 %lld cells: %.3f ms (%.0f GB/s)\n", (long long) big, ms2 / 10, bytes2 / (ms2 / 10) / 1e6);
            // decode windows at the end of the same cells, int8 against NVFP4
            constexpr int TWB = basalt::kernels::kGqaMaxWindow;
            float* dsb = dev<float>(basalt::kernels::gqa_decode_scratch_floats(big, TWB, NH));
            float *dqb = dev<float>((size_t) TWB * NH * HD), *dob = dev<float>((size_t) TWB * NH * HD);
            cudaMemset(dqb, 0x3C, (size_t) TWB * NH * HD * 4);
            for (int T : {1, 16})
                for (int fmt = 0; fmt < 2; ++fmt) {
                    const basalt::kernels::KvInt8 kv = fmt ? b4 : b8;
                    const auto run = [&] {
                        basalt::kernels::gqa_decode_attn(dqb, nullptr, nullptr, NH, NKV, big - T, T, dsb, big, dob, nullptr, nullptr, kv);
                    };
                    for (int i = 0; i < 3; ++i) run();
                    cudaEventRecord(a2);
                    for (int i = 0; i < 50; ++i) run();
                    cudaEventRecord(b2);
                    cudaEventSynchronize(b2);
                    cudaEventElapsedTime(&ms2, a2, b2);
                    const double kvb = (double) big * NKV * HD * 2 * (fmt ? 0.5 + 1.0 / 16 : 1.0 + 1.0 / 32);
                    std::printf("bench: decode %d rows x %lld cells, %s cache: %.1f us (%.0f GB/s of K/V)\n", T, (long long) big,
                                fmt ? "nvfp4" : "int8", 1000.0 * ms2 / 50, kvb / (ms2 / 50) / 1e6);
                }
            // batched segs_dev benchmark: uniform multi-session verify windows and mixed (T=1 + wide) batches, NTL=1 vs NTL=2
            {
                struct SegCase { const char* name; int n_small; int t_small; int n_wide; int t_wide; };
                const SegCase cases[] = {
                    {"4x4", 0, 0, 4, 4},
                    {"4x8", 0, 0, 4, 8},
                    {"8x8", 0, 0, 8, 8},
                    {"4x16", 0, 0, 4, 16},
                    {"8x16", 0, 0, 8, 16},
                    {"1x1+3x8", 1, 1, 3, 8},
                    {"4x1+4x8", 4, 1, 4, 8},
                    {"15x1+1x4", 15, 1, 1, 4},
                };
                const int G = NH / NKV;
                basalt::kernels::AttnBatchMeta* dmb = nullptr;
                basalt::kernels::AttnSegKv* dkb = nullptr;
                ck(cudaMalloc(&dmb, sizeof(basalt::kernels::AttnBatchMeta)), "malloc bench meta");
                ck(cudaMalloc(&dkb, (size_t) basalt::kernels::kWindowSegsMax * sizeof(basalt::kernels::AttnSegKv)), "malloc bench kv");
                for (const SegCase& sc : cases) {
                    const int S = sc.n_small + sc.n_wide;
                    for (int fmt = 0; fmt < 2; ++fmt) {
                        const basalt::kernels::KvInt8 kv = fmt ? b4 : b8;
                        std::vector<basalt::kernels::AttnSegKv> hkb((size_t) S);
                        for (int k = 0; k < S; ++k) hkb[(size_t) k] = {nullptr, nullptr, kv, {}};
                        ck(cudaMemcpy(dkb, hkb.data(), hkb.size() * sizeof(basalt::kernels::AttnSegKv), cudaMemcpyHostToDevice), "copy bench kv");
                        int tiles[2] = {0, 0};
                        float us[2] = {0.f, 0.f};
                        const int max_ntl = basalt::kernels::gqa_decode_segs_dev_ntl(2, 1, big, true, fmt != 0);
                        for (int ntl = 1; ntl <= max_ntl; ++ntl) {
                            const int R = 16 * ntl;
                            basalt::kernels::AttnBatchMeta hmb{};
                            hmb.n = S;
                            int row = 0;
                            for (int k = 0; k < S; ++k) {
                                const int T = k < sc.n_small ? sc.t_small : sc.t_wide;
                                hmb.row0[k + 1] = row + T;
                                hmb.tile0[k + 1] = hmb.tile0[k] + (T * G + R - 1) / R;
                                hmb.pos0[k] = (int32_t) (big - T);
                                row += T;
                            }
                            tiles[ntl - 1] = hmb.tile0[S];
                            ck(cudaMemcpy(dmb, &hmb, sizeof hmb, cudaMemcpyHostToDevice), "copy bench meta");
                            const auto run = [&] {
                                basalt::kernels::gqa_decode_attn_segs_dev(dqb, NH, NKV, row, hmb.tile0[S], dmb, dkb, 1,
                                                                          true, fmt != 0, dsb, big, dob, nullptr, nullptr, nullptr, ntl);
                            };
                            for (int i = 0; i < 2; ++i) run();
                            cudaEventRecord(a2);
                            for (int i = 0; i < 10; ++i) run();
                            cudaEventRecord(b2);
                            cudaEventSynchronize(b2);
                            cudaEventElapsedTime(&ms2, a2, b2);
                            us[ntl - 1] = 1000.0f * ms2 / 10.0f;
                        }
                        if (max_ntl == 2) {
                            const int chosen = basalt::kernels::gqa_decode_segs_dev_ntl(tiles[0], tiles[1], big, true, fmt != 0);
                            std::printf("bench: segs_dev %-8s x %lld (%s): ntl1=%.1f us ntl2=%.1f us (%.2fx, plan=ntl%d)\n",
                                        sc.name, (long long) big, fmt ? "nvfp4" : "int8", us[0], us[1], us[0] / us[1], chosen);
                        }
                    }
                }
                cudaFree(dmb);
                cudaFree(dkb);
            }
            cudaFree(dsb); cudaFree(dqb); cudaFree(dob);
            cudaFree(b4.k); cudaFree(b4.v); cudaFree(b4.ks); cudaFree(b4.vs);
            cudaFree(b8.k); cudaFree(b8.v); cudaFree(b8.ks); cudaFree(b8.vs);
        }
        cudaFree(f4.k); cudaFree(f4.v); cudaFree(f4.ks); cudaFree(f4.vs);
        cudaFree(o8.k); cudaFree(o8.v); cudaFree(o8.ks); cudaFree(o8.vs);
    }
}

void decode_frozen_checks(int& fails) {
    // ---- the decode kernel's bits are frozen: random fp16 and int8 caches, many (pos0, T), a device pos0, two windows in one launch.
    // The hashes below are those of the kernel before its next-chunk fetch; a change that must not move a bit leaves them as they are.
    {
        std::mt19937 hr(99);
        std::normal_distribution<float> hn(0.f, 1.f);
        const int64_t cap = 4096;
        const size_t n = (size_t) cap * NKV * HD;
        std::vector<uint16_t> hk(n), hv(n);
        for (size_t i = 0; i < n; ++i) {
            hk[i] = basalt::kernels::f16_from_f32(hn(hr));
            hv[i] = basalt::kernels::f16_from_f32(hn(hr));
        }
        std::vector<int8_t> k8(n), v8(n);
        std::vector<uint16_t> ks(n / 64), vs(n / 64);
        const auto quant = [&](const std::vector<uint16_t>& src, std::vector<int8_t>& q8v, std::vector<uint16_t>& sc) {
            for (size_t g = 0; g < n / 64; ++g) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(h2f(src[g * 64 + i])));
                sc[g] = basalt::kernels::f16_from_f32(amax / 127.0f);
                const float s16 = h2f(sc[g]);
                for (int i = 0; i < 64; ++i) q8v[g * 64 + i] = (int8_t) (s16 > 0 ? std::lrint(h2f(src[g * 64 + i]) / s16) : 0);
            }
        };
        quant(hk, k8, ks);
        quant(hv, v8, vs);
        uint16_t *dk = dev<uint16_t>(n), *dv = dev<uint16_t>(n);
        ck(cudaMemcpy(dk, hk.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(dv, hv.data(), n * 2, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::KvInt8 c8;
        ck(cudaMalloc(&c8.k, n), "malloc");
        ck(cudaMalloc(&c8.v, n), "malloc");
        ck(cudaMalloc(&c8.ks, ks.size() * 2), "malloc");
        ck(cudaMalloc(&c8.vs, vs.size() * 2), "malloc");
        ck(cudaMemcpy(c8.k, k8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.v, v8.data(), n, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(c8.vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice), "copy");
        constexpr int TW2 = basalt::kernels::kGqaMaxWindow;
        std::vector<float> hq((size_t) TW2 * NH * HD);
        for (auto& x : hq) x = 2.0f * hn(hr);
        float *dq = dev<float>(hq.size()), *dout = dev<float>(hq.size());
        float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, TW2, NH));
        int32_t* dpos = dev<int32_t>(1);
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "copy");
        std::vector<float> got(hq.size());
        unsigned long long hash[4] = {1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull};
        unsigned long long hash_dev = 1469598103934665603ull;
        unsigned long long hash_dev2 = 1469598103934665603ull;
        const auto fold = [&](unsigned long long& h, size_t floats) {
            ck(cudaMemcpy(got.data(), dout, floats * 4, cudaMemcpyDeviceToHost), "copy");
            for (size_t i = 0; i < floats; ++i) {
                unsigned u;
                std::memcpy(&u, &got[i], 4);
                h = (h ^ u) * 1099511628211ull;
            }
        };
        const int64_t starts[] = {0, 1, 31, 32, 33, 500, 1999, 2047, 3000, 4000};
        for (int cache = 0; cache < 2; ++cache) {
            const uint16_t* kk = cache ? nullptr : dk;
            const uint16_t* vv = cache ? nullptr : dv;
            const basalt::kernels::KvInt8 q8 = cache ? c8 : basalt::kernels::KvInt8{};
            for (int T : {1, 2, 5, 8, 12, 16})
                for (int64_t p0 : starts) {
                    if (p0 + T > cap) continue;
                    basalt::kernels::gqa_decode_attn(dq, kk, vv, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, q8);
                    fold(hash[cache], (size_t) T * NH * HD);
                }
            for (int p0 : {1500, 3000}) {
                ck(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice), "copy");
                basalt::kernels::gqa_decode_attn(dq, kk, vv, NH, NKV, 0, 3, dscr, cap, dout, nullptr, dpos, q8);
                fold(hash[2], (size_t) 3 * NH * HD);
            }
            basalt::kernels::GqaSeg sg[2];
            sg[0].T = 5;
            sg[0].k_cache = kk;
            sg[0].v_cache = vv;
            sg[0].pos0 = 1000;
            sg[0].q8 = q8;
            sg[1] = sg[0];
            sg[1].T = 7;
            sg[1].pos0 = 3333;
            basalt::kernels::gqa_decode_attn_segs(dq, NH, NKV, sg, 2, dscr, cap, dout, nullptr);
            fold(hash[3], (size_t) 12 * NH * HD);
            // device-table indirect path must match hash[3] bit for bit across both fp16 and int8 (NTL=1 and NTL=2)
            const int G = NH / NKV;
            const int t1 = (5 * G + 15) / 16 + (7 * G + 15) / 16;
            const int t2 = (5 * G + 31) / 32 + (7 * G + 31) / 32;
            const int dev_ntl2 = basalt::kernels::gqa_decode_segs_dev_ntl(t1, t2, cap, cache != 0, false);
            basalt::kernels::AttnSegKv hkv[2] = {
                {const_cast<uint16_t*>(kk), const_cast<uint16_t*>(vv), q8, {}},
                {const_cast<uint16_t*>(kk), const_cast<uint16_t*>(vv), q8, {}},
            };
            basalt::kernels::AttnBatchMeta* dmeta = nullptr;
            basalt::kernels::AttnSegKv* dkv = nullptr;
            ck(cudaMalloc(&dmeta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
            ck(cudaMalloc(&dkv, sizeof hkv), "malloc kv");
            ck(cudaMemcpy(dkv, hkv, sizeof hkv, cudaMemcpyHostToDevice), "copy kv");
            for (int pass = 0; pass < 2; ++pass) {
                const int ntl = pass == 0 ? 1 : dev_ntl2;
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 2;
                hmeta.row0[1] = 5;
                hmeta.row0[2] = 12;
                hmeta.tile0[1] = (5 * G + R - 1) / R;
                hmeta.tile0[2] = hmeta.tile0[1] + (7 * G + R - 1) / R;
                hmeta.pos0[0] = 1000;
                hmeta.pos0[1] = 3333;
                ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
                basalt::kernels::gqa_decode_attn_segs_dev(dq, NH, NKV, 12, hmeta.tile0[2], dmeta, dkv, 1, cache != 0, false, dscr,
                                                          cap, dout, nullptr, nullptr, nullptr, ntl);
                fold(pass == 0 ? hash_dev : hash_dev2, (size_t) 12 * NH * HD);
            }
            cudaFree(dmeta);
            cudaFree(dkv);
        }
        // The standard library picks the normal draws. MSVC's first draw agrees on x64 and Arm64, but the
        // logf rounding in later draws changes three fp16 V entries. Choose by the inputs, before comparing
        // any output, so an emulated build also checks exactly one set of frozen hashes.
        const unsigned long long frozen_gnu[4] = {0x430a8888287f57faull, 0xb6471ecdf9c79b73ull, 0x1c64ae81d108b6b5ull, 0x24e2ead0c780fabeull};
        const unsigned long long frozen_msvc[4] = {0x4a8675564e19f4f0ull, 0x8d652fcb367e3acdull, 0xac8c3ba3d0ba5e33ull, 0x1d2012ee1b903b97ull};
        const unsigned long long frozen_msvc_arm64[4] = {0xe35b7690c97ac733ull, 0x8d652fcb367e3acdull, 0xe239e290b91860d0ull, 0x0861fbee7aa145deull};
        std::mt19937 dr(99);
        std::normal_distribution<float> dn(0.f, 1.f);
        const float first = dn(dr);
        uint32_t first_bits = 0;
        std::memcpy(&first_bits, &first, 4);
        const unsigned long long* frozen = frozen_gnu;
        if (first_bits == 0x3f6d9ae4u) {
            unsigned long long v_hash = 1469598103934665603ull;
            for (uint16_t v : hv) v_hash = (v_hash ^ v) * 1099511628211ull;
            frozen = v_hash == 0xb185e7a2317e51deull ? frozen_msvc_arm64 : frozen_msvc;
        }
        std::printf("decode hashes: %016llx %016llx %016llx %016llx (dev1 %016llx dev2 %016llx)\n", hash[0], hash[1], hash[2],
                    hash[3], hash_dev, hash_dev2);
        bool frozen_ok = hash_dev == frozen[3] && hash_dev2 == frozen[3];
        for (int i = 0; i < 4; ++i) frozen_ok = frozen_ok && hash[i] == frozen[i];
        std::printf("decode kernel bits against the frozen hashes: %s\n", frozen_ok ? "identical" : "DIFFERENT");
        if (!frozen_ok) ++fails;
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(c8.k);
        cudaFree(c8.v);
        cudaFree(c8.ks);
        cudaFree(c8.vs);
        cudaFree(dq);
        cudaFree(dout);
        cudaFree(dscr);
        cudaFree(dpos);
    }
    // ---- NVFP4 decode bits frozen (platform-independent integer draws from mt19937, so one hash set spans all STLs):
    // covers pre == 0, 0 < pre < CHUNK, pre == CHUNK, NTL=1 and NTL=2, pos_dev, gqa_decode_attn_segs and _segs_dev.
    {
        std::mt19937 fr(199);
        const int64_t cap = 4096;
        const size_t n = (size_t) cap * NKV * HD;
        std::vector<uint8_t> ck4(n / 2), cv4(n / 2), sk4(n / 16), sv4(n / 16);
        for (auto& x : ck4) x = (uint8_t) fr();
        for (auto& x : cv4) x = (uint8_t) fr();
        for (auto& x : sk4) x = (uint8_t) (fr() % 0x7f);   // all finite positive E4M3 codes (0, subnormals, normals)
        for (auto& x : sv4) x = (uint8_t) (fr() % 0x7f);
        const basalt::kernels::KvInt8 f4 = alloc4(n);
        ck(cudaMemcpy(f4.k, ck4.data(), ck4.size(), cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.v, cv4.data(), cv4.size(), cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.ks, sk4.data(), sk4.size(), cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.vs, sv4.data(), sv4.size(), cudaMemcpyHostToDevice), "copy");
        constexpr int TW2 = basalt::kernels::kGqaMaxWindow;
        std::vector<float> hq((size_t) TW2 * NH * HD);
        for (auto& x : hq) x = (float) ((int32_t) (fr() & 0xffffu) - 32768) * (1.0f / 8192.0f);
        float *dq = dev<float>(hq.size()), *dout = dev<float>(hq.size());
        float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, TW2, NH));
        int32_t* dpos = dev<int32_t>(1);
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "copy");
        std::vector<float> got(hq.size());
        const auto fold = [&](unsigned long long& h, size_t floats) {
            ck(cudaMemcpy(got.data(), dout, floats * 4, cudaMemcpyDeviceToHost), "copy");
            for (size_t i = 0; i < floats; ++i) {
                unsigned u;
                std::memcpy(&u, &got[i], 4);
                h = (h ^ u) * 1099511628211ull;
            }
        };
        unsigned long long h4[3] = {1469598103934665603ull, 1469598103934665603ull, 1469598103934665603ull};
        unsigned long long h4_dev1 = 1469598103934665603ull, h4_dev2 = 1469598103934665603ull;
        const int64_t starts[] = {0, 1, 31, 32, 33, 500, 1999, 2047, 3000, 4000};
        for (int T : {1, 2, 5, 8, 12, 16})
            for (int64_t p0 : starts) {
                if (p0 + T > cap) continue;
                basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, f4);
                fold(h4[0], (size_t) T * NH * HD);
            }
        for (int p0 : {1500, 3000}) {
            ck(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, 0, 3, dscr, cap, dout, nullptr, dpos, f4);
            fold(h4[1], (size_t) 3 * NH * HD);
        }
        basalt::kernels::GqaSeg sg[2];
        sg[0].T = 5;
        sg[0].pos0 = 1000;
        sg[0].q8 = f4;
        sg[1] = sg[0];
        sg[1].T = 7;
        sg[1].pos0 = 3333;
        basalt::kernels::gqa_decode_attn_segs(dq, NH, NKV, sg, 2, dscr, cap, dout, nullptr);
        fold(h4[2], (size_t) 12 * NH * HD);
        const int G = NH / NKV;
        basalt::kernels::AttnSegKv hkv[2] = {{nullptr, nullptr, f4, {}}, {nullptr, nullptr, f4, {}}};
        basalt::kernels::AttnBatchMeta* dmeta = nullptr;
        basalt::kernels::AttnSegKv* dkv = nullptr;
        ck(cudaMalloc(&dmeta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
        ck(cudaMalloc(&dkv, sizeof hkv), "malloc kv");
        ck(cudaMemcpy(dkv, hkv, sizeof hkv, cudaMemcpyHostToDevice), "copy kv");
        for (int ntl : {1, 2}) {
            const int R = 16 * ntl;
            basalt::kernels::AttnBatchMeta hmeta{};
            hmeta.n = 2;
            hmeta.row0[1] = 5;
            hmeta.row0[2] = 12;
            hmeta.tile0[1] = (5 * G + R - 1) / R;
            hmeta.tile0[2] = hmeta.tile0[1] + (7 * G + R - 1) / R;
            hmeta.pos0[0] = 1000;
            hmeta.pos0[1] = 3333;
            ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
            ck(cudaMemset(dout, 0x7f, (size_t) 12 * NH * HD * 4), "poison out");
            ck(cudaMemset(dscr, 0x7f, basalt::kernels::gqa_decode_scratch_floats(cap, TW2, NH) * 4), "poison scr");
            basalt::kernels::gqa_decode_attn_segs_dev(dq, NH, NKV, 12, hmeta.tile0[2], dmeta, dkv, 1, true, true, dscr, cap, dout,
                                                      nullptr, nullptr, nullptr, ntl);
            fold(ntl == 1 ? h4_dev1 : h4_dev2, (size_t) 12 * NH * HD);
        }
        // Forced NTL=1 and NTL=2 over chunk-0 / prefix-boundary starts (including pre == 0 and pos0=29, T=6 where tile 0
        // finishes at cell 32 while tile 1 remains active in chunk 1): both must match host gqa_decode_attn bit for bit.
        unsigned long long h4_edge_host = 1469598103934665603ull, h4_edge_dev1 = 1469598103934665603ull,
                           h4_edge_dev2 = 1469598103934665603ull;
        const int64_t edge_starts[] = {0, 1, 15, 16, 29, 31, 32, 33};
        for (const int T : {1, 5, 6, 8, 16})
            for (const int64_t p0 : edge_starts) {
                ck(cudaMemset(dout, 0x7f, (size_t) T * NH * HD * 4), "poison host edge");
                basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, f4);
                fold(h4_edge_host, (size_t) T * NH * HD);
                for (const int ntl : {1, 2}) {
                    const int R = 16 * ntl;
                    basalt::kernels::AttnBatchMeta hmeta{};
                    hmeta.n = 1;
                    hmeta.row0[1] = T;
                    hmeta.tile0[1] = (T * G + R - 1) / R;
                    hmeta.pos0[0] = (int32_t) p0;
                    ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy edge meta");
                    ck(cudaMemset(dout, 0x7f, (size_t) T * NH * HD * 4), "poison edge out");
                    ck(cudaMemset(dscr, 0x7f, basalt::kernels::gqa_decode_scratch_floats(cap, TW2, NH) * 4), "poison edge scr");
                    basalt::kernels::gqa_decode_attn_segs_dev(dq, NH, NKV, T, hmeta.tile0[1], dmeta, dkv, 1, true, true, dscr, cap,
                                                              dout, nullptr, nullptr, nullptr, ntl);
                    fold(ntl == 1 ? h4_edge_dev1 : h4_edge_dev2, (size_t) T * NH * HD);
                }
            }
        cudaFree(dmeta);
        cudaFree(dkv);
        free4(f4);
        cudaFree(dq);
        cudaFree(dout);
        cudaFree(dscr);
        cudaFree(dpos);
        const unsigned long long frozen_f4[4] = {0x7545bab56f2bd98dull, 0x6c1b7db9b4590806ull, 0xa68e22d996ce9692ull,
                                                 0xf2c6ed3b272a191bull};
        std::printf("nvfp4 decode hashes: %016llx %016llx %016llx (dev1 %016llx dev2 %016llx; edge host %016llx dev1 %016llx "
                    "dev2 %016llx)\n",
                    h4[0], h4[1], h4[2], h4_dev1, h4_dev2, h4_edge_host, h4_edge_dev1, h4_edge_dev2);
        const bool f4_ok = h4[0] == frozen_f4[0] && h4[1] == frozen_f4[1] && h4[2] == frozen_f4[2] && h4_dev1 == frozen_f4[2] &&
                           h4_dev2 == frozen_f4[2] && h4_edge_host == frozen_f4[3] && h4_edge_dev1 == frozen_f4[3] &&
                           h4_edge_dev2 == frozen_f4[3];
        std::printf("nvfp4 decode kernel bits against the frozen hashes: %s\n", f4_ok ? "identical" : "DIFFERENT");
        if (!f4_ok) ++fails;
    }
}

void nvfp4_decode_extra_checks(int& fails) {
    // ---- NVFP4 decode edge cases: small & split-boundary capacities, nonzero aligned cell stride cs, gated BF16 output
    // with null FP32 output, and producer-to-decode overlap inside an enabled PdlScope.
    std::mt19937 rng(271);
    const auto rf = [&]() { return (float) ((int32_t) (rng() & 0xffffu) - 32768) * (1.0f / 8192.0f); };
    // 1) Small capacities (1, 17, 31, 32, 33) and split-boundary capacities (2047, 2048, 2049), NTL=1 and NTL=2
    {
        bool ok_cap = true;
        Err ec;
        for (const int64_t cap : {1, 17, 31, 32, 33, 2047, 2048, 2049}) {
            const size_t n = (size_t) cap * NKV * HD;
            std::vector<uint8_t> ck4(n / 2), cv4(n / 2), sk4(n / 16), sv4(n / 16);
            std::vector<uint16_t> dk(n), dv(n);
            for (auto& x : ck4) x = (uint8_t) rng();
            for (auto& x : cv4) x = (uint8_t) rng();
            for (auto& x : sk4) x = (uint8_t) (rng() % 0x30);   // zero, subnormals, and normal scales up to 0.46875 (0x2f)
            for (auto& x : sv4) x = (uint8_t) (rng() % 0x30);
            for (size_t i = 0; i < n; ++i) {
                dk[i] = basalt::kernels::f16_from_f32(e2m1_value(code_at(ck4, i)) * e4m3_value(sk4[i / 16]));
                dv[i] = basalt::kernels::f16_from_f32(e2m1_value(code_at(cv4, i)) * e4m3_value(sv4[i / 16]));
            }
            const basalt::kernels::KvInt8 f4 = alloc4(n);
            ck(cudaMemcpy(f4.k, ck4.data(), ck4.size(), cudaMemcpyHostToDevice), "cap k");
            ck(cudaMemcpy(f4.v, cv4.data(), cv4.size(), cudaMemcpyHostToDevice), "cap v");
            ck(cudaMemcpy(f4.ks, sk4.data(), sk4.size(), cudaMemcpyHostToDevice), "cap ks");
            ck(cudaMemcpy(f4.vs, sv4.data(), sv4.size(), cudaMemcpyHostToDevice), "cap vs");
            const int T = (int) std::min<int64_t>(cap, 8);
            const int64_t p0 = cap - T;
            std::vector<float> hq((size_t) T * NH * HD);
            for (auto& x : hq) x = 0.5f * rf();
            float *dq = dev<float>(hq.size()), *dout = dev<float>(hq.size());
            float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, T, NH));
            ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "cap q");
            basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, f4);
            std::vector<float> host_out(hq.size()), dev_out(hq.size());
            ck(cudaMemcpy(host_out.data(), dout, host_out.size() * 4, cudaMemcpyDeviceToHost), "cap out");
            std::vector<double> ref((size_t) NH * HD);
            ref_attn(&hq[(size_t) (T - 1) * NH * HD], dk, dv, cap, ref.data());
            for (int j = 0; j < NH * HD; ++j) ec.add(host_out[(size_t) (T - 1) * NH * HD + j], ref[(size_t) j]);
            const int G = NH / NKV;
            basalt::kernels::AttnBatchMeta* dmeta = dev<basalt::kernels::AttnBatchMeta>(1);
            basalt::kernels::AttnSegKv* dkv = dev<basalt::kernels::AttnSegKv>(1);
            const basalt::kernels::AttnSegKv hkv{nullptr, nullptr, f4, {}};
            ck(cudaMemcpy(dkv, &hkv, sizeof hkv, cudaMemcpyHostToDevice), "cap kv");
            for (const int ntl : {1, 2}) {
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 1;
                hmeta.row0[1] = T;
                hmeta.tile0[1] = (T * G + R - 1) / R;
                hmeta.pos0[0] = (int32_t) p0;
                ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "cap meta");
                ck(cudaMemset(dout, 0x7f, dev_out.size() * 4), "cap poison");
                basalt::kernels::gqa_decode_attn_segs_dev(dq, NH, NKV, T, hmeta.tile0[1], dmeta, dkv, 1, true, true, dscr, cap,
                                                          dout, nullptr, nullptr, nullptr, ntl);
                ck(cudaMemcpy(dev_out.data(), dout, dev_out.size() * 4, cudaMemcpyDeviceToHost), "cap dev out");
                if (std::memcmp(host_out.data(), dev_out.data(), host_out.size() * 4) != 0) ok_cap = false;
            }
            cudaFree(dmeta);
            cudaFree(dkv);
            free4(f4);
            cudaFree(dq);
            cudaFree(dout);
            cudaFree(dscr);
        }
        std::printf("nvfp4 cache: small and boundary capacities (1..2049), max abs %.3g rel %.3g vs double, ntl=1,2 bitwise host: %s\n",
                    ec.abs, ec.rel, ok_cap ? "yes" : "NO");
        if (ec.abs > 1e-3 || !ok_cap) ++fails;
    }
    // 2) Nonzero 16-byte-aligned cell stride cs (interleaved pooled layout) + gated BF16 output with null FP32 out
    {
        const int64_t cap = 512;
        const size_t n = (size_t) cap * NKV * HD;
        const size_t k_row = (size_t) NKV * (HD / 2), s_row = (size_t) NKV * (HD / 16);
        const int64_t cs = (int64_t) (2 * k_row + 2 * s_row + 16);   // 1168 B: 16-byte aligned with extra gap
        std::vector<uint8_t> ck4(n / 2), cv4(n / 2), sk4(n / 16), sv4(n / 16), pool((size_t) cap * (size_t) cs, 0xee);
        for (auto& x : ck4) x = (uint8_t) rng();
        for (auto& x : cv4) x = (uint8_t) rng();
        for (auto& x : sk4) x = (uint8_t) (rng() % 0x7f);
        for (auto& x : sv4) x = (uint8_t) (rng() % 0x7f);
        for (int64_t c = 0; c < cap; ++c) {
            uint8_t* dst = pool.data() + (size_t) c * (size_t) cs;
            std::memcpy(dst, ck4.data() + (size_t) c * k_row, k_row);
            std::memcpy(dst + k_row, cv4.data() + (size_t) c * k_row, k_row);
            std::memcpy(dst + 2 * k_row, sk4.data() + (size_t) c * s_row, s_row);
            std::memcpy(dst + 2 * k_row + s_row, sv4.data() + (size_t) c * s_row, s_row);
        }
        const basalt::kernels::KvInt8 tight = alloc4(n);
        ck(cudaMemcpy(tight.k, ck4.data(), ck4.size(), cudaMemcpyHostToDevice), "cs tk");
        ck(cudaMemcpy(tight.v, cv4.data(), cv4.size(), cudaMemcpyHostToDevice), "cs tv");
        ck(cudaMemcpy(tight.ks, sk4.data(), sk4.size(), cudaMemcpyHostToDevice), "cs tks");
        ck(cudaMemcpy(tight.vs, sv4.data(), sv4.size(), cudaMemcpyHostToDevice), "cs tvs");
        uint8_t* dpool = dev<uint8_t>(pool.size());
        ck(cudaMemcpy(dpool, pool.data(), pool.size(), cudaMemcpyHostToDevice), "cs pool");
        basalt::kernels::KvInt8 strided;
        strided.k = reinterpret_cast<int8_t*>(dpool);
        strided.v = reinterpret_cast<int8_t*>(dpool + k_row);
        strided.ks = reinterpret_cast<uint16_t*>(dpool + 2 * k_row);
        strided.vs = reinterpret_cast<uint16_t*>(dpool + 2 * k_row + s_row);
        strided.fp4 = true;
        strided.cs = cs;
        const int T = 8;
        std::vector<float> hq((size_t) T * NH * HD), hgate((size_t) T * NH * 2 * HD);
        for (auto& x : hq) x = rf();
        for (auto& x : hgate) x = rf();
        float *dq = dev<float>(hq.size()), *dg = dev<float>(hgate.size()), *do1 = dev<float>(hq.size()), *do2 = dev<float>(hq.size());
        uint16_t* dg16 = dev<uint16_t>(hq.size());
        float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, T, NH));
        ck(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "cs q");
        ck(cudaMemcpy(dg, hgate.data(), hgate.size() * 4, cudaMemcpyHostToDevice), "cs gate");
        basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, cap - T, T, dscr, cap, do1, nullptr, nullptr, tight);
        basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, cap - T, T, dscr, cap, do2, nullptr, nullptr, strided);
        std::vector<float> o1(hq.size()), o2(hq.size());
        ck(cudaMemcpy(o1.data(), do1, o1.size() * 4, cudaMemcpyDeviceToHost), "cs o1");
        ck(cudaMemcpy(o2.data(), do2, o2.size() * 4, cudaMemcpyDeviceToHost), "cs o2");
        bool cs_ok = std::memcmp(o1.data(), o2.data(), o1.size() * 4) == 0;
        // Also check NTL=2 strided + gated BF16 output with null FP32 out
        const int G = NH / NKV;
        basalt::kernels::AttnBatchMeta* dmeta = dev<basalt::kernels::AttnBatchMeta>(1);
        basalt::kernels::AttnSegKv* dkv = dev<basalt::kernels::AttnSegKv>(1);
        basalt::kernels::AttnBatchMeta hmeta{};
        hmeta.n = 1;
        hmeta.row0[1] = T;
        hmeta.tile0[1] = (T * G + 31) / 32;
        hmeta.pos0[0] = (int32_t) (cap - T);
        const basalt::kernels::AttnSegKv hkv{nullptr, nullptr, strided, {}};
        ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "cs meta");
        ck(cudaMemcpy(dkv, &hkv, sizeof hkv, cudaMemcpyHostToDevice), "cs kv");
        ck(cudaMemset(dg16, 0xab, hq.size() * 2), "cs g16 poison");
        basalt::kernels::gqa_decode_attn_segs_dev(dq, NH, NKV, T, hmeta.tile0[1], dmeta, dkv, 1, true, true, dscr, cap, nullptr,
                                                  nullptr, dg, dg16, 2);
        std::vector<uint16_t> g16(hq.size());
        ck(cudaMemcpy(g16.data(), dg16, g16.size() * 2, cudaMemcpyDeviceToHost), "cs g16");
        bool gate_ok = true;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < NH; ++h)
                for (int d = 0; d < HD; ++d) {
                    const size_t idx = ((size_t) t * NH + h) * HD + d;
                    const float gv = hgate[((size_t) t * NH + h) * 2 * HD + HD + d];
                    const float want = o1[idx] / (1.0f + std::exp(-gv));
                    const float got_f = f32_from_bf16(g16[idx]);
                    if (!std::isfinite(got_f) || std::fabs(got_f - want) > std::max(1e-2f, 2e-2f * std::fabs(want)))
                        gate_ok = false;
                }
        std::printf("nvfp4 cache: strided cs=%lld bitwise tight (%s) and gated BF16 with null out (%s)\n", (long long) cs,
                    cs_ok ? "yes" : "NO", gate_ok ? "yes" : "NO");
        if (!cs_ok || !gate_ok) ++fails;
        cudaFree(dmeta);
        cudaFree(dkv);
        free4(tight);
        cudaFree(dpool);
        cudaFree(dq);
        cudaFree(dg);
        cudaFree(do1);
        cudaFree(do2);
        cudaFree(dg16);
        cudaFree(dscr);
    }
    // 3) PDL-enabled producer-to-decode parity under PdlScope: attn_qk_prepare -> gqa_decode_attn across chunk
    // boundaries at both cap=4096 (NTL=1) and cap=8192 (NTL=2 for T >= 5), poisoning producer outputs before PDL.
    {
        const int Tmax = 16;
        std::vector<float> hqf((size_t) Tmax * NH * 2 * HD), hk((size_t) Tmax * NKV * HD), hv(hk.size()), hn(HD, 1.0f);
        for (auto& x : hqf) x = rf();
        for (auto& x : hk) x = rf();
        for (auto& x : hv) x = rf();
        float *dqf = dev<float>(hqf.size()), *dk = dev<float>(hk.size()), *dv = dev<float>(hv.size()), *dn = dev<float>(HD),
              *dqo = dev<float>((size_t) Tmax * NH * HD), *do1 = dev<float>((size_t) Tmax * NH * HD),
              *do2 = dev<float>((size_t) Tmax * NH * HD);
        int32_t* dpos = dev<int32_t>((size_t) Tmax * 3);
        ck(cudaMemcpy(dqf, hqf.data(), hqf.size() * 4, cudaMemcpyHostToDevice), "pdl qf");
        ck(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "pdl k");
        ck(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "pdl v");
        ck(cudaMemcpy(dn, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice), "pdl n");
        basalt::kernels::RopeSpec rope;
        rope.rot = ROT;
        rope.theta = 1e7f;
        cudaStream_t st = nullptr;
        ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "pdl stream");
        bool pdl_ok = true;
        long total_pdl = 0, expected_pdl = 0;
        for (const int64_t cap : {4096, 8192}) {
            const size_t n = (size_t) cap * NKV * HD;
            const size_t scr_floats = basalt::kernels::gqa_decode_scratch_floats(cap, Tmax, NH);
            float* dscr = dev<float>(scr_floats);
            const basalt::kernels::KvInt8 f4_plain = alloc4(n), f4_pdl = alloc4(n);
            ck(cudaMemset(f4_plain.k, 0x35, n / 2), "pdl pk");
            ck(cudaMemset(f4_plain.v, 0x24, n / 2), "pdl pv");
            ck(cudaMemset(f4_plain.ks, 0x30, n / 16), "pdl pks");
            ck(cudaMemset(f4_plain.vs, 0x30, n / 16), "pdl pvs");
            ck(cudaMemcpy(f4_pdl.k, f4_plain.k, n / 2, cudaMemcpyDeviceToDevice), "pdl ck");
            ck(cudaMemcpy(f4_pdl.v, f4_plain.v, n / 2, cudaMemcpyDeviceToDevice), "pdl cv");
            ck(cudaMemcpy(f4_pdl.ks, f4_plain.ks, n / 16, cudaMemcpyDeviceToDevice), "pdl cks");
            ck(cudaMemcpy(f4_pdl.vs, f4_plain.vs, n / 16, cudaMemcpyDeviceToDevice), "pdl cvs");
            ck(cudaDeviceSynchronize(), "pdl init sync");
            for (const int T : {1, 5, 16})
                for (const int64_t p0 : {0, 1, 31, 32, 33, 63, 64}) {
                    std::vector<int32_t> pos((size_t) T * 3);
                    for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = (int32_t) (p0 + t);
                    ck(cudaMemcpyAsync(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, st), "pdl pos");
                    basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, T, NH, NKV, dqo, nullptr, nullptr, p0, st,
                                                     256, true, 0, nullptr, f4_plain);
                    basalt::kernels::gqa_decode_attn(dqo, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, do1, st, nullptr, f4_plain);
                    // Poison intermediate producer/scratch/output buffers on st so premature reads cannot inherit plain results
                    ck(cudaMemsetAsync(dqo, 0x7f, (size_t) T * NH * HD * 4, st), "pdl poison q");
                    ck(cudaMemsetAsync(dscr, 0x7f, scr_floats * 4, st), "pdl poison scr");
                    ck(cudaMemsetAsync(do2, 0x7f, (size_t) T * NH * HD * 4, st), "pdl poison out");
                    {
                        basalt::kernels::pdl_count() = 0;
                        basalt::kernels::PdlScope scope(true, true);
                        basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, T, NH, NKV, dqo, nullptr, nullptr, p0,
                                                         st, 256, true, 0, nullptr, f4_pdl);
                        basalt::kernels::gqa_decode_attn(dqo, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, do2, st, nullptr, f4_pdl);
                        if (basalt::kernels::pdl_count() != 2) pdl_ok = false;
                        total_pdl += basalt::kernels::pdl_count();
                        expected_pdl += 2;
                    }
                    ck(cudaStreamSynchronize(st), "pdl sync");
                    std::vector<float> a((size_t) T * NH * HD), b((size_t) T * NH * HD);
                    ck(cudaMemcpy(a.data(), do1, a.size() * 4, cudaMemcpyDeviceToHost), "pdl a");
                    ck(cudaMemcpy(b.data(), do2, b.size() * 4, cudaMemcpyDeviceToHost), "pdl b");
                    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) pdl_ok = false;
                }
            free4(f4_plain);
            free4(f4_pdl);
            cudaFree(dscr);
        }
        std::printf("nvfp4 cache: PDL-enabled producer-to-decode parity bitwise plain (%ld/%ld PDL launches, cap=4096,8192): %s\n",
                    total_pdl, expected_pdl, (pdl_ok && total_pdl == expected_pdl) ? "yes" : "NO");
        if (!pdl_ok || total_pdl != expected_pdl) ++fails;
        // Long-context cap=16384 (n_chunks=512 > 4*64): verifies large-SM upstream PDL skip (pdl_count=1 for partial
        // waves, 2 for full waves / smaller GPUs) stays bitwise identical to plain launch under poisoned buffers.
        {
            const int64_t cap = 16384;
            const size_t n = (size_t) cap * NKV * HD;
            const size_t scr_floats = basalt::kernels::gqa_decode_scratch_floats(cap, Tmax, NH);
            float* dscr = dev<float>(scr_floats);
            auto fill4 = [&](const basalt::kernels::KvInt8& f, size_t ne) {
                ck(cudaMemset(f.k, 0x35, ne / 2), "pdl16 k");
                ck(cudaMemset(f.v, 0x24, ne / 2), "pdl16 v");
                ck(cudaMemset(f.ks, 0x30, ne / 16), "pdl16 ks");
                ck(cudaMemset(f.vs, 0x30, ne / 16), "pdl16 vs");
            };
            const basalt::kernels::KvInt8 f4_plain = alloc4(n), f4_pdl = alloc4(n);
            fill4(f4_plain, n);
            fill4(f4_pdl, n);
            ck(cudaDeviceSynchronize(), "pdl16 init sync");
            const int sms = basalt::kernels::cuda_launch::device_sms(st);
            bool pdl16_ok = true;
            long total16 = 0, expect16 = 0;
            for (const int T : {1, 5, 16}) {
                const int tiles = (T * (NH / NKV) + 15) / 16;
                const int ntl = tiles > 1 ? 2 : 1;
                const int64_t ctas = (int64_t) 64 * NKV * ((tiles + ntl - 1) / ntl);
                const bool skip_mma = sms > 0 && ctas < (int64_t) (ntl == 1 ? 4 : 2) * sms;
                const long want = skip_mma ? 1 : 2;
                for (const int64_t p0 : {0, 31, 32, 16368}) {
                    std::vector<int32_t> pos((size_t) T * 3);
                    for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = (int32_t) (p0 + t);
                    ck(cudaMemcpyAsync(dpos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice, st), "pdl16 pos");
                    basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, T, NH, NKV, dqo, nullptr, nullptr, p0, st,
                                                     256, true, 0, nullptr, f4_plain);
                    basalt::kernels::gqa_decode_attn(dqo, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, do1, st, nullptr, f4_plain);
                    ck(cudaMemsetAsync(dqo, 0x7f, (size_t) T * NH * HD * 4, st), "pdl16 poison q");
                    ck(cudaMemsetAsync(dscr, 0x7f, scr_floats * 4, st), "pdl16 poison scr");
                    ck(cudaMemsetAsync(do2, 0x7f, (size_t) T * NH * HD * 4, st), "pdl16 poison out");
                    {
                        basalt::kernels::pdl_count() = 0;
                        basalt::kernels::PdlScope scope(true, true);
                        basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, T, NH, NKV, dqo, nullptr, nullptr, p0,
                                                         st, 256, true, 0, nullptr, f4_pdl);
                        basalt::kernels::gqa_decode_attn(dqo, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, do2, st, nullptr, f4_pdl);
                        if (basalt::kernels::pdl_count() != want) pdl16_ok = false;
                        total16 += basalt::kernels::pdl_count();
                        expect16 += want;
                    }
                    ck(cudaStreamSynchronize(st), "pdl16 sync");
                    std::vector<float> a((size_t) T * NH * HD), b((size_t) T * NH * HD);
                    ck(cudaMemcpy(a.data(), do1, a.size() * 4, cudaMemcpyDeviceToHost), "pdl16 a");
                    ck(cudaMemcpy(b.data(), do2, b.size() * 4, cudaMemcpyDeviceToHost), "pdl16 b");
                    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) pdl16_ok = false;
                }
            }
            // 1-KV-head DevDecSegs (grid=64 CTAs) exercises the skip branch even on 36-SM GPUs for both NTL=1 and
            // NTL=2, plus first-in-scope PdlScope(true, true) to verify pdl_consume_plain() keeps merge on PDL.
            constexpr int NH1 = 6, NKV1 = 1;
            const int64_t p1 = 16383;
            const size_t n1 = (size_t) cap * NKV1 * HD;
            const basalt::kernels::KvInt8 f4_1p = alloc4(n1), f4_1d = alloc4(n1);
            fill4(f4_1p, n1);
            fill4(f4_1d, n1);
            basalt::kernels::AttnBatchMeta hmeta{};
            hmeta.n = 1;
            hmeta.row0[1] = 1;
            hmeta.tile0[1] = 1;
            hmeta.pos0[0] = (int32_t) p1;
            basalt::kernels::AttnSegKv hkv{nullptr, nullptr, f4_1d, {}};
            basalt::kernels::AttnBatchMeta* dmeta = nullptr;
            basalt::kernels::AttnSegKv* dkv = nullptr;
            ck(cudaMalloc(&dmeta, sizeof hmeta), "pdl16 meta");
            ck(cudaMalloc(&dkv, sizeof hkv), "pdl16 kv");
            ck(cudaMemcpy(dmeta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "pdl16 cmeta");
            ck(cudaMemcpy(dkv, &hkv, sizeof hkv, cudaMemcpyHostToDevice), "pdl16 ckv");
            const int32_t pos1[3] = {(int32_t) p1, (int32_t) p1, (int32_t) p1};
            ck(cudaMemcpyAsync(dpos, pos1, sizeof pos1, cudaMemcpyHostToDevice, st), "pdl16 pos1");
            basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, 1, NH1, NKV1, dqo, nullptr, nullptr, p1, st,
                                             256, true, 0, nullptr, f4_1p);
            basalt::kernels::gqa_decode_attn(dqo, nullptr, nullptr, NH1, NKV1, p1, 1, dscr, cap, do1, st, nullptr, f4_1p);
            ck(cudaStreamSynchronize(st), "pdl16 ref1 sync");
            std::vector<float> ref1((size_t) NH1 * HD), got1((size_t) NH1 * HD);
            ck(cudaMemcpy(ref1.data(), do1, ref1.size() * 4, cudaMemcpyDeviceToHost), "pdl16 ref1");
            for (const int ntl : {1, 2}) {
                const bool skip_dev = sms > 0 && 64 < (ntl == 1 ? 4 : 2) * sms;
                const long want_dev = skip_dev ? 1 : 2;
                ck(cudaMemsetAsync(dqo, 0x7f, (size_t) NH1 * HD * 4, st), "pdl16 poison q1");
                ck(cudaMemsetAsync(dscr, 0x7f, scr_floats * 4, st), "pdl16 poison scr1");
                ck(cudaMemsetAsync(do2, 0x7f, (size_t) NH1 * HD * 4, st), "pdl16 poison out1");
                {
                    basalt::kernels::pdl_count() = 0;
                    basalt::kernels::PdlScope scope(true, true);
                    basalt::kernels::attn_qk_prepare(dqf, dk, dv, dn, dn, 1e-6f, rope, dpos, 1, NH1, NKV1, dqo, nullptr, nullptr, p1,
                                                     st, 256, true, 0, nullptr, f4_1d);
                    basalt::kernels::gqa_decode_attn_segs_dev(dqo, NH1, NKV1, 1, 1, dmeta, dkv, 1, true, true, dscr, cap, do2, st,
                                                              nullptr, nullptr, ntl);
                    if (basalt::kernels::pdl_count() != want_dev) pdl16_ok = false;
                    total16 += basalt::kernels::pdl_count();
                    expect16 += want_dev;
                }
                ck(cudaStreamSynchronize(st), "pdl16 dev1 sync");
                ck(cudaMemcpy(got1.data(), do2, got1.size() * 4, cudaMemcpyDeviceToHost), "pdl16 got1");
                if (std::memcmp(ref1.data(), got1.data(), ref1.size() * 4) != 0) pdl16_ok = false;
                // First-in-scope decode call: pdl_consume_plain() must consume first_plain so merge still uses PDL (count == 1).
                ck(cudaMemsetAsync(dscr, 0x7f, scr_floats * 4, st), "pdl16 poison scr2");
                ck(cudaMemsetAsync(do2, 0x7f, (size_t) NH1 * HD * 4, st), "pdl16 poison out2");
                {
                    basalt::kernels::pdl_count() = 0;
                    basalt::kernels::PdlScope scope(true, true);
                    basalt::kernels::gqa_decode_attn_segs_dev(dqo, NH1, NKV1, 1, 1, dmeta, dkv, 1, true, true, dscr, cap, do2, st,
                                                              nullptr, nullptr, ntl);
                    if (basalt::kernels::pdl_count() != 1) pdl16_ok = false;
                    total16 += basalt::kernels::pdl_count();
                    expect16 += 1;
                }
                ck(cudaStreamSynchronize(st), "pdl16 dev2 sync");
                ck(cudaMemcpy(got1.data(), do2, got1.size() * 4, cudaMemcpyDeviceToHost), "pdl16 got2");
                if (std::memcmp(ref1.data(), got1.data(), ref1.size() * 4) != 0) pdl16_ok = false;
            }
            cudaFree(dmeta);
            cudaFree(dkv);
            free4(f4_1p);
            free4(f4_1d);
            free4(f4_plain);
            free4(f4_pdl);
            cudaFree(dscr);
            std::printf("nvfp4 cache: long-ctx cap=16384 PDL-skip parity bitwise plain (%ld/%ld PDL launches, sms=%d): %s\n",
                        total16, expect16, sms, (pdl16_ok && total16 == expect16) ? "yes" : "NO");
            if (!pdl16_ok || total16 != expect16) ++fails;
        }
        cudaStreamDestroy(st);
        cudaFree(dqf);
        cudaFree(dk);
        cudaFree(dv);
        cudaFree(dn);
        cudaFree(dqo);
        cudaFree(do1);
        cudaFree(do2);
        cudaFree(dpos);
    }
}

}  // namespace gqa_attn_parity_test
