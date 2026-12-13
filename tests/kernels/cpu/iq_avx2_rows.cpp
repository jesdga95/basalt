// tests/kernels/cpu/iq_avx2_rows.cpp - iq_avx2_test row cases: Q2_0 down rows, the native Q8_K quantizer and exact multi-token
// gate/up dispatch.
#include "iq_avx2_test.hpp"

namespace iq_avx2_test {
int iq_rows_cases(bool vnni, bool avx512, int& bad, int& compared, std::mt19937& rng, std::normal_distribution<float>& nd) {
    // ---- Q2_0 down rows (the pool's ActQ activations): 64-value blocks of 18 bytes, value i in byte i/4 bits 2*(i%4)
    {
        constexpr int NB = FF / 64;
        constexpr size_t ROW = (size_t) NB * 18;
        Stats st, st512;
        int q2_512_diff = 0;
        for (int mode = 0; mode < 3; ++mode) {   // random, all codes 3, random codes with activations at +-127
            std::vector<uint8_t> blob(ROW * (size_t) H);
            std::mt19937_64 wr(2300 + (uint64_t) mode);
            for (auto& b : blob) b = mode == 1 ? 0xFF : (uint8_t) wr();
            for (size_t b = 0; b + 18 <= blob.size(); b += 18) {
                const uint16_t d = (uint16_t) (0x2800 + (blob[b] & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<cpu::ActQ> a(MAXT);
            std::vector<float> h(FF);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::act_quant_q8_1_avx2(h.data(), FF, a[(size_t) t]);
                if (avx512) {   // the AVX-512 quantizer is the same rule
                    cpu::ActQ a512;
                    cpu::act_quant_q8_1(h.data(), FF, a512);
                    ++compared;
                    const cpu::ActQ& a2 = a[(size_t) t];
                    bool same = a512.nchunks == a2.nchunks && !std::memcmp(a512.q, a2.q, FF);
                    for (int c = 0; same && c < a2.nchunks; ++c)
                        same = !std::memcmp(&a512.scale[c], &a2.scale[c], 4) && a512.sum[c] == a2.sum[c];
                    if (!same) {
                        std::printf("MISMATCH act_quant avx512 mode %d token %d\n", mode, t);
                        ++bad;
                    }
                }
            }
            const cpu::ActQ* ap[MAXT];
            for (int t = 0; t < MAXT; ++t) ap[t] = &a[(size_t) t];
            for (int nt = 1; nt <= MAXT; ++nt) {
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H));
                float *pb[MAXT], *pv[MAXT];
                for (int t = 0; t < nt; ++t) { pb[t] = ob[(size_t) t].data(); pv[t] = ov[(size_t) t].data(); }
                cpu::q2_0_gguf_rows_multi_avx2_base(blob.data(), ROW, NB, ap, nt, pb, 0, H);
                if (avx512) {   // the AVX-512 rows give the same bits
                    std::vector<std::vector<float>> oa(nt, std::vector<float>(H));
                    float* pa[MAXT];
                    for (int t = 0; t < nt; ++t) pa[t] = oa[(size_t) t].data();
                    cpu::q2_0_gguf_rows_multi(blob.data(), ROW, NB, ap, nt, pa, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pa[t], pb[t], H * 4)) ++q2_512_diff;
                        for (int r = 0; r < H; ++r) st512.add(pa[t][r], pb[t][r]);
                    }
                }
                if (vnni) {
                    cpu::q2_0_gguf_rows_multi_avx2_vnni(blob.data(), ROW, NB, ap, nt, pv, 0, H);
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pb[t], pv[t], H * 4)) { std::printf("MISMATCH Q2_0 down nt %d mode %d token %d\n", nt, mode, t); ++bad; }
                    }
                }
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::q2_0_gguf_rows_multi_avx2_vnni : cpu::q2_0_gguf_rows_multi_avx2_base;
                    float* const* full = v ? pv : pb;
                    std::vector<float> one(H, 0.f);
                    for (int t = 0; t < nt; ++t) {
                        float* op[1] = {one.data()};
                        fn(blob.data(), ROW, NB, ap + t, 1, op, 0, H);
                        ++compared;
                        if (std::memcmp(op[0], full[t], H * 4)) { std::printf("MISMATCH Q2_0 down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt); ++bad; }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), ROW, NB, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) { std::printf("MISMATCH Q2_0 down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t); ++bad; }
                    }
                }
                for (int r : {0, 5, 1234, H - 1}) {   // (code - 1) * d_w * q * scale, in double
                    const uint8_t* row = blob.data() + (size_t) r * ROW;
                    for (int t = 0; t < nt; ++t) {
                        double want = 0;
                        for (int b = 0; b < NB; ++b) {
                            uint16_t dh;
                            std::memcpy(&dh, row + b * 18, 2);
                            const double dw = ggml_fp16_to_fp32(dh);
                            for (int i = 0; i < 64; ++i) {
                                const int code = (row[b * 18 + 2 + i / 4] >> (2 * (i % 4))) & 3;
                                want += dw * (code - 1) * (double) a[(size_t) t].q[b * 64 + i] * (double) a[(size_t) t].scale[(b * 64 + i) / 32];
                            }
                        }
                        st.add(pb[t][r], want);
                    }
                }
            }
        }
        std::printf("  Q2_0 down rows: vs double reference: max abs %.3g rel %.3g\n", st.max_abs, st.max_rel);
        if (st.max_rel > 1e-3) { std::printf("REFERENCE ERROR too large for Q2_0 down\n"); ++bad; }
        if (avx512) {
            std::printf("  Q2_0 down rows: avx512 vs avx2: %d tokens differ, max abs %.3g rel %.3g\n", q2_512_diff, st512.max_abs, st512.max_rel);
            if (st512.max_rel > 1e-3) { std::printf("AVX-512 Q2_0 down rows too far from AVX2\n"); ++bad; }
        }
    }
    // Q8_K hidden activation quantization (`native_quant_h`) and exact multi-token IQ down rows (`iq_exact_256_rows`
    // and `native_down_rows`) against ggml's scalar quantizer and single-token vec_dot, bit for bit.
    {
        constexpr int kRows = 256, kCols = 2304;
        const auto* qa = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
        std::vector<float> h(kCols);
        std::vector<uint8_t> hgot(cpu::kNativeHBytes), href(cpu::kNativeHBytes);
        cpu::NativeFmt qf{};
        std::string qerr;
        if (!cpu::native_fmt(16, 16, kRows, kCols, qf, qerr)) {
            std::printf("native_fmt(16, 16): %s\n", qerr.c_str());
            return 1;
        }
        size_t qdiff = 0;
        for (int trial = 0; trial < 16; ++trial) {
            for (auto& v : h) v = trial == 0 ? 0.f : nd(rng);
            cpu::native_quant_h(qf, h.data(), hgot.data());
            qa->from_float(h.data(), href.data(), kCols);
            qdiff += std::memcmp(hgot.data(), href.data(), qf.h_bytes) != 0;
        }
        if (qdiff) { std::printf("FAIL: native_quant_h Q8_K differs from ggml ref (%zu trials)\n", qdiff); ++bad; }

        for (int type : {16, 17, 18, 21, 22, 23}) {
            cpu::NativeFmt f{};
            std::string err;
            if (!cpu::native_fmt(type, type, kRows, kCols, f, err)) {
                std::printf("native_fmt(%d, %d): %s\n", type, type, err.c_str());
                return 1;
            }
            std::vector<uint8_t> blob(f.bytes);
            fill(blob, type, 700 + (uint64_t) type, 0);
            std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes));
            const void* hp[MAXT];
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : h) v = nd(rng);
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                hp[t] = hq[(size_t) t].data();
            }
            const auto* tc = ggml_get_type_traits_cpu((ggml_type) type);
            std::vector<std::vector<float>> ref(MAXT, std::vector<float>(kRows));
            for (int t = 0; t < MAXT; ++t)
                for (int r = 0; r < kRows; ++r)
                    tc->vec_dot(kCols, &ref[(size_t) t][(size_t) r], 0,
                                blob.data() + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);

            size_t exact_diff = 0;
            constexpr float kGuard = -777.f;
            constexpr int r0 = 7, r1 = kRows - 11;
            for (int nt = 1; nt <= MAXT; ++nt) {
                std::vector<std::vector<float>> out(nt, std::vector<float>(kRows, kGuard));
                float* op[MAXT];
                for (int t = 0; t < nt; ++t) op[t] = out[(size_t) t].data();
                for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                    auto fn = v ? cpu::iq_exact_256_rows_vnni : cpu::iq_exact_256_rows_base;
                    for (int t = 0; t < nt; ++t) std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                    fn(type, blob.data() + f.down_off, f.d_row, kCols, hp, nt, op, r0, r1);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < kRows; ++r) {
                            const float want = (r >= r0 && r < r1) ? ref[(size_t) t][(size_t) r] : kGuard;
                            exact_diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                        }
                    ++compared;
                }
                for (int t = 0; t < nt; ++t) std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                cpu::native_down_rows(f, blob.data(), hp, nt, op, r0, r1);
                for (int t = 0; t < nt; ++t)
                    for (int r = 0; r < kRows; ++r) {
                        const float want = (r >= r0 && r < r1) ? ref[(size_t) t][(size_t) r] : kGuard;
                        exact_diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                    }
            }
            if (exact_diff) {
                std::printf("FAIL: type %d exact down rows differ from ggml (%zu values)\n", type, exact_diff);
                ++bad;
            }
        }
        std::printf("  exact IQ down rows & Q8_K quant_h (cols=%d): %s\n", kCols, bad ? "FAIL" : "bit-exact ok");
    }
    // Exact multi-token AVX2 IQ gate/up dispatch (limit, softcap, GELU; uniform & mixed) + multi-chunk nt/edge checks.
    {
        constexpr int kCols = 512, kRows = 256, kMaxNt = 13;
        std::vector<std::vector<uint8_t>> acts(kMaxNt, std::vector<uint8_t>(cpu::kNativeActBytes));
        std::vector<std::vector<float>> actf(kMaxNt, std::vector<float>(kCols));
        const void* ap[kMaxNt];
        for (int t = 0; t < kMaxNt; ++t) {
            std::vector<float> x(kCols);
            for (auto& v : x) v = nd(rng);
            cpu::quantize_q8_K_avx2(x.data(), acts[(size_t) t].data(), kCols);
            dequant_q8_K(acts[(size_t) t].data(), actf[(size_t) t].data(), kCols);
            ap[t] = acts[(size_t) t].data();
        }
        const auto run_pair = [&](int gu_type, int up_type) {
            cpu::NativeFmt base_f{};
            std::string err;
            if (!cpu::native_fmt(gu_type, gu_type, kCols, kRows, base_f, err, 0.f, up_type)) {
                std::printf("native_fmt(%d, %d): %s\n", gu_type, up_type, err.c_str());
                ++bad;
                return;
            }
            std::vector<uint8_t> blob(base_f.bytes);
            fill(blob, gu_type, 900 + (uint64_t) gu_type * 31 + (uint64_t) up_type, 0);
            if (up_type != gu_type) {
                std::vector<uint8_t> up_blob(base_f.up_row * (size_t) kRows);
                fill(up_blob, up_type, 1300 + (uint64_t) up_type, 0);
                std::memcpy(blob.data() + base_f.up_off, up_blob.data(), up_blob.size());
            }
            const auto* tg = ggml_get_type_traits_cpu((ggml_type) gu_type);
            const auto* tu = ggml_get_type_traits_cpu((ggml_type) up_type);
            const auto* tr = ggml_get_type_traits((ggml_type) gu_type);
            std::vector<std::vector<float>> g_ref(kMaxNt, std::vector<float>(kRows)),
                u_ref(kMaxNt, std::vector<float>(kRows));
            for (int t = 0; t < kMaxNt; ++t)
                for (int r = 0; r < kRows; ++r) {
                    tg->vec_dot(kCols, &g_ref[(size_t) t][(size_t) r], 0, blob.data() + (size_t) r * base_f.gu_row, 0,
                                ap[t], 0, 1);
                    tu->vec_dot(kCols, &u_ref[(size_t) t][(size_t) r], 0,
                                blob.data() + base_f.up_off + (size_t) r * base_f.up_row, 0, ap[t], 0, 1);
                }

            constexpr float kGuard = -777.f;
            constexpr int r0 = 5, r1 = kRows - 7;
            if (gu_type == up_type) {
                Stats st;
                std::vector<float> wrow(kCols);
                for (int nt : {-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}) {
                    std::vector<std::vector<float>> out(kMaxNt, std::vector<float>(kRows, kGuard));
                    float* op[kMaxNt];
                    for (int t = 0; t < kMaxNt; ++t) op[t] = out[(size_t) t].data();
                    for (int v = 0; v < (vnni ? 2 : 1); ++v) {
                        auto fn = v ? cpu::iq_exact_256_rows_vnni : cpu::iq_exact_256_rows_base;
                        for (int t = 0; t < kMaxNt; ++t)
                            std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                        fn(gu_type, blob.data(), base_f.gu_row, kCols, ap, nt, op, r0, r1);
                        size_t diff = 0;
                        for (int t = 0; t < kMaxNt; ++t)
                            for (int r = 0; r < kRows; ++r) {
                                const float want = (t < nt && r >= r0 && r < r1) ? g_ref[(size_t) t][(size_t) r] : kGuard;
                                diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                            }
                        ++compared;
                        if (diff) {
                            std::printf("FAIL: iq_exact_256_rows(%d) %s nt=%d differs (%zu)\n", gu_type,
                                        v ? "vnni" : "base", nt, diff);
                            ++bad;
                        }
                        if (nt == 6 && v == 0) {
                            for (int r : {r0, r0 + 17, r1 - 1}) {
                                tr->to_float(blob.data() + (size_t) r * base_f.gu_row, wrow.data(), kCols);
                                for (int t = 0; t < nt; ++t) {
                                    double want = 0;
                                    for (int i = 0; i < kCols; ++i)
                                        want += (double) wrow[(size_t) i] * (double) actf[(size_t) t][(size_t) i];
                                    st.add(out[(size_t) t][(size_t) r], want);
                                }
                            }
                        }
                    }
                    if (nt >= 2 && nt <= 8) {
                        const void* rap[kMaxNt];
                        for (int t = 0; t < nt; ++t) rap[t] = ap[nt - 1 - t];
                        for (int t = 0; t < nt; ++t)
                            std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                        cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, rap, nt, op, r0, r1);
                        size_t pos_diff = 0;
                        for (int t = 0; t < nt; ++t)
                            for (int r = r0; r < r1; ++r)
                                pos_diff += std::memcmp(&out[(size_t) t][(size_t) r],
                                                        &g_ref[(size_t) (nt - 1 - t)][(size_t) r], 4) != 0;
                        ++compared;
                        if (pos_diff) {
                            std::printf("FAIL: iq_exact_256_rows(%d) position invariance nt=%d (%zu)\n", gu_type, nt,
                                        pos_diff);
                            ++bad;
                        }
                    }
                }
                // Empty row-range no-op (r0 >= r1).
                std::vector<std::vector<float>> out_empty(4, std::vector<float>(kRows, kGuard));
                float* op_e[4];
                for (int t = 0; t < 4; ++t) op_e[t] = out_empty[(size_t) t].data();
                cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, ap, 4, op_e, 10, 10);
                cpu::iq_exact_256_rows(gu_type, blob.data(), base_f.gu_row, kCols, ap, 4, op_e, 12, 10);
                for (int t = 0; t < 4; ++t)
                    for (float v : out_empty[(size_t) t])
                        if (std::memcmp(&v, &kGuard, 4) != 0) {
                            std::printf("FAIL: iq_exact_256_rows(%d) empty range wrote sentinel\n", gu_type);
                            ++bad;
                            break;
                        }
                std::printf("  exact IQ256 type %2d vs double ref: max abs %.3g rel %.3g\n", gu_type, st.max_abs,
                            st.max_rel);
                if (st.max_rel > 1e-4) {
                    std::printf("FAIL: exact IQ256 type %d double ref rel %.3g > 1e-4\n", gu_type, st.max_rel);
                    ++bad;
                }
            }

            struct ModeCfg {
                const char* name;
                float limit;
                float gcap;
                float ucap;
                bool gelu;
            };
            const ModeCfg cfgs[] = {
                {"limit=7", 7.f, 0.f, 0.f, false},
                {"softcap", 0.f, 20.f, 30.f, false},
                {"gelu", 0.f, 0.f, 0.f, true},
            };
            for (const ModeCfg& cfg : cfgs) {
                cpu::NativeFmt f = base_f;
                f.swiglu_limit = cfg.limit;
                f.gate_softcap = cfg.gcap;
                f.up_softcap = cfg.ucap;
                f.gelu = cfg.gelu;
                const cpu::SwiGlu glu{f.swiglu_limit, f.gate_softcap, f.up_softcap, f.gelu};
                for (int nt : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13}) {
                    std::vector<std::vector<float>> out(kMaxNt, std::vector<float>(kRows, kGuard));
                    float* op[kMaxNt];
                    for (int t = 0; t < kMaxNt; ++t) op[t] = out[(size_t) t].data();
                    cpu::native_gu_rows(f, blob.data(), ap, nt, op, r0, r1);
                    size_t diff = 0;
                    for (int t = 0; t < kMaxNt; ++t)
                        for (int r = 0; r < kRows; ++r) {
                            const float want = (t < nt && r >= r0 && r < r1)
                                                   ? cpu::swiglu(glu, g_ref[(size_t) t][(size_t) r],
                                                                 u_ref[(size_t) t][(size_t) r])
                                                   : kGuard;
                            diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                        }
                    ++compared;
                    if (diff) {
                        std::printf("FAIL: native_gu_rows(%d,%d) %s nt=%d differs (%zu)\n", gu_type, up_type,
                                    cfg.name, nt, diff);
                        ++bad;
                    }
                }
            }
        };
        for (int type : {16, 17, 18, 21, 22, 23}) run_pair(type, type);
        run_pair(16, 17);
        run_pair(18, 21);
        run_pair(22, 23);
        std::printf("  exact IQ256 gate/up (limit=7, softcap, gelu; uniform & mixed): %s\n", bad ? "FAIL" : "bit-exact ok");
    }
    return 0;
}
}  // namespace iq_avx2_test
