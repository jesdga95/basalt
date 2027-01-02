// tests/kernels/cpu/iq_avx2_rows.cpp - iq_avx2_test row cases: Q2_0 down rows, the native Q8_K quantizer and exact multi-token
// gate/up dispatch.
#include "iq_avx2_test.hpp"
#include <bit>

namespace iq_avx2_test {
int iq_rows_cases(bool vnni, bool bmi2, bool avx512, int& bad, int& compared, std::mt19937& rng,
                  std::normal_distribution<float>& nd) {
    // ---- Q2_0 activation quantizer (act_quant_q8_1_avx2) against scalar rule across edge values
    {
        auto act_quant_scalar = [](const float* x, int n, cpu::ActQ& a) {
            a.nchunks = n / cpu::QKA;
            for (int k = 0; k < a.nchunks; ++k) {
                const float* xb = x + k * cpu::QKA;
                float amax = 0.f;
                for (int j = 0; j < cpu::QKA; ++j) amax = std::fmax(amax, std::fabs(xb[j]));
                const float s = amax > 0.f ? amax / 127.f : 0.f;
                const float inv = s > 0.f ? 1.f / s : 0.f;
                int32_t sum = 0;
                int8_t* q = a.q + k * cpu::QKA;
                for (int j = 0; j < cpu::QKA; ++j) {
                    const float t = xb[j] * inv;
                    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
                    int v = (int) r;
                    v = v < -127 ? -127 : (v > 127 ? 127 : v);
                    q[j] = (int8_t) v;
                    sum += v;
                }
                a.scale[k] = s;
                a.sum[k] = sum;
                a.hx[k] = s * (float) sum;
            }
        };
        int quant_diffs = 0;
        std::vector<float> edge(cpu::kActMaxWidth, 0.f);
        // Chunk 0: +0.0f; Chunk 1: -0.0f
        for (int j = 0; j < 32; ++j) edge[(size_t) (32 + j)] = -0.0f;
        // Chunk 2: +/-127 extremes mixed with +/-0.0f
        edge[64 + 0] = 1.f;
        edge[64 + 1] = -0.0f;
        edge[64 + 15] = -1.f;
        edge[64 + 31] = 1.f;
        // Chunk 3: distinct lane ramp to verify every byte lane of SIMD pack
        for (int j = 0; j < 32; ++j) edge[(size_t) (96 + j)] = (float) (j - 16);
        // Chunk 4: exact half-way ties with max 127.f (round half away from zero, not half-to-even)
        for (int j = 0; j < 31; ++j) edge[(size_t) (128 + j)] = (j % 2 ? 1.f : -1.f) * ((float) j + 0.5f);
        edge[128 + 31] = 127.f;
        // Chunk 5: full signed span across [-127, 127]
        for (int j = 0; j < 32; ++j) edge[(size_t) (160 + j)] = (float) (-127 + j * 8);
        edge[160 + 31] = 127.f;
        // Chunk 6: subnormals whose scale amax/127 underflows to 0.f
        for (int j = 0; j < 32; ++j) edge[(size_t) (192 + j)] = (j % 2 ? 1e-42f : -1e-42f);
        // Chunk 7: subnormal nonzero scale with finite reciprocal
        for (int j = 0; j < 32; ++j) edge[(size_t) (224 + j)] = (float) (j - 16) * 1e-36f;
        // Chunk 8: large finite magnitudes
        for (int j = 0; j < 32; ++j) edge[(size_t) (256 + j)] = (float) (j - 16) * 1e30f;
        for (int j = 288; j < cpu::kActMaxWidth; ++j) edge[(size_t) j] = nd(rng);

        cpu::ActQ got{}, want{};
        std::memset(&got, 0xA5, sizeof(got));
        std::memset(&want, 0x5A, sizeof(want));
        cpu::act_quant_q8_1_avx2(edge.data(), cpu::kActMaxWidth, got);
        act_quant_scalar(edge.data(), cpu::kActMaxWidth, want);
        ++compared;
        const size_t nc = (size_t) want.nchunks;
        if (got.nchunks != want.nchunks || std::memcmp(got.q, want.q, cpu::kActMaxWidth) != 0 ||
            std::memcmp(got.scale, want.scale, nc * sizeof(float)) != 0 ||
            std::memcmp(got.sum, want.sum, nc * sizeof(int32_t)) != 0 ||
            std::memcmp(got.hx, want.hx, nc * sizeof(float)) != 0) {
            std::printf("MISMATCH act_quant_q8_1_avx2 vs scalar on edge cases\n");
            ++quant_diffs;
            ++bad;
        }
        // Non-finite inputs (NaN / +-Inf): packed bytes must still clamp strictly inside [-127, 127] and match sum.
        std::vector<float> nf(96, 0.f);
        for (int j = 0; j < 32; ++j) nf[(size_t) j] = (float) (j - 16);
        nf[3] = std::numeric_limits<float>::quiet_NaN();
        nf[32 + 5] = std::numeric_limits<float>::infinity();
        nf[32 + 19] = -std::numeric_limits<float>::infinity();
        nf[64 + 7] = std::numeric_limits<float>::quiet_NaN();
        nf[64 + 28] = std::numeric_limits<float>::infinity();
        cpu::ActQ qnf{};
        cpu::act_quant_q8_1_avx2(nf.data(), (int) nf.size(), qnf);
        ++compared;
        for (int c = 0; c < qnf.nchunks; ++c) {
            int32_t s = 0;
            for (int j = 0; j < cpu::QKA; ++j) {
                const int v = (int) qnf.q[c * cpu::QKA + j];
                if (v < -127 || v > 127) {
                    std::printf("OUT-OF-RANGE act_quant_q8_1_avx2 non-finite chunk %d lane %d: %d\n", c, j, v);
                    ++quant_diffs;
                    ++bad;
                }
                s += v;
            }
            if (s != qnf.sum[c]) {
                std::printf("MISMATCH act_quant_q8_1_avx2 non-finite sum chunk %d: got %d want %d\n", c, qnf.sum[c], s);
                ++quant_diffs;
                ++bad;
            }
        }
        std::printf("  act_quant_q8_1_avx2 vs scalar (edge values, %d chunks): %d bit-diffs\n", got.nchunks, quant_diffs);
    }

    // Probe each code position with a one-hot activation. Each packed byte
    // runs through all 256 inputs, with different values in adjacent bytes.
    {
        constexpr int rows = 256, stride = 19;
        std::vector<uint8_t> w(rows * stride);
        for (int r = 0; r < rows; ++r) {
            w[r * stride + 1] = 0x3c;  // fp16 one
            for (int j = 0; j < 16; ++j) w[r * stride + 2 + j] = (uint8_t) (r + 17 * j);
        }
        cpu::ActQ a{};
        a.nchunks = 2;
        a.scale[0] = a.scale[1] = 1.f;
        const cpu::ActQ* ap = &a;
        float result[rows], *out = result;
        for (int i = 0; i < 64; ++i) {
            a.q[i] = 1;
            a.hx[i / 32] = 1.f;
            cpu::q2_0_gguf_rows_multi_avx2(w.data(), stride, 1, &ap, 1, &out, 0, rows);
            for (int r = 0; r < rows; ++r) {
                const int code = (w[r * stride + 2 + i / 4] >> (2 * (i % 4))) & 3;
                if (result[r] != code - 1.f) ++bad;
                ++compared;
            }
            a.q[i] = 0;
            a.hx[i / 32] = 0.f;
        }
    }

    // Odd row strides exercise unaligned half loads. Compare every token position to the old single-token rows.
    {
        constexpr uint16_t scales[] = {0, 0x8000, 1, 0x83ff, 0x0400, 0x3800, 0xbc00, 0x7bff, 0xfbff};
        constexpr int rows = 11;
        uint64_t hash = 14695981039346656037ULL;
        for (int nb : {10, 40}) {
            const int stride = 18 * nb + 1;
            std::vector<uint8_t> data(rows * stride + 1);
            auto* w = data.data() + 1;
            for (int r = 0; r < rows; ++r)
                for (int b = 0; b < nb; ++b) {
                    auto* block = w + r * stride + 18 * b;
                    std::memcpy(block, &scales[(r + b) % 9], 2);
                    for (int i = 2; i < 18; ++i) block[i] = (uint8_t) (r * 29 + b * 17 + i * 53);
                }
            cpu::ActQ a[8]{};
            float ref[8][rows]{};
            for (int t = 0; t < 8; ++t) {
                a[t].nchunks = 2 * nb;
                for (int j = 0; j < 2 * nb; ++j) {
                    int sum = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int q = (i * 53 + t * 17 + j * 19) % 256 - 128;
                        a[t].q[32 * j + i] = (int8_t) q;
                        sum += q;
                    }
                    a[t].scale[j] = (float) (j + 1) / 1024.f;
                    a[t].sum[j] = sum;
                    a[t].hx[j] = a[t].scale[j] * sum;
                }
                const cpu::ActQ* act = &a[t];
                float* out = ref[t];
                cpu::q2_0_gguf_rows_multi_avx2_base(w, stride, nb, &act, 1, &out, 0, rows);
            }
            for (int nt = 1; nt <= 8; ++nt) {
                const cpu::ActQ* act[8];
                float result[8][rows], *out[8];
                for (int t = 0; t < nt; ++t) {
                    act[t] = &a[(nt + t) % 8];
                    out[t] = result[t];
                    std::fill_n(out[t], rows, -77.f);
                }
                cpu::q2_0_gguf_rows_multi_avx2(w, stride, nb, act, nt, out, 1, rows - 1);
                for (int t = 0; t < nt; ++t) {
                    ++compared;
                    if (out[t][0] != -77.f || out[t][rows - 1] != -77.f ||
                        std::memcmp(out[t] + 1, ref[(nt + t) % 8] + 1, (rows - 2) * sizeof(float))) ++bad;
                    for (int r = 1; r < rows - 1; ++r)
                        hash = (hash ^ std::bit_cast<uint32_t>(out[t][r])) * 1099511628211ULL;
                }
            }
        }
        std::printf("  Q2_0 edge hash %016llx\n", (unsigned long long) hash);
        if (hash != 0xc7bac9a93b20c1fcULL) ++bad;
    }

    // ---- Q2_0 down rows (the pool's ActQ activations): 64-value blocks of 18 bytes, value i in byte i/4 bits 2*(i%4)
    {
        constexpr int NB = FF / 64;
        constexpr size_t ROW = (size_t) NB * 18;
        constexpr int kQ2MaxNT = MAXT + 1;   // nt = 1..9 (single-pass 1..8 plus chunked 8+1)
        Stats st, st512;
        int q2_512_diff = 0;
        int q2_bit_diffs = 0;
        for (int mode = 0; mode < 3; ++mode) {   // random, all codes 3, random codes with activations at +-127
            std::vector<uint8_t> blob(ROW * (size_t) H);
            std::mt19937_64 wr(2300 + (uint64_t) mode);
            for (auto& b : blob) b = mode == 1 ? 0xFF : (uint8_t) wr();
            for (size_t b = 0; b + 18 <= blob.size(); b += 18) {
                const uint16_t d = (uint16_t) (0x2800 + (blob[b] & 0xff));
                std::memcpy(&blob[b], &d, 2);
            }
            std::vector<cpu::ActQ> a(kQ2MaxNT);
            std::vector<float> h(FF);
            for (int t = 0; t < kQ2MaxNT; ++t) {
                for (auto& v : h) v = mode == 2 ? (rng() & 1 ? 1.f : -1.f) : nd(rng);
                cpu::act_quant_q8_1_avx2(h.data(), FF, a[(size_t) t]);
                if (avx512) {   // the AVX-512 quantizer is the same rule
                    cpu::ActQ a512;
                    cpu::act_quant_q8_1(h.data(), FF, a512);
                    ++compared;
                    const cpu::ActQ& a2 = a[(size_t) t];
                    bool same = a512.nchunks == a2.nchunks && !std::memcmp(a512.q, a2.q, FF);
                    for (int c = 0; same && c < a2.nchunks; ++c)
                        same = !std::memcmp(&a512.scale[c], &a2.scale[c], 4) && a512.sum[c] == a2.sum[c] &&
                               !std::memcmp(&a512.hx[c], &a2.hx[c], 4);
                    if (!same) {
                        std::printf("MISMATCH act_quant avx512 mode %d token %d\n", mode, t);
                        ++bad;
                    }
                }
            }
            const cpu::ActQ* ap[kQ2MaxNT];
            for (int t = 0; t < kQ2MaxNT; ++t) ap[t] = &a[(size_t) t];
            for (int nt = 1; nt <= kQ2MaxNT; ++nt) {
                std::vector<std::vector<float>> ob(nt, std::vector<float>(H)), ov(nt, std::vector<float>(H)),
                    od(nt, std::vector<float>(H));
                float *pb[kQ2MaxNT], *pv[kQ2MaxNT], *pd[kQ2MaxNT];
                for (int t = 0; t < nt; ++t) {
                    pb[t] = ob[(size_t) t].data();
                    pv[t] = ov[(size_t) t].data();
                    pd[t] = od[(size_t) t].data();
                }
                cpu::q2_0_gguf_rows_multi_avx2_base(blob.data(), ROW, NB, ap, nt, pb, 0, H);
                cpu::q2_0_gguf_rows_multi_avx2(blob.data(), ROW, NB, ap, nt, pd, 0, H);
                for (int t = 0; t < nt; ++t) {
                    ++compared;
                    if (std::memcmp(pb[t], pd[t], H * 4)) {
                        std::printf("MISMATCH Q2_0 down dispatch nt %d mode %d token %d\n", nt, mode, t);
                        ++q2_bit_diffs;
                        ++bad;
                    }
                }
                if (avx512) {   // the AVX-512 rows give the same bits
                    std::vector<std::vector<float>> oa(nt, std::vector<float>(H));
                    float* pa[kQ2MaxNT];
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
                        if (std::memcmp(pb[t], pv[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down nt %d mode %d token %d\n", nt, mode, t);
                            ++q2_bit_diffs;
                            ++bad;
                        }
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
                        if (std::memcmp(op[0], full[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down %s token %d alone vs nt %d\n", v ? "vnni" : "base", t, nt);
                            ++q2_bit_diffs;
                            ++bad;
                        }
                    }
                    std::vector<std::vector<float>> part(nt, std::vector<float>(H, 0.f));
                    float* pp[kQ2MaxNT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < H;) {
                        const int r1 = std::min(H, r + 1 + (r * 7 + nt) % 13);
                        fn(blob.data(), ROW, NB, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        ++compared;
                        if (std::memcmp(pp[t], full[t], H * 4)) {
                            std::printf("MISMATCH Q2_0 down %s row ranges nt %d token %d\n", v ? "vnni" : "base", nt, t);
                            ++q2_bit_diffs;
                            ++bad;
                        }
                    }
                    // Empty row range and zero-block edge cases
                    std::vector<std::vector<float>> sentinel(nt, std::vector<float>(4, -77.f));
                    float* sp[kQ2MaxNT];
                    for (int t = 0; t < nt; ++t) sp[t] = sentinel[(size_t) t].data();
                    fn(blob.data(), ROW, NB, ap, nt, sp, 2, 2);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 4; ++r)
                            if (sp[t][r] != -77.f) { ++q2_bit_diffs; ++bad; }
                    fn(blob.data(), ROW, 0, ap, nt, sp, 0, 4);
                    for (int t = 0; t < nt; ++t)
                        for (int r = 0; r < 4; ++r)
                            if (sp[t][r] != 0.f) { ++q2_bit_diffs; ++bad; }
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
        std::printf("  Q2_0 down rows (nt=1..%d, base/vnni/dispatch): %d bit-diffs, vs double reference: max abs %.3g rel %.3g\n",
                    kQ2MaxNT, q2_bit_diffs, st.max_abs, st.max_rel);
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
                struct ExactRung { const char* tag; decltype(&cpu::iq_exact_256_rows_base) fn; };
                std::vector<ExactRung> rungs = {{"base", cpu::iq_exact_256_rows_base}};
                if (vnni) rungs.push_back({"vnni", cpu::iq_exact_256_rows_vnni});
                if (vnni && cpu::cpu_avxvnni_int8_ok()) rungs.push_back({"vnni_i8", cpu::iq_exact_256_rows_vnni_int8});
                if (bmi2) rungs.push_back({"bmi2", cpu::iq_exact_256_rows_bmi2});
                for (const auto& rung : rungs) {
                    for (int t = 0; t < nt; ++t) std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                    rung.fn(type, blob.data() + f.down_off, f.d_row, kCols, hp, nt, op, r0, r1);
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
                    struct ExactRung { const char* tag; decltype(&cpu::iq_exact_256_rows_base) fn; };
                    std::vector<ExactRung> rungs = {{"base", cpu::iq_exact_256_rows_base}};
                    if (vnni) rungs.push_back({"vnni", cpu::iq_exact_256_rows_vnni});
                    if (vnni && cpu::cpu_avxvnni_int8_ok()) rungs.push_back({"vnni_i8", cpu::iq_exact_256_rows_vnni_int8});
                    if (bmi2) rungs.push_back({"bmi2", cpu::iq_exact_256_rows_bmi2});
                    for (size_t v = 0; v < rungs.size(); ++v) {
                        const auto& rung = rungs[v];
                        for (int t = 0; t < kMaxNt; ++t)
                            std::fill(out[(size_t) t].begin(), out[(size_t) t].end(), kGuard);
                        rung.fn(gu_type, blob.data(), base_f.gu_row, kCols, ap, nt, op, r0, r1);
                        size_t diff = 0;
                        for (int t = 0; t < kMaxNt; ++t)
                            for (int r = 0; r < kRows; ++r) {
                                const float want = (t < nt && r >= r0 && r < r1) ? g_ref[(size_t) t][(size_t) r] : kGuard;
                                diff += std::memcmp(&out[(size_t) t][(size_t) r], &want, 4) != 0;
                            }
                        ++compared;
                        if (diff) {
                            std::printf("FAIL: iq_exact_256_rows(%d) %s nt=%d differs (%zu)\n", gu_type,
                                        rung.tag, nt, diff);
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
