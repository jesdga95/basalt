// Clamped SwiGLU on PAIR1 (DeepSeek-V4.1 uses limit = 10.0f; test tight limit = 0.5f so clamping actually triggers)
int clamp_checks() {
    const int t40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    const int t26 = cpu::kStqPairTypeBase + (26 - 24) / 2;
    constexpr float kLim = 0.5f;
    cpu::NativeFmt f_clamp, f_plain;
    std::string err;
    if (!cpu::native_fmt(t40, t26, H, FF, f_clamp, err, kLim) || !cpu::native_fmt(t40, t26, H, FF, f_plain, err, 0.f)) {
        std::printf("clamp_checks: native_fmt failed: %s\n", err.c_str());
        return 1;
    }
    int failures = 0;
    std::mt19937 rng(999);
    std::vector<uint8_t> blob(f_clamp.bytes);
    random_blob(f_clamp, blob.data(), rng);
    std::vector<float> x;
    inputs(x, 2, rng);
    for (float& v : x) v *= 4.0f;   // push gate/up values well past +-0.5 so clamping must trigger

    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f_clamp.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f_clamp.gu_type, blob.data() + f_clamp.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f_clamp.d_type, blob.data() + f_clamp.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f_clamp.bytes - f_clamp.tail;
    std::vector<double> want((size_t) 2 * H);
    for (int t = 0; t < 2; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) {
            const double gc = std::min(gg[(size_t) r], (double) kLim);
            const double uc = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
            hh[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
        }
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }
    std::vector<float> sc, plain, got;
    cpu_expert(f_clamp, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, sc);
    cpu_expert(f_plain, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, plain);
    if (std::memcmp(sc.data(), plain.data(), sc.size() * sizeof(float)) == 0) {
        std::printf("  clamp_checks: clamped output matched unclamped (clamp did not trigger)\n");
        ++failures;
    }
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f_clamp, isa, blob.data(), x.data(), 2, 1, got);
        const Err e = err_of(got, want);
        const bool exact = std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) == 0;
        const bool ok = e.rel < kRelTol && e.row < kRowTol && exact;
        std::printf("clamped PAIR1 n40/n26 %-6s (lim=%.1f): rel %.3e worst %.3e vs-scalar %s %s\n",
                    cpu::exl3_isa_name(isa), kLim, e.rel, e.row, exact ? "BIT-EXACT" : "DIFFER", ok ? "ok" : "FAIL");
        failures += !ok;
    }
    return failures;
}

int vnni_bit_exact_check() {
    if (!cpu::cpu_avxvnni_ok()) return 0;
    std::mt19937 rng(42);
    std::vector<float> x;
    inputs(x, 6, rng);
    std::vector<uint8_t> suh((size_t) 2 * H);
    for (int i = 0; i < H; ++i) {
        const uint16_t bits = basalt::kernels::f16_from_f32(i % 2 ? 1.0f : -1.0f);
        std::memcpy(suh.data() + 2 * i, &bits, 2);
    }
    cpu::Exl3Act acts[6];
    const cpu::Exl3Act* ap[6];
    for (int t = 0; t < 6; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::avx2, x.data() + (size_t) t * H, suh.data(), H, acts[t]);
        ap[t] = &acts[t];
    }
    int failures = 0;
    for (const int n : {16, 18, 20, 22, 26, 40, 48, 60}) {
        const int type = cpu::stq_pair_type_from_n(n);
        std::vector<uint8_t> w(cpu::stq_pair_matrix_bytes(type, H, FF));
        for (uint8_t& b : w) b = (uint8_t) (rng() & 0xffu);
        for (const int nt : {1, 6}) {
            std::vector<float> o_base((size_t) nt * FF), o_vnni((size_t) nt * FF);
            float* p_base[6];
            float* p_vnni[6];
            for (int t = 0; t < nt; ++t) {
                p_base[t] = o_base.data() + (size_t) t * FF;
                p_vnni[t] = o_vnni.data() + (size_t) t * FF;
            }
            cpu::exl3_detail::stq_rows_avx2(n, w.data(), H, ap, nt, p_base, 0, FF);
            cpu::exl3_detail::stq_rows_avx2_vnni(n, w.data(), H, ap, nt, p_vnni, 0, FF);
            if (std::memcmp(o_base.data(), o_vnni.data(), o_base.size() * sizeof(float)) != 0) {
                std::printf("  vnni_bit_exact_check: MISMATCH at n=%d nt=%d\n", n, nt);
                ++failures;
            }
        }
    }
    std::printf("stq_rows_avx2 vs stq_rows_avx2_vnni (n=16,18,20,22,26,40,48,60; nt=1,6): %s\n", failures ? "FAIL" : "BIT-EXACT ok");
    return failures;
}

// Prepare one scalar input and compare every available SIMD implementation bit for bit.
int simd_direct_check() {
    int failures = 0;
    constexpr int NIN = 256, NOUT = 256, kNT = 2;
    std::mt19937 rng(4242);
    std::vector<float> x;
    inputs(x, kNT, rng);   // H-wide; use the first NIN values
    std::vector<uint8_t> suh((size_t) 2 * NIN);
    for (int i = 0; i < NIN; ++i) put_f16(suh.data() + 2 * i, 0.007f * ((i % 7) - 3));
    cpu::Exl3Act act[kNT];
    const cpu::Exl3Act* ap[kNT];
    for (int t = 0; t < kNT; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::scalar, x.data() + (size_t) t * H, suh.data(), NIN, act[t]);
        ap[t] = &act[t];
    }
    for (const int window : {16, 18}) {
        const int n_lo = window == 18 ? cpu::kStqPairW18MinN : cpu::kStqPairMinN;
        for (int n = n_lo; n <= cpu::kStqPairMaxN; n += 2) {
            const int type = pair_type_of(n, window);
            const size_t bytes = cpu::stq_pair_matrix_bytes(type, NIN, NOUT);
            std::vector<uint8_t> w(bytes);
            for (uint8_t& b : w) b = (uint8_t) rng();
            std::vector<float> ref((size_t) kNT * NOUT), got(ref.size());
            float* rp[kNT];
            float* gp[kNT];
            for (int t = 0; t < kNT; ++t) {
                rp[t] = ref.data() + (size_t) t * NOUT;
                gp[t] = got.data() + (size_t) t * NOUT;
            }
            cpu::stq_rows(cpu::Exl3Isa::scalar, type, w.data(), NIN, ap, kNT, rp, 0, NOUT);
            auto cmp = [&](const char* name) {
                if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) {
                    std::printf("  direct W%d n%d %s vs scalar: DIFFER\n", window, n, name);
                    ++failures;
                }
            };
            if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx2)) {
                cpu::exl3_detail::stq_rows_avx2(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx2");
            }
            if (cpu::cpu_avxvnni_ok()) {
                cpu::exl3_detail::stq_rows_avx2_vnni(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx2-vnni");
            }
            if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx512)) {
                cpu::exl3_detail::stq_rows_avx512(n, w.data(), NIN, ap, kNT, gp, 0, NOUT, window);
                cmp("avx512");
            }
            if (cpu::exl3_isa_ok(cpu::Exl3Isa::neon)) {
                cpu::stq_rows(cpu::Exl3Isa::neon, type, w.data(), NIN, ap, kNT, gp, 0, NOUT);
                cmp("neon");
            }
        }
    }
    std::printf("direct SIMD PAIR1 rows bit-exact vs scalar (25 W16 + 11 W18 rates): %s\n",
                failures ? "FAIL" : "ok");
    return failures;
}

// Exhaustive codebook bound check across all 21 PAIR1 rates x 65,536 16-bit codewords: verifies the exact int16 weight
// bound |w * 4096| <= 15464 and that 8 products/lane against |q15| <= 16384 strictly never overflow int32 (`vpdpwssd`).
int codebook_bound_check() {
    constexpr int64_t kMaxWeightQ = 15464;
    constexpr int64_t kMaxActQ15 = 16384;
    static_assert(8LL * kMaxWeightQ * kMaxActQ15 < (int64_t) INT32_MAX, "PAIR1 quarter accumulator must fit int32");
    int failures = 0;
    int64_t worst_q = 0;
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) {
        const cpu::StqPair& p = cpu::stq_pair_row(n);
        if ((p.mask0 & 0xf000f000u) != 0x80008000u || (p.mask1 & 0xf000f000u) != 0x80008000u ||
            (p.rot != 3u && p.rot != 19u)) {
            std::printf("  codebook_bound_check: n=%d violates pure-int mask/rot invariant\n", n);
            ++failures;
            continue;
        }
        auto int_half = [](uint16_t raw, uint16_t mask_abs) -> int64_t {
            const int64_t x = (int64_t) (raw & mask_abs);
            const int64_t u = x + (x > 2048 ? x - 2048 : 0);
            const int64_t mag = u + (u > 4096 ? u - 4096 : 0);
            return (raw & 0x8000u) ? -mag : mag;
        };
        int64_t rate_max = 0;
        for (uint32_t cw = 0; cw < 65536u; ++cw) {
            uint16_t w0 = 0, w1 = 0;
            cpu::stq_decode_pair((uint16_t) cw, p, w0, w1);
            const double f0 = std::fabs((double) basalt::kernels::f32_from_f16(w0) * 4096.0);
            const double f1 = std::fabs((double) basalt::kernels::f32_from_f16(w1) * 4096.0);
            const int64_t q0 = (int64_t) std::llround(f0);
            const int64_t q1 = (int64_t) std::llround(f1);
            if (std::fabs(f0 - (double) q0) > 1e-6 || std::fabs(f1 - (double) q1) > 1e-6) {
                std::printf("  codebook_bound_check: n=%d cw=%u non-exact integer weight\n", n, cw);
                ++failures;
                break;
            }
            const uint32_t prod = cw * p.mult;
            const uint32_t rot = (prod << p.rot) | (prod >> (32u - p.rot));
            const int64_t iq0 = std::llabs(int_half((uint16_t) prod, (uint16_t) (p.mask0 & 0x0fffu)) +
                                           int_half((uint16_t) (prod >> 16), (uint16_t) ((p.mask0 >> 16) & 0x0fffu)));
            const int64_t iq1 = std::llabs(int_half((uint16_t) rot, (uint16_t) (p.mask1 & 0x0fffu)) +
                                           int_half((uint16_t) (rot >> 16), (uint16_t) ((p.mask1 >> 16) & 0x0fffu)));
            rate_max = std::max(rate_max, std::max(std::max(q0, q1), std::max(iq0, iq1)));
        }
        worst_q = std::max(worst_q, rate_max);
        if (rate_max > kMaxWeightQ) {
            std::printf("  codebook_bound_check: n=%d max |w*4096| = %lld > %lld\n", n, (long long) rate_max,
                        (long long) kMaxWeightQ);
            ++failures;
        }
    }
    std::printf("PAIR1 codebook bound check (25 rates x 65536 cw): max |w*4096| = %lld <= %lld (8*max*16384 = %lld < INT32_MAX) %s\n",
                (long long) worst_q, (long long) kMaxWeightQ, (long long) (8LL * worst_q * kMaxActQ15),
                failures ? "FAIL" : "ok");
    return failures;
}

// The same exactness and weight bound across all 11 W18 rates x 262,144 18-bit codewords.
int codebook_bound_w18_check() {
    constexpr int64_t kMaxWeightQ = 15464;
    constexpr int64_t kMaxActQ15 = 16384;
    static_assert(8LL * kMaxWeightQ * kMaxActQ15 < (int64_t) INT32_MAX, "PAIR1 quarter accumulator must fit int32");
    int failures = 0;
    int64_t worst_q = 0;
    for (const Rate& r : kPairW18Rates) {
        const cpu::StqPair& p = cpu::stq_pair_row(r.n);
        if ((p.mask0 & 0xf000f000u) != 0x80008000u || (p.mask1 & 0xf000f000u) != 0x80008000u ||
            (p.rot != 3u && p.rot != 19u)) {
            std::printf("  codebook_bound_w18_check: n=%d violates pure-int mask/rot invariant\n", r.n);
            ++failures;
            continue;
        }
        auto int_half = [](uint16_t raw, uint16_t mask_abs) -> int64_t {
            const int64_t x = (int64_t) (raw & mask_abs);
            const int64_t u = x + (x > 2048 ? x - 2048 : 0);
            const int64_t mag = u + (u > 4096 ? u - 4096 : 0);
            return (raw & 0x8000u) ? -mag : mag;
        };
        int64_t rate_max = 0;
        for (uint32_t cw = 0; cw < (1u << 18); ++cw) {
            uint16_t w0 = 0, w1 = 0;
            cpu::stq_decode_pair(cw, p, w0, w1);
            const double f0 = std::fabs((double) basalt::kernels::f32_from_f16(w0) * 4096.0);
            const double f1 = std::fabs((double) basalt::kernels::f32_from_f16(w1) * 4096.0);
            const int64_t q0 = (int64_t) std::llround(f0);
            const int64_t q1 = (int64_t) std::llround(f1);
            if (std::fabs(f0 - (double) q0) > 1e-6 || std::fabs(f1 - (double) q1) > 1e-6) {
                std::printf("  codebook_bound_w18_check: n=%d cw=%u non-exact integer weight\n", r.n, cw);
                ++failures;
                break;
            }
            const uint32_t prod = cw * p.mult;
            const uint32_t rot = (prod << p.rot) | (prod >> (32u - p.rot));
            const int64_t iq0 = std::llabs(int_half((uint16_t) prod, (uint16_t) (p.mask0 & 0x0fffu)) +
                                           int_half((uint16_t) (prod >> 16), (uint16_t) ((p.mask0 >> 16) & 0x0fffu)));
            const int64_t iq1 = std::llabs(int_half((uint16_t) rot, (uint16_t) (p.mask1 & 0x0fffu)) +
                                           int_half((uint16_t) (rot >> 16), (uint16_t) ((p.mask1 >> 16) & 0x0fffu)));
            rate_max = std::max(rate_max, std::max(std::max(q0, q1), std::max(iq0, iq1)));
        }
        worst_q = std::max(worst_q, rate_max);
        if (rate_max > kMaxWeightQ) {
            std::printf("  codebook_bound_w18_check: n=%d max |w*4096| = %lld > %lld\n", r.n, (long long) rate_max,
                        (long long) kMaxWeightQ);
            ++failures;
        }
    }
    std::printf("PAIR1 W18 codebook bound check (11 rates x 262144 cw): max |w*4096| = %lld <= %lld %s\n",
                (long long) worst_q, (long long) kMaxWeightQ, failures ? "FAIL" : "ok");
    return failures;
}
