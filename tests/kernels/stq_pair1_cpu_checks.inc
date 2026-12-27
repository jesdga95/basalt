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

// Softcapped SiTU-GLU on PAIR1 (ERNIE-5.5 uses gate_softcap=4.0, up_softcap=25.0; also exercises native_gu_rows)
int softcap_checks() {
    const int t40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    const int t32 = cpu::kStqPairTypeBase + (32 - 24) / 2;
    constexpr float kGateCap = 4.0f;
    constexpr float kUpCap = 25.0f;
    cpu::NativeFmt f_cap, f_plain;
    std::string err;
    if (!cpu::native_fmt(t40, t32, H, FF, f_cap, err, 0.f) || !cpu::native_fmt(t40, t32, H, FF, f_plain, err, 0.f)) {
        std::printf("softcap_checks: native_fmt failed: %s\n", err.c_str());
        return 1;
    }
    f_cap.gate_softcap = kGateCap;
    f_cap.up_softcap = kUpCap;

    int failures = 0;
    std::mt19937 rng(1234);
    std::vector<uint8_t> blob(f_cap.bytes);
    random_blob(f_cap, blob.data(), rng);
    std::vector<float> x;
    inputs(x, 2, rng);
    for (float& v : x) v *= 6.0f;   // push gate/up past softcap bounds so SiTU-GLU differs markedly from plain SwiGLU

    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f_cap.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f_cap.gu_type, blob.data() + f_cap.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f_cap.d_type, blob.data() + f_cap.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f_cap.bytes - f_cap.tail;
    std::vector<double> want((size_t) 2 * H);
    for (int t = 0; t < 2; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) {
            const double gv = gg[(size_t) r], uv = uu[(size_t) r];
            const double sg = ((double) kGateCap * std::tanh(gv / (double) kGateCap)) / (1.0 + std::exp(-gv));
            const double su = (double) kUpCap * std::tanh(uv / (double) kUpCap);
            hh[(size_t) r] = sg * su;
        }
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }

    std::vector<float> sc, plain, got;
    cpu_expert(f_cap, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, sc);
    cpu_expert(f_plain, cpu::Exl3Isa::scalar, blob.data(), x.data(), 2, 1, plain);
    if (std::memcmp(sc.data(), plain.data(), sc.size() * sizeof(float)) == 0) {
        std::printf("  softcap_checks: SiTU-GLU output matched plain SwiGLU\n");
        ++failures;
    }
    for (const cpu::Exl3Isa isa : kIsas) {
        if (!cpu::exl3_isa_ok(isa)) continue;
        cpu_expert(f_cap, isa, blob.data(), x.data(), 2, 1, got);
        const Err e = err_of(got, want);
        const bool exact = std::memcmp(got.data(), sc.data(), got.size() * sizeof(float)) == 0;
        const bool ok = e.rel < kRelTol && e.row < kRowTol && exact;
        std::printf("SiTU-GLU PAIR1 n40/n32 %-6s (%.0f/%.0f): rel %.3e worst %.3e vs-scalar %s %s\n",
                    cpu::exl3_isa_name(isa), kGateCap, kUpCap, e.rel, e.row, exact ? "BIT-EXACT" : "DIFFER",
                    ok ? "ok" : "FAIL");
        failures += !ok;
    }
    // Also exercise native_gu_rows / native_down_rows directly (single-threaded fallback path)
    std::vector<float> ff0((size_t) FF), ff1((size_t) FF), nat((size_t) 2 * H);
    const void* act[2] = {x.data(), x.data() + H};
    float* ffp[2] = {ff0.data(), ff1.data()};
    const void* hp[2] = {ff0.data(), ff1.data()};
    float* op[2] = {nat.data(), nat.data() + H};
    cpu::native_gu_rows(f_cap, blob.data(), act, 2, ffp, 0, FF);
    cpu::native_down_rows(f_cap, blob.data(), hp, 2, op, 0, H);
    const bool nat_exact = std::memcmp(nat.data(), sc.data(), nat.size() * sizeof(float)) == 0;
    std::printf("SiTU-GLU PAIR1 native_gu_rows/native_down_rows vs scalar: %s\n", nat_exact ? "BIT-EXACT ok" : "FAIL");
    failures += !nat_exact;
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

// A SIMD build of the PAIR1 rows, called directly, so a CPU with AVX-VNNI runs both AVX2 builds.
struct RowsBuild {
    const char* name;
    void (*rows)(int n, const uint8_t* w, int n_in, const cpu::Exl3Act* const* a, int nt, float* const* out, int r0, int r1,
                 int window);
};

// The builds this CPU runs.
std::vector<RowsBuild> rows_builds() {
    std::vector<RowsBuild> b;
    if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx2)) b.push_back({"avx2", cpu::exl3_detail::stq_rows_avx2});
    if (cpu::cpu_avxvnni_ok()) b.push_back({"avx2-vnni", cpu::exl3_detail::stq_rows_avx2_vnni});
    if (cpu::exl3_isa_ok(cpu::Exl3Isa::avx512)) b.push_back({"avx512", cpu::exl3_detail::stq_rows_avx512});
    if (cpu::exl3_isa_ok(cpu::Exl3Isa::neon))
        b.push_back({"neon", [](int n, const uint8_t* w, int n_in, const cpu::Exl3Act* const* a, int nt, float* const* out,
                                int r0, int r1, int window) {
                         cpu::stq_rows(cpu::Exl3Isa::neon, pair_type_of(n, window), w, n_in, a, nt, out, r0, r1);
                     }});
    return b;
}

// Every SIMD build bit for bit the scalar rows, from one scalar prep: every rate and window, 1 to 8 tokens, row ranges
// that start or end on an odd band, and nothing written outside the range.  Token 1's quantized inputs are all of the
// largest magnitude there is (16384).
int simd_direct_check() {
    constexpr int NIN = 256, NOUT = 160;
    constexpr int kRanges[][2] = {{0, NOUT}, {16, 48}, {16, NOUT}, {0, 16}, {32, 144}};
    constexpr float kUntouched = -1.2345e30f;
    const std::vector<RowsBuild> builds = rows_builds();
    int failures = 0;
    std::mt19937 rng(4242);
    std::vector<float> x;
    inputs(x, cpu::kExl3MaxTokens, rng);   // H-wide; use the first NIN values
    std::vector<uint8_t> suh((size_t) 2 * NIN);
    for (int i = 0; i < NIN; ++i) put_f16(suh.data() + 2 * i, 0.007f * ((i % 7) - 3));
    std::vector<cpu::Exl3Act> act((size_t) cpu::kExl3MaxTokens);
    const cpu::Exl3Act* ap[cpu::kExl3MaxTokens];
    for (int t = 0; t < cpu::kExl3MaxTokens; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::scalar, x.data() + (size_t) t * H, suh.data(), NIN, act[(size_t) t]);
        ap[t] = &act[(size_t) t];
    }
    for (int i = 0; i < NIN; ++i) act[1].qi[i] = (int16_t) ((i / 16) % 3 == 0 ? -16384 : 16384);
    for (const int window : {16, 18}) {
        const int n_lo = window == 18 ? cpu::kStqPairW18MinN : cpu::kStqPairMinN;
        for (int n = n_lo; n <= cpu::kStqPairMaxN; n += 2) {
            const int type = pair_type_of(n, window);
            std::vector<uint8_t> w(cpu::stq_pair_matrix_bytes(type, NIN, NOUT));
            for (uint8_t& b : w) b = (uint8_t) rng();
            for (int nt = 1; nt <= cpu::kExl3MaxTokens; ++nt) {
                std::vector<float> ref((size_t) nt * NOUT), got(ref.size());
                float* rp[cpu::kExl3MaxTokens];
                float* gp[cpu::kExl3MaxTokens];
                for (int t = 0; t < nt; ++t) {
                    rp[t] = ref.data() + (size_t) t * NOUT;
                    gp[t] = got.data() + (size_t) t * NOUT;
                }
                cpu::stq_rows(cpu::Exl3Isa::scalar, type, w.data(), NIN, ap, nt, rp, 0, NOUT);
                for (const RowsBuild& b : builds)
                    for (const auto& range : kRanges) {
                        std::fill(got.begin(), got.end(), kUntouched);
                        b.rows(n, w.data(), NIN, ap, nt, gp, range[0], range[1], window);
                        bool ok = true;
                        for (int t = 0; t < nt; ++t)
                            for (int i = 0; i < NOUT; ++i) {
                                const float want = i >= range[0] && i < range[1] ? rp[t][i] : kUntouched;
                                ok = ok && std::memcmp(&gp[t][i], &want, sizeof(float)) == 0;
                            }
                        if (ok) continue;
                        std::printf("  direct W%d n%d nt%d %s rows [%d, %d) vs scalar: DIFFER\n", window, n, nt, b.name,
                                    range[0], range[1]);
                        ++failures;
                    }
            }
        }
    }
    std::printf("direct SIMD PAIR1 rows bit-exact vs scalar (25 W16 + 11 W18 rates, nt 1-8, 5 row ranges):");
    for (const RowsBuild& b : builds) std::printf(" %s", b.name);
    std::printf(" %s\n", failures ? "FAIL" : "ok");
    return failures;
}

// One rate of guard_check, the buffers at the end or at the start of their pages.
int guard_rate(int n, int window, bool at_end, const std::vector<RowsBuild>& builds, std::mt19937& rng) {
    constexpr int kIn = 256, kMid = 128, kRows = 96;
    constexpr int kRanges[][2] = {{0, kRows}, {16, 48}, {80, kRows}, {0, 16}};
    const int type = pair_type_of(n, window);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, kIn, kMid, f, err, 0.5f)) {
        std::printf("\n  guard_check: W%d n%d: %s\n", window, n, err.c_str());
        return 1;
    }
    const size_t trellis = f.bytes - f.tail;
    guard_pages::Buffer w(cpu::stq_pair_matrix_bytes(type, kIn, kRows), at_end), blob(f.bytes, at_end);
    for (size_t i = 0; i < w.size(); ++i) w.data()[i] = (uint8_t) rng();
    for (size_t i = 0; i < trellis; ++i) blob.data()[i] = (uint8_t) rng();
    for (size_t i = trellis; i < f.bytes; i += 2) put_f16(blob.data() + i, (rng() & 1) ? 0.11f : -0.07f);
    std::normal_distribution<float> nd(0.f, 1.f);
    int failures = 0;
    for (const int nt : {1, 2, 3, 4, 5, 8}) {
        guard_pages::Buffer x((size_t) nt * kIn * sizeof(float), at_end), h((size_t) nt * kMid * sizeof(float), at_end),
            out((size_t) nt * kIn * sizeof(float), at_end), rows_out((size_t) nt * kRows * sizeof(float), at_end);
        for (int i = 0; i < nt * kIn; ++i) x.floats()[i] = nd(rng);
        std::vector<cpu::Exl3Act> acts((size_t) nt);
        std::vector<float> rows_want((size_t) nt * kRows), want((size_t) nt * kIn);
        const cpu::Exl3Act* ap[cpu::kExl3MaxTokens];
        const float *xp[cpu::kExl3MaxTokens], *hp[cpu::kExl3MaxTokens];
        float *fp[cpu::kExl3MaxTokens], *op[cpu::kExl3MaxTokens], *wp[cpu::kExl3MaxTokens], *gp[cpu::kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            xp[t] = x.floats() + (size_t) t * kIn;
            hp[t] = fp[t] = h.floats() + (size_t) t * kMid;
            op[t] = out.floats() + (size_t) t * kIn;
            wp[t] = rows_want.data() + (size_t) t * kRows;
            gp[t] = rows_out.floats() + (size_t) t * kRows;
            cpu::stq_prep(cpu::exl3_isa(), xp[t], blob.data() + trellis, kIn, acts[(size_t) t]);
            ap[t] = &acts[(size_t) t];
        }
        const auto differ = [&](const char* what) {
            std::printf("\n  guard_check: W%d n%d nt%d %s, buffers at the %s of their pages: DIFFER", window, n, nt, what,
                        at_end ? "end" : "start");
            ++failures;
        };
        const auto expert = [&](cpu::Exl3Isa isa) {
            std::memset(out.data(), 0, out.size());
            cpu::stq_gu_rows(isa, f, blob.data(), xp, nt, fp, 0, kMid);
            cpu::stq_down_rows(isa, f, blob.data(), hp, nt, op, 0, kIn);
        };
        cpu::stq_rows(cpu::Exl3Isa::scalar, type, w.data(), kIn, ap, nt, wp, 0, kRows);
        for (const RowsBuild& b : builds) {
            bool ok = true;
            for (const auto& range : kRanges) {
                std::memset(rows_out.data(), 0, rows_out.size());
                b.rows(n, w.data(), kIn, ap, nt, gp, range[0], range[1], window);
                for (int t = 0; t < nt; ++t)
                    ok = ok && std::memcmp(gp[t] + range[0], wp[t] + range[0],
                                           (size_t) (range[1] - range[0]) * sizeof(float)) == 0;
            }
            if (!ok) differ(b.name);
        }
        expert(cpu::Exl3Isa::scalar);
        std::memcpy(want.data(), out.data(), out.size());
        for (const cpu::Exl3Isa isa : kIsas) {
            if (isa == cpu::Exl3Isa::scalar || !cpu::exl3_isa_ok(isa)) continue;
            expert(isa);
            if (std::memcmp(out.data(), want.data(), out.size()) != 0) differ("whole expert");
        }
    }
    return failures;
}

// The PAIR1 rows and a whole expert on buffers with no byte to spare: the matrix, the blob (its fp16 vectors last), the
// inputs, the intermediate and the outputs all end at a guard page, then all start after one.  The codewords come from
// 16-byte loads out of tiles of 32 to 128 bytes, so a window placed wrongly at either end of a tile stops the test here
// at the matrix's first or last tile.
int guard_check() {
    const std::vector<RowsBuild> builds = rows_builds();
    std::mt19937 rng(80);
    int failures = 0;
    std::printf("PAIR1 between guard pages (a crash here is an access outside a buffer):");
    for (const int window : {16, 18}) {
        std::printf(" W%d n", window);
        for (int n = window == 18 ? cpu::kStqPairW18MinN : cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) {
            std::printf(" %d", n);
            std::fflush(stdout);   // the rate a crash belongs to
            for (const bool at_end : {true, false}) failures += guard_rate(n, window, at_end, builds, rng);
        }
    }
    std::printf("%s\n", failures ? "\nPAIR1 between guard pages: FAIL" : ": BIT-EXACT ok");
    return failures;
}

// Exhaustive codebook bound check across all 25 W16 rates x 65,536 16-bit codewords: verifies the exact int16 weight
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
