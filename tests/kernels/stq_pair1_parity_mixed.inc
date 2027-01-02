// tests/kernels/stq_pair1_parity_mixed.inc - mixed_parity() extracted from stq_pair1_parity.cpp.

int mixed_parity() {
    int failures = 0;
    failures += type_pair_parity(pair_type_of(46, 16), pair_type_of(48, 18), 5001u, "mixed W16 gu n46 + W18 d n48");
    failures += type_pair_parity(pair_type_of(48, 18), pair_type_of(46, 16), 5002u, "mixed W18 gu n48 + W16 d n46");
    failures += type_pair_parity(pair_type_of(50, 18), pair_type_of(44, 16), 5003u, "mixed W18 gu n50 + W16 d n44");
    failures += type_pair_parity(pair_type_of(44, 18), pair_type_of(64, 18), 5004u, "W18 gu n44 + W18 d n64");
    return failures;
}

#include "stq_pair1_cpu_checks.inc"

}  // namespace

// Median of `runs` timings (µs) of one call, after a warm-up call.
template <typename Fn>
static double median_us(Fn&& fn, int runs = 15) {
    fn();
    std::vector<double> us;
    us.reserve((size_t) runs);
    for (int i = 0; i < runs; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

// stq_rows over the DeepSeek-V4.1 geometry (5120 x 2304) at n = 28, 16 experts, NT = 1..8: the spill gate for the
// NT >= 5 quarter split. Off the normal test path.
static int bench_stq_rows() {
    constexpr int BH = 5120, BF = 2304, kExperts = 16, kN = 28;
    const int type = cpu::kStqPairTypeBase + (kN - 24) / 2;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, BH, BF, f, err)) {
        std::printf("bench: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(7);
    std::vector<uint8_t> w((size_t) f.bytes * kExperts);
    const int dims[6] = {BH, BF, BH, BF, BF, BH};
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* blob = w.data() + (size_t) f.bytes * e;
        for (size_t i = 0; i < f.bytes - f.tail; ++i) blob[i] = (uint8_t) rng();
        uint8_t* v = blob + f.bytes - f.tail;
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < dims[m]; ++i, v += 2)
                put_f16(v, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? 1.0f : 0.01f));
    }
    std::vector<float> x((size_t) cpu::kExl3MaxTokens * BH);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    for (float& v : x) v = ux(rng);
    std::printf("bench stq_rows n=%d (%dx%d), %d experts, median of 15 runs\n", kN, BH, BF, kExperts);
    for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
        std::vector<std::vector<float>> ff((size_t) nt, std::vector<float>((size_t) BF));
        std::vector<float> out((size_t) nt * BH);
        const float* xp[cpu::kExl3MaxTokens];
        float* fp[cpu::kExl3MaxTokens];
        float* op[cpu::kExl3MaxTokens];
        for (int t = 0; t < nt; ++t) {
            xp[t] = x.data() + (size_t) t * BH;
            fp[t] = ff[(size_t) t].data();
            op[t] = out.data() + (size_t) t * BH;
        }
        for (const cpu::Exl3Isa isa : kIsas) {
            if (!cpu::exl3_isa_ok(isa) || (nt > 1 && isa == cpu::Exl3Isa::scalar)) continue;
            const double us = median_us([&] {
                for (int e = 0; e < kExperts; ++e) {
                    const uint8_t* blob = w.data() + (size_t) f.bytes * e;
                    cpu::stq_gu_rows(isa, f, blob, xp, nt, fp, 0, BF);
                    cpu::stq_down_rows(isa, f, blob, fp, nt, op, 0, BH);
                }
            });
            const double per = us / kExperts;
            std::printf("  nt=%d %-6s: %.1f us per expert, %.2f GB/s of weights\n", nt, cpu::exl3_isa_name(isa), per,
                        (double) f.bytes / (per * 1e3));
        }
    }
    return 0;
}

// W16 vs W18 PAIR1 rows throughput on the DeepSeek-V4.1 matrix shape (5120 x 2304, n = 48, 56, 64), NT = 1 and 4:
// median of 15 runs per (window, ISA), GB/s of trellis bytes.
static int bench_stq_w16_w18() {
    constexpr int BH = 5120, BF = 2304, kNT = 4;
    std::mt19937 rng(19);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    std::vector<float> x((size_t) kNT * BH);
    for (float& v : x) v = ux(rng);
    std::vector<uint8_t> suh((size_t) 2 * BH);
    for (int i = 0; i < BH; ++i) put_f16(suh.data() + 2 * i, ((i % 5) - 2) * 0.01f);
    std::vector<cpu::Exl3Act> acts((size_t) kNT);
    const cpu::Exl3Act* ap[kNT];
    for (int t = 0; t < kNT; ++t) {
        cpu::stq_prep(cpu::Exl3Isa::scalar, x.data() + (size_t) t * BH, suh.data(), BH, acts[(size_t) t]);
        ap[t] = &acts[(size_t) t];
    }
    std::printf("bench PAIR1 rows W16 vs W18 (%dx%d, median of 15 runs, GB/s of trellis weights)\n", BH, BF);
    for (const int n : {48, 56, 64}) {
        const int t16 = pair_type_of(n, 16), t18 = pair_type_of(n, 18);
        std::vector<uint8_t> w16(cpu::stq_pair_matrix_bytes(t16, BH, BF));
        std::vector<uint8_t> w18(cpu::stq_pair_matrix_bytes(t18, BH, BF));
        for (uint8_t& b : w16) b = (uint8_t) rng();
        for (uint8_t& b : w18) b = (uint8_t) rng();
        const double bytes = (double) w16.size();
        for (const int nt : {1, 4}) {
            std::vector<float> out((size_t) nt * BF);
            float* op[cpu::kExl3MaxTokens];
            for (int t = 0; t < nt; ++t) op[t] = out.data() + (size_t) t * BF;
            for (const cpu::Exl3Isa isa : kIsas) {
                if (!cpu::exl3_isa_ok(isa)) continue;
                const double us16 = median_us([&] { cpu::stq_rows(isa, t16, w16.data(), BH, ap, nt, op, 0, BF); });
                const double us18 = median_us([&] { cpu::stq_rows(isa, t18, w18.data(), BH, ap, nt, op, 0, BF); });
                std::printf("  n=%d nt=%d %-6s: W16 %6.1f us (%5.2f GB/s)  W18 %6.1f us (%5.2f GB/s)  W18/W16 %.2fx\n",
                            n, nt, cpu::exl3_isa_name(isa), us16, bytes / (us16 * 1e3), us18,
                            bytes / (us18 * 1e3), us18 / us16);
            }
        }
    }
    return 0;
}

