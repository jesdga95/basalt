    // flash attention: token-major BF16 q/k/v [rows][2 * 128] against an fp32 CPU reference
    {
        const int fh = 2, fhd = 128, fw = fh * fhd, fr = 70;
        auto rv = [&](int seed) {
            auto v = rnd((size_t) fr * fw, -1, 1, seed);
            return v;
        };
        const auto fq = rv(62), fk = rv(63), fv = rv(64);
        const auto bits = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x8000u) >> 16); };
        std::vector<uint16_t> bq(fq.size()), bk(fq.size()), bv(fq.size());
        for (size_t i = 0; i < fq.size(); ++i) {
            bq[i] = bits(fq[i]);
            bk[i] = bits(fk[i]);
            bv[i] = bits(fv[i]);
        }
        uint16_t *dq = dev(bq), *dk = dev(bk), *dv = dev(bv), *dout = zeros<uint16_t>(bq.size());
        v_attention(dq, dk, dv, dout, fr, fw, fh, 1.f / std::sqrt((float) fhd), nullptr);
        const auto out = host(dout, bq.size());
        const auto to_f = [](uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; std::memcpy(&f, &u, 4); return f; };
        double ferr = 0, fref = 0;
        for (int r = 0; r < fr; ++r)
            for (int h = 0; h < fh; ++h) {
                std::vector<double> sc((size_t) fr);
                double mx = -1e300, sum = 0;
                for (int k = 0; k < fr; ++k) {
                    double a = 0;
                    for (int d = 0; d < fhd; ++d)
                        a += (double) to_f(bq[(size_t) r * fw + h * fhd + d]) * (double) to_f(bk[(size_t) k * fw + h * fhd + d]);
                    sc[(size_t) k] = a / std::sqrt((double) fhd);
                    mx = std::max(mx, sc[(size_t) k]);
                }
                for (int k = 0; k < fr; ++k) { sc[(size_t) k] = std::exp(sc[(size_t) k] - mx); sum += sc[(size_t) k]; }
                for (int d = 0; d < fhd; ++d) {
                    double a = 0;
                    for (int k = 0; k < fr; ++k) a += sc[(size_t) k] / sum * (double) to_f(bv[(size_t) k * fw + h * fhd + d]);
                    const double got = to_f(out[(size_t) r * fw + h * fhd + d]);
                    ferr += (got - a) * (got - a);
                    fref += a * a;
                }
            }
        expect(std::sqrt(ferr / fref) < 0.01, "v_attention");
        for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dout}) cudaFree(p);
    }
