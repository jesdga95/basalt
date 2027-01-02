// ---------------------------------------------------------------------------------- (2) native_expert_grouped
struct Grouped {
    k::NativeExpertLayout L;
    int n_groups = 0, n_ent = 0, cap_groups = 0, cap_ent = 0, n_tok = 0;
    int64_t grid_groups = 0;
    std::vector<int32_t> start, tok, dst;   // the plan, for a host-side reference to retrace
    std::vector<uint8_t*> blobs;
    unsigned long long* dptr = nullptr;
    int32_t *dstart = nullptr, *dn = nullptr, *ddst = nullptr, *dtok = nullptr;
    float* dx = nullptr;
    uint8_t *dxq = nullptr, *dscr = nullptr;
    float* dout = nullptr;
    size_t out_floats = 0;

    Grouped(int gu, int dt, int64_t H, int64_t FF, const std::vector<int>& counts, int tokens, std::mt19937& rng,
            int64_t cap_entries = -1, int64_t grid_groups = 0) {
        L = k::native_expert_layout(gu, dt, H, FF);
        n_groups = (int) counts.size();
        cap_groups = n_groups + 2;              // the extra grid rows must exit
        n_tok = tokens;
        start = std::vector<int32_t>(1, 0);
        for (int c : counts) start.push_back(start.back() + c);
        n_ent = start.back();
        cap_ent = cap_entries < 0 ? n_ent + 3 : cap_entries;
        this->grid_groups = grid_groups;
        std::uniform_int_distribution<int> tk(0, tokens - 1);
        for (int e = 0; e < n_ent; ++e) tok.push_back(tk(rng));
        dst.resize(n_ent);
        std::iota(dst.begin(), dst.end(), 0);
        std::shuffle(dst.begin(), dst.end(), rng);
        std::vector<unsigned long long> ptr;
        for (int g = 0; g < n_groups; ++g) {
            // one blob per group: gate rows | up rows (format gu, H values) | down rows (format dt, FF values)
            g_nv_profile = g % 3;   // the narrow, the pack-like, the pack-like with odd scale bytes
            auto b = random_rows(gu, 2 * FF, H, rng);
            const auto d = random_rows(dt, H, FF, rng);
            b.insert(b.end(), d.begin(), d.end());
            if (gu == 40) append_nvfp4_tail(b, rng);
            g_nv_profile = -1;
            if (b.size() != L.bytes) { std::fprintf(stderr, "blob size %zu != %zu\n", b.size(), L.bytes); std::exit(2); }
            uint8_t* db = dalloc<uint8_t>(b.size());
            ck(cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice), "blob");
            blobs.push_back(db);
            ptr.push_back((unsigned long long) db);
        }
        dptr = dalloc<unsigned long long>(cap_groups);
        dstart = dalloc<int32_t>(cap_groups + 1);
        dn = dalloc<int32_t>(1);
        ddst = dalloc<int32_t>(cap_ent);
        dtok = dalloc<int32_t>(cap_ent);
        ck(cudaMemcpy(dptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(dn, &n_groups, 4, cudaMemcpyHostToDevice), "n");
        if (n_ent) {
            ck(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "dst");
            ck(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice), "tok");
        }
        const auto x = random_x((size_t) tokens * H, rng);
        dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        dxq = dalloc<uint8_t>((size_t) tokens * (H / 32) * 36);
        dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap_ent, FF));
        out_floats = (size_t) cap_ent * H;
        dout = dalloc<float>(out_floats);
    }
    ~Grouped() {
        for (auto* b : blobs) cudaFree(b);
        cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
        cudaFree(dx); cudaFree(dxq); cudaFree(dscr); cudaFree(dout);
    }
    void run(bool old, cudaStream_t s) {
        k::iq_set_old_kernels(old);
        k::quantize_q8_1_rows(dx, n_tok, L.n_embd, dxq, s);
        k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, cap_groups, cap_ent, dxq, dscr, dout, s, grid_groups);
        k::iq_set_old_kernels(false);
    }
    std::vector<float> result(bool old, cudaStream_t s) {
        ck(cudaMemset(dout, 0xFF, out_floats * 4), "memset");      // NaN rows: must stay NaN where nothing writes
        ck(cudaMemset(dscr, 0, k::native_expert_scratch_bytes(cap_ent, L.n_ff)), "memset");
        run(old, s);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> o(out_floats);
        ck(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

void check_grouped(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng,
                   const std::vector<int>& counts = std::vector<int>{1, 3, 4, 5, 0, 8, 2, 11, 1},
                   int64_t cap_entries = -1, int64_t grid_groups = 0) {
    // Default: 0..11 entries per group across one, partial, two and three GRP_NC = 4 passes.
    Grouped G(gu, dt, H, FF, counts, 8, rng, cap_entries, grid_groups);
    const auto a = G.result(true, s), b = G.result(false, s);
    size_t diff = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) {
        diff += std::memcmp(&a[i], &b[i], 4) != 0;
        if (i < (size_t) G.n_ent * H) { finite = finite && std::isfinite(b[i]); }
    }
    const bool ok = diff == 0 && finite;
    std::printf("%-8s/%-7s %5lld x %4lld  native_expert_grouped, %d groups, %d entries: %s\n", name_of(gu),
                name_of(dt), (long long) H, (long long) FF, G.n_groups, G.n_ent,
                ok ? "bitwise equal to the old kernels" : "FAIL");
    if (!ok) {
        std::printf("  %zu of %zu floats differ%s\n", diff, a.size(), finite ? "" : ", non-finite outputs");
        ++g_fail;
    }
}

// A double-precision reference of the whole grouped expert, for the down formats the real files carry (MXFP4,
// IQ3_S) at their real shape: gate/up and IQ3_S down dequantized with the GPU dequantizer, MXFP4 down with its
// host port (basalt::dequantize_mxfp4), the GPU MXFP4 dequantizer checked bitwise against it, the same
// q8_1-rounded input activations the kernel quantized, the SwiGLU product and its q8_1 rounding (q8_1_store's
// formula, as check_q8_1_finite pins it) redone on the host, all three dots accumulated in double.  Against
// the old kernels it must still be bitwise equal.  The printed rel is the check_mmvq one, sum |err| /
// sum |ref|: a per-output relative error explodes where a reference output cancels to zero, so this sum form
// carries the 1e-2 tolerance, same as check_mmvq's (max rel is printed too, as a diagnostic).
void check_grouped_ref(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng,
                       const std::vector<int>& counts = std::vector<int>{1, 5, 0, 11}, int64_t cap_entries = -1,
                       int64_t grid_groups = 0) {
    // Default: one entry, partial/full passes, a group past one pass, and an empty group.
    Grouped G(gu, dt, H, FF, counts, 8, rng, cap_entries, grid_groups);
    const auto a = G.result(true, s), b = G.result(false, s);
    size_t diff = 0;
    bool finite = true;
    for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0;
    const size_t xq_bytes = (size_t) G.n_tok * (H / 32) * 36;
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), G.dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const auto xd = dequant_q8_1(xq, (size_t) G.n_tok * H);
    float* df = dalloc<float>((size_t) FF * H);   // one role matrix dequantized at a time
    std::vector<float> wg((size_t) FF * H), wu((size_t) FF * H), wd;
    std::vector<float> hf((size_t) FF);
    std::vector<double> hq((size_t) FF);
    double o_abs = 0, o_num = 0, o_den = 0, o_mrel = 0, r_abs = 0, r_num = 0, r_den = 0, r_mrel = 0, r_maxref = 0,
           r_entrel = 0;
    size_t dq_diff = 0;
    const auto mrel = [](double err, double ref) {
        return ref == 0.0 ? (err == 0.0 ? 0.0 : 1e300) : err / std::fabs(ref);
    };
    for (int g = 0; g < G.n_groups; ++g) {
        const uint8_t* blob = G.blobs[g];
        float tail[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (gu == 40 || dt == 40) {
            // NVFP4 stores four FP32 scales in a 16-byte tail; the kernels apply them after each dot.
            ck(cudaMemcpy(tail, blob + G.L.bytes - sizeof tail, sizeof tail, cudaMemcpyDeviceToHost), "nvfp4 tail");
        }
        k::iq_dequant_f32(gu, blob, FF * H, df, s);
        ck(cudaMemcpy(wg.data(), df, wg.size() * 4, cudaMemcpyDeviceToHost), "gate");
        k::iq_dequant_f32(gu, blob + G.L.up_off, FF * H, df, s);
        ck(cudaMemcpy(wu.data(), df, wu.size() * 4, cudaMemcpyDeviceToHost), "up");
        if (dt == 39) {
            std::vector<uint8_t> dw((size_t) H * G.L.d_row);
            ck(cudaMemcpy(dw.data(), blob + G.L.down_off, dw.size(), cudaMemcpyDeviceToHost), "down");
            wd = mxfp4_dequant_host(dw.data(), H, FF);
            k::iq_dequant_f32(dt, blob + G.L.down_off, H * FF, df, s);
            std::vector<float> wgpu((size_t) FF * H);
            ck(cudaMemcpy(wgpu.data(), df, wgpu.size() * 4, cudaMemcpyDeviceToHost), "down gpu");
            for (size_t i = 0; i < wgpu.size(); ++i) dq_diff += std::memcmp(&wgpu[i], &wd[i], 4) != 0;
        } else {
            wd.assign((size_t) FF * H, 0.0f);
            k::iq_dequant_f32(dt, blob + G.L.down_off, H * FF, df, s);
            ck(cudaMemcpy(wd.data(), df, wd.size() * 4, cudaMemcpyDeviceToHost), "down");
        }
        ck(cudaStreamSynchronize(s), "dequant");
        if (gu == 40) {   // an NVFP4 blob's tail scales each matrix's finished dots
            float t[4];
            ck(cudaMemcpy(t, blob + G.L.bytes - sizeof t, sizeof t, cudaMemcpyDeviceToHost), "tail");
            for (float& v : wg) v *= t[0];
            for (float& v : wu) v *= t[1];
            for (float& v : wd) v *= t[2];
        }
        for (int e = G.start[g]; e < G.start[g + 1]; ++e) {
            const double* xv = xd.data() + (size_t) G.tok[e] * H;
            for (int64_t j = 0; j < FF; ++j) {
                const float* gr = wg.data() + (size_t) j * H;
                const float* ur = wu.data() + (size_t) j * H;
                double gs = 0, us = 0;
                for (int64_t i = 0; i < H; ++i) { gs += xv[i] * gr[i]; us += xv[i] * ur[i]; }
                if (gu == 40) {
                    gs *= tail[0];
                    us *= tail[1];
                }
                const float gf = (float) gs, uf = (float) us;
                hf[j] = (gf / (1.0f + (float) std::exp(-(double) gf))) * uf;
            }
            for (int64_t b32 = 0; b32 < FF / 32; ++b32) {   // the q8_1 block the down dot reads
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(hf[(size_t) b32 * 32 + j]));
                float d = amax == 0.0f ? 0.0f : amax / 127.0f;
                if (std::fabs(d) > 65504.0f) d = std::copysign(65504.0f, d);
                const double ds = amax == 0.0f ? 0.0 : k::f32_from_f16(k::f16_from_f32(d));
                for (int j = 0; j < 32; ++j) {
                    const float v = hf[(size_t) b32 * 32 + j];
                    double q = 0.0;
                    if (amax != 0.0f) q = std::max(-127.0, std::min(127.0, std::round((double) (v / d))));
                    hq[(size_t) b32 * 32 + j] = ds * q;
                }
            }
            double ent_err = 0, ent_ref = 0;   // the entry's max |err| and max |ref| over its H outputs, for the per-entry bound
            for (int64_t r = 0; r < H; ++r) {
                const float* wr = wd.data() + (size_t) r * FF;
                double acc = 0;
                for (int64_t j = 0; j < FF; ++j) acc += hq[j] * (double) wr[j];
                if (dt == 40) acc *= tail[2];
                const size_t o = (size_t) G.dst[e] * H + r;
                finite = finite && std::isfinite(b[o]);
                const double eo = std::fabs((double) b[o] - (double) a[o]);
                o_abs = std::max(o_abs, eo); o_num += eo; o_den += std::fabs((double) a[o]);
                o_mrel = std::max(o_mrel, mrel(eo, (double) a[o]));
                const double er = std::fabs((double) b[o] - acc);
                r_abs = std::max(r_abs, er); r_num += er; r_den += std::fabs(acc);
                r_maxref = std::max(r_maxref, std::fabs(acc));
                r_mrel = std::max(r_mrel, mrel(er, acc));
                ent_err = std::max(ent_err, er); ent_ref = std::max(ent_ref, std::fabs(acc));
            }
            r_entrel = std::max(r_entrel, mrel(ent_err, ent_ref));
        }
    }
    const double rel_o = o_num / (o_den + 1e-30), rel_r = r_num / (r_den + 1e-30);
    const bool ok = diff == 0 && finite && !(rel_r >= 1e-2) && r_entrel <= 1e-2;
    std::printf("%-8s/%-7s %5lld x %4lld  grouped vs double, %d groups, %d entries: %s\n", name_of(gu), name_of(dt),
                (long long) H, (long long) FF, G.n_groups, G.n_ent,
                ok ? "bitwise equal to the old kernels, within 1e-2 of the reference" : "FAIL");
    std::printf("  old kernel: max abs %.2e, rel %.2e, max rel %.2e   double reference: max abs %.2e, rel %.2e, "
                "max rel %.2e, max |ref| %.2e, worst entry rel %.2e\n", o_abs, rel_o, o_mrel, r_abs, rel_r, r_mrel,
                r_maxref, r_entrel);
    if (dt == 39) {
        std::printf("  MXFP4 down GPU dequantizer vs host port: %zu of %zu values differ\n", dq_diff,
                    (size_t) G.n_groups * FF * H);
        if (dq_diff != 0) ++g_fail;
    }
    if (!ok) ++g_fail;
    cudaFree(df);
}
