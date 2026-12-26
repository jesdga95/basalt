// sdsa_parity_nvfp4.inc - FP64 parity, width/position/H=8 invariance, and microbench for KvFmt::Nvfp4. Included by sdsa_parity.cpp.

void host_fwht256(double v[kSdsaHeadDim]) {
    for (int h = 1; h < kSdsaHeadDim; h <<= 1) {
        for (int i = 0; i < kSdsaHeadDim; i += 2 * h) {
            for (int j = 0; j < h; ++j) {
                const double x = v[i + j], y = v[i + j + h];
                v[i + j] = x + y;
                v[i + j + h] = x - y;
            }
        }
    }
    for (int i = 0; i < kSdsaHeadDim; ++i) v[i] *= 0.0625;
}

double host_e2m1(uint8_t nibble) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double m = kMag[nibble & 7u];
    return (nibble & 8u) ? -m : m;
}

void decode_nvfp4_vec(const uint8_t* row, int part, double out_v[kSdsaHeadDim]) {
    const uint8_t* p = row + part * 144;
    for (int g = 0; g < 16; ++g) {
        const double sc = (double) host_e4m3(p[128 + g]);
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = p[g * 8 + i];
            out_v[g * 16 + 2 * i] = host_e2m1(byte & 0x0Fu) * sc;
            out_v[g * 16 + 2 * i + 1] = host_e2m1(byte >> 4) * sc;
        }
    }
    host_fwht256(out_v);
}

void test_nvfp4_parity(cudaStream_t st) {
    constexpr int kHeads = 16, kH8 = 8, kTop = 2048, kRows = 16;
    const int64_t n_keys = 3072;
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);

    const auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 1401);
    const auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 1402);
    const auto q_in = rnd((size_t) kRows * ld_q, -1.f, 1.f, 1403);
    std::vector<int32_t> all_pos((size_t) n_keys);
    std::iota(all_pos.begin(), all_pos.end(), 0);
    std::vector<int32_t> qpos_h = {31, 63, 127, 255, 511, 1023, 2047, 2048, 2200, 2400, 2600, 2800, 2900, 3000, 3050, 3071};
    std::vector<int32_t> sel_h((size_t) kRows * kTop);
    for (int r = 0; r < kRows; ++r) {
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 3 + r * 7) % (qpos_h[(size_t) r] + 1));
        std::sort(sel_h.begin() + (ptrdiff_t) r * kTop, sel_h.begin() + (ptrdiff_t) (r + 1) * kTop);
    }

    float *d_k = dev(k_in), *d_v = dev(v_in), *d_q = dev(q_in);
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    const size_t rb = kv_row_bytes(KvFmt::Nvfp4);
    expect(rb == 288, "kv_row_bytes(Nvfp4) == 288");

    // Test both packed (cs=0) and pooled-strided (cs=432) layouts.
    SdsaCache cache{};
    cache.fmt = KvFmt::Nvfp4;
    cache.kv = zeros<uint8_t>((size_t) n_keys * rb);
    kv_store(d_k, d_v, kSdsaHeadDim, d_all, (int) n_keys, cache, st);

    const int64_t pooled_cs = 432;
    SdsaCache pooled{};
    pooled.fmt = KvFmt::Nvfp4;
    pooled.cs = pooled_cs;
    pooled.kv = zeros<uint8_t>((size_t) n_keys * (size_t) pooled_cs);
    kv_store(d_k, d_v, kSdsaHeadDim, d_all, (int) n_keys, pooled, st);

    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(kRows, kHeads, kTop, n_keys));
    float* d_out16 = zeros<float>((size_t) kRows * kHeads * kSdsaHeadDim);
    float* d_out_rows = zeros<float>((size_t) kRows * kHeads * kSdsaHeadDim);
    float* d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    float* d_out_pooled = zeros<float>((size_t) kRows * kHeads * kSdsaHeadDim);
    void* d_q8_fused = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, kRows));
    void* d_q8_ref = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, kRows));

    sdsa_attend(d_q, ld_q, d_qpos, d_sel, kRows, kHeads, kTop, scale, cache, n_keys, d_scr, d_out16, st);
    sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, kRows, kHeads, kTop, scale, cache, d_out_rows, st);
    sdsa_attend(d_q + (size_t) 15 * ld_q, ld_q, d_qpos + 15, d_sel + (size_t) 15 * kTop, 1, kHeads, kTop, scale, cache,
                n_keys, d_scr, d_out1, st);
    sdsa_attend(d_q, ld_q, d_qpos, d_sel, kRows, kHeads, kTop, scale, pooled, n_keys, d_scr, d_out_pooled, st);
    sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, kRows, kHeads, kTop, scale, cache, n_keys, d_scr, d_q8_fused, st);
    basalt::kernels::native_quantize_q8_1(d_out16, d_q8_ref, kHeads * kSdsaHeadDim, kRows, st);

    // H=8 vs H=16 bit-exact check (for TP=2).
    std::vector<float> q8_raw((size_t) 4 * kH8 * kSdsaHeadDim), q16_pad((size_t) 4 * kHeads * kSdsaHeadDim, 0.f);
    for (int r = 0; r < 4; ++r) {
        std::memcpy(&q8_raw[(size_t) r * kH8 * kSdsaHeadDim], &q_in[(size_t) (r + 12) * ld_q],
                    (size_t) kH8 * kSdsaHeadDim * sizeof(float));
        std::memcpy(&q16_pad[(size_t) r * kHeads * kSdsaHeadDim], &q8_raw[(size_t) r * kH8 * kSdsaHeadDim],
                    (size_t) kH8 * kSdsaHeadDim * sizeof(float));
    }
    float *dq8 = dev(q8_raw), *dq16p = dev(q16_pad);
    float *o8 = zeros<float>((size_t) 4 * kH8 * kSdsaHeadDim), *o16p = zeros<float>((size_t) 4 * kHeads * kSdsaHeadDim);
    float *or8 = zeros<float>((size_t) 4 * kH8 * kSdsaHeadDim), *or16p = zeros<float>((size_t) 4 * kHeads * kSdsaHeadDim);
    sdsa_attend(dq8, kH8 * kSdsaHeadDim, d_qpos + 12, d_sel + (size_t) 12 * kTop, 4, kH8, kTop, scale, cache, n_keys, d_scr, o8, st);
    sdsa_attend(dq16p, kHeads * kSdsaHeadDim, d_qpos + 12, d_sel + (size_t) 12 * kTop, 4, kHeads, kTop, scale, cache, n_keys, d_scr, o16p, st);
    sdsa_attend_rows(dq8, kH8 * kSdsaHeadDim, d_qpos + 12, d_sel + (size_t) 12 * kTop, 4, kH8, kTop, scale, cache, or8, st);
    sdsa_attend_rows(dq16p, kHeads * kSdsaHeadDim, d_qpos + 12, d_sel + (size_t) 12 * kTop, 4, kHeads, kTop, scale, cache, or16p, st);
    ck(cudaStreamSynchronize(st), "nvfp4 parity sync");

    const auto h16 = host(d_out16, (size_t) kRows * kHeads * kSdsaHeadDim);
    const auto hrows = host(d_out_rows, (size_t) kRows * kHeads * kSdsaHeadDim);
    const auto h1 = host(d_out1, (size_t) kHeads * kSdsaHeadDim);
    const auto hp = host(d_out_pooled, (size_t) kRows * kHeads * kSdsaHeadDim);
    const size_t q8_b = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, kRows);
    const auto hq8f = host(static_cast<const uint8_t*>(d_q8_fused), q8_b);
    const auto hq8r = host(static_cast<const uint8_t*>(d_q8_ref), q8_b);
    const auto ho8 = host(o8, (size_t) 4 * kH8 * kSdsaHeadDim), ho16 = host(o16p, (size_t) 4 * kHeads * kSdsaHeadDim);
    const auto hor8 = host(or8, (size_t) 4 * kH8 * kSdsaHeadDim), hor16 = host(or16p, (size_t) 4 * kHeads * kSdsaHeadDim);

    expect(std::memcmp(h1.data(), h16.data() + (size_t) 15 * kHeads * kSdsaHeadDim, (size_t) kHeads * kSdsaHeadDim * 4) == 0,
           "nvfp4 width invariance: rows=1 bit-exact vs row 15 of rows=16");
    expect(std::memcmp(h16.data(), hp.data(), h16.size() * 4) == 0, "nvfp4 pooled stride bit-exact vs packed");
    expect(hq8f == hq8r, "nvfp4 sdsa_attend_q8_1 bit-exact vs native_quantize_q8_1");
    bool h8_ok = true;
    for (int r = 0; r < 4; ++r)
        for (int i = 0; i < kH8 * kSdsaHeadDim; ++i)
            if (std::memcmp(&ho8[(size_t) r * kH8 * kSdsaHeadDim + i], &ho16[(size_t) r * kHeads * kSdsaHeadDim + i], 4) != 0 ||
                std::memcmp(&hor8[(size_t) r * kH8 * kSdsaHeadDim + i], &hor16[(size_t) r * kHeads * kSdsaHeadDim + i], 4) != 0)
                h8_ok = false;
    expect(h8_ok, "nvfp4 H=8 bit-exact vs H=16 padded (decode and prompt)");

    // FP64 CPU reference check across dense (r=0, nk=32) and sparse (r=15, nk=2048).
    const auto hkv = host(cache.kv, (size_t) n_keys * rb);
    double max_abs = 0.0, max_rel = 0.0, max_abs_rows = 0.0;
    for (int r : {0, 4, 15}) {
        const int nk = std::min(qpos_h[(size_t) r] + 1, kTop);
        const bool use_sel = qpos_h[(size_t) r] + 1 > kTop;
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> scores((size_t) nk);
            double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
            for (int ki = 0; ki < nk; ++ki) {
                const int64_t key = use_sel ? sel_h[(size_t) r * kTop + ki] : ki;
                double kk[kSdsaHeadDim];
                decode_nvfp4_vec(hkv.data() + (size_t) key * rb, 0, kk);
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q_in[(size_t) r * ld_q + h * kSdsaHeadDim + d] * kk[d];
                scores[(size_t) ki] = dot * (double) scale;
                mx = std::max(mx, scores[(size_t) ki]);
            }
            for (int ki = 0; ki < nk; ++ki) {
                const int64_t key = use_sel ? sel_h[(size_t) r * kTop + ki] : ki;
                const double w = std::exp(scores[(size_t) ki] - mx);
                sum += w;
                double vv[kSdsaHeadDim];
                decode_nvfp4_vec(hkv.data() + (size_t) key * rb, 1, vv);
                for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * vv[d];
            }
            double nrm = 0.0;
            for (int d = 0; d < kSdsaHeadDim; ++d) nrm = std::max(nrm, std::fabs(acc[d] / sum));
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const double ref = acc[d] / sum;
                const size_t ii = ((size_t) r * kHeads + h) * kSdsaHeadDim + d;
                const double ea = std::fabs((double) h16[ii] - ref);
                const double er = std::fabs((double) hrows[ii] - ref);
                max_abs = std::max(max_abs, ea);
                max_rel = std::max(max_rel, ea / (nrm + 1e-2));
                max_abs_rows = std::max(max_abs_rows, er);
            }
        }
    }
    std::printf("sdsa_attend nvfp4 fp64 parity: max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e\n", max_abs, max_rel, max_abs_rows);
    expect(max_abs < 5e-3 && max_rel < 1e-2 && max_abs_rows < 5e-3, "nvfp4 sdsa_attend vs fp64 reference");

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_q, (void*) d_all, (void*) d_qpos, (void*) d_sel, (void*) cache.kv,
                    (void*) pooled.kv, d_scr, (void*) d_out16, (void*) d_out_rows, (void*) d_out1, (void*) d_out_pooled,
                    d_q8_fused, d_q8_ref, (void*) dq8, (void*) dq16p, (void*) o8, (void*) o16p, (void*) or8, (void*) or16p})
        cudaFree(p);
}

void bench_nvfp4_microbenches(cudaStream_t st) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");
    auto bench = [&](const char* name, int iters, double bytes, auto fn) {
        for (int i = 0; i < 10; ++i) fn();
        ck(cudaStreamSynchronize(st), "warm");
        ck(cudaEventRecord(ev0, st), "ev0");
        for (int i = 0; i < iters; ++i) fn();
        ck(cudaEventRecord(ev1, st), "ev1");
        ck(cudaEventSynchronize(ev1), "sync");
        float ms = 0.f;
        ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = (double) ms * 1000.0 / iters;
        std::printf("BENCH %-44s %7.2f us/call  (%7.1f GB/s)\n", name, us, bytes / (us * 1e3));
    };
    constexpr int kHeads = 16, kTop = 2048;
    const int64_t n_keys = 65536;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;
    SdsaCache c4{};
    c4.fmt = KvFmt::Nvfp4;
    c4.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(KvFmt::Nvfp4));
    float* d_q = dev(rnd((size_t) 128 * ld_q, -1.f, 1.f, 1410));
    std::vector<int32_t> pos_h(128, (int32_t) (n_keys - 1)), sel_h((size_t) 128 * kTop);
    for (int r = 0; r < 128; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 29 + r * 7) % n_keys);
    int32_t *d_pos = dev(pos_h), *d_sel = dev(sel_h);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(128, kHeads, kTop, n_keys));
    float* d_out = zeros<float>((size_t) 128 * kHeads * kSdsaHeadDim);
    void* d_q8 = zeros<uint8_t>(basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16));
    bench("sdsa_attend_q8_1 rows=1 nk=2048 nvfp4", 100, 2048.0 * kv_row_bytes(KvFmt::Nvfp4),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 1, kHeads, kTop, scale, c4, n_keys, d_scr, d_q8, st); });
    bench("sdsa_attend_q8_1 rows=4 nk=2048 nvfp4", 100, 4.0 * 2048.0 * kv_row_bytes(KvFmt::Nvfp4),
          [&] { sdsa_attend_q8_1(d_q, ld_q, d_pos, d_sel, 4, kHeads, kTop, scale, c4, n_keys, d_scr, d_q8, st); });
    bench("sdsa_attend rows=128 nk=2048 nvfp4", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Nvfp4),
          [&] { sdsa_attend(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, c4, n_keys, d_scr, d_out, st); });
    bench("sdsa_attend_rows rows=128 nk=2048 nvfp4", 50, 128.0 * 2048.0 * kv_row_bytes(KvFmt::Nvfp4),
          [&] { sdsa_attend_rows(d_q, ld_q, d_pos, d_sel, 128, kHeads, kTop, scale, c4, d_out, st); });
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    for (void* p : {(void*) c4.kv, (void*) d_q, (void*) d_pos, (void*) d_sel, d_scr, (void*) d_out, d_q8}) cudaFree(p);
}
