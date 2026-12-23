// TP=2 8-head specialization parity: sdsa_attend and sdsa_attend_rows at heads=8 vs FP64 CPU ref
// and bit-exact vs heads=16 padded with 8 zero heads (across Fp8, Int8, Bf16).
void test_attend_h8_parity(cudaStream_t st) {
    constexpr int kH8 = 8, kH16 = 16, kTop = 2048, kRows = 4;
    const int64_t n_keys = 3072;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto k_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 901);
    const auto v_in = rnd((size_t) n_keys * kSdsaHeadDim, -1.f, 1.f, 902);
    const auto q8_raw = rnd((size_t) kRows * kH8 * kSdsaHeadDim, -1.f, 1.f, 903);
    std::vector<float> q16_in((size_t) kRows * kH16 * kSdsaHeadDim, 0.f);
    for (int r = 0; r < kRows; ++r)
        std::memcpy(&q16_in[(size_t) r * kH16 * kSdsaHeadDim], &q8_raw[(size_t) r * kH8 * kSdsaHeadDim],
                    (size_t) kH8 * kSdsaHeadDim * sizeof(float));
    std::vector<int32_t> all_pos((size_t) n_keys), qpos = {127, 511, 2047, 3071};
    std::iota(all_pos.begin(), all_pos.end(), 0);
    std::vector<int32_t> sel_h((size_t) kRows * kTop);
    for (int r = 0; r < kRows; ++r)
        for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 3 + r * 5) % (qpos[r] + 1));
    float *dk = dev(k_in), *dv = dev(v_in), *dq8 = dev(q8_raw), *dq16 = dev(q16_in);
    int32_t *d_all = dev(all_pos), *d_qpos = dev(qpos), *d_sel = dev(sel_h);
    float *o8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *o16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    float *or8 = zeros<float>((size_t) kRows * kH8 * kSdsaHeadDim), *or16 = zeros<float>((size_t) kRows * kH16 * kSdsaHeadDim);
    void* scr = zeros<uint8_t>(std::max(attn_scratch_bytes(kRows, kH8, kTop, n_keys), attn_scratch_bytes(kRows, kH16, kTop, n_keys)));
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache c{}; c.fmt = fmt; c.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, c, st);
        sdsa_attend(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, n_keys, scr, o8, st);
        sdsa_attend(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, n_keys, scr, o16, st);
        sdsa_attend_rows(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, c, or8, st);
        sdsa_attend_rows(dq16, kH16 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH16, kTop, scale, c, or16, st);
        ck(cudaStreamSynchronize(st), "h8 attend");
        const auto h8 = host(o8, (size_t) kRows * kH8 * kSdsaHeadDim), h16 = host(o16, (size_t) kRows * kH16 * kSdsaHeadDim);
        const auto hr8 = host(or8, (size_t) kRows * kH8 * kSdsaHeadDim), hr16 = host(or16, (size_t) kRows * kH16 * kSdsaHeadDim);
        SplitCache split(fmt, 63, n_keys);
        kv_store(dk, dv, kSdsaHeadDim, d_all, (int) n_keys, split.c, st);
        sdsa_attend(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, split.c, n_keys, scr, o8, st);
        sdsa_attend_rows(dq8, kH8 * kSdsaHeadDim, d_qpos, d_sel, kRows, kH8, kTop, scale, split.c, or8, st);
        ck(cudaStreamSynchronize(st), "h8 mapped attention");
        const auto direct = host(o8, h8.size()), prompt = host(or8, hr8.size());
        expect(std::memcmp(h8.data(), direct.data(), h8.size() * sizeof(float)) == 0 &&
               std::memcmp(hr8.data(), prompt.data(), hr8.size() * sizeof(float)) == 0, "h8 mapped attention bits");
        bool exact_a = true, exact_r = true;
        for (int r = 0; r < kRows; ++r)
            for (int i = 0; i < kH8 * kSdsaHeadDim; ++i) {
                if (std::memcmp(&h8[(size_t) r * kH8 * kSdsaHeadDim + i], &h16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_a = false;
                if (std::memcmp(&hr8[(size_t) r * kH8 * kSdsaHeadDim + i], &hr16[(size_t) r * kH16 * kSdsaHeadDim + i], 4) != 0) exact_r = false;
            }
        const auto hkv = host(c.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto dec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = hkv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                float sc[4];
                std::memcpy(sc, row + 2 * kSdsaHeadDim, sizeof(sc));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t cd = row[part * kSdsaHeadDim + d];
                    out_v[d] = (fmt == KvFmt::Fp8 ? (double) host_e4m3(cd) : (double) (int8_t) cd) * (double) sc[part * 2 + (d >= 128)];
                }
            }
        };
        double max_abs = 0.0, max_abs_r = 0.0;
        for (int h = 0; h < kH8; ++h) {
            std::vector<double> scores((size_t) kTop);
            double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
            for (int ki = 0; ki < kTop; ++ki) {
                double kk[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 0, kk);
                double dot = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q8_raw[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] * kk[d];
                scores[(size_t) ki] = dot * scale; mx = std::max(mx, scores[(size_t) ki]);
            }
            for (int ki = 0; ki < kTop; ++ki) {
                const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                double vv[kSdsaHeadDim]; dec(sel_h[(size_t) 3 * kTop + ki], 1, vv);
                for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * vv[d];
            }
            for (int d = 0; d < kSdsaHeadDim; ++d) {
                const double ref = acc[d] / sum;
                max_abs = std::max(max_abs, std::fabs((double) h8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
                max_abs_r = std::max(max_abs_r, std::fabs((double) hr8[((size_t) 3 * kH8 + h) * kSdsaHeadDim + d] - ref));
            }
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "sdsa_attend h8 vs h16-pad bit-exact & fp64 (fmt=%d max=%.2e rows=%.2e)", (int) fmt, max_abs, max_abs_r);
        expect(exact_a && exact_r && max_abs < 5e-3 && max_abs_r < 5e-3, msg);
        cudaFree(c.kv);
    }
    for (void* p : {(void*) dk, (void*) dv, (void*) dq8, (void*) dq16, (void*) d_all, (void*) d_qpos, (void*) d_sel,
                    (void*) o8, (void*) o16, (void*) or8, (void*) or16, scr}) cudaFree(p);
}
