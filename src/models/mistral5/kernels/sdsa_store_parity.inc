// Compare four independent, strided cache destinations against the original per-segment launches.
template <int H>
void test_store_batch(KvFmt fmt) {
    constexpr int R = 16, D = kSdsaHeadDim, Q = H * kIdxDim, K = kIdxDim + H, ld = 2 * D + 32;
    const auto input = seeded_uniform(R * ld, -2, 2, 67);
    auto* kv = dev(input);
    auto* q = dev(seeded_uniform(R * Q, -2, 2, 68));
    auto* kw = dev(seeded_uniform(R * K, -2, 2, 69));
    auto* kn = dev(seeded_uniform(kIdxDim, 0.5f, 1.5f, 70));
    auto* kb = dev(seeded_uniform(kIdxDim, -0.1f, 0.1f, 71));
    const int cs = (int) kv_row_bytes(fmt) + 32, is = kIdxRowBytes + 16;
    constexpr int slots = 4, cells = slots * R;
    auto* expected = zeros<uint8_t>(cells * (cs + is));
    auto* actual = zeros<uint8_t>(cells * (cs + is));
    auto* ref = zeros<float>(R * (Q + H));
    auto* got = zeros<float>(R * (Q + H));
    SdsaCache layout{nullptr, nullptr, fmt, cs, is};
    for (int rows : {1, 10, R}) {
        std::vector<uint8_t*> table(2 * rows);
        std::vector<int32_t> pos(rows);
        for (int r = 0; r < rows; ++r) {
            const int slot = (r + rows) % slots;
            pos[r] = R - 1 - r / slots;
            table[r] = actual + slot * R * cs;
            table[rows + r] = actual + cells * cs + slot * R * is;
        }
        auto** t = dev(table);
        auto* p = dev(pos);
        cudaMemset(expected, 0, cells * (cs + is));
        cudaMemset(actual, 0, cells * (cs + is));
        for (int r = 0; r < rows; ++r) {
            const int slot = (r + rows) % slots;
            SdsaCache c{expected + slot * R * cs, expected + cells * cs + slot * R * is, fmt, cs, is};
            kv_store(kv + r * ld, kv + r * ld + D, ld, p + r, 1, c, nullptr);
            idx_prepare(q + r * Q, kw + r * K, K, kn, kb, 1e-6f, p + r, 1, H, 0.125f, c, ref + r * Q, ref + R * Q + r * H, nullptr);
        }
        const auto store = [&] {
            sdsa_store_batch(kv, ld, q, kw, K, kn, kb, 1e-6f, p, rows, H, 0.125f, layout, t, t + rows, got, got + R * Q, nullptr);
        };
        store();
        const auto bytes = host(actual, cells * (cs + is));
        const auto y = host(got, R * (Q + H)), x = host(ref, R * (Q + H));
        expect(bytes == host(expected, bytes.size()) && !std::memcmp(y.data(), x.data(), y.size() * sizeof(float)),
               "sdsa_store_batch: same KV, index and query bits as individual rows");
        double abs = 0, rel = 0;
        for (int r = 0; r < rows; ++r) {
            const auto* row = bytes.data() + (((r + rows) % slots) * R + pos[r]) * cs;
            double values[2 * D];
            std::copy_n(input.data() + r * ld, 2 * D, values);
            if (fmt == KvFmt::Nvfp4) {
                hadamard256(values);
                hadamard256(values + D);
            }
            for (int i = 0; i < 2 * D; ++i) {
                const double value = values[i];
                const double e = std::abs(kv_row_host(row, i / D, i % D, fmt, e4m3) - value);
                abs = std::max(abs, e);
                if (value) rel = std::max(rel, e / std::abs(value));
            }
        }
        expect(abs < (fmt == KvFmt::Nvfp4 ? 1.25 : fmt == KvFmt::Fp8 ? 0.13 : 0.008), "sdsa_store_batch: KV rounding");
        const double us = time_us(store, 100);
        const double traffic = (double) rows * ((2 * D + Q + K + Q + H) * 4 + (int) kv_row_bytes(fmt) + (int) kIdxRowBytes);
        std::printf("sdsa_store_batch fmt=%d heads=%d rows=%d: KV vs FP64 max abs %.3e relative %.3e, %.2f us (%.1f GB/s)\n",
                    (int) fmt, H, rows, abs, rel, us, traffic / (us * 1000));
        cudaFree(p);
        cudaFree(t);
    }
    for (float* v : {kv, q, kw, kn, kb, ref, got}) cudaFree(v);
    cudaFree(expected);
    cudaFree(actual);
}
