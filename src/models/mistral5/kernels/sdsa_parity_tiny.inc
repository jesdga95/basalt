// sdsa_parity_tiny.inc - attention over weights so small that their code scale would overflow. Included by sdsa_parity.cpp.

// A dominant first key leaves every later tile with weights that are tiny but not zero, beside lanes whose value scale is
// zero. Two heads have a nearly zero query: one whole tile is tiny, and one only its residual.
void test_attend_tiny_weights(cudaStream_t st) {
    constexpr int kTop = 2048, kKeys = kTop + 1, kDim = kSdsaHeadDim, kMaxHeads = 16;
    std::vector<float> keys((size_t) kKeys * kDim, 0.f), values((size_t) kKeys * kDim, 0.f);
    std::fill_n(keys.data(), kDim, 5.f);
    for (int i = 0; i < kKeys; i += 2) std::fill_n(values.data() + (size_t) i * kDim, kDim, 1.f);
    std::vector<float> query((size_t) kMaxHeads * kDim, 1.f);
    std::fill_n(query.data() + kDim, 2 * kDim, 0.f);
    query[kDim] = 0x1p-122f;
    query[2 * kDim] = 0x1.4cp-118f, query[2 * kDim + 1] = 0x1p-118f;
    std::vector<int32_t> ids((size_t) kKeys);
    std::iota(ids.begin(), ids.end(), 0);
    int32_t* d_ids = dev(ids);
    float *d_k = dev(keys), *d_v = dev(values), *d_q = dev(query), *d_out = zeros<float>((size_t) kMaxHeads * kDim);
    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8}) {
        SdsaCache cache{};
        cache.fmt = fmt;
        cache.kv = zeros<uint8_t>((size_t) kKeys * kv_row_bytes(fmt));
        kv_store(d_k, d_v, kDim, d_ids, kKeys, cache, st);
        for (int heads : {8, kMaxHeads}) {
            sdsa_attend_rows(d_q, (int64_t) heads * kDim, d_ids + kTop, d_ids, 1, heads, kTop, 1.0f / std::sqrt((float) kDim),
                             cache, d_out, st);
            ck(cudaStreamSynchronize(st), "tiny weights");
            const auto got = host(d_out, (size_t) heads * kDim);
            int not_finite = 0;
            double max_abs = 0.0;
            for (int i = 0; i < heads * kDim; ++i) {
                // the dominant key's value, or the mean of all of them where the query is nearly zero
                const double ref = i / kDim == 1 || i / kDim == 2 ? 0.5 : 1.0;
                if (!std::isfinite(got[(size_t) i])) ++not_finite;
                else max_abs = std::max(max_abs, std::abs((double) got[(size_t) i] - ref));
            }
            std::printf("sdsa_attend_rows tiny weights fmt=%d heads=%d: %d of %zu not finite, max_abs=%.3e\n", (int) fmt, heads,
                        not_finite, got.size(), max_abs);
            expect(not_finite == 0 && max_abs < 1e-4, "sdsa_attend_rows: finite and exact with tiny weights");
        }
        cudaFree(cache.kv);
    }
    for (void* p : {(void*) d_ids, (void*) d_k, (void*) d_v, (void*) d_q, (void*) d_out}) cudaFree(p);
}
