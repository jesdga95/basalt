// Partial acceptance replays a prefix of each layer's window, with a full window between records.
void test_gdp_commit() {
    const GdpShape s;
    constexpr int layers = 32;
    const int C = s.conv_cols(), A = s.heads * (1 + s.n);
    const size_t S = (size_t) s.heads * kGdpV * kGdpK;
    Rng rng(73);
    const auto random_rows = [&](size_t n, float scale, float bias) {
        std::vector<float> v(n);
        for (float& x : v) x = scale * rng.unit() + bias;
        return dev(v);
    };
    float* conv = random_rows((size_t) layers * kRows * C, 0.25f, -0.125f);
    float* ab = random_rows((size_t) layers * kRows * A, 0.5f, 0.5f);
    float* initial = random_rows(layers * S, 0.5f, -0.25f);
    float* ref = zeros<float>(layers * S);
    const auto serial = [&](int n) {
        for (int l = 0; l < layers; ++l)
            gdp_scan(conv + (size_t) l * kRows * C, ab + (size_t) l * kRows * A, A, ref + l * S, ref + l * S,
                     n, s, nullptr, nullptr);
    };
    float* got = zeros<float>(layers * S);
    const size_t bytes = layers * S * sizeof(float);
    const uint64_t hashes[] = {0x92ca6fac71944a62ull, 0xb159d1125efe0031ull, 0xb4dc7fe8075fc122ull, 0x9e462745ae805510ull};
    int i = 0;
    for (int n : {1, 2, 3, kRows - 1}) {
        cudaMemcpy(ref, initial, bytes, cudaMemcpyDeviceToDevice);
        cudaMemcpy(got, initial, bytes, cudaMemcpyDeviceToDevice);
        serial(n);
        gdp_commit(conv, ab, got, layers, n, s, nullptr);
        const auto expected = host(ref, layers * S), actual = host(got, layers * S);
        expect(std::memcmp(actual.data(), expected.data(), bytes) == 0, "gdp_commit: the bits of separate layers");
        expect(fnv1a64(actual.data(), bytes) == hashes[i++], "gdp_commit: frozen state");
        if (n <= 3) {
            const double before = time_us([&] { serial(n); });
            const double after = time_us([&] { gdp_commit(conv, ab, got, layers, n, s, nullptr); });
            const double traffic = 2.0 * bytes + (double) layers * n * (C - s.q_cols() + A) * sizeof(float);
            std::printf("bench gdp_commit %d rows: separate %.2f us, together %.2f us (%.0f effective GB/s, warm)\n", n, before, after,
                        traffic / (after * 1e3));
        }
    }
    for (float* p : {conv, ab, initial, ref, got}) cudaFree(p);
}
