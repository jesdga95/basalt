// src/models/mistral5/kernels/peer_ops_parity.inc - included by kernels_parity.cpp.
void test_peer_ops() {
    const int R = 5, K = 10, L = 768;
    const float eps = 1e-5f;
    auto e = seeded_uniform((size_t) R * K * L, -1, 1, 8);
    auto wr = seeded_uniform((size_t) R * K, 0, 1, 9);
    auto nm = seeded_uniform(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    std::vector<int32_t> h_ids((size_t) R * K);
    std::vector<uint8_t> h_mask(512);
    for (int i = 0; i < 64; ++i) h_mask[i] = (uint8_t) (i & 1);
    for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = (int32_t) ((i * 7 + 3) % 64);
    int32_t *d_ids = dev(h_ids), *d_loc = zeros<int32_t>(h_ids.size()), *d_pr = zeros<int32_t>(h_ids.size());
    uint8_t* d_mask = dev(h_mask);
    split_peer_ids(d_ids, d_mask, d_loc, d_pr, (int) h_ids.size(), nullptr);
    auto got_loc = host(d_loc, h_ids.size()), got_pr = host(d_pr, h_ids.size());
    for (size_t i = 0; i < h_ids.size(); ++i) {
        const bool is_p = h_mask[(size_t) h_ids[i]] != 0;
        expect(got_loc[i] == (is_p ? -1 : h_ids[i]) && got_pr[i] == (is_p ? h_ids[i] : -1), "split_peer_ids");
    }
    // 32 of 512 experts are remote, but the hot set routes half of all slots to them.
    // A frequency-based allocation for this case used to overflow at 14 of the 25 remote slots.
    std::vector<float> local(e.size(), 0.f), remote(e.size(), 0.f);
    for (int p = 0; p < R * K; ++p) {
        const size_t off = (size_t) p * L;
        std::copy_n(e.data() + off, L, (got_pr[p] >= 0 ? remote : local).data() + off);
    }
    float *d_local = dev(local), *d_remote = dev(remote), *d_ref = zeros<float>(lc.size()), *d_out = zeros<float>(lc.size());
    peer_scatter_active(d_remote, d_pr, R * K, L, d_local, nullptr);
    expect(host(d_local, e.size()) == e, "peer scatter keeps every routed slot");
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_ref, nullptr);
    latent_combine(d_local, d_wr, R, K, L, d_nm, eps, d_out, nullptr);
    const auto got = host(d_out, lc.size()), ref = host(d_ref, lc.size());
    expect(rel_err(got, lc, 1e-2) < 1e-4, "peer combine vs double");
    expect(std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }) &&
               std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0,
           "peer combine bitwise exact");
    for (void* p : {(void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_ids, (void*) d_loc, (void*) d_pr,
                    (void*) d_mask, (void*) d_local, (void*) d_remote, (void*) d_out, (void*) d_ref})
        cudaFree(p);
}
