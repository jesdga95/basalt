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
    std::vector<uint8_t> h_mask(64);
    for (int i = 0; i < 64; ++i) h_mask[i] = (uint8_t) (i & 1);
    for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = (int32_t) ((i * 7 + 3) % 64);
    int32_t *d_ids = dev(h_ids), *d_loc = zeros<int32_t>(h_ids.size()), *d_pr = zeros<int32_t>(h_ids.size());
    uint8_t* d_mask = dev(h_mask);
    float *d_part = zeros<float>((size_t) R * L), *d_lca = zeros<float>((size_t) R * L);
    split_peer_ids(d_ids, d_mask, d_loc, d_pr, (int) h_ids.size(), nullptr);
    auto got_loc = host(d_loc, h_ids.size()), got_pr = host(d_pr, h_ids.size());
    for (size_t i = 0; i < h_ids.size(); ++i) {
        const bool is_p = h_mask[(size_t) h_ids[i]] != 0;
        expect(got_loc[i] == (is_p ? -1 : h_ids[i]) && got_pr[i] == (is_p ? h_ids[i] : -1), "split_peer_ids");
    }
    latent_peer_sum(d_e, d_wr, d_pr, R, K, L, d_part, nullptr);
    latent_combine_add(d_e, d_loc, d_wr, d_part, R, K, L, d_nm, eps, d_lca, nullptr);
    expect(rel_err(host(d_lca, lc.size()), lc, 1e-2) < 1e-4, "latent_combine_add");
    // Late-merge fallback: latent_sum_norm (out-of-place and in-place).
    float *d_loc_sum = zeros<float>((size_t) R * L), *d_lsn = zeros<float>((size_t) R * L);
    latent_peer_sum(d_e, d_wr, d_loc, R, K, L, d_loc_sum, nullptr);
    latent_sum_norm(d_loc_sum, d_part, R, L, d_nm, eps, d_lsn, nullptr);
    expect(rel_err(host(d_lsn, lc.size()), lc, 1e-2) < 1e-4, "latent_sum_norm");
    latent_sum_norm(d_loc_sum, d_part, R, L, d_nm, eps, d_part, nullptr);
    expect(rel_err(host(d_part, lc.size()), lc, 1e-2) < 1e-4, "latent_sum_norm in-place");
    // Exact 0..k-1 slot-order pack/scatter/combine matches latent_combine bitwise.
    const int cap = R * K;
    float *d_pout = zeros<float>((size_t) cap * L), *d_e_loc = zeros<float>((size_t) R * K * L);
    float *d_lex = zeros<float>((size_t) R * L), *d_lc_ref = zeros<float>((size_t) R * L);
    int32_t *d_ppos = zeros<int32_t>((size_t) cap), *d_pcnt = zeros<int32_t>(1);
    std::vector<float> h_e_loc(e.size(), 0.f);
    for (int p = 0; p < R * K; ++p)
        if (got_loc[(size_t) p] >= 0) std::copy_n(e.data() + (size_t) p * L, L, h_e_loc.data() + (size_t) p * L);
    cudaMemcpy(d_e_loc, h_e_loc.data(), h_e_loc.size() * sizeof(float), cudaMemcpyHostToDevice);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc_ref, nullptr);
    peer_pack_active(d_e, d_pr, 0, R, K, L, d_pout, d_ppos, d_pcnt, cap, nullptr);
    peer_scatter_active(d_pout, d_ppos, d_pcnt, cap, L, d_e_loc, nullptr);
    latent_combine_exact_or_add(d_e_loc, d_loc, d_wr, d_part, d_pcnt, cap, R, K, L, d_nm, eps, d_lex, nullptr);
    auto got_lex = host(d_lex, lc.size()), got_ref = host(d_lc_ref, lc.size());
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        const auto finite = [](float v) { return std::isfinite(v); };
        return a.size() == b.size() && std::all_of(a.begin(), a.end(), finite) &&
               std::all_of(b.begin(), b.end(), finite) && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    expect(same(got_lex, got_ref), "latent_combine_exact_or_add bitwise exact");
    // Overflow must use the peer subtotal, not stale scattered slots or the in-place normalization above.
    constexpr int small = 1;
    latent_peer_sum(d_e, d_wr, d_pr, R, K, L, d_part, nullptr);
    cudaMemcpy(d_e_loc, h_e_loc.data(), h_e_loc.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_pcnt, 0, sizeof(int32_t));
    cudaMemset(d_lex, 0xff, lc.size() * sizeof(float));
    peer_pack_active(d_e, d_pr, 0, R, K, L, d_pout, d_ppos, d_pcnt, small, nullptr);
    expect(host(d_pcnt, 1).front() > small, "peer pack exceeds capacity");
    peer_scatter_active(d_pout, d_ppos, d_pcnt, small, L, d_e_loc, nullptr);
    latent_combine_exact_or_add(d_e_loc, d_loc, d_wr, d_part, d_pcnt, small, R, K, L, d_nm, eps, d_lex, nullptr);
    expect(same(host(d_lex, lc.size()), host(d_lca, lc.size())), "latent_combine_exact_or_add overflow vs add");
    for (void* p : {(void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_ids, (void*) d_loc, (void*) d_pr,
                    (void*) d_mask, (void*) d_part, (void*) d_lca, (void*) d_loc_sum, (void*) d_lsn,
                    (void*) d_pout, (void*) d_e_loc, (void*) d_lex, (void*) d_lc_ref, (void*) d_ppos, (void*) d_pcnt})
        cudaFree(p);
}
