// tests/kernels/mmvq_mx_parity_packed.inc - packed-activation MXFP8 parity check, included from mmvq_mx_parity.cu.
        // the packed activations: bitwise equal to the plain call, and nothing written past the call's columns
        void* d_p = nullptr;
        ck(cudaMalloc(&d_p, basalt::kernels::native_mxfp8_packed_bytes(n_in, max_cols) + 64), "malloc packed");
        bool packed_same = true;
        for (int T : {1, 8, 9, 16, 17, 24, 31, 33, 40, 63, 64}) {
            if (T > max_cols) continue;
            ck(cudaMemset(d_y, 0xFF, sizeof(float) * (size_t) n_out * max_cols), "poison y");
            basalt::kernels::native_mxfp8_pack_act(d_q, d_p, n_in, T, s);
            {   // the records against the host's own layout of the Q8_1 blocks (columns past T zero)
                const int nbk = n_in / 32, ntiles = (T + 7) / 8;
                const std::vector<uint32_t> pk = host((const uint32_t*) d_p, (size_t) nbk * ntiles * 72);
                auto qword = [&](int col, int u, int k) {
                    uint32_t v;
                    std::memcpy(&v, q.data() + (size_t) col * qrow + (size_t) u * 36 + 4 * k, 4);
                    return v;
                };
                for (int u = 0; u < nbk && packed_same; ++u)
                    for (int tile = 0; tile < ntiles && packed_same; ++tile) {
                        const uint32_t* rec = pk.data() + ((size_t) u * ntiles + tile) * 72;
                        for (int i = 0; i < 32; ++i) {
                            const int col = tile * 8 + (i >> 2), t = i & 3;
                            packed_same = packed_same && rec[2 * i] == (col < T ? qword(col, u, 1 + t) : 0u) &&
                                          rec[2 * i + 1] == (col < T ? qword(col, u, 5 + t) : 0u);
                        }
                        for (int j = 0; j < 8; ++j) {
                            const int col = tile * 8 + j;
                            const float d = col < T ? (float) half_lo(q.data() + (size_t) col * qrow + (size_t) u * 36) : 0.0f;
                            uint32_t want;
                            std::memcpy(&want, &d, 4);
                            packed_same = packed_same && rec[64 + j] == want;
                        }
                    }
            }
            basalt::kernels::native_mxfp8_mmvq_packed(d_w, d_p, d_y, n_in, n_out, T, s);
            const std::vector<float> y = host(d_y, (size_t) n_out * max_cols);
            for (int c = 0; c < T && packed_same; ++c)
                packed_same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
            for (size_t i = (size_t) n_out * T; i < (size_t) n_out * max_cols && packed_same; ++i) {
                uint32_t u;
                std::memcpy(&u, &y[i], 4);
                packed_same = u == 0xFFFFFFFFu;
            }
        }
        if (bench && max_cols >= 64) {
            const double us = cold_us([&] { basalt::kernels::native_mxfp8_mmvq_packed(d_w, d_p, d_y, n_in, n_out, 64, s); }, s);
            std::printf("  bench pk    [%6d x %5d] T=64 %8.1f us  %7.1f GB/s of weights (L2 cold)\n", n_out, n_in, us,
                        (double) m.bytes.size() / (us * 1e3));
        }
        cudaFree(d_p);
        std::snprintf(what, sizeof what, "MXFP8 [%d x %d]: packed activations: records as the host lays them out, products bitwise equal to single-column calls, no stray writes",
                      n_out, n_in);
        check(packed_same, what);
