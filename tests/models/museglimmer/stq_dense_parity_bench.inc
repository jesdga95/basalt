// Microbenchmark for stq_dense_parity (`--bench`): included inside the test's anonymous namespace.
void run_bench(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Decode Microbenchmark (vs NVFP4 wgemm) ===\n");
    struct Case {
        const char* name;
        int64_t rows, K;
    };
    const Case cases[] = {
        {"attn_qgkv 8704x6656", 8704, 6656},
        {"attn_o    6656x4096", 6656, 4096},
        {"ffn_gate  19968x6656", 19968, 6656},
        {"ffn_down  6656x19968", 6656, 19968},
    };
    // Row-width curve, including both sides of the ws16/ws32 and single/double-weight-pass edges (T=17, 33).
    const int Ts[] = {1, 4, 8, 16, 17, 24, 32, 33, 48, 64};
    uint16_t* d_x16 = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x16, (size_t) 64 * 19968 * 2), "bench x16");
    need_cuda(cudaMalloc(&d_y, (size_t) 64 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x16, 0x3c, (size_t) 64 * 19968 * 2), "init x16");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    // Also prepare NVFP4 wgemm baseline workspace: the slice count is not monotone in rows x K, so size it over
    // every case (a card with more SMs can pick more slices for a smaller matrix than the largest one).
    wg::Workspace ws{};
    {
        for (const Case& c : cases) {
            wg::Call wc{};
            wc.fmt = wg::Format::Nvfp4;
            wc.K = c.K;
            wc.m[0] = {nullptr, c.rows, nullptr, nullptr, c.rows};
            wc.n = 1;
            std::size_t p = 0, t = 0;
            wg::workspace_need(wc, p, t);
            ws.partial_floats = std::max(ws.partial_floats, p);
            ws.tickets_n = std::max(ws.tickets_n, t);
        }
        if (ws.tickets_n) {
            need_cuda(cudaMalloc(&ws.partial, ws.partial_floats * 4), "ws partial");
            need_cuda(cudaMalloc(&ws.tickets, ws.tickets_n * 4), "ws tickets");
            need_cuda(cudaMemset(ws.tickets, 0, ws.tickets_n * 4), "ws zero");
        }
    }
    float* d_scale = nullptr;
    need_cuda(cudaMalloc(&d_scale, 4), "scale");
    const float one = 1.0f;
    need_cuda(cudaMemcpy(d_scale, &one, 4, cudaMemcpyHostToDevice), "copy scale");

    for (const Case& c : cases) {
        // NVFP4 baseline.
        const size_t nv_bytes = (size_t) nvfp4p::bytes(c.rows, c.K);
        uint8_t* d_nv = nullptr;
        need_cuda(cudaMalloc(&d_nv, nv_bytes), "nv");
        need_cuda(cudaMemset(d_nv, 0x11, nv_bytes), "nv init");
        wg::Call wc{};
        wc.fmt = wg::Format::Nvfp4;
        wc.K = c.K;
        wc.m[0] = {d_nv, c.rows, d_scale, d_y, c.rows};
        wc.n = 1;
        std::printf("\n%s (NVFP4 %.1f MiB):\n", c.name, (double) nv_bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaStreamSynchronize(st), "warm nv");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "r0");
            for (int it = 0; it < kIter; ++it) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaEventRecord(e1, st), "r1");
            need_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  NVFP4  T=%2d: %7.1f us  (%5.1f GB/s)\n", T, us, (double) nv_bytes / (us * 1e3));
        }
        cudaFree(d_nv);

        for (int n : {40, 48, 56, 60, 64}) {
            HostStqMat m;
            m.fill_random(c.rows, c.K, n, (uint32_t) (9000 + n));
            m.upload();
            const double bytes = (double) (m.trellis.size() + m.suh.size() * 2 + m.svh.size() * 2);
            for (int T : Ts) {
                for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm stq");
                constexpr int kIter = 40;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double us = (double) ms * 1e3 / kIter;
                std::printf("  STQ%2d  T=%2d: %7.1f us  (%5.1f GB/s, %.2f bpw)\n", n, T, us, bytes / (us * 1e3), n / 16.0);
            }
        }
    }

    // Fused MLP (dual gate+up, SwiGLU, down), the per-layer path used by Muse Glimmer decode: one rate for all three,
    // and gate and up at their own rates.
    for (const auto& [ng, nu] : {std::pair<int, int>{56, 56}, {54, 60}}) {
        HostStqMat gate, up, down;
        gate.fill_random(19968, 6656, ng, 9101);
        up.fill_random(19968, 6656, nu, 9102);
        down.fill_random(6656, 19968, 56, 9103);
        gate.upload();
        up.upload();
        down.upload();
        const double bytes = (double) (gate.trellis.size() + up.trellis.size() + down.trellis.size() +
                                       (gate.suh.size() + up.suh.size() + down.suh.size() +
                                        gate.svh.size() + up.svh.size() + down.svh.size()) * 2);
        std::printf("\nFused MLP gate+up+swiglu+down (rates %d/%d/56, %.1f MiB):\n", ng, nu, bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w)
                sk::stq_dense_mlp(gate.dev(), up.dev(), down.dev(), d_x16, true, d_y, 6656, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "warm mlp");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "mlp r0");
            for (int it = 0; it < kIter; ++it)
                sk::stq_dense_mlp(gate.dev(), up.dev(), down.dev(), d_x16, true, d_y, 6656, T, sc, st);
            need_cuda(cudaEventRecord(e1, st), "mlp r1");
            need_cuda(cudaEventSynchronize(e1), "mlp sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "mlp elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  MLP%d/%d  T=%2d: %7.1f us  (%5.1f GB/s)\n", ng, nu, T, us, bytes / (us * 1e3));
        }
    }

    // Dense EXL3 mul1 decode (k2 8 and 12): the codebook path of stq_dense_gemm (T <= 8 band-pair, T >= 9 ws).
    {
        struct Mul1Case {
            const char* name;
            int64_t rows, K;
        };
        const Mul1Case mcases[] = {
            {"attn_o 6656x4096", 6656, 4096},
            {"ffn_gate 19968x6656", 19968, 6656},
        };
        const int mTs[] = {1, 8, 9, 32};
        for (const Mul1Case& mc : mcases) {
            for (int k2 : {8, 12}) {
                HostMul1Mat m;
                m.fill_random(mc.rows, mc.K, k2, (uint32_t) (9300 + k2));
                m.upload();
                const double bytes = (double) (m.trellis.size() + (m.suh_all.size() + m.svh.size()) * 2);
                std::printf("\nEXL3 mul1 k2=%d %s (%.1f MiB):\n", k2, mc.name, bytes / (1024.0 * 1024.0));
                for (int T : mTs) {
                    for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, mc.rows, T, sc, st);
                    need_cuda(cudaStreamSynchronize(st), "warm mul1");
                    constexpr int kIter = 40;
                    need_cuda(cudaEventRecord(e0, st), "mul1 r0");
                    for (int it = 0; it < kIter; ++it)
                        sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, mc.rows, T, sc, st);
                    need_cuda(cudaEventRecord(e1, st), "mul1 r1");
                    need_cuda(cudaEventSynchronize(e1), "mul1 sync");
                    float ms = 0.f;
                    need_cuda(cudaEventElapsedTime(&ms, e0, e1), "mul1 elapsed");
                    const double us = (double) ms * 1e3 / kIter;
                    std::printf("  EXL3%2d T=%2d: %7.1f us  (%5.1f GB/s)\n", k2, T, us, bytes / (us * 1e3));
                }
            }
        }
    }

    if (ws.partial) cudaFree(ws.partial);
    if (ws.tickets) cudaFree(ws.tickets);
    cudaFree(d_scale);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x16);
    cudaFree(d_y);
}
