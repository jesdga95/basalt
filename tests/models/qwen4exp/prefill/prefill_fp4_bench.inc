// Timing portion of prefill_fp4_test, sharing the parity fixture and its GPU buffers.
void bench(cudaStream_t s) {
    constexpr int T = 16384, E = 512;
    std::mt19937 rng(77);
    // random code bytes with sane sub-block scales (timing only): one blob copied to every slot
    std::vector<uint8_t> h(BYTES);
    for (auto& v : h) v = (uint8_t) (rng() & 0x77);
    const float t4[4] = {0.01f, 0.01f, 0.01f, 0.0f};
    std::memcpy(h.data() + TAIL_OFF, t4, 16);
    const size_t stride = (BYTES + 255) / 256 * 256;
    Dev all(stride * E);
    for (int e = 0; e < E; ++e) ck(cudaMemcpy(all.as<uint8_t>() + stride * e, h.data(), BYTES, cudaMemcpyHostToDevice), "blob");
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = all.as<uint8_t>() + stride * e;
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    const Layer L = route(T, E, rng, 0);
    const int64_t rows = (int64_t) T * K;
    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaDeviceSynchronize(), "uploads");
    mmq::Context ctx;
    Bufs b(rows, L.bh.size());
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int w = 0; w < 2; ++w) run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    constexpr int R = 10;
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) run_mmq(ctx, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, true, s);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / R, flop = 2.0 * (double) rows * (1280.0 * N + (double) N * FF);
    const size_t cmp_rows = 4096;
    std::vector<float> m_gu(cmp_rows * 1280), m_dm(cmp_rows * N);
    ck(cudaMemcpy(m_gu.data(), b.gu.p, m_gu.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(m_dm.data(), b.dm.p, m_dm.size() * 4, cudaMemcpyDeviceToHost), "d");
    F4 f(rows, L.order.size());
    for (int w = 0; w < 2; ++w) run_fp4(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s, false);
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) run_fp4(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s, false);
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench fp4");
    float ms4 = 0;
    cudaEventElapsedTime(&ms4, e0, e1);
    std::vector<float> f_gu(cmp_rows * 1280), f_dm(cmp_rows * N);
    ck(cudaMemcpy(f_gu.data(), b.gu.p, f_gu.size() * 4, cudaMemcpyDeviceToHost), "d");
    ck(cudaMemcpy(f_dm.data(), b.dm.p, f_dm.size() * 4, cudaMemcpyDeviceToHost), "d");
    auto rel = [](const std::vector<float>& a, const std::vector<float>& r) {
        double e = 0, q = 0;
        for (size_t i = 0; i < a.size(); ++i) { e += (double) (a[i] - r[i]) * (a[i] - r[i]); q += (double) r[i] * r[i]; }
        return std::sqrt(e / q);
    };
    std::printf("bench: FP4 layer %.1f us (x%.2f vs MMQ); rel rms fp4 vs mmq: gate/up %.3e (tail-free), down %.3e\n",
                1e3 * ms4 / R, ms / ms4, rel(f_gu, m_gu), rel(f_dm, m_dm));
    // the production path: token planes, the gate/up product with the SwiGLU in its epilogue, a group per run
    F4Run run(rows);
    auto prod = [&]() { enqueue_fp4_group(f, run, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, (int64_t) 1 << 40, s); };
    for (int w = 0; w < 2; ++w) prod();
    cudaEventRecord(e0, s);
    for (int r = 0; r < R; ++r) prod();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench production");
    float msp = 0;
    cudaEventElapsedTime(&msp, e0, e1);
    const double flop4 = 2.0 * (double) rows * (1280.0 * N + (double) N * FF);
    std::printf("bench: FP4 expert path, %d tokens x top %d over %d experts: quantize per row + plain gate/up + SwiGLU "
                "%.1f us (%.1f TFLOP/s), token planes + fused SwiGLU %.1f us (%.1f TFLOP/s), x%.2f\n", T, K, E,
                1e3 * ms4 / R, flop4 / (1e3 * ms4 / R) * 1e-6, 1e3 * msp / R, flop4 / (1e3 * msp / R) * 1e-6, ms4 / msp);
    if (fp4::batch_supported(N, FF)) {
        std::vector<float> p_dm(cmp_rows * N);
        ck(cudaMemcpy(p_dm.data(), b.dm.p, p_dm.size() * 4, cudaMemcpyDeviceToHost), "p_dm");
        Dev a4x_b(fp4::token_bytes(T, N)), gsx_b((size_t) T * 4);
        Dev h_bf((size_t) rows * FF * 2);
        Dev a4h_b(fp4::a4_bytes(rows, FF, E)), gsh_b(fp4::scale_count(rows, E) * 4);
        Dev to_b((size_t) (E + 1) * 4), bo_b((size_t) (E + 1) * 4), dm_b((size_t) rows * N * 4);
        std::vector<int32_t> bounds_all((size_t) (E + 1), 0);
        for (size_t j = 0; j < L.order.size(); ++j) bounds_all[(size_t) L.order[j] + 1] = L.bh[j + 1] - L.bh[j];
        for (int e = 0; e < E; ++e) bounds_all[(size_t) (e + 1)] += bounds_all[(size_t) e];
        Dev bounds_dev((size_t) (E + 1) * 4);
        ck(cudaMemcpy(bounds_dev.p, bounds_all.data(), (size_t) (E + 1) * 4, cudaMemcpyHostToDevice), "bounds");
        auto run_batched = [&]() {
            fp4::quantize_tokens(x_dev.as<float>(), T, N, N, a4x_b.p, gsx_b.as<float>(), s);
            fp4::plan_blocks(bounds_dev.as<int32_t>(), E, to_b.as<int32_t>(), bo_b.as<int32_t>(), s);
            for (int e0 = 0; e0 < E; e0 += fp4::kMaxBatch) {
                const int n = std::min(fp4::kMaxBatch, E - e0);
                fp4::Batch fb;
                fb.n_embd = N; fb.ff = FF;
                fb.n = n;
                for (int i = 0; i < n; ++i) fb.blob[i] = blob[(size_t) (e0 + i)];
                fb.bounds = bounds_dev.as<int32_t>() + e0;
                fb.tile_off = to_b.as<int32_t>() + e0;
                fb.blk_off = bo_b.as<int32_t>() + e0;
                fb.ids = src_dev.as<int32_t>();
                fb.a4x = a4x_b.p; fb.gsx = gsx_b.as<float>();
                fb.tokens = T; fb.total_rows = rows;
                fb.down_off = DOWN_OFF; fb.tail_off = TAIL_OFF;
                fb.h_bf16 = h_bf.as<uint16_t>();
                fb.a4h = a4h_b.p; fb.gsh = gsh_b.as<float>();
                fb.dm = dm_b.as<float>();
                fp4::run_batch(fb, s);
            }
        };
        for (int w = 0; w < 2; ++w) run_batched();
        cudaEventRecord(e0, s);
        for (int r = 0; r < R; ++r) run_batched();
        cudaEventRecord(e1, s);
        ck(cudaEventSynchronize(e1), "bench batch");
        float msb = 0;
        cudaEventElapsedTime(&msb, e0, e1);
        std::vector<float> b_dm(cmp_rows * N);
        ck(cudaMemcpy(b_dm.data(), dm_b.p, b_dm.size() * 4, cudaMemcpyDeviceToHost), "b_dm");
        std::printf("bench: FP4 flat batch (4x128, BF16 H): %.1f us (%.1f TFLOP/s), x%.2f vs group; rel rms vs group %.3e\n",
                    1e3 * msb / R, flop4 / (1e3 * msb / R) * 1e-6, msp / msb, rel(b_dm, p_dm));
    }
    std::printf("bench: NVFP4 MMQ layer, %d tokens x top %d over %d experts (%zu with rows): %.1f us, %.1f TFLOP/s "
                "(gathers + q8_1 + gate/up + SwiGLU + down)\n", T, K, E, L.order.size(), us, flop / us * 1e-6);
}
