// tests/kernels/iq_multi_muse.hpp - Muse Glimmer IQ MMA parity and prompt-path experiments.
#pragma once

// Compare the Muse decode path with the V1 launches, including graph replay.
void check_muse_mma(int ty, int m, int n, cudaStream_t st, std::mt19937& rng, bool measure) {
    constexpr int cols = 16, sample_rows = 8;
    const auto w = random_rows(ty, m, n, rng);
    auto* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "muse weights");
    auto x = random_x((size_t) cols * n, rng);
    for (float& v : x) v *= 0.125f;
    auto* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "muse activations");
    const size_t stride = (size_t) (n / 32) * 36;
    auto* q = dalloc<uint8_t>(cols * stride);
    k::quantize_q8_1_rows(dx, cols, n, q, st);
    auto* out = dalloc<float>((size_t) m * cols);
    std::vector<float> old((size_t) m * cols), got(old.size());
    auto ref = [&] {
        for (int c = 0; c < cols; c += 8)
            k::iq_mmvq(ty, dw, q + c * stride, out + c * m, n, m, 8, st, ty == 21);
    };
    auto mma = [&] { k::iq_mmvq(ty, dw, q, out, n, m, cols, st, true); };
    auto read = [&](std::vector<float>& dest) {
        ck(cudaMemcpyAsync(dest.data(), out, dest.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "muse outputs");
        ck(cudaStreamSynchronize(st), "muse synchronize");
    };
    ref();
    read(old);
    const auto before = k::iq_mmvq_mma_launches();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "muse capture");
    mma();
    ck(cudaStreamEndCapture(st, &graph), "muse end capture");
    ck(cudaGraphInstantiate(&exec, graph, 0), "muse instantiate");
    auto replay = [&] { ck(cudaGraphLaunch(exec, st), "muse graph"); };
    replay();
    read(got);
    const bool dispatched = k::iq_mmvq_mma_launches() == before + 1;
    double abs_max = 0.0, rel_max = 0.0, peak = 0.0;
    bool ok = dispatched;
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::abs((double) got[i] - old[i]);
        ok &= std::isfinite(got[i]) && std::isfinite(old[i]);
        abs_max = std::max(abs_max, err);
        rel_max = std::max(rel_max, err / std::max(0.01, std::abs((double) old[i])));
        peak = std::max(peak, std::abs((double) old[i]));
    }
    ok &= abs_max < 1e-3 && rel_max < 1e-3;
    if (!measure) {
        const auto all = got;
        for (int width = 2; width <= cols; ++width) {
            const int first = cols - width;
            const auto launches = k::iq_mmvq_mma_launches();
            k::iq_mmvq(ty, dw, q + first * stride, out, n, m, width, st, true);
            read(got);
            ok &= k::iq_mmvq_mma_launches() == launches + 1;
            ok &= std::equal(got.begin(), got.begin() + width * m, all.begin() + first * m);
        }
    }
    auto* deq = dalloc<float>((size_t) sample_rows * n);
    k::iq_dequant_f32(ty, dw, (int64_t) sample_rows * n, deq, st);
    std::vector<float> weights((size_t) sample_rows * n);
    std::vector<uint8_t> activations(cols * stride);
    ck(cudaMemcpyAsync(weights.data(), deq, weights.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "muse dequant");
    ck(cudaMemcpyAsync(activations.data(), q, activations.size(), cudaMemcpyDeviceToHost, st), "muse q8");
    ck(cudaStreamSynchronize(st), "muse double reference");
    if (!measure) { replay(); read(got); }
    const auto xq = dequant_q8_1(activations, (size_t) cols * n);
    double cpu_abs = 0.0, cpu_rel = 0.0;
    for (int c = 0; c < cols; ++c)
        for (int r = 0; r < sample_rows; ++r) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += weights[(size_t) r * n + i] * xq[(size_t) c * n + i];
            const double err = std::abs(sum - got[(size_t) c * m + r]);
            cpu_abs = std::max(cpu_abs, err);
            cpu_rel = std::max(cpu_rel, err / std::max(0.01, std::abs(sum)));
        }
    auto* half = dalloc<uint16_t>((size_t) sample_rows * n);
    k::iq_dequant_f16(ty, dw, (int64_t) sample_rows * n, half, st);
    std::vector<uint16_t> half_cpu(weights.size());
    ck(cudaMemcpyAsync(half_cpu.data(), half, half_cpu.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, st), "muse half");
    ck(cudaStreamSynchronize(st), "muse half dequantize");
    for (size_t i = 0; i < weights.size(); ++i)
        ok &= half_cpu[i] == k::f16_from_f32(weights[i]);
    cudaFree(half);
    // IQ3_XXS's scalar integer scale truncates prior to float conversion.
    ok &= cpu_abs < std::max(0.002, peak * 0.004);
    std::printf("%s M=%d K=%d n=16 graph=%s max_abs=%.7g max_rel=%.7g double_abs=%.7g double_rel=%.7g",
                name_of(ty), m, n, dispatched ? "MMA" : "fallback", abs_max, rel_max, cpu_abs, cpu_rel);
    if (measure) {
        constexpr int it = 24;
        const float a1 = time_ms(st, it, ref), b1 = time_ms(st, it, mma);
        const float b2 = time_ms(st, it, mma), a2 = time_ms(st, it, ref);
        const float a = (a1 + a2) * 0.5f, b = (b1 + b2) * 0.5f;
        std::printf(" ABBA_ms=%.4f,%.4f,%.4f,%.4f 52x_ms=%.3f->%.3f GB/s=%.0f",
                    a1, b1, b2, a2, a * 52, b * 52, (double) w.size() / (b * 1e6));
    }
    std::printf(" %s\n", ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    ck(cudaGraphExecDestroy(exec), "muse graph exec destroy");
    ck(cudaGraphDestroy(graph), "muse graph destroy");
    cudaFree(deq);
    cudaFree(out);
    cudaFree(q);
    cudaFree(dx);
    cudaFree(dw);
}

// A scalar-scale E4M3 GEMM check. Timings exclude the experimental conversion.
void bench_muse_fp8(cudaStream_t st, const uint16_t* w, const std::vector<uint16_t>& x, const float* expected,
                   int m, int n, int rows, uint8_t* work, size_t work_bytes) {
    auto codes = [](const uint16_t* half, size_t count, float& scale) {
        float peak = 0;
        for (size_t i = 0; i < count; ++i) peak = std::max(peak, std::abs(k::f32_from_f16(half[i])));
        scale = peak > 0 ? peak / 448.f : 1.f;
        std::vector<uint8_t> out(count);
        for (size_t i = 0; i < count; ++i)
            out[i] = __nv_cvt_float_to_fp8(k::f32_from_f16(half[i]) / scale, __NV_SATFINITE, __NV_E4M3);
        auto* dev = dalloc<uint8_t>(count);
        ck(cudaMemcpy(dev, out.data(), count, cudaMemcpyHostToDevice), "prefill FP8 codes");
        return dev;
    };
    std::vector<uint16_t> host_w((size_t) m * n);
    std::vector<float> ref((size_t) m * rows), got(ref.size());
    ck(cudaMemcpy(host_w.data(), w, host_w.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "FP8 weights");
    ck(cudaMemcpy(ref.data(), expected, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "FP8 reference");
    float ws = 0, xs = 0;
    auto* a8 = codes(host_w.data(), host_w.size(), ws);
    auto* b8 = codes(x.data(), (size_t) rows * n, xs);
    auto* y = dalloc<float>(ref.size());
    cublasLtHandle_t h = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t result{};
    const auto ok = [](cublasStatus_t e) { return e == CUBLAS_STATUS_SUCCESS; };
    const cublasOperation_t trans = CUBLAS_OP_T;
    const float alpha = ws * xs, beta = 0;
    int found = 0;
    const bool ready = ok(cublasLtCreate(&h)) && ok(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F)) &&
        ok(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans))) &&
        ok(cublasLtMatrixLayoutCreate(&a, CUDA_R_8F_E4M3, n, m, n)) &&
        ok(cublasLtMatrixLayoutCreate(&b, CUDA_R_8F_E4M3, n, rows, n)) &&
        ok(cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, m, rows, m)) &&
        ok(cublasLtMatmulPreferenceCreate(&pref)) &&
        ok(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &work_bytes, sizeof(work_bytes))) &&
        ok(cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 1, &result, &found));
    auto run = [&] { return cublasLtMatmul(h, op, &alpha, a8, a, b8, b, &beta, y, c, y, c, &result.algo, work, work_bytes, st); };
    if (ready && found && ok(run())) {
        const float ms = time_ms(st, 24, [&] { if (!ok(run())) std::exit(2); });
        ck(cudaMemcpy(got.data(), y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "FP8 output");
        double e2 = 0, r2 = 0;
        int nonfinite = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double error = (double) got[i] - ref[i];
            e2 += error * error;
            r2 += (double) ref[i] * ref[i];
            nonfinite += !std::isfinite(got[i]);
        }
        std::printf("  fp8_gemm_ms=%.4f fp8_rel_l2=%.6g fp8_nonfinite=%d\n", ms, std::sqrt(e2 / r2), nonfinite);
    } else std::printf("  fp8 FP32-output GEMM unavailable (heuristics=%d)\n", found);
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
    if (h) cublasLtDestroy(h);
    cudaFree(y);
    cudaFree(b8);
    cudaFree(a8);
}

// The same layouts and scratch cap as PromptPath::product_gguf. A synthetic
// activation check measures headroom and error for the half-output candidate.
void bench_muse_prefill(cudaStream_t st, std::mt19937& rng) {
    cublasHandle_t h = nullptr;
    auto blas = [](cublasStatus_t status) {
        if (status == CUBLAS_STATUS_SUCCESS) return;
        std::fprintf(stderr, "cuBLAS status %d\n", (int) status);
        std::exit(2);
    };
    blas(cublasCreate(&h));
    blas(cublasSetStream(h, st));
    constexpr int max_rows = 1024, max_tile = 6656;
    constexpr size_t work_bytes = 8u << 20;
    auto* work = dalloc<uint8_t>(work_bytes);
    blas(cublasSetWorkspace(h, work, work_bytes));
    const float one = 1, zero = 0;
    const uint16_t hone = 0x3c00, hzero = 0;
    for (int ty : {12, 13, 18, 21}) {
        for (auto [m, n] : {std::pair{4096, 6656}, {256, 6656}, {6656, 4096}, {19968, 6656}, {6656, 19968}}) {
            const int tile = max_tile * max_tile / n / 128 * 128;
            const int capacity = std::min(tile, m);
            const auto w = random_rows(ty, capacity, n, rng);
            auto* dw = dalloc<uint8_t>(w.size());
            ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "prefill weights");
            const auto x = random_x((size_t) max_rows * n, rng);
            std::vector<uint16_t> half_x(x.size());
            for (size_t i = 0; i < x.size(); ++i) half_x[i] = k::f16_from_f32(x[i] * 0.125f);
            auto* dx = dalloc<uint16_t>(x.size());
            ck(cudaMemcpy(dx, half_x.data(), half_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "prefill activations");
            auto* wb = dalloc<uint16_t>((size_t) std::min(tile, m) * n);
            auto* y = dalloc<float>((size_t) capacity * max_rows);
            for (int rows : {512, 1024}) {
                auto dequant = [&](int take) {
                    k::iq_dequant_f16(ty, dw, (int64_t) take * n, wb, st);
                };
                auto gemm = [&](int take) {
                    blas(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, take, rows, n, &one, wb, CUDA_R_16F, n, dx,
                                      CUDA_R_16F, n, &zero, y, CUDA_R_32F, capacity, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                };
                auto each = [&](const auto& f) {
                    for (int at = 0; at < m; at += tile) f(std::min(tile, m - at));
                };
                const float d = time_ms(st, 8, [&] { each(dequant); });
                const float g = time_ms(st, 8, [&] { each(gemm); });
                const float total = time_ms(st, 8, [&] {
                    each([&](int take) { dequant(take); gemm(take); });
                });
                std::printf("%s M=%d K=%d R=%d tile=%d dq_ms=%.4f gemm_ms=%.4f total_ms=%.4f\n",
                            name_of(ty), m, n, rows, tile, d, g, total);
                if (rows != 512 || m != 4096) continue;
                const int take = std::min(tile, m);
                auto* small = dalloc<uint16_t>((size_t) take * rows);
                dequant(take);
                auto gemm16 = [&] {
                    return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, take, rows, n, &hone, wb, CUDA_R_16F, n, dx,
                                        CUDA_R_16F, n, &hzero, small, CUDA_R_16F, take, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
                };
                const auto status = gemm16();
                if (status == CUBLAS_STATUS_SUCCESS) {
                    const float half_ms = time_ms(st, 16, [&] { blas(gemm16()); });
                    const float float_ms = time_ms(st, 16, [&] { gemm(take); });
                    std::vector<float> ref((size_t) capacity * rows);
                    std::vector<uint16_t> got((size_t) take * rows);
                    ck(cudaMemcpy(ref.data(), y, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "prefill float");
                    ck(cudaMemcpy(got.data(), small, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "prefill half");
                    double e2 = 0.0, ref2 = 0.0;
                    int nonfinite = 0;
                    for (int col = 0; col < rows; ++col)
                        for (int r = 0; r < take; ++r) {
                            const float a = ref[(size_t) col * capacity + r], b = k::f32_from_f16(got[(size_t) col * take + r]);
                            nonfinite += !std::isfinite(b);
                            e2 += (a - b) * (a - b);
                            ref2 += a * a;
                        }
                    std::printf("  fp32_ms=%.4f fp16_ms=%.4f fp16_rel_l2=%.6g fp16_nonfinite=%d\n",
                                float_ms, half_ms, std::sqrt(e2 / ref2), nonfinite);
                } else std::printf("  fp16 status=%d\n", (int) status);
                cudaFree(small);
                if (ty == 12) {
                    gemm(take);
                    ck(cudaStreamSynchronize(st), "prefill FP8 input");
                    bench_muse_fp8(st, wb, half_x, y, take, n, rows, work, work_bytes);
                }
            }
            cudaFree(y);
            cudaFree(wb);
            cudaFree(dx);
            cudaFree(dw);
        }
    }
    cudaFree(work);
    cublasDestroy(h);
}
