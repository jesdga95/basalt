// tests/kernels/iq_multi_muse.hpp - Muse Glimmer IQ MMA decode parity checks.
#pragma once

// Compare the Muse decode path with the V1 launches, including graph replay.
void check_muse_mma(int ty, int m, int n, cudaStream_t st, std::mt19937& rng, bool measure, int w_off = 0) {
    constexpr int cols = 16, sample_rows = 8;
    const auto w = random_rows(ty, m, n, rng);
    auto* raw = dalloc<uint8_t>(w.size() + 16);
    auto* dw = raw + w_off;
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
    for (const float v : old) peak = std::max(peak, std::abs((double) v));
    for (size_t i = 0; i < got.size(); ++i) {
        const double err = std::abs((double) got[i] - old[i]);
        ok &= std::isfinite(got[i]) && std::isfinite(old[i]);
        // The MMA is the more accurate of the two paths (exact int32 dot, one float scale), so it need not match the
        // scalar path's per-sub-block float rounding bit for bit: the bound scales with the output magnitude, not
        // with a cancelled element near zero.  The double reference below stays the tight accuracy anchor.
        ok &= err <= 1e-3 + 1e-4 * std::max(std::abs((double) old[i]), peak);
        abs_max = std::max(abs_max, err);
        rel_max = std::max(rel_max, err / std::max(0.01, std::abs((double) old[i])));
    }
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
        const int first = cols - 1;
        const auto launches = k::iq_mmvq_mma_launches();
        k::iq_mmvq(ty, dw, q + first * stride, out, n, m, 1, st, true);
        read(got);
        ok &= k::iq_mmvq_mma_launches() == launches;   // width 1 falls back to the scalar single-column kernel
        for (int r : {0, m - 1}) {
            const float want = all[(size_t) first * m + r], have = got[r];
            const double err = std::abs((double) have - (double) want);
            const bool close = err < 1e-3 && err / std::max(0.01, std::abs((double) want)) < 1e-3;
            ok &= std::isfinite(have) && ((ty == 18 || ty == 21) ? have == want : close);
        }
        // Strided output (ld_y = m + odd padding) with sentinel-filled padding: valid columns are bitwise equal to the
        // contiguous call, and every padding element between columns and after the matrix still holds the sentinel.
        const int ld = m + 37;
        auto* outs = dalloc<float>((size_t) cols * ld);
        const std::vector<float> sent((size_t) cols * ld, 12345.5f);
        std::vector<float> sgot(sent.size());
        auto strided = [&](int width, bool prefer, bool mma_launched) {
            const int first = cols - width;
            k::iq_mmvq(ty, dw, q + first * stride, out, n, m, width, st, prefer);
            read(got);
            ck(cudaMemcpyAsync(outs, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice, st), "sentinel");
            const auto launches = k::iq_mmvq_mma_launches();
            k::iq_mmvq(ty, dw, q + first * stride, outs, n, m, width, st, prefer, ld);
            ck(cudaMemcpyAsync(sgot.data(), outs, sgot.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "strided");
            ck(cudaStreamSynchronize(st), "strided synchronize");
            bool same = k::iq_mmvq_mma_launches() == launches + (mma_launched ? 1 : 0);
            for (int c = 0; c < width && same; ++c) {
                same &= std::memcmp(&sgot[(size_t) c * ld], &got[(size_t) c * m], (size_t) m * sizeof(float)) == 0;
                for (int r = m; r < ld; ++r) same &= sgot[(size_t) c * ld + r] == 12345.5f;
            }
            return same;
        };
        ok &= strided(16, true, true);
        ok &= strided(11, true, true);
        ok &= strided(1, true, false);
        ok &= strided(11, false, false);
        cudaFree(outs);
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
    cudaFree(raw);
}
