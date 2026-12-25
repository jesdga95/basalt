// tests/kernels/window_gemm_parity_mxfp8.inc - the MXFP8 case of window_gemm_parity.cpp, inside its anonymous namespace.

// MXFP8 blocks (132 bytes per 128 values: four exponent bytes, then 128 E4M3 codes) laid out as MXFP8 planes
// (mxfp8_planes) against a double reference on code x 2^(d - 127), exact in bf16; rows bitwise at any T
void parity_mxfp8(int64_t rows, int64_t K) {
    std::vector<uint8_t> blk((size_t) rows * K / 128 * 132);
    for (size_t b = 0; b < blk.size() / 132; ++b) {
        for (int s = 0; s < 4; ++s) blk[b * 132 + s] = (uint8_t) (110 + rng() % 26);
        for (int k = 0; k < 128; ++k) {
            uint8_t code;
            do code = (uint8_t) rng(); while ((code & 0x7f) == 0x7f);   // no NaN
            blk[b * 132 + 4 + k] = code;
        }
    }
    auto e4m3 = [](uint8_t v) {
        const int e = (v >> 3) & 15, m = v & 7;
        const double f = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
        return v & 0x80 ? -f : f;
    };
    uint8_t* d_blk = up(blk);
    uint8_t* d_pl;
    cudaMalloc(&d_pl, (size_t) rows * K / 32 * 34);
    int32_t* d_bad;
    cudaMalloc(&d_bad, sizeof(int32_t));
    cudaMemset(d_bad, 0, sizeof(int32_t));
    wg::mxfp8_planes(d_blk, rows, K, d_pl, d_bad, nullptr);
    int32_t bad = 0;
    cudaMemcpy(&bad, d_bad, sizeof bad, cudaMemcpyDeviceToHost);
    const auto x = make_x(K);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float *d_y, *d_y2;
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    cudaMalloc(&d_y2, (size_t) R * rows * 4);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call c;
    c.fmt = wg::Format::Mxfp8;
    c.K = K;
    c.m[0] = {d_pl, rows, nullptr, d_y, rows};
    need(c);
    wg::gemm(c, act, R, ws, nullptr);
    const auto y = down(d_y, (size_t) R * rows);
    const auto hx = bf16_rows(act, (size_t) R * K);
    double worst = 0, worst_abs = 0;
    for (int t = 0; t < R; ++t)
        for (int64_t r = 0; r < rows; r += 7) {
            double sum = 0, sa = 0;
            for (int64_t k = 0; k < K; ++k) {
                const size_t b = (size_t) r * (K / 128) + k / 128, v = (size_t) k % 128;
                const double w = e4m3(blk[b * 132 + 4 + v]) * std::ldexp(1.0, blk[b * 132 + v / 32] - 127);
                sum += w * hx[(size_t) t * K + k];
                sa += std::fabs(w * hx[(size_t) t * K + k]);
            }
            const double e = std::fabs(y[(size_t) t * rows + r] - sum);
            worst_abs = std::max(worst_abs, e);
            worst = std::max(worst, e / std::max(sa, 1e-30));
        }
    int diff = 0;
    for (int T : {1, 5, 8, 9, 16, 17, 24, 25, 32, 48, 49, 64}) {
        cudaMemset(d_y2, 0, (size_t) R * rows * 4);
        c.m[0].y = d_y2;
        wg::gemm(c, act, T, ws, nullptr);
        diff += std::memcmp(down(d_y2, (size_t) T * rows).data(), y.data(), (size_t) T * rows * 4) != 0;
    }
    // Add with a scale into fp32 rows: every row of a window has the bits of its one-row call
    c.epi = wg::Epilogue::Add;
    float* d_sc = up(std::vector<float>{0.0317f});
    c.m[0].scale = d_sc;
    cudaMemcpy(d_y2, d_y, (size_t) R * rows * 4, cudaMemcpyDeviceToDevice);
    for (int t = 0; t < R; ++t) {
        c.m[0].y = d_y2 + (size_t) t * rows;
        wg::gemm(c, (const uint16_t*) act + (size_t) t * K, 1, ws, nullptr);
    }
    const auto alone = down(d_y2, (size_t) R * rows);
    c.m[0].y = d_y2;
    for (int T : {2, 8, 9, 16, 17, 24, 32, 33, 48, 63, 64}) {
        if (T > R) break;
        cudaMemcpy(d_y2, d_y, (size_t) R * rows * 4, cudaMemcpyDeviceToDevice);
        wg::gemm(c, act, T, ws, nullptr);
        diff += std::memcmp(down(d_y2, (size_t) T * rows).data(), alone.data(), (size_t) T * rows * 4) != 0;
    }
    c.m[0].scale = nullptr;
    cudaFree(d_sc);
    c.epi = wg::Epilogue::Store;
    // T >= 64 takes the wide instance: 128 rows against one-row calls, bitwise at T 64, 65, 100, 127, 128
    {
        constexpr int RW = 2 * wg::kRows;
        std::vector<float> x2((size_t) RW * K);
        std::normal_distribution<float> nd;
        for (int t = 0; t < RW; ++t)
            for (int64_t k = 0; k < K; ++k) x2[(size_t) t * K + k] = std::ldexp(1.0f, (3 * t) % 20 - 10) * nd(rng);
        float* d_x2 = up(x2);
        void* act2;
        cudaMalloc(&act2, (size_t) RW * K * 2);
        wg::pack(d_x2, K, K, RW, act2, nullptr);
        float *d_ref, *d_wide;
        cudaMalloc(&d_ref, (size_t) RW * rows * 4);
        cudaMalloc(&d_wide, (size_t) RW * rows * 4);
        need(c, 2);
        for (int t = 0; t < RW; ++t) {
            c.m[0].y = d_ref + (size_t) t * rows;
            wg::gemm(c, (const uint16_t*) act2 + (size_t) t * K, 1, ws, nullptr);
        }
        const auto ref = down(d_ref, (size_t) RW * rows);
        for (int T : {64, 65, 100, 127, 128}) {
            cudaMemset(d_wide, 0, (size_t) RW * rows * 4);
            c.m[0].y = d_wide;
            wg::gemm(c, act2, T, ws, nullptr);
            diff += std::memcmp(down(d_wide, (size_t) T * rows).data(), ref.data(), (size_t) T * rows * 4) != 0;
        }
        cudaFree(d_x2); cudaFree(act2); cudaFree(d_ref); cudaFree(d_wide);
    }
    const bool ok = worst < 5e-5 && diff == 0 && bad == 0;
    char name[64];
    std::snprintf(name, sizeof name, "MXFP8 %lldx%lld", (long long) rows, (long long) K);
    std::printf("%-24s vs double: max abs %.3g, rel %.3g; rows bitwise across T: %s; inexact %d%s\n", name, worst_abs, worst,
                diff ? "NO" : "yes", bad, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    cudaFree(d_blk); cudaFree(d_pl); cudaFree(d_bad); cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y2);
}
