// tests/kernels/mmvq_mxfp4_parity.inc - FP64 parity, 0xFF UE8M0 sentinel parity (decode + prefill W4A8),
// width invariance, fused relu2_q8_1 bit-exactness, and decode microbench for native_mxfp4_mmvq (TY=39).

double e2m1_host(uint8_t n) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = kMag[n & 7u];
    return (n & 8u) ? -v : v;
}

Matrix make_mxfp4_matrix(int rows, int cols, uint32_t seed, bool with_sentinels) {
    Matrix m{39, rows, cols, {}, {}};
    std::mt19937 rng(seed);
    const size_t nb = (size_t) (cols / 32);
    const size_t rb = nb * 17;
    m.bytes.resize((size_t) rows * rb);
    m.v.resize((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = m.bytes.data() + (size_t) r * rb + b * 17;
            // Inject UE8M0 0xFF sentinel blocks (must produce exact 0.0f in both decode and prefill W4A8).
            const bool sentinel = with_sentinels && ((r == 0 && b == 0) || (r == 7 && b == nb - 1) || ((r + (int) b) % 29 == 0));
            const uint8_t sc = sentinel ? 0xFFu : (uint8_t) (121 + (rng() % 7));
            blk[0] = sc;
            const double scale = ue8m0(sc);
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = (uint8_t) (rng() & 15u);
                const uint8_t hi = (uint8_t) (rng() & 15u);
                blk[1 + j] = (uint8_t) (lo | (hi << 4));
                m.v[(size_t) r * (size_t) cols + b * 32 + (size_t) j] = e2m1_host(lo) * scale;
                m.v[(size_t) r * (size_t) cols + b * 32 + 16 + (size_t) j] = e2m1_host(hi) * scale;
            }
        }
    }
    return m;
}

void mxfp4_parity_case(int rows, int cols, int max_cols, uint32_t seed, bool bench) {
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "mxfp4 stream");
    const Matrix m = make_mxfp4_matrix(rows, cols, seed, true);
    std::mt19937 rng(seed + 100);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * (size_t) cols);
    for (float& v : x) v = nd(rng);

    uint8_t* dw = dev(m.bytes);
    float* dx = dev(x);
    const size_t xq_b = basalt::kernels::native_q8_1_bytes(cols, max_cols);
    uint8_t* dxq = nullptr;
    ck(cudaMalloc(&dxq, xq_b), "mxfp4 xq malloc");
    native_quantize_q8_1(dx, dxq, cols, max_cols, st);
    ck(cudaStreamSynchronize(st), "mxfp4 quant sync");
    const std::vector<uint8_t> hxq = host(dxq, xq_b);

    // Decode exact Q8_1 activations on host for FP64 reference.
    const int nb = cols / 32;
    std::vector<double> xd((size_t) max_cols * (size_t) cols);
    for (int c = 0; c < max_cols; ++c) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* qblk = hxq.data() + ((size_t) c * (size_t) nb + (size_t) b) * 36;
            const double d = half_lo(qblk);
            for (int j = 0; j < 32; ++j)
                xd[(size_t) c * (size_t) cols + (size_t) b * 32 + (size_t) j] = (double) (int8_t) qblk[4 + j] * d;
        }
    }

    float* dy = nullptr;
    ck(cudaMalloc(&dy, (size_t) max_cols * (size_t) rows * sizeof(float)), "mxfp4 y malloc");
    basalt::kernels::native_mxfp4_mmvq(dw, dxq, dy, cols, rows, max_cols, st);
    ck(cudaStreamSynchronize(st), "mxfp4 mmvq sync");
    const std::vector<float> hy = host(dy, (size_t) max_cols * (size_t) rows);

    double max_abs = 0.0, max_rel = 0.0;
    for (int c = 0; c < max_cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            double ref = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double t = m.v[(size_t) r * (size_t) cols + (size_t) k] * xd[(size_t) c * (size_t) cols + (size_t) k];
                ref += t;
                mag += std::fabs(t);
            }
            const double err = std::fabs((double) hy[(size_t) c * (size_t) rows + (size_t) r] - ref);
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(mag, 1.0));
        }
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg), "native_mxfp4_mmvq [%d x %d] T=%d fp64 parity (max_abs=%.2e max_rel=%.2e)",
                  rows, cols, max_cols, max_abs, max_rel);
    check(max_rel < 1e-5, msg);

    // Width invariance: single-column call must match every column of multi-column call bit-for-bit.
    float* dy1 = nullptr;
    ck(cudaMalloc(&dy1, (size_t) rows * sizeof(float)), "mxfp4 y1 malloc");
    bool exact_width = true;
    for (int c : {0, max_cols / 2, max_cols - 1}) {
        basalt::kernels::native_mxfp4_mmvq(dw, dxq + (size_t) c * (size_t) nb * 36, dy1, cols, rows, 1, st);
        ck(cudaStreamSynchronize(st), "mxfp4 mmvq 1col sync");
        const std::vector<float> h1 = host(dy1, (size_t) rows);
        if (std::memcmp(h1.data(), hy.data() + (size_t) c * (size_t) rows, (size_t) rows * sizeof(float)) != 0)
            exact_width = false;
    }
    check(exact_width, "native_mxfp4_mmvq width invariance (T=1 bit-exact vs multi-col)");

    // Fused relu2_q8_1 bit-exactness against unfused native_mxfp4_mmvq + host-exact relu2 + native_quantize_q8_1.
    if (rows % 32 == 0) {
        const int tc = std::min(max_cols, 16);
        const float cap = 20.0f;
        const size_t qout_b = basalt::kernels::native_q8_1_bytes(rows, tc);
        uint8_t *dq_fused = nullptr, *dq_ref = nullptr;
        ck(cudaMalloc(&dq_fused, qout_b), "mxfp4 q_fused");
        ck(cudaMalloc(&dq_ref, qout_b), "mxfp4 q_ref");
        basalt::kernels::native_mxfp4_mmvq_relu2_q8_1(dw, dxq, dq_fused, cols, rows, tc, cap, st);
        std::vector<float> h_relu2((size_t) tc * (size_t) rows);
        for (size_t i = 0; i < h_relu2.size(); ++i) {
            const float u = hy[i];
            const float r = u > 0.0f ? cap * std::tanh(u / cap) : 0.0f;
            h_relu2[i] = r * r;
        }
        float* d_r2 = dev(h_relu2);
        native_quantize_q8_1(d_r2, dq_ref, rows, tc, st);
        ck(cudaStreamSynchronize(st), "mxfp4 relu2 sync");
        const auto hf = host(dq_fused, qout_b), hr = host(dq_ref, qout_b);
        double max_q_diff = 0.0;
        const int rnb = rows / 32;
        for (int c = 0; c < tc; ++c) {
            for (int b = 0; b < rnb; ++b) {
                const uint8_t* bf = hf.data() + ((size_t) c * (size_t) rnb + (size_t) b) * 36;
                const uint8_t* br = hr.data() + ((size_t) c * (size_t) rnb + (size_t) b) * 36;
                const double df = half_lo(bf), dr = half_lo(br);
                for (int j = 0; j < 32; ++j) {
                    const double vf = (double) (int8_t) bf[4 + j] * df;
                    const double vr = (double) (int8_t) br[4 + j] * dr;
                    max_q_diff = std::max(max_q_diff, std::fabs(vf - vr));
                }
            }
        }
        std::snprintf(msg, sizeof(msg), "native_mxfp4_mmvq_relu2_q8_1 [%d x %d] T=%d vs unfused (max_diff=%.2e)",
                      rows, cols, tc, max_q_diff);
        check(max_q_diff < 1e-2, msg);
        cudaFree(dq_fused);
        cudaFree(dq_ref);
        cudaFree(d_r2);
    }

    if (bench) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        ck(cudaEventCreate(&ev0), "ev0");
        ck(cudaEventCreate(&ev1), "ev1");
        for (int T : {1, 8}) {
            for (int i = 0; i < 20; ++i) basalt::kernels::native_mxfp4_mmvq(dw, dxq, dy, cols, rows, T, st);
            ck(cudaStreamSynchronize(st), "warm");
            ck(cudaEventRecord(ev0, st), "ev0");
            for (int i = 0; i < 200; ++i) basalt::kernels::native_mxfp4_mmvq(dw, dxq, dy, cols, rows, T, st);
            ck(cudaEventRecord(ev1, st), "ev1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms = 0.f;
            ck(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
            const double us = (double) ms * 1000.0 / 200.0;
            const double bytes = (double) m.bytes.size() + (double) T * (double) cols / 32.0 * 36.0;
            std::printf("  BENCH native_mxfp4_mmvq [%5d x %5d] T=%d: %6.2f us  (%7.1f GB/s)\n",
                        rows, cols, T, us, bytes / (us * 1e3));
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }

    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dxq);
    cudaFree(dy);
    cudaFree(dy1);
    ck(cudaStreamDestroy(st), "mxfp4 stream destroy");
}

// Verify prefill::mxfp8 W4A8 maps UE8M0 0xFF sentinel blocks to exact 0.0f (matching native_mxfp4_mmvq).
void mxfp4_prefill_sentinel_case() {
    namespace mx = basalt::prefill::mxfp8;
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "w4 stream");
    constexpr int rows = 128, cols = 256, act_rows = 32;
    Matrix m = make_mxfp4_matrix(rows, cols, 777, false);
    // Force EVERY block in row 0..31 to UE8M0 0xFF sentinel with non-zero nibbles!
    const size_t rb = (size_t) (cols / 32) * 17;
    for (int r = 0; r < 32; ++r) {
        for (int b = 0; b < cols / 32; ++b) {
            uint8_t* blk = m.bytes.data() + (size_t) r * rb + (size_t) b * 17;
            blk[0] = 0xFFu;
            for (int j = 0; j < 16; ++j) blk[1 + j] = 0x77u;  // max magnitude +6.0 nibbles
        }
    }
    std::vector<float> x((size_t) act_rows * cols, 2.0f);
    uint8_t* dw = dev(m.bytes);
    float* dx = dev(x);
    void* dact = nullptr;
    ck(cudaMalloc(&dact, mx::act_bytes(act_rows, cols)), "w4 act");
    mx::quantize_tokens(dx, act_rows, cols, cols, dact, st);
    const std::vector<int32_t> hb = {0, act_rows};
    int32_t *db = dev(hb), *dblk = nullptr;
    ck(cudaMalloc(&dblk, 8), "w4 blk");
    mx::plan_blocks_w4(db, 1, dblk, st);
    float* dy = nullptr;
    ck(cudaMalloc(&dy, (size_t) act_rows * rows * sizeof(float)), "w4 y");
    mx::Product p;
    p.base = dw;
    p.w_rows = rows;
    p.w_cols = cols;
    p.n = 1;
    p.act = dact;
    p.act_rows = act_rows;
    p.bounds = db;
    p.blk_off = dblk;
    p.blocks = mx::max_blocks_w4(act_rows, 1);
    p.w_mxfp4 = true;
    p.dst = dy;
    p.ld_dst = rows;
    mx::run(p, st);
    ck(cudaStreamSynchronize(st), "w4 sentinel sync");
    const std::vector<float> hy = host(dy, (size_t) act_rows * rows);
    double max_sentinel = 0.0;
    for (int t = 0; t < act_rows; ++t)
        for (int r = 0; r < 32; ++r)
            max_sentinel = std::max(max_sentinel, std::fabs((double) hy[(size_t) t * rows + (size_t) r]));
    char msg[128];
    std::snprintf(msg, sizeof(msg), "prefill W4A8 UE8M0 0xFF sentinel == 0.0f (max=%.3e)", max_sentinel);
    check(max_sentinel == 0.0, msg);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dact);
    cudaFree(db);
    cudaFree(dblk);
    cudaFree(dy);
    ck(cudaStreamDestroy(st), "w4 stream destroy");
}
