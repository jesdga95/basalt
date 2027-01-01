// --------------------------------------------------------------------------- prefill::mmq 46
size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * cols + 15) & ~(size_t) 15; }

void mmq_case(int rows, int cols, int T, bool bench) {
    const Matrix m = make_matrix(46, rows, cols, 11 + rows);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * cols);
    for (float& f : x) f = nd(rng);
    std::vector<int32_t> ident(T), rev(T), bounds{0, T};
    for (int i = 0; i < T; ++i) ident[i] = i, rev[i] = T - 1 - i;
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    int32_t *d_ident = dev(ident), *d_rev = dev(rev), *d_bounds = dev(bounds);
    const size_t qb = mmq::q8_bytes(T, cols);
    void *d_q = nullptr, *d_q2 = nullptr;
    ck(cudaMalloc(&d_q, qb), "malloc q");
    ck(cudaMalloc(&d_q2, qb), "malloc q2");
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) T * rows), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    char what[160];
    check(mmq::supported(46) && mmq::fits(46, rows) && qb >= basalt::prefill::mxfp8::act_bytes(T, cols),
          "mmq: MXFP8 supported, fits, q8 buffers hold its planes");
    mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
    mmq::quantize(d_x, d_rev, d_q2, 46, cols, cols, T, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> act = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    const std::vector<uint8_t> act2 = host((const uint8_t*) d_q2, basalt::prefill::mxfp8::act_bytes(T, cols));
    const uint8_t* sc = act.data() + scale_off(T, cols);
    const uint8_t* sc2 = act2.data() + scale_off(T, cols);
    bool mapped = true;
    for (int r = 0; r < T && mapped; ++r)
        mapped = std::memcmp(act2.data() + (size_t) r * cols, act.data() + (size_t) rev[r] * cols, cols) == 0 &&
                 std::memcmp(sc2 + (size_t) r * (cols / 32), sc + (size_t) rev[r] * (cols / 32), cols / 32) == 0;
    check(mapped, "mmq quantize: row r of the planes is row ids[r] of x");
    mmq::Context ctx;
    mmq::Product p;
    p.w = d_w;
    p.type = 46;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = m.bytes.size();
    p.n = 1;
    p.xq = d_q;
    p.bounds = d_bounds;
    p.ids = d_ident;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = d_y;
    p.ld_dst = rows;
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "run");
    const std::vector<float> y = host(d_y, (size_t) T * rows);
    double worst = 0.0;
    for (int t = 0; t < T; t += std::max(1, T / 37))
        for (int r = 0; r < rows; r += 7) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double a = e4m3(act[(size_t) t * cols + k]) * ue8m0(sc[(size_t) t * (cols / 32) + k / 32]);
                const double pr = m.v[(size_t) r * cols + k] * a;
                sum += pr;
                mag += std::fabs(pr);
            }
            const double v = y[(size_t) t * rows + r];
            worst = std::max(worst, std::isfinite(v) ? std::fabs(v - sum) / std::max(mag, 1e-30) : 1e9);
        }
    // fp32 accumulation once per 128-value K step of the GEMM: cols / 128 roundings of at most 2^-24 of the running sum
    const double tol = (cols / 128 + 1) * std::ldexp(1.0, -23);
    std::snprintf(what, sizeof what, "mmq MXFP8 [%d x %d] x %d rows vs exact sums over its planes (worst %.2e, bound %.1e)",
                  rows, cols, T, worst, tol);
    check(worst < tol, what);
    // the clamped SwiGLU's planes: gate/up [T][2 cols] -> h [T][cols]
    std::vector<float> gu((size_t) T * 2 * cols);
    for (float& f : gu) f = 4.0f * nd(rng);
    float* d_gu = dev(gu);
    const float limit = 10.0f;
    mmq::swiglu_clamped_quantize(d_gu, nullptr, d_q, 46, T, cols, limit, s);
    ck(cudaStreamSynchronize(s), "swiglu");
    const std::vector<uint8_t> hs = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    double hw = 0.0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < cols; ++k) {
            const double g = std::min<double>(gu[(size_t) t * 2 * cols + k], limit);
            const double u = std::clamp<double>(gu[(size_t) t * 2 * cols + cols + k], -limit, limit);
            const double h = g / (1.0 + std::exp(-g)) * u;
            const double sb = ue8m0(hs[scale_off(T, cols) + (size_t) t * (cols / 32) + k / 32]);
            const double got = e4m3(hs[(size_t) t * cols + k]) * sb;
            hw = std::max(hw, std::fabs(got - h) / (std::fabs(h) * 0.0625 + sb * std::ldexp(1.0, -9) + 1e-30));
        }
    std::snprintf(what, sizeof what, "mmq MXFP8 clamped SwiGLU planes within E4M3 rounding of h (worst %.2f of it)", hw);
    check(hw <= 1.0001, what);
    if (bench) {
        mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
        const double sec = 1e-6 * cold_us([&] { ctx.run(p, s); }, s, 9);
        std::printf("  bench mmq MXFP8 [%6d x %5d] x %5d rows  %8.1f us  %6.1f TFLOPS\n", rows, cols, T, sec * 1e6,
                    2.0 * T * rows * cols / sec / 1e12);
    }
    cudaFree(d_gu);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_ident);
    cudaFree(d_rev);
    cudaFree(d_bounds);
    cudaFree(d_q);
    cudaFree(d_q2);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

void capture_case() {
    const int n_out = 512, n_in = 5120, T = 6;
    const Matrix m0 = make_matrix(46, n_out, n_in, 41);
    const Matrix m1 = make_matrix(46, n_out, n_in, 42);
    std::mt19937 rng(43);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * T), "malloc q");
    const size_t n = (size_t) n_out * T;
    const size_t ybytes = sizeof(float) * n;
    float *d_r0 = nullptr, *d_r1 = nullptr, *d_y0 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
    ck(cudaMalloc(&d_r0, ybytes), "malloc r0");
    ck(cudaMalloc(&d_r1, ybytes), "malloc r1");
    ck(cudaMalloc(&d_y0, ybytes), "malloc y0");
    ck(cudaMalloc(&d_p0, ybytes), "malloc p0");
    ck(cudaMalloc(&d_p1, ybytes), "malloc p1");
    cudaStream_t st = nullptr, br = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream st");
    ck(cudaStreamCreateWithFlags(&br, cudaStreamNonBlocking), "stream br");
    ck(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming), "event ev0");
    ck(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming), "event ev1");

    native_quantize_q8_1(d_x, d_q, n_in, T, st);
    ck(cudaStreamSynchronize(st), "quantize");

    const struct {
        cudaStreamCaptureMode mode;
        const char* name;
    } modes[] = {
        {cudaStreamCaptureModeGlobal, "Global"},
        {cudaStreamCaptureModeThreadLocal, "ThreadLocal"},
        {cudaStreamCaptureModeRelaxed, "Relaxed"},
    };
    std::vector<std::vector<float>> cap_y0, cap_p0, cap_p1;
    std::vector<std::string> cap_notes;
    cap_y0.resize(3);
    cap_p0.resize(3);
    cap_p1.resize(3);
    cap_notes.resize(3);
    for (size_t mi = 0; mi < 3; ++mi) {
        const auto& mc = modes[mi];
        ck(cudaMemsetAsync(d_y0, 0, ybytes, st), "zero y0");
        ck(cudaMemsetAsync(d_p0, 0, ybytes, st), "zero p0");
        ck(cudaMemsetAsync(d_p1, 0, ybytes, st), "zero p1");
        ck(cudaStreamSynchronize(st), "zero sync");

        std::string note;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, mc.mode) == cudaSuccess) {
            try {
                native_mmvq(46, d_w0, d_q, d_y0, n_in, n_out, T, st);
                if (cudaEventRecord(ev0, st) != cudaSuccess || cudaStreamWaitEvent(br, ev0, 0) != cudaSuccess) {
                    throw std::runtime_error("fork event failed");
                }
                native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_p0, d_p1, n_in, n_out, T, br);
                if (cudaEventRecord(ev1, br) != cudaSuccess || cudaStreamWaitEvent(st, ev1, 0) != cudaSuccess) {
                    throw std::runtime_error("join event failed");
                }
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                if (ce != cudaSuccess) {
                    note = std::string("end capture: ") + cudaGetErrorString(ce);
                } else {
                    const cudaError_t ci = cudaGraphInstantiateWithFlags(&ge, g, 0);
                    if (ci != cudaSuccess) {
                        note = std::string("instantiate: ") + cudaGetErrorString(ci);
                    } else if (cudaGraphLaunch(ge, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                        note = std::string("replay: ") + cudaGetErrorString(cudaGetLastError());
                    } else {
                        cap_y0[mi] = host(d_y0, n);
                        cap_p0[mi] = host(d_p0, n);
                        cap_p1[mi] = host(d_p1, n);
                    }
                }
            } catch (const std::exception& ex) {
                note = ex.what();
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(st, &junk);
                if (junk) cudaGraphDestroy(junk);
            }
        } else {
            note = std::string("begin capture: ") + cudaGetErrorString(cudaGetLastError());
        }
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        cap_notes[mi] = note;
    }

    // Plain (non-capturing) reference after capture exercises the cudaStreamGetDevice path too.
    native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, st);
    native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, st);
    ck(cudaStreamSynchronize(st), "plain ref");
    const std::vector<float> r0 = host(d_r0, n), r1 = host(d_r1, n);

    for (size_t mi = 0; mi < 3; ++mi) {
        const auto& mc = modes[mi];
        std::string note = cap_notes[mi];
        bool ok = false;
        if (note.empty()) {
            ok = std::memcmp(cap_y0[mi].data(), r0.data(), ybytes) == 0 &&
                 std::memcmp(cap_p0[mi].data(), r0.data(), ybytes) == 0 &&
                 std::memcmp(cap_p1[mi].data(), r1.data(), ybytes) == 0;
            if (!ok) note = "output mismatch";
        }
        char what[160];
        if (note.empty()) {
            std::snprintf(what, sizeof what, "MXFP8 graph capture (%s, direct + forked pair): bitwise equal", mc.name);
        } else {
            std::snprintf(what, sizeof what, "MXFP8 graph capture (%s): %s", mc.name, note.c_str());
        }
        check(ok, what);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaStreamDestroy(br);
    cudaFree(d_w0);
    cudaFree(d_w1);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_r0);
    cudaFree(d_r1);
    cudaFree(d_y0);
    cudaFree(d_p0);
    cudaFree(d_p1);
}

void edge_scale_case() {
    // Exercise UE8M0 edge exponents (0x00 subnormal 2^-127, 0xFF NaN -> 0, 0x7F -> 1) and full int8 range [-128, 127].
    const int n_in = 4096, n_out = 64, T = 6;
    Matrix m{46, n_out, n_in, {}, {}};
    const size_t rb = (size_t) n_in / 128 * 132;
    m.bytes.resize(rb * n_out);
    m.v.resize((size_t) n_out * n_in);
    const uint8_t edge_sc[4] = {0x00u, 0xFFu, 0x7Fu, 0x7Bu};
    std::mt19937 rng(314);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < n_in / 128; ++b) {
            uint8_t* blk = m.bytes.data() + (size_t) r * rb + (size_t) b * 132;
            for (int s = 0; s < 4; ++s) blk[s] = edge_sc[(r + b + s) & 3];
            for (int k = 0; k < 128; ++k) {
                uint8_t c = (uint8_t) ((r * 13 + b * 7 + k) & 0xFFu);
                if ((c & 0x7F) == 0x7F) c = 0x38;
                blk[4 + k] = c;
                m.v[(size_t) r * n_in + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
            }
        }
    }
    // Sweep synthetic Q8_1 blocks directly so every int8 value [-128, 127] appears.
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    std::vector<uint8_t> q(qrow * T, 0);
    std::vector<double> xv((size_t) T * n_in);
    const uint16_t d_one = 0x3C00u;   // fp16 1.0
    for (int c = 0; c < T; ++c) {
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            std::memcpy(blk, &d_one, 2);
            for (int k = 0; k < 32; ++k) {
                const int8_t iv = (int8_t) ((c * 53 + b * 32 + k) - 128);
                blk[4 + k] = (uint8_t) iv;
                xv[(size_t) c * n_in + 32 * b + k] = (double) iv;
            }
        }
    }
    uint8_t* d_w = dev(m.bytes);
    uint8_t* d_q = dev(q);
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * T), "malloc edge y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc edge y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "edge stream");
    native_mmvq(46, d_w, d_q, d_y, n_in, n_out, T, s);
    const std::vector<float> y = host(d_y, (size_t) n_out * T);
    double worst = 0.0;
    bool same = true;
    for (int c = 0; c < T; ++c) {
        native_mmvq(46, d_w, d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        const std::vector<float> y1 = host(d_y1, n_out);
        if (std::memcmp(y.data() + (size_t) c * n_out, y1.data(), 4 * (size_t) n_out) != 0) same = false;
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const float got = y[(size_t) c * n_out + r];
            const double err = std::isfinite(got) ? std::fabs((double) got - sum) / std::max(mag, 1e-30) : 1e9;
            worst = std::max(worst, err);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "MXFP8 UE8M0 edge scales (0x00/0xFF) + full int8 range (rel %.2e)", worst);
    check(same && worst < std::ldexp(1.0, -20), what);
    cudaFree(d_w);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}
