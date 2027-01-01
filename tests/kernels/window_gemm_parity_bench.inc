// tests/kernels/window_gemm_parity_bench.inc - bench and hash helpers extracted from window_gemm_parity.cpp.

void bench_call(const char* name, wg::Format fmt, int64_t rows, int64_t K, bool swiglu, bool random = false,
                std::initializer_list<int> Ts = {1, 8, 16, 32, 48, 64}) {
    const size_t wb = fmt == wg::Format::F8 ? (size_t) rows * K : fmt == wg::Format::Bf16 ? (size_t) rows * K * 2
                      : fmt == wg::Format::Q8 || fmt == wg::Format::Mxfp8 ? (size_t) rows * K / 32 * 34 : np::bytes(rows, K);
    const size_t per = swiglu ? 2 * wb : wb;
    const int copies = (int) std::max<size_t>(2, (512u << 20) / per + 1);
    std::vector<uint8_t*> d_w((size_t) copies * (swiglu ? 2 : 1));
    std::vector<uint8_t> hw;
    if (random) {   // random codes (NVFP4: UE4M3 scales 0x30..0x3f after them), as a model's weights toggle
        hw.resize(wb);
        for (auto& b : hw) b = (uint8_t) rng();
        if (fmt == wg::Format::Nvfp4)
            for (size_t i = (size_t) rows * K / 2; i < wb; ++i) hw[i] = (uint8_t) (0x30 + (hw[i] & 15));
        if (fmt == wg::Format::Mxfp8)   // E4M3 codes without NaN, then scales of 1
            for (size_t i = 0; i < wb; ++i) hw[i] = i < (size_t) rows * K ? (uint8_t) (hw[i] & 0xBF) : i & 1 ? 0x3F : 0x80;
    }
    for (auto& p : d_w) {
        cudaMalloc(&p, wb);
        if (random) cudaMemcpy(p, hw.data(), wb, cudaMemcpyHostToDevice);
        else cudaMemset(p, 0x31, wb);
    }
    std::vector<float> x((size_t) R * K, 0.5f);
    if (random) {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
    }
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float* d_y;
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call c;
    c.fmt = fmt;
    c.K = K;
    if (swiglu) {
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
    }
    auto set = [&](int i) {
        if (swiglu) {
            c.m[0] = {d_w[2 * i], rows, nullptr, d_y, rows};
            c.m[1] = {d_w[2 * i + 1], rows, nullptr, nullptr, rows};
        } else {
            c.m[0] = {d_w[i], rows, nullptr, d_y, rows};
        }
    };
    set(0);
    need(c);
    {
        size_t p, t;
        wg::workspace_need(c, p, t);
        std::printf("%-24s tiles %zu, slices %zu\n", name, t, p ? p / R / (swiglu ? 2 * rows : rows) : 1);
    }
    basalt::kernels::PdlScope pdl(true);   // as a decode window launches them
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int T : Ts) {
        int it = 0;
        for (int i = 0; i < copies; ++i) {
            set(it++ % copies);
            wg::gemm(c, act, T, ws, nullptr);
        }
        const int n = 6 * copies;
        cudaEventRecord(e0);
        for (int i = 0; i < n; ++i) {
            set(it++ % copies);
            wg::gemm(c, act, T, ws, nullptr);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / n;
        const double flop = 2.0 * (double) rows * (double) K * T * (swiglu ? 2 : 1);
        std::printf("%-24s %6.1f MB  T=%2d %7.1f us (%5.0f GB/s, %5.1f TFLOPS)\n", name, per / 1e6, T, us, per / us / 1e3, flop / us / 1e6);
    }
    for (auto p : d_w) cudaFree(p);
    cudaFree(d_x); cudaFree(act); cudaFree(d_y);
}

// --hashes: a hash of every output of a set of calls (NVFP4 at Muse Glimmer's and Qwen3.8-27B's widths and its head, its
// SwiGLU pair with the bf16 rows, the Add, AddBf16 and three-matrix calls; F8, BF16 and Q8 too) at T = 1..16 and
// wider windows, fixed seeds: two builds whose lists match give the same bits.
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
void hashes() {
    struct H { wg::Format fmt; int64_t rows, K; int n; wg::Epilogue epi; const char* name; };
    const H hs[] = {{wg::Format::Nvfp4, 8704, 6656, 1, wg::Epilogue::Store, "fp4 qgkv"},
                    {wg::Format::Nvfp4, 6656, 4096, 1, wg::Epilogue::Store, "fp4 o"},
                    {wg::Format::Nvfp4, 19968, 6656, 2, wg::Epilogue::SwiGLU, "fp4 gate+up"},
                    {wg::Format::Nvfp4, 6656, 19968, 1, wg::Epilogue::Store, "fp4 down"},
                    {wg::Format::Nvfp4, 1024, 6656, 1, wg::Epilogue::Store, "fp4 drafter kv"},
                    {wg::Format::Nvfp4, 202112, 6656, 1, wg::Epilogue::Store, "fp4 head"},
                    {wg::Format::Nvfp4, 17408, 5120, 2, wg::Epilogue::SwiGLU, "fp4 27B gate+up"},
                    {wg::Format::Nvfp4, 5120, 17408, 1, wg::Epilogue::Add, "fp4 27B down add"},
                    {wg::Format::Nvfp4, 5120, 6144, 1, wg::Epilogue::AddBf16, "fp4 out addbf16"},
                    {wg::Format::Nvfp4, 2048, 5120, 3, wg::Epilogue::Store, "fp4 three"},
                    {wg::Format::Nvfp4, 128, 2048, 1, wg::Epilogue::Store, "fp4 128 rows"},
                    {wg::Format::F8, 10240, 5120, 1, wg::Epilogue::Store, "f8 qkv"},
                    {wg::Format::Bf16, 256, 5120, 1, wg::Epilogue::Store, "bf16 selector"},
                    {wg::Format::Q8, 6144, 2048, 1, wg::Epilogue::Store, "q8 gate"},
                    {wg::Format::Mxfp8, 12288, 3072, 1, wg::Epilogue::Store, "mxfp8 12288 rows"},
                    {wg::Format::Mxfp8, 3072, 12288, 1, wg::Epilogue::Add, "mxfp8 add"},
                    {wg::Format::Mxfp8, 5120, 6144, 1, wg::Epilogue::AddBf16, "mxfp8 addbf16"},
                    {wg::Format::Mxfp8, 1024, 3072, 3, wg::Epilogue::Store, "mxfp8 three"},
                    {wg::Format::Mxfp8, 608, 3072, 1, wg::Epilogue::Store, "mxfp8 608 rows"}};
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const H& h : hs) {
        rng.seed(11);
        std::vector<Mat> mats;
        std::vector<uint8_t*> dw;
        for (int i = 0; i < h.n; ++i) {
            mats.push_back(make_mat(h.fmt == wg::Format::Q8 || h.fmt == wg::Format::Mxfp8 ? wg::Format::F8 : h.fmt, h.rows, h.K));
            if (h.fmt == wg::Format::Q8) {   // Q8 planes: int8 codes, then fp16 scales per 32
                Mat& m = mats.back();
                m.bytes.resize((size_t) h.rows * h.K + (size_t) h.rows * (h.K / 32) * 2);
                for (size_t j = (size_t) h.rows * h.K; j < m.bytes.size(); j += 2) { m.bytes[j] = (uint8_t) rng(); m.bytes[j + 1] = 0x20; }
            }
            if (h.fmt == wg::Format::Mxfp8) {   // MXFP8 planes: E4M3 codes (no NaN), then bf16 powers of two per 32
                Mat& m = mats.back();
                m.bytes.resize((size_t) h.rows * h.K + (size_t) h.rows * (h.K / 32) * 2);
                for (size_t j = 0; j < (size_t) h.rows * h.K; ++j) m.bytes[j] = (uint8_t) (rng() & 0xBF);
                for (size_t j = (size_t) h.rows * h.K; j < m.bytes.size(); j += 2) {
                    const unsigned s = (120 + rng() % 10) << 7;
                    m.bytes[j] = (uint8_t) s;
                    m.bytes[j + 1] = (uint8_t) (s >> 8);
                }
            }
            dw.push_back(up(mats.back().bytes));
        }
        std::vector<float> x((size_t) R * h.K);
        for (auto& v : x) v = nd(rng);
        float* d_x = up(x);
        void* act;
        cudaMalloc(&act, wg::act_bytes(h.K));
        wg::pack(d_x, h.K, h.K, R, act, nullptr);
        const int64_t outs = h.epi == wg::Epilogue::SwiGLU ? 1 : h.n;
        float* d_y;
        cudaMalloc(&d_y, (size_t) outs * R * h.rows * 4);
        uint16_t* d_y16;
        cudaMalloc(&d_y16, (size_t) R * h.rows * 2);
        uint16_t* d_h;
        cudaMalloc(&d_h, (size_t) R * h.rows * 2);
        std::vector<float> y0((size_t) outs * R * h.rows);
        for (auto& v : y0) v = nd(rng);
        std::vector<uint16_t> y16((size_t) R * h.rows);
        for (auto& v : y16) v = bf16_of(nd(rng));
        float sc = 0.75f;
        float* d_sc = up(std::vector<float>{sc});
        wg::Call c;
        c.fmt = h.fmt;
        c.K = h.K;
        c.n = h.n;
        c.epi = h.epi;
        for (int i = 0; i < h.n; ++i)
            c.m[i] = {dw[(size_t) i], h.rows, i == 0 ? d_sc : nullptr, d_y + (h.epi == wg::Epilogue::SwiGLU ? 0 : (size_t) i * R * h.rows), h.rows};
        if (h.epi == wg::Epilogue::SwiGLU) c.act_out = d_h;
        if (h.epi == wg::Epilogue::AddBf16) c.m[0].y16 = d_y16;
        need(c, 1);
        std::printf("%-18s", h.name);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64}) {
            cudaMemcpy(d_y, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_y16, y16.data(), y16.size() * 2, cudaMemcpyHostToDevice);
            cudaMemset(d_h, 0, (size_t) R * h.rows * 2);
            if (h.fmt == wg::Format::F8 && T > 16) continue;
            wg::gemm(c, act, T, ws, nullptr);
            uint64_t hv = fnv(down(d_y, y0.size()).data(), y0.size() * 4);
            hv = fnv(down(d_y16, y16.size()).data(), y16.size() * 2, hv);
            hv = fnv(down(d_h, (size_t) R * h.rows).data(), (size_t) R * h.rows * 2, hv);
            std::printf(" %d:%016llx", T, (unsigned long long) hv);
        }
        std::printf("\n");
        for (auto p : dw) cudaFree(p);
        cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y16); cudaFree(d_h); cudaFree(d_sc);
    }
}

// Muse Glimmer's four layer products at T rows, back to back over 16 layers' random weights (more than L2), for
// `seconds`: us per layer (a card at its power cap runs at the clock this load sets).
void bench_layer(int T, double seconds) {
    struct M { int64_t rows, K; bool swiglu; };
    const M ms[] = {{8704, 6656, false}, {6656, 4096, false}, {19968, 6656, true}, {6656, 19968, false}};
    constexpr int L = 16;
    std::vector<uint8_t*> w;
    std::vector<wg::Call> calls;
    void* act;
    const int64_t Kmax = 19968;
    cudaMalloc(&act, wg::act_bytes(Kmax));
    std::vector<float> x((size_t) R * Kmax);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float* d_x = up(x);
    wg::pack(d_x, Kmax, Kmax, R, act, nullptr);
    float* d_y;
    cudaMalloc(&d_y, (size_t) R * 19968 * 4);
    for (int l = 0; l < L; ++l)
        for (const M& m : ms) {
            const size_t wb = np::bytes(m.rows, m.K);
            std::vector<uint8_t> hw(wb);
            for (auto& b : hw) b = (uint8_t) rng();
            for (size_t i = (size_t) m.rows * m.K / 2; i < wb; ++i) hw[i] = (uint8_t) (0x30 + (hw[i] & 15));
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = m.K;
            for (int j = 0; j < (m.swiglu ? 2 : 1); ++j) {
                uint8_t* d;
                cudaMalloc(&d, wb);
                cudaMemcpy(d, hw.data(), wb, cudaMemcpyHostToDevice);
                w.push_back(d);
                c.m[j] = {d, m.rows, nullptr, j == 0 ? d_y : nullptr, m.rows};
            }
            if (m.swiglu) {
                c.n = 2;
                c.epi = wg::Epilogue::SwiGLU;
            }
            need(c);
            calls.push_back(c);
        }
    basalt::kernels::PdlScope pdl(true);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const auto& c : calls) wg::gemm(c, act, T, ws, nullptr);
    cudaEventRecord(e0);
    int layers = 0;
    float ms_total = 0;
    while (ms_total < seconds * 1000.0) {
        for (int r = 0; r < 20; ++r)
            for (const auto& c : calls) wg::gemm(c, act, T, ws, nullptr);
        layers += 20 * L;
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms_total, e0, e1);
    }
    std::printf("glimmer layer T=%d: %.1f us a layer (%d layers)\n", T, 1000.0 * ms_total / layers, layers);
    for (auto p : w) cudaFree(p);
    cudaFree(act); cudaFree(d_x); cudaFree(d_y);
}

}  // namespace

