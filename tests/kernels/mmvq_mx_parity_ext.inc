// tests/kernels/mmvq_mx_parity_ext.inc - the paired-layout and 32-column MXFP8 checks and the paired product's
// microbench, included from mmvq_mx_parity.cu inside its anonymous namespace.

// Reference device relu2 + q8_1 matching the unfused two-kernel path (same tanhf and q8_1 rounding).
__global__ void ref_relu2_q8_1_kernel(const float* __restrict__ x, uint8_t* __restrict__ q, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) { const float v = fmaxf(cap * tanhf(xi / cap), 0.0f); r = v * v; }
    float am = fabsf(r), sum = r;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float raw_d = am * (1.0f / 127.0f);
    const float d = fabsf(raw_d) > 65504.0f ? copysignf(65504.0f, raw_d) : raw_d;
    const float s = fabsf(sum) > 65504.0f ? copysignf(65504.0f, sum) : sum;
    uint8_t* blk = q + (size_t) (i >> 5) * 36;
    if ((threadIdx.x & 31) == 0) *reinterpret_cast<__half2*>(blk) = __halves2half2(__float2half(d), __float2half(s));
    const float qv = am == 0.0f ? 0.0f : rintf(r / d);
    blk[4 + (threadIdx.x & 31)] = (uint8_t) (int8_t) fminf(fmaxf(qv, -127.0f), 127.0f);
}

void ext_parity_cases() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "ext stream");
    auto rand_x = [](int n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(n);
        for (float& v : x) v = nd(rng);
        return x;
    };
    // 1. paired_mmvq + full32 (unpaired & paired) + strided across every paired shape: Mistral 5 Nano's 3072 rows of
    // K {2048, 4096, 6144, 12288} and Flash's 5632 rows of K {7168, 22528} (full32 covers Nano's).
    struct Shape { int M, K; };
    for (Shape sh : {Shape{3072, 2048}, Shape{3072, 4096}, Shape{3072, 6144}, Shape{3072, 12288}, Shape{5632, 7168},
                     Shape{5632, 22528}}) {
        const int M = sh.M, K = sh.K;
        const size_t qrow = (size_t) (K / 32) * 36;
        auto m = make_matrix(46, M, K, 41 + K / 1024);
        auto x = rand_x(K * 32, 42 + K / 1024);
        for (int c = 0; c < 32; ++c)
            for (int i = 0; i < K; ++i)
                if ((i + c) % 3 == 0) x[(size_t) c * K + i] = 0.0f;
        uint8_t* dw = dev(m.bytes), *dw_p = dev(m.bytes);
        uint8_t* dq = nullptr, *scr = nullptr;
        float* dx = dev(x), *dy0 = nullptr, *dy1 = nullptr;
        const size_t scr_b = std::max(m.bytes.size() + 4, (size_t) K * 36);
        ck(cudaMalloc(&dq, qrow * 32), "ext dq");
        ck(cudaMalloc(&scr, scr_b), "ext scr");
        ck(cudaMalloc(&dy0, (size_t) M * 32 * 4), "ext dy0");
        ck(cudaMalloc(&dy1, (size_t) M * 32 * 4), "ext dy1");
        native_quantize_q8_1(dx, dq, K, 32, s);
        bool packed = false;
        char what[160];
        std::snprintf(what, sizeof what, "native_mxfp8_pairs [%d x %d]: pack", M, K);
        check(basalt::kernels::native_mxfp8_pairs(dw_p, K, M, scr, scr_b, packed) && packed, what);
        bool pair_ok = true;
        for (int nc : {1, 2, 3, 4, 5, 8, 16, 32}) {
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, nc, s);
            basalt::kernels::native_mxfp8_paired_mmvq(dw_p, dq, dy1, K, M, nc, s);
            ck(cudaStreamSynchronize(s), "pair sync");
            const auto a = host(dy0, (size_t) M * nc), b = host(dy1, (size_t) M * nc);
            pair_ok &= std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        }
        std::snprintf(what, sizeof what, "native_mxfp8_paired_mmvq [%d x %d]: bitwise exact (1..32)", M, K);
        check(pair_ok, what);
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 32, s);
        const auto ref32 = host(dy0, (size_t) M * 32);
        if (M == 3072 && K != 12288) {
            bool f32_u = basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s);
            ck(cudaStreamSynchronize(s), "full32 u");
            f32_u &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
            check(f32_u, "native_mxfp8_full32 [3072 x K]: unpaired bitwise exact");
        } else if (M == 3072) {
            check(!basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s),
                  "native_mxfp8_full32 [3072 x 12288]: unpaired cleanly declined");
        }
        if (M == 3072) {
            bool f32_p = basalt::kernels::native_mxfp8_full32(dw_p, dq, dy1, K, M, true, scr, scr_b, s);
            ck(cudaStreamSynchronize(s), "full32 p");
            f32_p &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
            check(f32_p, "native_mxfp8_full32 [3072 x K]: paired bitwise exact");
        }
        if (K == 4096) {
            auto bad = m.bytes;
            bad[4] = 0x7f;
            uint8_t* dbad = dev(bad);
            bool pbad = true;
            check(basalt::kernels::native_mxfp8_pairs(dbad, K, M, scr, scr_b, pbad) && !pbad &&
                      host(dbad, bad.size()) == bad,
                  "native_mxfp8_pairs: non-finite E4M3 rejected untouched");
            ck(cudaFree(dbad), "f");
        }
        const int ld = M + 64;
        float* ds = nullptr;
        ck(cudaMalloc(&ds, (size_t) ld * 4 * 4), "strided ds");
        ck(cudaMemset(ds, 0x55, (size_t) ld * 4 * 4), "strided fill");
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 4, s);
        basalt::kernels::native_mxfp8_mmvq_strided(dw, dq, ds, K, M, ld, 4, s);
        const auto a = host(dy0, (size_t) M * 4), b = host(ds, (size_t) ld * 4);
        bool sok = true;
        for (int c = 0; c < 4 && sok; ++c)
            sok = std::memcmp(a.data() + (size_t) c * M, b.data() + (size_t) c * ld, M * 4) == 0;
        check(sok, "native_mxfp8_mmvq_strided [3072 x K]: matches contiguous");
        ck(cudaFree(ds), "f"); ck(cudaFree(dy1), "f"); ck(cudaFree(dy0), "f");
        ck(cudaFree(scr), "f"); ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw_p), "f");
        ck(cudaFree(dw), "f");
    }
    // 2. fused relu2_q8_1 bitwise identical to native_mxfp8_mmvq + device relu2_q8_1 across [2048/4096/6144 x 3072].
    for (int M : {2048, 4096, 6144}) {
        const int K = 3072;
        const size_t qrow = (size_t) (K / 32) * 36, orow = (size_t) (M / 32) * 36;
        auto m = make_matrix(46, M, K, 43 + M / 1024);
        auto x = rand_x(K * 16, 44 + M / 1024);
        uint8_t* dw = dev(m.bytes), *dq = nullptr, *qo0 = nullptr, *qo1 = nullptr;
        float* dx = dev(x), *dy = nullptr;
        ck(cudaMalloc(&dq, qrow * 16), "r dq");
        ck(cudaMalloc(&dy, (size_t) M * 16 * 4), "r dy");
        ck(cudaMalloc(&qo0, orow * 16), "r qo0");
        ck(cudaMalloc(&qo1, orow * 16), "r qo1");
        native_quantize_q8_1(dx, dq, K, 16, s);
        bool ok = true;
        for (int nc : {1, 4, 8, 9, 16}) {
            const int64_t n = (int64_t) M * nc;
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy, K, M, nc, s);
            ref_relu2_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dy, qo0, n, 30.f);
            basalt::kernels::native_mxfp8_mmvq_relu2_q8_1(dw, dq, qo1, K, M, nc, 30.f, s);
            ck(cudaStreamSynchronize(s), "r sync");
            ok &= host(qo0, orow * nc) == host(qo1, orow * nc);
        }
        check(ok, "native_mxfp8_mmvq_relu2_q8_1 [M x 3072]: bitwise exact vs mmvq + relu2_q8_1 (1..16)");
        ck(cudaFree(qo1), "f"); ck(cudaFree(qo0), "f"); ck(cudaFree(dy), "f");
        ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw), "f");
    }
    ck(cudaStreamDestroy(s), "ext stream destroy");
}

// The paired product against the unpaired one, L2 cold, at T = 1..5, 8, 16 and 32 columns whose values are zero with
// probability `zero_pct` each (the squared ReLU's zeros): bitwise the same output, fewer weight bytes read where pairs
// are zero.
void paired_bench(int M, int K) {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "paired bench stream");
    const auto m = make_matrix(46, M, K, 51 + K / 1024);
    uint8_t* dw = dev(m.bytes), *dw_p = dev(m.bytes), *scr = nullptr, *dq = nullptr;
    float* dy = nullptr;
    const size_t scr_b = m.bytes.size() + 4;
    ck(cudaMalloc(&scr, scr_b), "paired bench scr");
    ck(cudaMalloc(&dq, (size_t) (K / 32) * 36 * 32), "paired bench q");
    ck(cudaMalloc(&dy, (size_t) M * 32 * 4), "paired bench y");
    bool packed = false;
    check(basalt::kernels::native_mxfp8_pairs(dw_p, K, M, scr, scr_b, packed) && packed, "paired bench: pack");
    for (int zero_pct : {0, 50, 80}) {
        std::mt19937 rng(61 + zero_pct);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        std::vector<float> x((size_t) K * 32);
        for (float& v : x) v = u(rng) * 100.0f < (float) zero_pct ? 0.0f : 4.0f * u(rng);
        float* dx = dev(x);
        native_quantize_q8_1(dx, dq, K, 32, s);
        ck(cudaStreamSynchronize(s), "paired bench quantize");
        for (int T : {1, 2, 3, 4, 5, 8, 16, 32}) {
            const double a = cold_us([&] { basalt::kernels::native_mxfp8_mmvq(dw, dq, dy, K, M, T, s); }, s);
            const double b = cold_us([&] { basalt::kernels::native_mxfp8_paired_mmvq(dw_p, dq, dy, K, M, T, s); }, s);
            std::printf("  bench PAIRED [%5d x %5d] zero %2d%% T=%2d  unpaired %7.1f us (%6.1f GB/s)  paired %7.1f us (%.2fx)\n",
                        M, K, zero_pct, T, a, (double) m.bytes.size() / (a * 1e3), b, a / b);
        }
        cudaFree(dx);
    }
    cudaFree(dy);
    cudaFree(dq);
    cudaFree(scr);
    cudaFree(dw_p);
    cudaFree(dw);
    cudaStreamDestroy(s);
}
