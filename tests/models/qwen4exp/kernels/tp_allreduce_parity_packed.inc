// tests/models/qwen4exp/kernels/tp_allreduce_parity_packed.inc - the packed all-reduce's checks against a CPU coding of
// the same partials, included from tp_allreduce_parity.cu.
// A row as tp_pack_rows codes it: per 32 values a BF16 scale (the largest magnitude / 2047, rounded up) and 12-bit codes to
// nearest, ties to even; a value comes back as code * scale.
void coded_rows(const std::vector<float>& y, std::vector<float>& back) {
    constexpr float kRound = 12582912.f;   // adding and taking it off rounds a small float to an integer, ties to even
    back.resize(y.size());
    for (size_t g = 0; g < y.size(); g += 32) {
        const float* in = y.data() + g;
        float* out = back.data() + g;
        float m = 0.f;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(in[i]));
        const float want = m * (1.0f / 2047.0f);
        uint32_t b;
        std::memcpy(&b, &want, 4);
        if (b & 0xffffu) b = (b & 0xffff0000u) + 0x10000u;
        float scale;
        std::memcpy(&scale, &b, 4);
        const float inv = scale > 0.f ? 1.0f / scale : 0.f;
        float q[32];   // (a product of its own: no fused multiply-add)
        for (int i = 0; i < 32; ++i) q[i] = in[i] * inv;
        for (int i = 0; i < 32; ++i) out[i] = ((q[i] + kRound) - kRound) * scale;
    }
}

// The packed sums against the exact ones, in double precision (the checks that ask for it).
struct CodedError {
    double most = 0, err = 0, all = 0;
} g_coded;

void check_packed(Pair& p, Dev d[2], int rows, bool produce, uint32_t seed, bool error = false, long long delay0 = 0,
                  long long delay1 = 0) {
    const size_t n = (size_t) rows * N;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemset(d[r].out16, 0xff, n * 2));
        if (!produce) CK(cudaMemcpy(d[r].in, h[r].data(), n * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
    }
    both([&](int r) {
        const long long dl = r == 0 ? delay0 : delay1;
        if (dl > 0) spin_kernel<<<1, 1, 0, p.s[r]>>>(dl);
        const auto prod = [&](int r0, int nr) {
            CK(cudaMemcpyAsync(d[r].in + (size_t) r0 * N, h[r].data() + (size_t) r0 * N, (size_t) nr * N * 4,
                               cudaMemcpyHostToDevice, p.s[r]));
        };
        const TpSliced t = produce ? tp_packed_begin(d[r].in, d[r].out16, rows, N, p.pk[r], p.s[r], prod)
                                   : tp_packed_begin(d[r].in, d[r].out16, rows, N, p.pk[r], p.s[r]);
        for (int sl = 0; sl < t.slices; ++sl) tp_packed_slice(t, sl, p.pk[r], p.s[r]);
        tp_packed_end(t, p.pk[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<uint16_t> o[2] = {std::vector<uint16_t>(n), std::vector<uint16_t>(n)};
    std::vector<float> c[2];
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), d[r].out16, n * 2, cudaMemcpyDeviceToHost));
        coded_rows(h[r], c[r]);
    }
    size_t bad = 0, diff = 0, first = n;
    for (size_t i = 0; i < n; ++i) {
        if (o[0][i] != bf16_rn(c[0][i] + c[1][i])) {
            ++bad;
            if (first == n) first = i;
        }
        if (o[0][i] != o[1][i]) ++diff;
    }
    if (bad) fail(produce ? "packed (producer) sum != bf16 of the coded partials" : "packed sum != bf16 of the coded partials",
                  p.name, rows, (long long) first);
    if (diff) fail("packed rank 0 != rank 1", p.name, rows, (long long) diff);
    for (size_t i = 0; error && i < n; ++i) {
        const double want = (double) h[0][i] + (double) h[1][i], e = (double) c[0][i] + (double) c[1][i] - want;
        g_coded.most = std::max(g_coded.most, std::fabs(e));
        g_coded.err += e * e;
        g_coded.all += want * want;
    }
}
