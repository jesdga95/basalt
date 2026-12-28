float f16(uint16_t bits) { return __half2float(__half_raw{bits}); }

struct VisionError {
    double abs = 0., rel = 0.;
    void add(uint16_t bits, double want) {
        const double diff = std::fabs(f16(bits) - want);
        if (!std::isfinite(diff)) throw std::runtime_error("non-finite vision value");
        abs = std::max(abs, diff);
        if (want != 0.) rel = std::max(rel, diff / std::fabs(want));
    }
    void check(const char* label, double limit) const {
        std::printf("%s vs FP64: max abs %.3e relative %.3e\n", label, abs, rel);
        expect(abs < limit, label);
    }
};

void test_vision_attention(int gx, int gy, bool bench) {
    constexpr int heads = 16, D = kVisionHeadDim, W = heads * D;
    const int n = gx * gy;
    const size_t count = (size_t) n * W;
    auto qkv = seeded_uniform(count * 3, -2, 2, 61);
    std::fill_n(qkv.begin(), W, 0.f);   // a uniform row catches unmasked padding in the last tile
    float* src = dev(qkv);
    uint16_t *q = zeros<uint16_t>(count), *k = zeros<uint16_t>(count), *v = zeros<uint16_t>(count);
    uint16_t *out = zeros<uint16_t>(count);
    auto rotate = [&] { v_qkv_rope(src, n, gx, heads, 10000.f, q, k, v, nullptr); };
    auto attend = [&] { v_attention(q, k, v, out, n, heads, 0, n, nullptr); };
    rotate();
    attend();
    const auto Q = host(q, count), K = host(k, count), V = host(v, count), y = host(out, count);
    VisionError rope, attn;
    for (int r = 0; r < n; ++r)
        for (int j = 0; j < D / 2; ++j) {
            const int m = j < D / 4 ? 2 * j : 2 * (j - D / 4) + 1;
            const double a = (j < D / 4 ? r / gx : r % gx) * std::pow(10000., -2.0 * m / D);
            const double c = std::cos(a), s = std::sin(a);
            for (int h = 0; h < heads; ++h) {
                const size_t at = ((size_t) h * n + r) * D + 2 * j;
                const float* x = qkv.data() + (size_t) r * 3 * W + h * D + 2 * j;
                rope.add(Q[at], x[0] * c - x[1] * s);
                rope.add(Q[at + 1], x[0] * s + x[1] * c);
                rope.add(K[at], x[W] * c - x[W + 1] * s);
                rope.add(K[at + 1], x[W] * s + x[W + 1] * c);
                rope.add(V[at], x[2 * W]);
                rope.add(V[at + 1], x[2 * W + 1]);
            }
        }
    rope.check("v_qkv_rope", 0.0011);
    // Compare every query in a short grid, and the tile boundaries and extremes in a large one.
    std::vector<double> scores(n);
    for (int r = 0; r < n; ++r) {
        if (n > 256 && r != 0 && r != 63 && r != 64 && r != n / 2 && r != n - 1) continue;
        for (int h = 0; h < heads; ++h) {
            const size_t base = (size_t) h * n * D;
            for (int t = 0; t < n; ++t) {
                double dot = 0.;
                for (int i = 0; i < D; ++i) dot += (double) f16(Q[base + r * D + i]) * f16(K[base + t * D + i]);
                scores[t] = dot / std::sqrt((double) D);
            }
            const double mx = *std::max_element(scores.begin(), scores.end());
            double sum = 0., acc[D] = {};
            for (int t = 0; t < n; ++t) {
                const double p = std::exp(scores[t] - mx);
                sum += p;
                for (int i = 0; i < D; ++i) acc[i] += p * f16(V[base + t * D + i]);
            }
            for (int i = 0; i < D; ++i) attn.add(y[(size_t) r * W + h * D + i], acc[i] / sum);
        }
    }
    attn.check("v_attention", 0.0015);
    // Keep the entire key set. Move a query to another warp and test a partial first and last query tile.
    for (int begin : {1, n / 2, n - 1}) {
        const int end = std::min(n, begin + 65);
        v_attention(q, k, v, out, n, heads, begin, end, nullptr);
        const auto part = host(out, (size_t) (end - begin) * W);
        expect(std::equal(part.begin(), part.end(), y.begin() + (size_t) begin * W), "v_attention query window");
    }
    if (bench) {
        const double rotation = time_us(rotate), attention = time_us(attend, 5);
        std::printf("v_qkv_rope n=%d: %.2f us %.2f GB/s\n", n, rotation, 18. * count / rotation / 1e3);
        std::printf("v_attention n=%d: %.2f us %.2f TFLOP/s\n", n, attention, 4. * W * n * n / attention / 1e6);
    }
    // Change the head stride, keeping the patch coordinates of the first rows.
    const int prefix = std::min(n / 2, 65);
    v_qkv_rope(src, prefix, gx, heads, 10000.f, q, k, v, nullptr);
    auto same = [&](const uint16_t* ptr, const std::vector<uint16_t>& full) {
        const auto part = host(ptr, prefix * W);
        for (int h = 0; h < heads; ++h) {
            const auto first = part.begin() + h * prefix * D;
            if (!std::equal(first, first + prefix * D, full.begin() + h * n * D)) return false;
        }
        return true;
    };
    expect(same(q, Q) && same(k, K) && same(v, V), "v_qkv_rope head stride");
    for (void* p : {(void*) src, (void*) q, (void*) k, (void*) v, (void*) out}) cudaFree(p);
}

void test_vision_products(bool bench) {
    constexpr int rows = 68, width = 2048, ff = 6144, dim = 3072;
    const auto x = seeded_uniform(rows * width, -2, 2, 62), w = seeded_uniform(width, -1, 1, 63);
    const auto gu = seeded_uniform(rows * 2 * ff, -4, 4, 64), a = seeded_uniform(rows * dim, -3, 3, 65);
    float *dx = dev(x), *dw = dev(w), *dg = dev(gu), *da = dev(a);
    uint16_t* out = zeros<uint16_t>(rows * ff);
    auto norm = [&](int n, int r) { v_rms_f16(dx + r * width, dw, n, width, 1e-5f, out, nullptr); };
    auto gate = [&](int n, int r) { v_swiglu(dg + r * 2 * ff, n, ff, out, nullptr); };
    auto gelu = [&](int n, int r) { v_gelu_f16(da + r * dim, n * dim, out, nullptr); };
    auto product = [&](const char* label, auto run, int cols, int bytes) {
        run(rows, 0);
        const auto all = host(out, rows * cols);
        for (int r : {1, 31, rows - 1}) {
            run(1, r);
            const auto one = host(out, cols);
            expect(std::equal(one.begin(), one.end(), all.begin() + r * cols), label);
        }
        if (bench) {
            const double us = time_us([&] { run(rows, 0); });
            std::printf("%s: %.2f us %.2f GB/s\n", label, us, bytes / us / 1e3);
        }
        return all;
    };
    const auto y = product("v_rms_f16", norm, width, (6 * rows + 4) * width);
    const auto z = product("v_swiglu", gate, ff, 10 * rows * ff);
    // Dense document pages can drive the last layer past the finite FP16 range in either direction.
    std::vector<float> page(2 * ff, 256.f);
    page[ff] = 263.f;
    page[ff + 1] = -263.f;
    auto* large = dev(page);
    v_swiglu(large, 1, ff, out, nullptr);
    const auto high = host(out, 2);
    expect(f16(high[0]) * kVisionSwiGluDivisor == 67328.f && f16(high[1]) * kVisionSwiGluDivisor == -67328.f,
           "vision SwiGLU document range");
    cudaFree(large);
    const auto g = product("v_gelu_f16", gelu, dim, 6 * rows * dim);
    VisionError yn, zn, gn;
    for (int r = 0; r < rows; ++r) {
        double ss = 0.;
        for (int i = 0; i < width; ++i) ss += (double) x[r * width + i] * x[r * width + i];
        for (int i = 0; i < width; ++i) yn.add(y[r * width + i], x[r * width + i] / std::sqrt(ss / width + 1e-5) * w[i]);
        for (int i = 0; i < ff; ++i) {
            const double u = gu[r * 2 * ff + i];
            zn.add(z[r * ff + i], u * sig(u) * gu[r * 2 * ff + ff + i] / kVisionSwiGluDivisor);
        }
        for (int i = 0; i < dim; ++i) {
            const double u = a[r * dim + i];
            gn.add(g[r * dim + i], 0.5 * u * (1. + std::tanh(0.7978845608028654 * (u + 0.044715 * u * u * u))));
        }
    }
    yn.check("v_rms_f16", 0.0006);
    zn.check("v_swiglu", 0.004 / kVisionSwiGluDivisor);
    gn.check("v_gelu_f16", 0.0011);
    for (void* p : {(void*) dx, (void*) dw, (void*) dg, (void*) da, (void*) out}) cudaFree(p);
}

void test_vision(bool bench) {
    test_vision_products(bench);
    test_vision_attention(2, 2, false);
    test_vision_attention(10, 6, false);
    test_vision_attention(8, 8, false);
    test_vision_attention(34, 2, bench);
    test_vision_attention(16, 18, bench);
    if (bench) test_vision_attention(110, 110, true);
    const int gx = 6, gy = 4, rows = gx * gy;

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    cudaFree(d_x);
    cudaFree(d_u);
}
