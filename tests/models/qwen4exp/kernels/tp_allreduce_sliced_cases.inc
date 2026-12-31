// ---- the shared primitives the later models use: all-max, the FP32 / BF16 / INT8 sliced variants, the sequence-
// parallel exchange and the striped LM head.  Each against a CPU reference, bit for bit, on both ranks.

float bf16_f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// one 32-value Q8_0 block as the TP kernels code it: a BF16 scale rounded up from amax / 127, codes rounded to nearest
// even and clamped to +-127
void q8_block(const float* x, int8_t* c, uint16_t& sb) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    float inv = 0.f;
    sb = 0u;
    if (amax > 0.f && std::isfinite(amax)) {
        const float raw = amax * (1.0f / 127.0f);
        uint32_t u;
        std::memcpy(&u, &raw, 4);
        if (u < 0x7F7F0000u && (u & 0xFFFFu)) u += 0x00010000u;
        sb = (uint16_t) (u >> 16);
        const float s = bf16_f(sb);
        inv = s > 0.f ? 1.0f / s : 0.f;
    }
    for (int i = 0; i < 32; ++i) {
        int q = (int) std::nearbyint(x[i] * inv);
        c[i] = (int8_t) std::min(127, std::max(-127, q));
    }
}

// a device buffer read back after the test's streams are done
struct Stage {
    int r = 0;
    void* d = nullptr;
    size_t bytes = 0;
    void open(int rank, size_t b) {
        r = rank;
        bytes = b;
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMalloc(&d, b));
        CK(cudaMemset(d, 0xff, b));
    }
    template <typename T>
    std::vector<T> read() {
        std::vector<T> v(bytes / sizeof(T));
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(v.data(), d, bytes, cudaMemcpyDeviceToHost));
        CK(cudaFree(d));
        d = nullptr;
        return v;
    }
};

void upload(int r, float* d, const std::vector<float>& h) {
    CK(cudaSetDevice(g_dev[r]));
    CK(cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}

void check_allmax(Pair& p, int n, uint32_t seed) {
    std::vector<float> h[2] = {partial(64, seed), partial(64, seed + 1)};
    float* d[2]{};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMalloc(&d[r], 64 * 4));
        upload(r, d[r], h[r]);
    }
    both([&](int r) {
        tp_allmax_f32(d[r], n, p.dec[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<float> o[2] = {std::vector<float>(64), std::vector<float>(64)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), d[r], 64 * 4, cudaMemcpyDeviceToHost));
        CK(cudaFree(d[r]));
    }
    size_t bad = 0;
    for (int i = 0; i < 64; ++i) {
        const float want = i < n ? std::fmax(h[0][i], h[1][i]) : h[0][i];
        const float want1 = i < n ? want : h[1][i];
        if (std::memcmp(&o[0][i], &want, 4) != 0 || std::memcmp(&o[1][i], &want1, 4) != 0) ++bad;
    }
    if (bad) fail("allmax != max(p0, p1)", p.name, n, (long long) bad);
}

// FP32 all-gather: out32 == p0 + p1 exactly
void check_sliced_f32(Pair& p, Dev d[2], int rows, uint32_t seed) {
    const size_t n = (size_t) rows * N;
    std::vector<float> h[2] = {partial(n, seed), partial(n, seed + 1)};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        upload(r, d[r].in, h[r]);
    }
    both([&](int r) {
        const TpSlicedF32 t = tp_sliced_begin_f32(d[r].in, d[r].out, rows, N, p.pf32[r], p.s[r]);
        for (int sl = 0; sl < t.slices; ++sl) tp_sliced_slice_f32(t, sl, p.pf32[r], p.s[r]);
        tp_sliced_end_f32(t, p.pf32[r], p.s[r]);
        CK(cudaStreamSynchronize(p.s[r]));
    });
    std::vector<float> o[2] = {std::vector<float>(n), std::vector<float>(n)};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o[r].data(), d[r].out, n * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const float want = h[0][i] + h[1][i];
        if (std::memcmp(&o[0][i], &want, 4) != 0 || std::memcmp(&o[1][i], &want, 4) != 0) ++bad;
    }
    if (bad) fail("sliced f32 != p0 + p1", p.name, rows, (long long) bad);
}

// the BF16 (fp8 = false) or Q8_0 (fp8 = true) sliced all-reduce, with and without a second partial: each rank's view
// of both halves against the CPU (the peer's half of a partial coded before the sum, the sum coded once)
void check_sliced_packed(Pair& p, Dev d[2], int rows, bool fp8, bool two, uint32_t seed) {
    const size_t n = (size_t) rows * N;
    const int h = N / 2;
    std::vector<float> a[2], b[2];
    for (int r = 0; r < 2; ++r) {
        a[r] = partial(n, seed + (uint32_t) r);
        b[r] = two ? partial(n, seed + 7u + (uint32_t) r) : std::vector<float>();
    }
    float* in2[2]{};
    for (int r = 0; r < 2; ++r) {
        d[r].ensure(r, n);
        upload(r, d[r].in, a[r]);
        if (two) {
            CK(cudaMalloc(&in2[r], n * 4));
            upload(r, in2[r], b[r]);
        }
    }
    const size_t half_n = (size_t) rows * h;
    const size_t code_bytes = fp8 ? half_n : half_n * 2, scale_bytes = fp8 ? half_n / 16 : 0;
    Stage st[2][2][2];   // [rank][lo, hi][codes, scales]
    for (int r = 0; r < 2; ++r)
        for (int k = 0; k < 2; ++k) {
            st[r][k][0].open(r, code_bytes);
            if (fp8) st[r][k][1].open(r, scale_bytes);
        }
    both([&](int r) {
        cudaStream_t cs = p.s[r];
        auto grab = [&](int k, int r0, int nr, const void* c, const void* s) {
            const size_t cb = fp8 ? (size_t) nr * h : (size_t) nr * h * 2;
            CK(cudaMemcpyAsync((uint8_t*) st[r][k][0].d + (fp8 ? (size_t) r0 * h : (size_t) r0 * h * 2), c, cb,
                               cudaMemcpyDefault, cs));
            if (fp8)
                CK(cudaMemcpyAsync((uint8_t*) st[r][k][1].d + (size_t) r0 * h / 16, s, (size_t) nr * h / 16,
                                   cudaMemcpyDefault, cs));
        };
        if (fp8) {
            const TpSlicedFp8 t = tp_sliced_begin_fp8(d[r].in, rows, N, p.pf32[r], cs, nullptr, in2[r]);
            for (int sl = 0; sl < t.slices; ++sl) {
                const uint8_t *lc, *ls, *hc, *hs;
                tp_sliced_slice_fp8(t, sl, p.pf32[r], cs, lc, ls, hc, hs);
                int r0 = 0, nr = 0;
                tp_sliced_fp8_rows(t, sl, r0, nr);
                grab(0, r0, nr, lc, ls);
                grab(1, r0, nr, hc, hs);
            }
            tp_sliced_end_fp8(t, p.pf32[r], cs);
        } else {
            const TpSlicedBf16 t = tp_sliced_begin_bf16(d[r].in, rows, N, p.pf32[r], cs, nullptr, in2[r]);
            for (int sl = 0; sl < t.slices; ++sl) {
                const uint16_t *lo, *hi;
                tp_sliced_slice_bf16(t, sl, p.pf32[r], cs, lo, hi);
                int r0 = 0, nr = 0;
                tp_sliced_bf16_rows(t, sl, r0, nr);
                grab(0, r0, nr, lo, nullptr);
                grab(1, r0, nr, hi, nullptr);
            }
            tp_sliced_end_bf16(t, p.pf32[r], cs);
        }
        CK(cudaStreamSynchronize(cs));
    });
    // the reference: rank k sums columns [k h, (k + 1) h) of every row
    size_t bad = 0, diff = 0;
    for (int k = 0; k < 2; ++k) {
        std::vector<uint8_t> got[2][2];
        for (int r = 0; r < 2; ++r) {
            got[r][0] = st[r][k][0].read<uint8_t>();
            if (fp8) got[r][1] = st[r][k][1].read<uint8_t>();
        }
        for (int row = 0; row < rows; ++row)
            for (int blk = 0; blk < h / 32; ++blk) {
                float part[2][32], sum[32];
                for (int r = 0; r < 2; ++r)
                    for (int i = 0; i < 32; ++i) {
                        const size_t at = (size_t) row * N + (size_t) k * h + (size_t) blk * 32 + i;
                        part[r][i] = two ? a[r][at] + b[r][at] : a[r][at];
                    }
                // the peer of rank k sends its partial coded
                const int o = 1 - k;
                if (fp8) {
                    int8_t c[32];
                    uint16_t sb;
                    q8_block(part[o], c, sb);
                    for (int i = 0; i < 32; ++i) part[o][i] = (float) c[i] * bf16_f(sb);
                } else {
                    for (int i = 0; i < 32; ++i) part[o][i] = bf16_f(bf16_rn(part[o][i]));
                }
                for (int i = 0; i < 32; ++i) sum[i] = part[0][i] + part[1][i];
                const size_t e0 = (size_t) row * h + (size_t) blk * 32;
                if (fp8) {
                    int8_t c[32];
                    uint16_t sb;
                    q8_block(sum, c, sb);
                    uint16_t gs;
                    std::memcpy(&gs, got[0][1].data() + e0 / 16, 2);
                    if (gs != sb || std::memcmp(got[0][0].data() + e0, c, 32) != 0) ++bad;
                } else {
                    for (int i = 0; i < 32; ++i) {
                        uint16_t g;
                        std::memcpy(&g, got[0][0].data() + (e0 + i) * 2, 2);
                        if (g != bf16_rn(sum[i])) ++bad;
                    }
                }
            }
        for (int j = 0; j < (fp8 ? 2 : 1); ++j)
            if (got[0][j] != got[1][j]) ++diff;
    }
    for (int r = 0; r < 2; ++r)
        if (in2[r]) {
            CK(cudaSetDevice(g_dev[r]));
            CK(cudaFree(in2[r]));
        }
    if (bad) fail(fp8 ? "sliced q8 != reference" : "sliced bf16 != reference", p.name, rows, (long long) bad);
    if (diff) fail(fp8 ? "sliced q8 rank 0 != rank 1" : "sliced bf16 rank 0 != rank 1", p.name, rows, (long long) diff);
}

// the sequence-parallel exchange: each rank's own slices read the peer's Q8_0 partial of their rows (against the CPU
// coding of the peer's rows), then push this rank's output rows into the peer's; after the end both ranks hold every
// row's output.  `reduce` false: a gather only (no partial sent).
void check_sp(Pair& p, Dev d[2], int rows, bool reduce, uint32_t seed) {
    TpSpPlan plan[2];
    for (int r = 0; r < 2; ++r)
        if (!tp_sp_plan(p.pf32[r], rows, N, 4096, plan[r])) {
            fail("sp plan", p.name, rows, r);
            return;
        }
    if (plan[0].n0 != plan[1].n0 || plan[0].slices != plan[1].slices) fail("sp plans differ", p.name, rows, 0);
    const size_t n = (size_t) rows * N;
    std::vector<float> in[2], out[2];
    for (int r = 0; r < 2; ++r) {
        in[r] = partial(n, seed + (uint32_t) r);
        out[r] = partial(n, seed + 11u + (uint32_t) r);   // rank r's outputs of its own rows
        d[r].ensure(r, n);
        upload(r, d[r].in, in[r]);
        CK(cudaMemset(d[r].out, 0xff, n * 4));
        CK(cudaDeviceSynchronize());
    }
    Stage codes[2], scales[2];
    for (int r = 0; r < 2; ++r) {
        codes[r].open(r, n);
        scales[r].open(r, n / 16);
    }
    both([&](int r) {
        cudaStream_t cs = p.s[r];
        const TpSp t = tp_sp_begin(plan[r], reduce ? d[r].in : nullptr, nullptr, p.pf32[r], cs);
        if (!t.live) fail("sp begin not live", p.name, rows, r);
        for (int s = plan[r].own_lo(r); s < plan[r].own_hi(r); ++s) {
            const int r0 = plan[r].r0[s], nr = plan[r].nr[s];
            const uint8_t *c = nullptr, *sc = nullptr;
            tp_sp_peer_partial(t, s, p.pf32[r], cs, c, sc);
            if (reduce != (c != nullptr)) fail("sp partial presence", p.name, rows, s);
            if (c) {
                CK(cudaMemcpyAsync((uint8_t*) codes[r].d + (size_t) r0 * N, c, (size_t) nr * N, cudaMemcpyDefault, cs));
                CK(cudaMemcpyAsync((uint8_t*) scales[r].d + (size_t) r0 * N / 16, sc, (size_t) nr * N / 16,
                                   cudaMemcpyDefault, cs));
            }
            CK(cudaMemcpyAsync(d[r].out + (size_t) r0 * N, out[r].data() + (size_t) r0 * N, (size_t) nr * N * 4,
                               cudaMemcpyHostToDevice, cs));
            const TpSpCopy cp{d[1 - r].out + (size_t) r0 * N, d[r].out + (size_t) r0 * N, (size_t) nr * N * 4};
            tp_sp_push(t, s, &cp, 1, p.pf32[r], cs);
        }
        tp_sp_end(t, p.pf32[r], cs);
        CK(cudaStreamSynchronize(cs));
    });
    size_t bad = 0, miss = 0;
    for (int r = 0; r < 2; ++r) {
        const std::vector<uint8_t> gc = codes[r].read<uint8_t>(), gs = scales[r].read<uint8_t>();
        std::vector<float> o(n);
        CK(cudaSetDevice(g_dev[r]));
        CK(cudaMemcpy(o.data(), d[r].out, n * 4, cudaMemcpyDeviceToHost));
        const int lo = plan[r].row0(r), hi = lo + plan[r].own_rows(r);
        for (int row = 0; row < rows; ++row) {
            const int owner = row < plan[r].n0 ? 0 : 1;
            if (std::memcmp(o.data() + (size_t) row * N, out[owner].data() + (size_t) row * N, (size_t) N * 4) != 0)
                ++miss;
            if (!reduce || row < lo || row >= hi) continue;
            for (int blk = 0; blk < N / 32; ++blk) {
                const size_t e0 = (size_t) row * N + (size_t) blk * 32;
                int8_t c[32];
                uint16_t sb, g;
                q8_block(in[1 - r].data() + e0, c, sb);
                std::memcpy(&g, gs.data() + e0 / 16, 2);
                if (g != sb || std::memcmp(gc.data() + e0, c, 32) != 0) ++bad;
            }
        }
    }
    if (bad) fail("sp peer partial != q8(peer rows)", p.name, rows, (long long) bad);
    if (miss) fail("sp gathered rows != owners' outputs", p.name, rows, (long long) miss);
}
