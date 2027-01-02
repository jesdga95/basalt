// NVFP4 decode parity with strided SegKv (cs > 0, as PooledKv::add_cells lays it out): attn_prep + attn_decode against
// double precision over the per-16 NVFP4-rounded cache rows.
void nvfp4_decode_case(const char* name, const LayerShape& sh, int P, int R, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd;
    const int64_t cap = sh.window > 0 ? sh.window + kRows : P;
    const int rb = kv_row_bytes(hd, KvType::F4);
    const int64_t cs = (int64_t) nk * rb + 64;   // non-zero stride simulating pooled cells
    Ref ref;
    ref.sh = sh;
    ref.qn = randv(hd, rng, 0.3f);
    ref.kn = randv(hd, rng, 0.3f);
    for (float& x : ref.qn) x += 1.f;
    for (float& x : ref.kn) x += 1.f;
    const double base = sh.window > 0 ? 1e4 : 1e6;
    ref.finv.assign(hd / 2, 0.0);
    for (int i = 0; i < sh.rot; ++i) ref.finv[i] = std::pow(base, -2.0 * i / hd);
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, P + kRows));
    rope_tables(hd, sh.rot, base, P + kRows, lo.data(), hi.data());
    auto q = randv((size_t) P * qd, rng, 2.f), k = randv((size_t) P * kd, rng, 2.f), v = randv((size_t) P * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *dqn = dev(ref.qn), *dkn = dev(ref.kn), *dlo = dev(lo), *dhi = dev(hi);
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, (size_t) cap * cs);
    cudaMalloc(&cv, (size_t) cap * cs);
    cudaMemset(ck, 0, (size_t) cap * cs);
    cudaMemset(cv, 0, (size_t) cap * cs);
    float *qp = nullptr, *out = nullptr, *scr = nullptr;
    cudaMalloc(&qp, (size_t) R * qd * 4);
    cudaMalloc(&out, (size_t) R * qd * 4);
    cudaMalloc(&scr, attn_scratch_floats(R, nq, hd) * 4);
    std::vector<int32_t> pos(R);
    int32_t* dpos = nullptr;
    cudaMalloc(&dpos, (size_t) R * 4);
    for (int p0 = 0; p0 < P; p0 += R) {
        const int n = std::min(R, P - p0);
        for (int i = 0; i < n; ++i) pos[i] = p0 + i;
        cudaMemcpy(dpos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice);
        Prep pr;
        pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd;
        pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.pos = dpos, pr.q_norm = dqn, pr.k_norm = dkn;
        pr.rope = {dlo, dhi}, pr.sh = sh, pr.kv_type = KvType::F4, pr.q_out = qp;
        pr.kv.c[0] = {ck, sh.one ? nullptr : cv, cap, cs, cs};
        attn_prep(pr, n, nullptr);
        Attn a;
        a.q = qp, a.pos = dpos, a.k_norm = dkn, a.rope = {dlo, dhi}, a.sh = sh, a.kv_type = KvType::F4, a.kv = pr.kv;
        a.max_keys = sh.window > 0 ? sh.window : P, a.scratch = scr, a.out = out;
        attn_decode(a, n, nullptr);
    }
    cudaDeviceSynchronize();
    const int last0 = (P - 1) / R * R, nl = P - last0;
    const std::vector<float> got = host(out, (size_t) nl * qd);
    std::vector<std::vector<double>> K((size_t) P * nk), V((size_t) P * nk);
    for (int p = 0; p < P; ++p)
        for (int h = 0; h < nk; ++h) {
            const float* kr = k.data() + (size_t) p * kd + (size_t) h * hd;
            const float* vr = (sh.one ? k : v).data() + (size_t) p * kd + (size_t) h * hd;
            std::vector<double> vv = nvfp4_round(ref.prep(vr, nullptr, false, p));
            std::vector<double> kk;
            if (sh.one) {
                kk.resize(hd);
                for (int i = 0; i < hd; ++i) kk[i] = vv[i] * ref.kn[i];
                std::vector<double> z = kk;
                for (int i = 0; i < sh.rot; ++i) {
                    const double ang = p * ref.finv[i], c = std::cos(ang), s = std::sin(ang);
                    z[i] = kk[i] * c - kk[i + hd / 2] * s;
                    z[i + hd / 2] = kk[i + hd / 2] * c + kk[i] * s;
                }
                kk = z;
            } else {
                kk = ref.prep(kr, ref.kn.data(), true, p);
                if (hd == 256) hadamard_cpu(kk);
                kk = nvfp4_round(kk);
            }
            K[(size_t) p * nk + h] = std::move(kk);
            V[(size_t) p * nk + h] = std::move(vv);
        }
    double maxerr = 0;
    for (int t = 0; t < nl; ++t) {
        const int p = last0 + t, lo0 = sh.window > 0 ? std::max(0, p - sh.window + 1) : 0;
        for (int hq = 0; hq < nq; ++hq) {
            const int h = hq / (nq / nk);
            std::vector<double> qq = ref.prep(q.data() + (size_t) p * qd + (size_t) hq * hd, ref.qn.data(), true, p);
            if (!sh.one && hd == 256) hadamard_cpu(qq);
            std::vector<double> sc;
            double M = -1e300;
            for (int j = lo0; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < hd; ++i) d += qq[i] * K[(size_t) j * nk + h][i];
                sc.push_back(d);
                M = std::max(M, d);
            }
            double L = 0;
            for (double& x : sc) L += (x = std::exp(x - M));
            for (int i = 0; i < hd; ++i) {
                double o = 0;
                for (int j = lo0; j <= p; ++j) o += sc[(size_t) (j - lo0)] * V[(size_t) j * nk + h][i];
                maxerr = std::max(maxerr, std::fabs(o / L - got[((size_t) t * nq + hq) * hd + i]));
            }
        }
    }
    expect(maxerr < 5e-2, name, maxerr);
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) dlo, (void*) dhi, ck, cv, (void*) qp, (void*) out,
                    (void*) scr, (void*) dpos})
        cudaFree(p);
}

// A picture's C rows after `past` positions read as one span: a window layer's row against double precision over the
// cache's keys (p - window, past + C), its own and the picture's later rows among them; a full layer's bitwise as without
// the span (causal); and the text rows before the picture unchanged by it.
void span_case(const char* name, const LayerShape& sh, int past, int C, std::mt19937& rng) {
    const int hd = sh.hd, nq = sh.n_head, nk = sh.n_kv, qd = nq * hd, kd = nk * hd, N = past + C, G = nq / nk;
    const int64_t cap = sh.window > 0 ? sh.window + std::max(past, C) : N;   // a ring that holds the window and either call
    auto qn = randv(hd, rng, 0.3f), kn = randv(hd, rng, 0.3f);
    for (float& x : qn) x += 1.f;
    for (float& x : kn) x += 1.f;
    std::vector<float> lo(rope_lo_floats(hd)), hi(rope_hi_floats(hd, N));
    rope_tables(hd, sh.rot, sh.window > 0 ? 1e4 : 1e6, N, lo.data(), hi.data());
    const RopeTab rt{dev(lo), dev(hi)};
    float *dqn = dev(qn), *dkn = dev(kn);
    auto q = randv((size_t) N * qd, rng, 2.f), k = randv((size_t) N * kd, rng, 2.f), v = randv((size_t) N * kd, rng, 2.f);
    float *dq = dev(q), *dk = dev(k), *dv = dev(v), *qp, *got, *plain;
    void *ck = nullptr, *cv = nullptr;
    cudaMalloc(&ck, (size_t) cap * kd * 2);
    cudaMalloc(&cv, (size_t) cap * kd * 2);
    cudaMalloc(&qp, (size_t) N * qd * 4);
    cudaMalloc(&got, (size_t) N * qd * 4);
    cudaMalloc(&plain, (size_t) N * qd * 4);
    std::vector<int32_t> pos(N);
    for (int i = 0; i < N; ++i) pos[i] = i;
    int32_t* dpos = dev(pos);
    Prep pr;
    pr.ldq = qd, pr.ldk = kd, pr.ldv = kd, pr.q_norm = dqn, pr.k_norm = dkn, pr.rope = rt, pr.sh = sh;
    pr.kv.c[0] = {ck, cv, cap};
    // the text before the picture as one call, then the picture's rows as one (the ring holds the window and the picture)
    for (const auto& [p0, n] : {std::pair<int, int>{0, past}, std::pair<int, int>{past, C}}) {
        if (n == 0) continue;
        pr.q = dq + (size_t) p0 * qd, pr.k = dk + (size_t) p0 * kd, pr.v = dv + (size_t) p0 * kd, pr.pos = dpos + p0;
        pr.q_out = qp + (size_t) p0 * qd;
        attn_prep(pr, n, nullptr);
        AttnPrompt ap;
        ap.q = pr.q_out, ap.pos0 = p0, ap.k_norm = dkn, ap.rope = rt, ap.sh = sh, ap.kv = pr.kv.c[0];
        ap.out = plain + (size_t) p0 * qd;
        attn_prompt(ap, n, nullptr);
        ap.span = p0 == past;
        ap.out = got + (size_t) p0 * qd;
        attn_prompt(ap, n, nullptr);
    }
    cudaDeviceSynchronize();
    const std::vector<float> o = host(got, (size_t) N * qd), pl = host(plain, (size_t) N * qd);
    if (sh.window == 0) {
        expect(std::memcmp(o.data(), pl.data(), o.size() * 4) == 0, name, 0.0);
    } else {
        expect(std::memcmp(o.data(), pl.data(), (size_t) past * qd * 4) == 0, "  the text rows before it: bitwise as without", 0.0);
        const std::vector<float> qh = host(qp + (size_t) past * qd, (size_t) C * qd);
        const std::vector<__half> kc = host((const __half*) ck, (size_t) cap * kd), vc = host((const __half*) cv, (size_t) cap * kd);
        double err = 0;
        for (int t = 0; t < C; ++t) {
            const int p = past + t, k0 = std::max(0, p - sh.window + 1), k1 = past + C - 1;
            for (int hq = 0; hq < nq; ++hq) {
                const int h = hq / G;
                std::vector<double> sc;
                double M = -1e300;
                for (int j = k0; j <= k1; ++j) {
                    double d = 0;
                    for (int i = 0; i < hd; ++i)
                        d += h2d(qh[((size_t) t * nq + hq) * hd + i]) * __half2float(kc[((size_t) (j % cap) * nk + h) * hd + i]);
                    sc.push_back(d);
                    M = std::max(M, d);
                }
                double L = 0;
                for (double& x : sc) L += (x = std::exp(x - M));
                for (int i = 0; i < hd; ++i) {
                    double y = 0;
                    for (int j = k0; j <= k1; ++j) y += sc[(size_t) (j - k0)] * __half2float(vc[((size_t) (j % cap) * nk + h) * hd + i]);
                    err = std::max(err, std::fabs(y / L - o[((size_t) p * nq + hq) * hd + i]));
                }
            }
        }
        expect(err < 2e-2, name, err);   // the probabilities rounded to fp16 (scores spread ~25)
    }
    for (void* p : {(void*) dq, (void*) dk, (void*) dv, (void*) dqn, (void*) dkn, (void*) rt.lo, (void*) rt.hi, ck, cv, (void*) qp,
                    (void*) got, (void*) plain, (void*) dpos})
        cudaFree(p);
}
