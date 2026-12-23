// src/models/mistral5/kernels/tp_ops_test_wire.inc - tp_ops_test.cpp's checks of the decode stream step's all-reduce
// (tp_ar_stream_step) over each link's wire (BF16 on P2P, FP32 on host memory), and its 2-GPU latency bench.
// Included by tp_ops_test.cpp inside its anonymous namespace, after the Ranks, Graphs and bf16_rne helpers.

struct Acc {   // the worst over a case's runs
    double cos = 1.0, rel = 0.0, md = 0.0;
    void add(const std::vector<float>& got, const std::vector<float>& ref, const std::vector<float>* base = nullptr) {
        double gg = 0, rr = 0, gr = 0, mr = 0, me = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double b = base ? (*base)[i] : 0.0, g = got[i] - b, r = ref[i] - b;
            gg += g * g, rr += r * r, gr += g * r;
            mr = std::max(mr, std::fabs(r)), me = std::max(me, std::fabs(g - r));
        }
        cos = std::min(cos, gg > 0 && rr > 0 ? gr / std::sqrt(gg * rr) : (gg == rr ? 1.0 : 0.0));
        rel = std::max(rel, mr > 0 ? me / mr : me);
        md = std::max(md, me);
    }
};

float bf16_round(float f) {
    const uint32_t v = (uint32_t) bf16_rne(f) << 16;
    float r;
    std::memcpy(&r, &v, 4);
    return r;
}

void test_ar_stream_step(Ranks& rk, int W = 3072) {
    const int qbytes = (W / 32) * 36, kRuns = 7;
    constexpr size_t kS = m5::kStreams;
    constexpr float max_forget = 0.9f, eps = 1e-5f;
    const bool is_bf16 = rk.sync[0].link == bk::TpLink::P2P;
    const char* wname = is_bf16 ? "bf16" : "fp32";
    Rng rng{0xfeedfacecafebeefull};
    for (int rows : {1, 8, 9, 16, 24, 32})
        for (int has_u2 : {0, 1})
            for (int nr : {0, 1, 2}) {
                const size_t ns = (size_t) rows * m5::kStreams * W, nu = (size_t) rows * W, nq = (size_t) rows * qbytes;
                std::vector<float> wr(m5::kStreams), ret(m5::kStreams), rl0(m5::kStreams), rl1(m5::kStreams), n0(W),
                    n1(W);
                for (auto* v : {&wr, &ret, &rl0, &rl1})
                    for (float& x : *v) x = rng.uni(-1.f, 1.f);
                for (float& x : n0) x = rng.uni(0.5f, 1.5f);
                for (float& x : n1) x = rng.uni(0.5f, 1.5f);
                DBuf<float> ds[2] = {{0, ns}, {1, ns}}, du[2] = {{0, nu}, {1, nu}}, dv[2] = {{0, nu}, {1, nu}};
                DBuf<float> dwr[2] = {{0, kS}, {1, kS}}, dret[2] = {{0, kS}, {1, kS}}, drl0[2] = {{0, kS}, {1, kS}},
                            drl1[2] = {{0, kS}, {1, kS}};
                DBuf<float> dn0[2] = {{0, (size_t) W}, {1, (size_t) W}}, dn1[2] = {{0, (size_t) W}, {1, (size_t) W}};
                DBuf<float> do0[2] = {{0, nu}, {1, nu}}, do1[2] = {{0, nu}, {1, nu}};
                DBuf<uint8_t> dq0[2] = {{0, nq}, {1, nq}}, dq1[2] = {{0, nq}, {1, nq}};
                for (int r = 0; r < 2; ++r) {
                    dwr[r].up(wr); dret[r].up(ret); drl0[r].up(rl0); drl1[r].up(rl1); dn0[r].up(n0); dn1[r].up(n1);
                }
                auto op = [&](int r, cudaStream_t st) {
                    const m5::StreamRead rd[2] = {{drl0[r].p, dn0[r].p, do0[r].p, nr == 1 ? dq0[r].p : nullptr},
                                                  {drl1[r].p, dn1[r].p, do1[r].p, dq1[r].p}};
                    m5::tp_ar_stream_step(ds[r].p, du[r].p, has_u2 ? dv[r].p : nullptr, dwr[r].p, dret[r].p,
                                          max_forget, rd, nr, eps, rows, W, rk.sync[r], st);
                };
                Graphs gr(rk, op);
                DBuf<float> rs(0, ns), ru(0, nu), ro0(0, nu), ro1(0, nu);
                DBuf<uint8_t> rq0(0, nq), rq1(0, nq);
                auto reference = [&](const std::vector<float>& s0, const std::vector<float>& sum_u) {
                    rs.up(s0); ru.up(sum_u);
                    CK(cudaSetDevice(0));
                    const m5::StreamRead rrd[2] = {{drl0[0].p, dn0[0].p, ro0.p, nr == 1 ? rq0.p : nullptr},
                                                   {drl1[0].p, dn1[0].p, ro1.p, rq1.p}};
                    m5::stream_step(rs.p, ru.p, nullptr, dwr[0].p, dret[0].p, max_forget, rrd, nr, eps, rows, W, rk.st[0]);
                    CK(cudaStreamSynchronize(rk.st[0]));
                };
                bool bits = true, exact = true, nan = false;
                int qdiff = 0;
                Acc acc;
                for (int run = 0; run < kRuns; ++run) {
                    std::vector<float> s0(ns), u[2] = {std::vector<float>(nu), std::vector<float>(nu)},
                                               v[2] = {std::vector<float>(nu), std::vector<float>(nu)};
                    for (float& x : s0) x = rng.uni(-1.f, 1.f);
                    for (int r = 0; r < 2; ++r) {
                        for (float& x : u[r]) x = rng.uni(-1.f, 1.f) * (run & 1 ? 1e-3f : 1.f);
                        for (float& x : v[r]) x = rng.uni(-1.f, 1.f);
                        ds[r].up(s0); du[r].up(u[r]); dv[r].up(v[r]);
                    }
                    if (run == 0) rk.run(op);
                    else gr.replay();
                    const auto g_s = ds[0].down(), g_o0 = do0[0].down(), g_o1 = do1[0].down();
                    const auto g_q0 = dq0[0].down(), g_q1 = dq1[0].down();
                    bits = bits && g_s == ds[1].down() && g_o0 == do0[1].down() && g_o1 == do1[1].down() &&
                           g_q0 == dq0[1].down() && g_q1 == dq1[1].down();
                    nan = nan || has_nan(g_s) || has_nan(g_o0) || has_nan(g_o1);
                    std::vector<float> sum_u(nu), sum_w(nu);
                    for (size_t i = 0; i < nu; ++i) {
                        const float p0 = has_u2 ? u[0][i] + v[0][i] : u[0][i], p1 = has_u2 ? u[1][i] + v[1][i] : u[1][i];
                        sum_u[i] = p0 + p1;
                        sum_w[i] = bf16_round(p0) + bf16_round(p1);
                    }
                    if (is_bf16) {
                        reference(s0, sum_w);
                        exact = exact && rs.down() == g_s;
                    }
                    reference(s0, sum_u);
                    const auto r_s = rs.down(), r_o0 = ro0.down(), r_o1 = ro1.down();
                    acc.add(g_s, r_s, &s0);
                    if (nr >= 1) acc.add(g_o0, r_o0);
                    if (nr >= 2) acc.add(g_o1, r_o1);
                    if (!is_bf16) {
                        const auto r_q0 = rq0.down(), r_q1 = rq1.down();
                        for (size_t i = 0; i < nq; ++i) qdiff += (nr == 1 && g_q0[i] != r_q0[i]) + (nr == 2 && g_q1[i] != r_q1[i]);
                        exact = exact && r_s == g_s;
                    }
                }
                bool ok = bits && !nan && rk.healthy();
                if (!is_bf16) ok = ok && exact && acc.md <= 1e-5 && qdiff <= 16 * kRuns;
                else ok = ok && exact && acc.cos >= 0.99998 && acc.rel < 0.01;
                expect(ok, "tp_ar_stream_step %s width=%d wire=%s rows=%d u2=%d reads=%d (direct + %d graph replays): ranks "
                       "bit_same=%d exact=%d min cos=%.7f max rel=%.2e max diff=%.2e qdiff=%d", rk.name(), W, wname, rows,
                       has_u2, nr, kRuns - 1, bits, (int) exact, acc.cos, acc.rel, acc.md, qdiff);
            }
}

// Chains of steps of mixed row counts, with signal exchanges between them on the same pair and the ranks skewed both ways,
// from one graph replayed `replays` times: the streams, which keep every update whole, equal the single-GPU chain bit for bit
// on both ranks. Then updates of NaNs with every bit set, which must arrive like any other value.
void test_ar_step_chain(Ranks& rk, int replays, const char* when) {
    constexpr int W = 3072, kCalls = 50, kMaxRows = 32, kRows[] = {1, 1, 5, 1, 32, 9, 1, 8, 2};
    constexpr size_t kPad = 4u << 20, nu = (size_t) kMaxRows * W, ns = nu * m5::kStreams;
    const bool is_bf16 = rk.sync[0].link == bk::TpLink::P2P;
    Rng rng{0x50a4ull};
    std::vector<float> s0(ns), u[2] = {std::vector<float>(nu + kCalls), std::vector<float>(nu + kCalls)}, sum(nu);
    for (float& x : s0) x = rng.uni(-1.f, 1.f);
    for (auto& v : u)
        for (float& x : v) x = rng.uni(-1.f, 1.f);
    // call c reads its update from 4 * (c % 12) floats on, so a value left from another turn of the slot is a wrong one
    const auto at = [](int c) { return (size_t) 4 * (c % 12); };
    const std::vector<float> wr = {0.3f, -0.2f, 0.9f}, keep((size_t) m5::kStreams, 40.f), norm(W, 1.f);
    DBuf<float> ds[2] = {{0, ns}, {1, ns}}, du[2] = {{0, nu + kCalls}, {1, nu + kCalls}}, dw[2] = {{0, wr.size()}, {1, wr.size()}},
                dk[2] = {{0, keep.size()}, {1, keep.size()}}, dn[2] = {{0, norm.size()}, {1, norm.size()}},
                dout[2] = {{0, nu}, {1, nu}}, dsig[2] = {{0, 64}, {1, 64}};
    DBuf<uint8_t> pad[2] = {{0, kPad}, {1, kPad}};
    for (int r = 0; r < 2; ++r) du[r].up(u[r]), dw[r].up(wr), dk[r].up(keep), dn[r].up(norm);

    DBuf<float> rs(0, ns), ru(0, nu), rout(0, nu);
    rs.up(s0);
    for (int c = 0; c < kCalls; ++c) {
        for (size_t i = 0; i < nu; ++i) {
            const float a = u[0][at(c) + i], b = u[1][at(c) + i];
            sum[i] = is_bf16 ? bf16_round(a) + bf16_round(b) : a + b;
        }
        ru.up(sum);
        const m5::StreamRead rd[1] = {{dk[0].p, dn[0].p, rout.p, nullptr}};
        m5::stream_step(rs.p, ru.p, nullptr, dw[0].p, dk[0].p, 0.9f, rd, 1, 1e-5f, kRows[c % std::size(kRows)], W, rk.st[0]);
        CK(cudaStreamSynchronize(rk.st[0]));
    }
    const std::vector<float> want = rs.down();

    int bad = 0;
    {
        Graphs gr(rk, [&](int r, cudaStream_t st) {
            for (int c = 0; c < kCalls; ++c) {
                if (c % 5 == 0 && r == (c / 5) % 2) CK(cudaMemsetAsync(pad[r].p, c, kPad, st));
                if (c % 7 == 3) bk::tp_allreduce_f32(du[r].p, dsig[r].p, 64, rk.sync[r], st);
                const m5::StreamRead rd[1] = {{dk[r].p, dn[r].p, dout[r].p, nullptr}};
                m5::tp_ar_stream_step(ds[r].p, du[r].p + at(c), nullptr, dw[r].p, dk[r].p, 0.9f, rd, 1, 1e-5f,
                                      kRows[c % std::size(kRows)], W, rk.sync[r], st);
            }
        });
        for (int i = 0; i < replays; ++i) {
            ds[0].up(s0), ds[1].up(s0);
            gr.replay();
            rk.sync_all();
            bad += !same_bits(ds[0].down(), want) + !same_bits(ds[1].down(), want);
        }
    }
    expect(bad == 0 && rk.healthy(), "tp_ar_stream_step %s chain%s: %d exchanges, %d of %d streams differ from the single-GPU chain",
           rk.name(), when, replays * kCalls, bad, 2 * replays);

    std::vector<float> ones(nu + kCalls);
    std::memset(ones.data(), 0xff, ones.size() * sizeof(float));
    for (int r = 0; r < 2; ++r) du[r].up(ones), ds[r].up(s0);
    for (int rows : {1, 1, 1, 1, 1, 3})
        rk.run([&](int r, cudaStream_t st) {
            const m5::StreamRead rd[1] = {{dk[r].p, dn[r].p, dout[r].p, nullptr}};
            m5::tp_ar_stream_step(ds[r].p, du[r].p, nullptr, dw[r].p, dk[r].p, 0.9f, rd, 1, 1e-5f, rows, W, rk.sync[r], st);
        });
    rk.sync_all();
    bool nan = true;
    for (int r = 0; r < 2; ++r) {
        const auto o = dout[r].down();
        for (size_t i = 0; i < (size_t) 3 * W; ++i) nan = nan && std::isnan(o[i]);
    }
    expect(nan && rk.healthy(), "tp_ar_stream_step %s%s: all-ones NaN updates arrive as NaNs", rk.name(), when);
}

// n floats a failed kernel must leave as they are: each its own bits, none zero or NaN.
std::vector<float> canary_f32(size_t n, uint32_t base) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t b = base + (uint32_t) i;
        std::memcpy(&v[i], &b, 4);
    }
    return v;
}
std::vector<uint8_t> canary_u8(size_t n) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = (uint8_t) (1 + i % 251);
    return v;
}

// The device itself reported a failed wait (the host raises the abort word only).
bool device_gave_up(const Ranks& rk) { return *reinterpret_cast<const volatile uint32_t*>(rk.sync[0].h_timeout) != 0u; }

// Two steps only rank 0 launched, aborted while they wait: they store nothing, and the pair is as good as new.
void test_ar_step_recovery(Ranks& rk) {
    constexpr int W = 3072;
    const auto s0 = canary_f32((size_t) W * m5::kStreams, 0x3f000000u), o0 = canary_f32(W, 0x41000000u);
    DBuf<float> s(0, s0.size()), u(0, W), g(0, m5::kStreams), n(0, W), o(0, W);
    s.up(s0), o.up(o0), u.up(std::vector<float>(W, 1.f)), n.up(std::vector<float>(W, 1.f));
    const m5::StreamRead rd[1] = {{g.p, n.p, o.p, nullptr}};
    for (int i = 0; i < 2; ++i)
        m5::tp_ar_stream_step(s.p, u.p, nullptr, g.p, g.p, 0.9f, rd, 1, 1e-5f, 1, W, rk.sync[0], rk.st[0]);
    (void) cudaStreamQuery(rk.st[0]);
    bk::tp_sync_abort(rk.sync[0]);
    CK(cudaStreamSynchronize(rk.st[0]));
    const bool kept = same_bits(s.down(), s0) && same_bits(o.down(), o0), reported = device_gave_up(rk);
    std::string err;
    const bool recovered = bk::tp_sync_recover(rk.sync, 5000, err);
    expect(kept && reported && recovered && rk.healthy(),
           "tp_ar_stream_step %s: a lone rank gives up on abort (outputs kept %d, reported %d) and the pair recovers %s",
           rk.name(), kept, reported, err.c_str());
    test_ar_step_chain(rk, 4, " after the recovery");
}

// One rank's step while the peer's values do not come: none of them or, over P2P, all but a few words of the middle row
// (the test writes the word inbox in the peer's place). The wait ends by the abort word or by its own timeout. A row that
// misses a value, and every row past the step's, keeps each output byte; a row that has all of its values stores the
// single-GPU step's; the device reports the failure; and after the reset both ranks' step is right again.
void test_ar_step_failed_wait(Ranks& rk) {
    constexpr int W = 3072, V = W / 4, kRows = 3, kS = m5::kStreams;
    constexpr size_t nu = (size_t) (kRows + 1) * W, ns = nu * kS, qb = (W / 32) * 36, nq = (kRows + 1) * qb;
    const bool words = rk.sync[0].link == bk::TpLink::P2P;
    struct Miss { const char* what; int lo, hi; };   // the words [lo, hi) of the middle row; hi == 0: everything
    std::vector<Miss> misses = {{"everything", 0, 0}};
    if (words) misses.insert(misses.end(), {{"word 0", 0, 1}, {"the last word", V - 1, V}, {"one warp's words", 416, 448}});
    Rng rng{0xfa11ull};
    std::vector<float> s0(ns), u[2] = {std::vector<float>(nu), std::vector<float>(nu)}, sum(nu), norm(W);
    for (float& x : s0) x = rng.uni(0.25f, 1.f);
    for (auto& v : u)
        for (float& x : v) x = rng.uni(-1.f, 1.f);
    for (float& x : norm) x = rng.uni(0.5f, 1.5f);
    for (size_t i = 0; i < nu; ++i) sum[i] = words ? bf16_round(u[0][i]) + bf16_round(u[1][i]) : u[0][i] + u[1][i];
    const std::vector<float> gate = {0.3f, -0.2f, 0.9f}, c0 = canary_f32(nu, 0x41000000u), c1 = canary_f32(nu, 0x42000000u);
    const std::vector<uint8_t> cq = canary_u8(nq);
    DBuf<float> ds[2] = {{0, ns}, {1, ns}}, du[2] = {{0, nu}, {1, nu}}, dg[2] = {{0, gate.size()}, {1, gate.size()}},
                dn[2] = {{0, norm.size()}, {1, norm.size()}}, do0[2] = {{0, nu}, {1, nu}}, do1[2] = {{0, nu}, {1, nu}};
    DBuf<uint8_t> dq[2] = {{0, nq}, {1, nq}};
    for (int r = 0; r < 2; ++r) du[r].up(u[r]), dg[r].up(gate), dn[r].up(norm);
    DBuf<float> rs(0, ns), ru(0, nu), ro0(0, nu), ro1(0, nu);
    ru.up(sum);
    int n_case = 0;
    for (int rows : {1, kRows}) {
        rs.up(s0);
        const m5::StreamRead rrd[2] = {{dg[0].p, dn[0].p, ro0.p, nullptr}, {dg[0].p, dn[0].p, ro1.p, nullptr}};
        m5::stream_step(rs.p, ru.p, nullptr, dg[0].p, dg[0].p, 0.9f, rrd, 2, 1e-5f, rows, W, rk.st[0]);
        CK(cudaStreamSynchronize(rk.st[0]));
        const auto want_s = rs.down(), want_o0 = ro0.down(), want_o1 = ro1.down();
        for (int nr : {0, 1, 2})
            for (const Miss& m : misses)
                for (bool timeout : {false, true}) {
                    if (timeout && (rows == 1 || nr != 1)) continue;   // a second each
                    const int me = n_case++ & 1, hole = rows / 2;
                    const bk::TpSync& sy = rk.sync[me];
                    auto step = [&](int r, cudaStream_t st) {
                        const m5::StreamRead rd[2] = {{dg[r].p, dn[r].p, do0[r].p, nr == 1 ? dq[r].p : nullptr},
                                                      {dg[r].p, dn[r].p, do1[r].p, dq[r].p}};
                        m5::tp_ar_stream_step(ds[r].p, du[r].p, nullptr, dg[r].p, dg[r].p, 0.9f, rd, nr, 1e-5f, rows, W,
                                              rk.sync[r], st);
                    };
                    ds[me].up(s0), do0[me].up(c0), do1[me].up(c1), dq[me].up(cq);
                    if (m.hi > 0) {
                        std::vector<uint16_t> wire((size_t) rows * W);
                        for (size_t i = 0; i < wire.size(); ++i) wire[i] = bf16_rne(u[1 - me][i]);
                        std::fill_n(wire.begin() + (size_t) hole * W + 4 * m.lo, 4 * (m.hi - m.lo), (uint16_t) 0xffff);
                        uint64_t ep = 0;
                        CK(cudaSetDevice(rk.dev[me]));
                        CK(cudaMemcpy(&ep, sy.my_epoch, sizeof ep, cudaMemcpyDeviceToHost));
                        const size_t slot = (size_t) ((ep + 1) % (uint64_t) bk::TpSync::kSlots);
                        CK(cudaMemcpy(sy.my_words + slot * (size_t) (sy.max_f32_elems / 4), wire.data(),
                                      wire.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
                        CK(cudaDeviceSynchronize());
                    }
                    if (!timeout) bk::tp_sync_abort(sy);
                    CK(cudaSetDevice(rk.dev[me]));
                    step(me, rk.st[me]);
                    CK(cudaStreamSynchronize(rk.st[me]));
                    const bool reported = device_gave_up(rk) && !rk.healthy();

                    const auto g_s = ds[me].down(), g_o0 = do0[me].down(), g_o1 = do1[me].down();
                    const auto g_q = dq[me].down();
                    int touched = 0, wrong = 0;   // rows
                    for (int row = 0; row <= kRows; ++row) {
                        const size_t at = (size_t) row * W, sat = at * kS, qat = (size_t) row * qb;
                        const bool keep = row >= rows || m.hi == 0 || row == hole;
                        const bool k0 = std::memcmp(&g_o0[at], &c0[at], W * 4) == 0, k1 = std::memcmp(&g_o1[at], &c1[at], W * 4) == 0;
                        const bool kq = std::memcmp(&g_q[qat], &cq[qat], qb) == 0;
                        if (keep) {
                            touched += !(k0 && k1 && kq && std::memcmp(&g_s[sat], &s0[sat], (size_t) kS * W * 4) == 0);
                            continue;
                        }
                        bool ok = std::memcmp(&g_s[sat], &want_s[sat], (size_t) kS * W * 4) == 0;
                        ok = ok && k0 == (nr < 1) && k1 == (nr < 2) && kq == (nr < 1);
                        for (int c = 0; c < W && ok; ++c)
                            ok = (nr < 1 || std::fabs(g_o0[at + c] - want_o0[at + c]) <= 1e-4f) &&
                                 (nr < 2 || std::fabs(g_o1[at + c] - want_o1[at + c]) <= 1e-4f);
                        wrong += !ok;
                    }

                    std::string err;
                    const bool recovered = bk::tp_sync_recover(rk.sync, 5000, err) && rk.healthy();
                    bool reuse = false;
                    if (recovered) {
                        ds[0].up(s0), ds[1].up(s0);
                        rk.run(step);
                        reuse = rk.healthy() && same_bits(ds[0].down(), want_s) && same_bits(ds[1].down(), want_s);
                    }
                    expect(reported && touched == 0 && wrong == 0 && recovered && reuse,
                           "tp_ar_stream_step %s rank %d rows=%d reads=%d, %s missing, %s: reported %d, %d kept rows touched, "
                           "%d whole rows wrong, recovered %d, reuse exact %d %s", rk.name(), me, rows, nr, m.what,
                           timeout ? "timeout" : "abort", reported, touched, wrong, recovered, reuse, err.c_str());
                    if (!recovered) return;
                }
    }
    test_ar_step_chain(rk, 4, " after the failed waits");
}

// The drafter's fused all-reduce on one rank alone: it reports the failure and leaves both outputs as they were.
void test_mtp_ffn_failed_wait(Ranks& rk) {
    constexpr int W = 3072;
    int n_case = 0;
    for (int rows : {1, 3})
        for (bool timeout : {false, true}) {
            const int me = n_case++ & 1;
            const size_t n = (size_t) rows * W;
            const auto c = canary_f32(n, 0x41000000u);
            const auto cq = canary_u8((size_t) rows * (W / 32) * 36);
            DBuf<float> a(me, n), res(me, n), norm(me, W), out(me, n);
            DBuf<uint8_t> q(me, cq.size());
            a.up(std::vector<float>(n, 1.f)), res.up(std::vector<float>(n, 1.f)), norm.up(std::vector<float>(W, 1.f));
            out.up(c), q.up(cq);
            if (!timeout) bk::tp_sync_abort(rk.sync[me]);
            CK(cudaSetDevice(rk.dev[me]));
            m5::tp_mtp_ffn_ar_norm(a.p, a.p, res.p, norm.p, 1e-5f, rows, W, out.p, q.p, rk.sync[me], rk.st[me]);
            CK(cudaStreamSynchronize(rk.st[me]));
            const bool reported = device_gave_up(rk), kept = same_bits(out.down(), c) && q.down() == cq;
            std::string err;
            const bool recovered = bk::tp_sync_recover(rk.sync, 5000, err) && rk.healthy();
            expect(reported && kept && recovered, "tp_mtp_ffn_ar_norm %s rank %d rows=%d alone, %s: reported %d, outputs kept %d, "
                   "recovered %d %s", rk.name(), me, rows, timeout ? "timeout" : "abort", reported, kept, recovered, err.c_str());
        }
}

// `split`: also the all-reduce and stream_step as two launches (the path a row too wide for the fused block takes).
void bench_ar_wire(Ranks& rk, int W = 3072, bool split = false) {
    constexpr int kCalls = 200, kMaxRows = 32;
    std::vector<float> host((size_t) kMaxRows * m5::kStreams * W);
    Rng rng{0xbe7c4ull};
    for (float& x : host) x = rng.uni(-1.f, 1.f);
    DBuf<float> ds[2] = {{0, host.size()}, {1, host.size()}}, du[2] = {{0, host.size()}, {1, host.size()}};
    DBuf<float> dg[2] = {{0, (size_t) m5::kStreams}, {1, (size_t) m5::kStreams}}, dn[2] = {{0, (size_t) W}, {1, (size_t) W}}, dout[2] = {{0, host.size()}, {1, host.size()}};
    DBuf<uint8_t> dq[2] = {{0, (size_t) kMaxRows * W}, {1, (size_t) kMaxRows * W}};
    for (int r = 0; r < 2; ++r) {
        ds[r].up(host); du[r].up(host); dg[r].up({0.1f, 0.2f, 0.3f}); dn[r].up(std::vector<float>(W, 1.f));
    }
    const char* wname = rk.sync[0].link == bk::TpLink::P2P ? "bf16" : "fp32";
    std::printf("bench tp_ar_stream_step %s (%s) W=%d (us a call, %d calls a graph, best of 5)\n", rk.name(), wname, W, kCalls);
    for (int rows : {1, 5, 9, 16, 24, 32}) {
        Graphs gr(rk, [&](int r, cudaStream_t st) {
            const m5::StreamRead rd[1] = {{dg[r].p, dn[r].p, dout[r].p, dq[r].p}};
            for (int c = 0; c < kCalls; ++c)
                m5::tp_ar_stream_step(ds[r].p, du[r].p, nullptr, dg[r].p, dg[r].p, 0.9f, rd, 1, 1e-5f, rows, W, rk.sync[r], st);
        });
        gr.replay();
        double best = 1e30;
        for (int it = 0; it < 5; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            gr.replay();
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        double best_split = 0;
        if (split) {
            Graphs gs(rk, [&](int r, cudaStream_t st) {
                const m5::StreamRead rd[1] = {{dg[r].p, dn[r].p, dout[r].p, dq[r].p}};
                for (int c = 0; c < kCalls; ++c) {
                    bk::tp_allreduce_f32(du[r].p, du[r].p, rows * W, rk.sync[r], st);
                    m5::stream_step(ds[r].p, du[r].p, nullptr, dg[r].p, dg[r].p, 0.9f, rd, 1, 1e-5f, rows, W, st);
                }
            });
            gs.replay();
            best_split = 1e30;
            for (int it = 0; it < 5; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                gs.replay();
                best_split = std::min(best_split,
                                      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        if (split) std::printf("  rows=%4d  %8.2f us  (all-reduce + stream_step: %8.2f us)\n", rows, best / kCalls,
                               best_split / kCalls);
        else std::printf("  rows=%4d  %8.2f us\n", rows, best / kCalls);
    }
    expect(rk.healthy(), "bench tp_ar_stream_step %s: the pair stayed healthy", rk.name());
}

// ---- the vocab-sharded LM head (tp_head_push / tp_head_finish, tp_push_logits_f32) in contiguous and striped 128-row
// layouts. A [T][V] head of distinct logits with planted cross-rank ties (the lower id wins: rank 1's below rank 0's and
// the reverse); each rank's local rows from its layout. keep 0: the global rows bit for bit and their argmax; keep 1:
// the argmax; keep 64: rank 0's ids exact, rank 1's -inf but each of its 8 slices' top 64. Both links, T 1, 5, 9,
// direct and 6 graph replays with fresh logits. Then the lazy re-gather (session_tp2.cpp ensure_full_logits_tp2): rank
// 1's push of full rows, rank 0's wait and its stripes' 2D copies.

struct HeadCase {
    int T = 0, V = 0, r0 = 0;
    bool striped = false;
    std::vector<float> G;            // [T][V]
    std::vector<float> loc[2];       // [T][r] each rank's rows
    std::vector<int32_t> arg;        // [T]
    int64_t id_of(int rank, int64_t l) const {
        return striped ? bk::tp_head_stripe_id(rank, l) : (int64_t) rank * r0 + l;
    }
    void fill(Rng& g) {
        G.resize((size_t) T * V);
        for (float& x : G) x = g.uni(-8.f, 8.f);
        arg.assign(T, 0);
        for (int t = 0; t < T; ++t) {
            float* row = G.data() + (size_t) t * V;
            // ties across the ranks (striped: a rank 1's, b_lo / b_hi rank 0's ids around it; contiguous: x < r0 <= y)
            const int blk = g.below(V / 256 - 1), a = blk * 256 + 128 + g.below(128);
            const int b_lo = blk * 256 + g.below(128), b_hi = (blk + 1) * 256 + g.below(128);
            const int x = g.below(r0), y = r0 + g.below(r0);
            if (t % 3 == 0) row[a] = row[b_hi] = 9.5f;
            else if (t % 3 == 1) row[b_lo] = row[a] = 9.5f;
            else row[x] = row[y] = 9.5f;
            for (int v = 0; v < V; ++v)
                if (row[v] > row[arg[t]]) arg[t] = v;
        }
        for (int r = 0; r < 2; ++r) {
            loc[r].resize((size_t) T * r0);
            for (int t = 0; t < T; ++t)
                for (int l = 0; l < r0; ++l) loc[r][(size_t) t * r0 + l] = G[(size_t) t * V + id_of(r, l)];
        }
    }
};

void test_head(Ranks& rk, bool striped) {
    const int V = 32768, r0 = V / 2, kSub = bk::TpSync::kHeadSub;
    const bool p2p = rk.link == bk::TpLink::P2P;
    const char* lay = striped ? "striped" : "contiguous";
    float* host_rows = nullptr;   // the host link's mapped [kHeadMaxT][r1]
    float* hr_dev[2] = {};
    if (!p2p) {
        CK(cudaHostAlloc((void**) &host_rows, (size_t) bk::TpSync::kHeadMaxT * r0 * 4, cudaHostAllocMapped | cudaHostAllocPortable));
        for (int r = 0; r < 2; ++r) {
            CK(cudaSetDevice(r));
            CK(cudaHostGetDevicePointer((void**) &hr_dev[r], host_rows, 0));
        }
    }
    for (const int T : {1, 5, 9, 17, 32})
        for (const int keep : {0, 1, 64}) {
            Rng g{(uint64_t) (7000 + T * 131 + keep + (striped ? 17 : 0) + (p2p ? 0 : 3))};
            HeadCase c;
            c.T = T, c.V = V, c.r0 = r0, c.striped = striped;
            DBuf<float> logits(0, (size_t) T * V), r0_rows(0, (size_t) T * r0), y1(1, (size_t) T * r0);
            DBuf<int32_t> pick(0, bk::TpSync::kHeadMaxT), keep_d[2] = {{0, 1}, {1, 1}};
            for (auto& k : keep_d) k.up({keep});
            auto fresh = [&] {
                c.fill(g);
                std::vector<float> l0((size_t) T * V, -1.f);   // a stale row: what the head must overwrite
                if (!striped)
                    for (int t = 0; t < T; ++t) std::copy_n(c.loc[0].data() + (size_t) t * r0, r0, l0.data() + (size_t) t * V);
                logits.up(l0);
                r0_rows.up(c.loc[0]);
                y1.up(c.loc[1]);
            };
            auto op = [&](int r, cudaStream_t s) {
                if (r == 0)
                    bk::tp_head_finish(logits.p, pick.p, p2p ? nullptr : hr_dev[0], keep_d[0].p, T, r0, V, rk.sync[0], s,
                                       striped, striped ? r0_rows.p : nullptr);
                else
                    bk::tp_head_push(y1.p, p2p ? (striped ? logits.p : logits.p + r0) : hr_dev[1], keep_d[1].p, T, r0, r0,
                                     p2p ? V : r0, rk.sync[1], s, striped);
            };
            auto verify = [&](const char* mode) {
                const std::vector<int32_t> pk = pick.down(T);
                const std::vector<float> got = logits.down();
                size_t bad = 0, bad_pick = 0;
                if (keep <= 1)
                    for (int t = 0; t < T; ++t) bad_pick += pk[t] != c.arg[t];
                if (keep == 0) bad = std::memcmp(got.data(), c.G.data(), got.size() * 4) == 0 ? 0 : 1;
                if (keep == 64)
                    for (int t = 0; t < T; ++t) {
                        std::vector<float> want(c.G.begin() + (size_t) t * V, c.G.begin() + (size_t) (t + 1) * V);
                        for (int s = 0; s < kSub; ++s) {   // rank 1's slice s: local float4 range of tp_head_push
                            const int lo = (int) ((int64_t) s * (r0 / 4) / kSub) * 4, hi = (int) ((int64_t) (s + 1) * (r0 / 4) / kSub) * 4;
                            std::vector<std::pair<float, int64_t>> v;
                            for (int l = lo; l < hi; ++l) v.push_back({c.loc[1][(size_t) t * r0 + l], c.id_of(1, l)});
                            std::sort(v.begin(), v.end(), [](auto a, auto b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                            for (size_t i = keep; i < v.size(); ++i) want[(size_t) v[i].second] = -INFINITY;
                        }
                        bad += std::memcmp(got.data() + (size_t) t * V, want.data(), (size_t) V * 4) != 0;
                    }
                expect(bad == 0 && bad_pick == 0, "tp_head %s %s T %d keep %d %s: %zu rows differ, %zu picks differ", rk.name(),
                       lay, T, keep, mode, bad, bad_pick);
            };
            fresh();
            rk.run(op);
            verify("direct");
            Graphs gr(rk, op);
            for (int it = 0; it < 6; ++it) {
                fresh();
                gr.replay();
                char mode[32];
                std::snprintf(mode, sizeof mode, "graph replay %d", it);
                verify(mode);
            }
            if (keep == 1) {   // the lazy re-gather of the greedy window's rows, as ensure_full_logits_tp2 does it
                const size_t sb = 128 * 4;
                rk.run([&](int r, cudaStream_t s) {
                    if (r == 1) {
                        bk::tp_push_logits_f32(y1.p, p2p ? (striped ? logits.p : logits.p + r0) : hr_dev[1], T, r0,
                                               p2p ? V : r0, rk.sync[1], s, striped && p2p);
                        return;
                    }
                    bk::tp_wait_logits(rk.sync[0], s);
                    if (!p2p && striped)
                        CK(cudaMemcpy2DAsync(logits.p + 128, 2 * sb, hr_dev[0], sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice, s));
                    else if (!p2p)
                        CK(cudaMemcpy2DAsync(logits.p + r0, (size_t) V * 4, hr_dev[0], (size_t) r0 * 4, (size_t) r0 * 4, T,
                                             cudaMemcpyDeviceToDevice, s));
                    if (striped)
                        CK(cudaMemcpy2DAsync(logits.p, 2 * sb, r0_rows.p, sb, sb, (size_t) T * r0 / 128, cudaMemcpyDeviceToDevice, s));
                });
                const std::vector<float> got = logits.down();
                expect(std::memcmp(got.data(), c.G.data(), got.size() * 4) == 0 && rk.healthy(),
                       "tp_push_logits_f32 + tp_wait_logits %s %s T %d: the re-gathered rows bit for bit", rk.name(), lay, T);
            }
        }
    expect(rk.healthy(), "tp_head %s %s: link healthy", rk.name(), lay);
    if (host_rows) cudaFreeHost(host_rows);
}

// ---- draft-in-verify's kernels: tp_mtp_sdsa_moe_ar over rows (each row the 1-row call's bits), tp_broadcast_i32 of n
// values, tp_accept_row, and the striped gather of draft head rows.

void test_mtp_rows(Ranks& rk, int we = 3072, int wl = 768) {
    const int k = 10;
    for (const int rows : {5, 16, 32}) {
        Rng g{(uint64_t) (950 + rows)};
        LatCase c(g, rows, k, wl);
        LatDev d0(rk.dev[0], c), d1(rk.dev[1], c);
        LatDev* d[2] = {&d0, &d1};
        DBuf<float> x[2], sp[2], res[2], res1[2], lat1[2];
        std::vector<float> hx((size_t) rows * we), hs[2];
        for (int r = 0; r < 2; ++r) {
            for (auto* b : {&x[r], &sp[r], &res[r], &res1[r]}) b->alloc(rk.dev[r], (size_t) rows * we);
            lat1[r].alloc(rk.dev[r], (size_t) rows * wl);
        }
        auto fresh = [&] {
            c = LatCase(g, rows, k, wl);
            for (float& v : hx) v = g.uni(-2.f, 2.f);
            for (int r = 0; r < 2; ++r) {
                hs[r].resize(hx.size());
                for (float& v : hs[r]) v = g.uni(-2.f, 2.f);
                x[r].up(hx), sp[r].up(hs[r]), d[r]->up(c, r);
            }
        };
        auto op = [&](int r, cudaStream_t s) {
            m5::tp_mtp_sdsa_moe_ar(x[r].p, sp[r].p, res[r].p, d[r]->e.p, d[r]->w.p, d[r]->ids.p, d[r]->mask.p, k, we, wl,
                                   d[r]->norm.p, kEps, d[r]->out.p, rk.sync[r], s, rows);
        };
        auto one = [&](int r, cudaStream_t s) {   // the same rows one call each
            for (int i = 0; i < rows; ++i)
                m5::tp_mtp_sdsa_moe_ar(x[r].p + (size_t) i * we, sp[r].p + (size_t) i * we, res1[r].p + (size_t) i * we,
                                       d[r]->e.p + (size_t) i * k * wl, d[r]->w.p + i * k, d[r]->ids.p + i * k,
                                       d[r]->mask.p, k, we, wl, d[r]->norm.p, kEps, lat1[r].p + (size_t) i * wl, rk.sync[r], s);
        };
        auto verify = [&](const char* mode) {
            rk.run(one);
            const bool same = same_bits(res[0].down(), res[1].down()) && same_bits(d0.out.down(), d1.out.down());
            const bool as_one = same_bits(res[0].down(), res1[0].down()) && same_bits(d0.out.down(), lat1[0].down());
            expect(same && as_one && !has_nan(res[0].down()), "tp_mtp_sdsa_moe_ar %s %d+%d rows %d %s: ranks bit-identical "
                   "%d, each row the 1-row call's bits %d", rk.name(), we, wl, rows, mode, (int) same, (int) as_one);
            char what[96];
            std::snprintf(what, sizeof what, "tp_mtp_sdsa_moe_ar %s %d+%d rows %d lat %s", rk.name(), we, wl, rows, mode);
            check_lat(what, c, d);
        };
        fresh();
        rk.run(op);
        verify("direct");
        Graphs gr(rk, op);
        for (int it = 0; it < 6; ++it) {
            fresh();
            gr.replay();
            char mode[32];
            std::snprintf(mode, sizeof mode, "graph replay %d", it);
            verify(mode);
        }
    }
    expect(rk.healthy(), "tp_mtp_sdsa_moe_ar %s rows: link healthy", rk.name());
}

// The drafter that routes after its mixer: tp_mtp_sdsa_moe_ar with no latent (width_l 0), res = x + (r0 + r1) exactly,
// both ranks' bits the same and each row the 1-row call's.
void test_mtp_attn(Ranks& rk, int we, std::initializer_list<int> row_counts) {
    for (const int rows : row_counts) {
        Rng g{(uint64_t) (970 + rows)};
        const size_t n = (size_t) rows * we;
        DBuf<float> x[2], sp[2], res[2], res1[2];
        for (int r = 0; r < 2; ++r)
            for (auto* b : {&x[r], &sp[r], &res[r], &res1[r]}) b->alloc(rk.dev[r], n);
        std::vector<float> hx(n), hs[2] = {std::vector<float>(n), std::vector<float>(n)};
        auto fresh = [&] {
            for (float& v : hx) v = g.uni(-2.f, 2.f);
            for (int r = 0; r < 2; ++r) {
                for (float& v : hs[r]) v = g.uni(-2.f, 2.f);
                x[r].up(hx), sp[r].up(hs[r]);
            }
        };
        auto op = [&](int r, cudaStream_t s) {
            m5::tp_mtp_sdsa_moe_ar(x[r].p, sp[r].p, res[r].p, nullptr, nullptr, nullptr, nullptr, 0, we, 0, nullptr, kEps,
                                   nullptr, rk.sync[r], s, rows);
        };
        auto one = [&](int r, cudaStream_t s) {
            for (int i = 0; i < rows; ++i)
                m5::tp_mtp_sdsa_moe_ar(x[r].p + (size_t) i * we, sp[r].p + (size_t) i * we, res1[r].p + (size_t) i * we,
                                       nullptr, nullptr, nullptr, nullptr, 0, we, 0, nullptr, kEps, nullptr, rk.sync[r], s);
        };
        auto verify = [&](const char* mode) {
            rk.run(one);
            const std::vector<float> r0 = res[0].down();
            size_t bad = 0;
            for (size_t i = 0; i < n; ++i) bad += r0[i] != hx[i] + (hs[0][i] + hs[1][i]);
            const bool same = same_bits(r0, res[1].down()), as_one = same_bits(r0, res1[0].down());
            expect(same && as_one && bad == 0, "tp_mtp_sdsa_moe_ar %s attention only, width %d rows %d %s: ranks "
                   "bit-identical %d, each row the 1-row call's bits %d, %zu differ from FP32 x + (r0 + r1)", rk.name(), we,
                   rows, mode, (int) same, (int) as_one, bad);
        };
        fresh();
        rk.run(op);
        verify("direct");
        Graphs gr(rk, op);
        for (int it = 0; it < 6; ++it) {
            fresh();
            gr.replay();
            char mode[32];
            std::snprintf(mode, sizeof mode, "graph replay %d", it);
            verify(mode);
        }
    }
    expect(rk.healthy(), "tp_mtp_sdsa_moe_ar %s attention only: link healthy", rk.name());
}

void test_div_misc(Ranks& rk, bool p2p, bool once) {
    DBuf<int32_t> d[2] = {{0, 32}, {1, 32}};
    for (const int n : {1, 5, 16, 32}) {
        std::vector<int32_t> v(32, -999), want(32, -999);
        for (int i = 0; i < n; ++i) v[i] = want[i] = 262143 - 7 * i * i;
        d[0].up(v), d[1].up(std::vector<int32_t>(32, -999));
        rk.run([&](int r, cudaStream_t st) { m5::tp_broadcast_i32(d[r].p, rk.sync[r], st, n); });
        expect(d[1].down() == want && d[0].down() == want && rk.healthy(), "tp_broadcast_i32 %s n=%d", rk.name(), n);
    }
    if (!once) return;   // the one-card and gather checks once
    {
        const int W = 3072;
        DBuf<int32_t> pick(0, 32), tok(0, 64), a(0, 1);
        DBuf<float> h(0, (size_t) 32 * W), out(0, W);
        std::vector<float> hh((size_t) 32 * W);
        for (size_t i = 0; i < hh.size(); ++i) hh[i] = (float) i * 0.5f;
        h.up(hh);
        for (const int rows : {1, 4, 16, 32})
            for (int m = 0; m <= rows; ++m) {   // picks match the next tokens up to row m (m == rows: all of them)
                std::vector<int32_t> pk(32), tk(64);
                for (int i = 0; i < 64; ++i) tk[i] = 1000 + i;
                for (int i = 0; i < 32; ++i) pk[i] = i < m ? tk[i + 1] : 5;
                pick.up(pk), tok.up(tk);
                CK(cudaSetDevice(0));
                m5::tp_accept_row(pick.p, tok.p, rows, h.p, W, out.p, a.p, nullptr);
                CK(cudaDeviceSynchronize());
                const int want = std::min(m, rows - 1);
                const std::vector<float> o = out.down();
                expect(a.down()[0] == want && std::equal(o.begin(), o.end(), hh.begin() + (size_t) want * W),
                       "tp_accept_row rows %d matched %d: row %d", rows, m, a.down()[0]);
            }
    }
    if (!p2p) return;
    const int64_t r0 = 4096, rb = 3168, V = 2 * r0;   // striped halves: global row id at rank tp_head_stripe_rank(id)
    DBuf<uint8_t> hv[2] = {{0, (size_t) r0 * rb}, {1, (size_t) r0 * rb}};
    for (int r = 0; r < 2; ++r) {
        std::vector<uint8_t> half((size_t) r0 * rb);
        for (int64_t l = 0; l < r0; ++l)
            for (int64_t b = 0; b < rb; ++b) half[(size_t) (l * rb + b)] = pat(bk::tp_head_stripe_id(r, l), b);
        hv[r].up(half);
    }
    Rng g{77};
    std::vector<int32_t> ids(64);
    const int edge[6] = {0, 127, 128, 255, 256, (int) V - 1};   // the stripes' bounds
    for (int i = 0; i < 64; ++i) ids[i] = i < 6 ? edge[i] : g.below((int) V);
    for (int dev = 0; dev < 2; ++dev) {
        DBuf<int32_t> d_ids(dev, ids.size());
        DBuf<uint8_t> dst(dev, ids.size() * rb);
        d_ids.up(ids);
        CK(cudaSetDevice(dev));
        m5::gather_rows_tp2(hv[0].p, hv[1].p, r0, rb, d_ids.p, (int64_t) ids.size(), dst.p, nullptr, true);
        CK(cudaDeviceSynchronize());
        const std::vector<uint8_t> got = dst.down();
        size_t bad = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            for (int64_t b = 0; b < rb; ++b) bad += got[i * rb + b] != pat(ids[i], b);
        expect(bad == 0, "gather_rows_tp2 striped on GPU %d: %zu bytes differ", dev, bad);
    }
}

void test_mtp_ffn_ar_norm(Ranks& rk, int W = 3072) {
    const float eps = 1e-5f;
    for (const int rows : {1, 5}) {
        const size_t n = (size_t) rows * W, qb = (size_t) rows * (W / 32) * 36;
        Rng rng{(uint64_t) (9910 + rows * 31 + (rk.link == bk::TpLink::P2P ? 0 : 7))};
        std::vector<float> ha[2], hb[2], hres(n), hnm(W);
        for (int r = 0; r < 2; ++r) {
            ha[r].resize(n); hb[r].resize(n);
            for (size_t i = 0; i < n; ++i) { ha[r][i] = rng.uni(-2.f, 2.f); hb[r][i] = rng.uni(-2.f, 2.f); }
        }
        for (float& v : hres) v = rng.uni(-2.f, 2.f);
        for (float& v : hnm) v = rng.uni(0.5f, 1.5f);
        // FP64 reference per row.
        std::vector<float> ref(n);
        for (int row = 0; row < rows; ++row) {
            double ss = 0.0;
            std::vector<double> tmp(W);
            for (int c = 0; c < W; ++c) {
                const size_t i = (size_t) row * W + c;
                const float s0 = ha[0][i] + hb[0][i], s1 = ha[1][i] + hb[1][i];
                const double x = (double) (hres[i] + (s0 + s1));
                tmp[c] = x; ss += x * x;
            }
            const double inv = 1.0 / std::sqrt(ss / (double) W + (double) eps);
            for (int c = 0; c < W; ++c) ref[(size_t) row * W + c] = (float) (tmp[c] * inv * (double) hnm[c]);
        }
        DBuf<float> da[2] = {{0, n}, {1, n}}, db[2] = {{0, n}, {1, n}}, dres[2] = {{0, n}, {1, n}},
                    dnm[2] = {{0, (size_t) W}, {1, (size_t) W}}, dout[2] = {{0, n}, {1, n}};
        DBuf<uint8_t> dq[2] = {{0, qb}, {1, qb}}, dq_ref(0, qb);
        for (int r = 0; r < 2; ++r) { da[r].up(ha[r]); db[r].up(hb[r]); dres[r].up(hres); dnm[r].up(hnm); }
        const bool want_q = rows == 1;
        auto op = [&](int r, cudaStream_t s) {
            m5::tp_mtp_ffn_ar_norm(da[r].p, db[r].p, dres[r].p, dnm[r].p, eps, rows, W, dout[r].p,
                                   want_q ? dq[r].p : nullptr, rk.sync[r], s);
        };
        rk.run(op);
        const auto o0 = dout[0].down(), o1 = dout[1].down();
        expect(o0 == o1 && rk.healthy(), "tp_mtp_ffn_ar_norm %s width=%d rows=%d: ranks bit-identical", rk.name(), W,
               rows);
        float max_d = 0.f;
        for (size_t i = 0; i < n; ++i) max_d = std::max(max_d, std::fabs(o0[i] - ref[i]));
        expect(max_d < 1e-5f, "tp_mtp_ffn_ar_norm %s width=%d rows=%d: max diff %.2e vs FP64", rk.name(), W, rows,
               max_d);
        if (want_q) {
            CK(cudaSetDevice(0));
            bk::native_quantize_q8_1(dout[0].p, dq_ref.p, W, rows, rk.st[0]);
            CK(cudaStreamSynchronize(rk.st[0]));
            expect(dq[0].down() == dq_ref.down() && dq[0].down() == dq[1].down(),
                   "tp_mtp_ffn_ar_norm %s width=%d rows=%d: q8_1 bits match native_quantize_q8_1", rk.name(), W, rows);
        }
        Graphs gr(rk, op);
        for (int rep = 0; rep < 6; ++rep) {
            gr.replay();
            expect(dout[0].down() == o0 && dout[1].down() == o1,
                   "tp_mtp_ffn_ar_norm %s width=%d rows=%d replay %d: exact", rk.name(), W, rows, rep);
        }
    }
}
