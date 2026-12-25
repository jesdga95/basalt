// src/models/mistral5/kernels/prefill_tp2_ops_test_sp.inc - sequence-parallel residual tests (included only by
// prefill_tp2_ops_test.cpp):
//   Test 7: stream_step_sp_pf (exact FP32 own partial + Q8_0 peer partial, two reads with FP32 / BF16 / MXFP8 outputs,
//           and the read-only form) vs an FP64 CPU reference; out_bf16 and out_mxfp8 byte-equal to rounding the kernel's
//           FP32 read (quantize_tokens).
//   Test 8: 2-GPU P2P tp_sp_{begin,peer_partial,push,end}: row reduce-scatter, own-row step emitting slice-compact MXFP8
//           planes + FP32 rows, row gather, an interleaved old tp_sliced_fp8 all-reduce, then a gather-only exchange, at
//           rows {300, 512, 4096, 14856} -> both ranks' gathered buffers bit-identical, planes byte-equal to
//           quantize_tokens, and the residual's error vs FP64 below the two-rounding FP8 all-reduce's.
//   Test 9: multi-pass SP (2-GPU P2P): chunk A's write-only exchange (n_rd = 0) whose own slices read chunk B's
//           streams (in = nullptr step, same plan) and gather B's plane and rows, with A's own rows of `in` overwritten
//           after the pushes are queued (own-slice after-push products); and with B on another plan, a write-only
//           exchange then a gather-only one. Streams, planes and rows bit-identical to a fused write + separate gather.
//   Test 10: sp_post's MXFP8 latent planes: each slice quantized on its own and copied to its place in the full [nr]
//           planes (codes at r0 * LT, scales at scale_off(nr) + r0 * LT/32) byte-equal to quantizing all nr rows at
//           once (run from test_sp_multipass).
//   Test 11: add_expert_counts over chunks sorted by moe_sort == a CPU count of each expert's pairs, exactly, at any chunk
//           split of the same rows, with a peer's pairs (negative ids) left out and the next layer's counts untouched.
//           The counts start as nonzero bytes: clear_expert_counts on the same stream leaves none of them, and without
//           it every count is off by what the memory held.

namespace sp_test {

double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

uint16_t bf16_rn(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

size_t align256(size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; }

struct Gates {
    std::vector<float> write, retain, logit0, logit1, norm0, norm1;
};

// One row's stream update and reads in FP64: streams_new = old * ret + wr * u, read j = rms(sum f_j[s] x[s]) * norm_j.
void ref_row(const Gates& gt, float max_forget, float eps, int W, const float* old, const double* u, double* s_new,
             double* rd0, double* rd1) {
    std::vector<double> mix0(W), mix1(W);
    for (int c = 0; c < W; ++c) {
        double m0 = 0.0, m1 = 0.0;
        for (int s = 0; s < m5::kStreams; ++s) {
            double v = old[(size_t) s * W + c];
            if (u) v = v * (1.0 - max_forget * sigmoid_d(-(double) gt.retain[s])) + 2.0 * sigmoid_d(gt.write[s]) * u[c];
            if (s_new) s_new[(size_t) s * W + c] = v;
            m0 += sigmoid_d(gt.logit0[s]) * v;
            m1 += sigmoid_d(gt.logit1[s]) * v;
        }
        mix0[c] = m0, mix1[c] = m1;
    }
    double ss0 = 0.0, ss1 = 0.0;
    for (int c = 0; c < W; ++c) ss0 += mix0[c] * mix0[c], ss1 += mix1[c] * mix1[c];
    const double i0 = 1.0 / std::sqrt(ss0 / W + eps), i1 = 1.0 / std::sqrt(ss1 / W + eps);
    for (int c = 0; c < W; ++c) {
        if (rd0) rd0[c] = mix0[c] * i0 * gt.norm0[c];
        if (rd1) rd1[c] = mix1[c] * i1 * gt.norm1[c];
    }
}

Gates make_gates(Rng& rng, int W) {
    Gates g;
    for (int s = 0; s < m5::kStreams; ++s) {
        g.write.push_back(rng.uni(-0.5f, 0.5f));
        g.retain.push_back(rng.uni(-1.0f, 1.0f));
        g.logit0.push_back(rng.uni(-0.5f, 0.5f));
        g.logit1.push_back(rng.uni(-0.5f, 0.5f));
    }
    for (int c = 0; c < W; ++c) g.norm0.push_back(rng.uni(0.5f, 1.5f)), g.norm1.push_back(rng.uni(0.5f, 1.5f));
    return g;
}

}  // namespace sp_test

void test_stream_step_sp_pf() {
    using namespace sp_test;
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    constexpr int W = 3072;
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;
    Rng rng{0x5eed5eed12345678ull};
    const Gates gt = make_gates(rng, W);
    DBuf<float> d_write(0, m5::kStreams), d_retain(0, m5::kStreams), d_l0(0, m5::kStreams), d_l1(0, m5::kStreams),
        d_n0(0, W), d_n1(0, W);
    d_write.up(gt.write), d_retain.up(gt.retain), d_l0.up(gt.logit0), d_l1.up(gt.logit1), d_n0.up(gt.norm0),
        d_n1.up(gt.norm1);
    for (int rows : {1, 37, 300}) {
        const size_t n = (size_t) rows * W;
        std::vector<float> h_st(n * m5::kStreams), h_u(n), h_u2(n);
        std::vector<uint8_t> h_codes(n);
        std::vector<uint16_t> h_scales(n / 32);
        for (float& v : h_st) v = rng.uni(-1.0f, 1.0f);
        for (float& v : h_u) v = rng.uni(-1.5f, 1.5f);
        for (float& v : h_u2) v = rng.uni(-0.5f, 0.5f);
        for (uint8_t& c : h_codes) c = (uint8_t) (int8_t) (int) std::lround(rng.uni(-127.4f, 127.4f));
        for (uint16_t& sc : h_scales) sc = bf16_rn(rng.uni(0.5f, 2.0f) / 127.0f);
        DBuf<float> d_st(0, n * m5::kStreams), d_u(0, n), d_u2(0, n), d_o0(0, n), d_o1(0, n);
        DBuf<uint8_t> d_codes(0, n), d_mx(0, basalt::prefill::mxfp8::act_bytes(rows, W)),
            d_mx_ref(0, basalt::prefill::mxfp8::act_bytes(rows, W));
        DBuf<uint16_t> d_scales(0, n / 32), d_b0(0, n);
        d_u.up(h_u), d_u2.up(h_u2), d_codes.up(h_codes), d_scales.up(h_scales);
        for (int mode = 0; mode < 2; ++mode) {   // 0: update + 2 reads, 1: read only
            d_st.up(h_st);
            m5::PfStreamRead rd[2];
            rd[0] = {{d_l0.p, d_n0.p, d_o0.p, nullptr, nullptr, d_b0.p}, d_mx.p};
            rd[1] = {{d_l1.p, d_n1.p, d_o1.p, nullptr, nullptr, nullptr}, nullptr};
            if (mode == 0)
                m5::stream_step_sp_pf(d_st.p, d_u.p, d_u2.p, d_codes.p, (const uint8_t*) d_scales.p, d_write.p,
                                      d_retain.p, kMaxForget, rd, 2, kEps, rows, W, st);
            else
                m5::stream_step_sp_pf(d_st.p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, kMaxForget, rd, 2,
                                      kEps, rows, W, st);
            basalt::prefill::mxfp8::quantize_tokens(d_o0.p, rows, W, W, d_mx_ref.p, st);
            CK(cudaStreamSynchronize(st));
            const auto g_st = d_st.down(), g_o0 = d_o0.down(), g_o1 = d_o1.down();
            const auto g_b0 = d_b0.down();
            const auto g_mx = d_mx.down(), g_mx_ref = d_mx_ref.down();
            double max_st = 0.0, max_rd = 0.0;
            std::vector<double> ref_rd, got_rd;
            std::vector<double> u(W), s_new((size_t) m5::kStreams * W), r0(W), r1(W);
            size_t bf_diff = 0;
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < W; ++c) {
                    const size_t i = (size_t) r * W + c;
                    u[c] = (double) h_u[i] + (double) h_u2[i] +
                           (double) (int8_t) h_codes[i] * bf16_to_d(h_scales[i / 32]);
                }
                ref_row(gt, kMaxForget, kEps, W, h_st.data() + (size_t) r * m5::kStreams * W, mode == 0 ? u.data() : nullptr,
                        s_new.data(), r0.data(), r1.data());
                for (size_t j = 0; j < s_new.size(); ++j)
                    max_st = std::max(max_st, std::fabs(s_new[j] - g_st[(size_t) r * m5::kStreams * W + j]));
                for (int c = 0; c < W; ++c) {
                    const size_t i = (size_t) r * W + c;
                    max_rd = std::max({max_rd, std::fabs(r0[c] - g_o0[i]), std::fabs(r1[c] - g_o1[i])});
                    ref_rd.push_back(r0[c]), ref_rd.push_back(r1[c]);
                    got_rd.push_back(g_o0[i]), got_rd.push_back(g_o1[i]);
                    bf_diff += g_b0[i] != bf16_rn(g_o0[i]);
                }
            }
            const double cs = cosine_sim(ref_rd.data(), got_rd.data(), ref_rd.size());
            const size_t mx_diff = byte_diffs(g_mx.data(), g_mx_ref.data(), g_mx.size());
            expect(max_st < 2e-5 && max_rd < 5e-4 && cs >= 0.9999999 && bf_diff == 0 && mx_diff == 0,
                   "stream_step_sp_pf %s R=%d W=%d (stream err=%.2e read err=%.2e cos=%.9f bf16 diffs=%zu mxfp8 diffs=%zu)",
                   mode == 0 ? "update" : "read-only", rows, W, max_st, max_rd, cs, bf_diff, mx_diff);
        }
    }
    CK(cudaStreamDestroy(st));
}

void test_sp_exchange() {
    using namespace sp_test;
    namespace mx = basalt::prefill::mxfp8;
    int ndev = 0, can01 = 0, can10 = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP test_sp_exchange: fewer than 2 CUDA devices\n");
        return;
    }
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) {
        std::printf("SKIP test_sp_exchange: P2P not available between GPU 0 and GPU 1\n");
        return;
    }
    constexpr int W = 3072, kMaxRows = 14856;
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;
    bk::TpSync sync[2];
    std::string err;
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, (int64_t) kMaxRows * W, bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::printf("tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    cudaStream_t st[2] = {};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    }
    Rng rng{0xa11ce5eedbeef001ull};
    const Gates gt = make_gates(rng, W);
    for (int rows : {300, 512, 4096, kMaxRows}) {
        bk::TpSpPlan plan{};
        const bool ok_plan = bk::tp_sp_plan(sync[0], rows, W, 4096, plan);
        expect(ok_plan && plan.n0 + (rows - plan.n0) == rows && plan.slices >= 2, "tp_sp_plan R=%d (n0=%d slices=%d)",
               rows, plan.n0, plan.slices);
        if (!ok_plan) continue;
        const size_t n = (size_t) rows * W;
        size_t plane_bytes = 0;
        std::vector<size_t> poff(plan.slices);
        for (int s = 0; s < plan.slices; ++s) poff[s] = plane_bytes, plane_bytes += align256(mx::act_bytes(plan.nr[s], W));
        std::vector<float> h_st(n * m5::kStreams), h_in[2], h_in2[2];
        for (float& v : h_st) v = rng.uni(-1.0f, 1.0f);
        for (int r = 0; r < 2; ++r) {
            h_in[r].resize(n), h_in2[r].resize(n);
            for (float& v : h_in[r]) v = rng.uni(-1.5f, 1.5f);
            for (float& v : h_in2[r]) v = rng.uni(-0.75f, 0.75f);
        }
        struct Rank {
            std::unique_ptr<DBuf<float>> streams, full, in, in2, out, out2, gates[6];
            std::unique_ptr<DBuf<uint8_t>> plane, plane2, chk;
        } rk[2];
        for (int r = 0; r < 2; ++r) {
            Rank& k = rk[r];
            const int own = plan.own_rows(r);
            k.streams = std::make_unique<DBuf<float>>(r, (size_t) own * m5::kStreams * W);
            k.full = std::make_unique<DBuf<float>>(r, n * m5::kStreams);
            k.in = std::make_unique<DBuf<float>>(r, n), k.in2 = std::make_unique<DBuf<float>>(r, n);
            k.out = std::make_unique<DBuf<float>>(r, n), k.out2 = std::make_unique<DBuf<float>>(r, n);
            k.plane = std::make_unique<DBuf<uint8_t>>(r, plane_bytes);
            k.plane2 = std::make_unique<DBuf<uint8_t>>(r, plane_bytes);
            k.chk = std::make_unique<DBuf<uint8_t>>(r, plane_bytes);
            const std::vector<float>* gv[6] = {&gt.write, &gt.retain, &gt.logit0, &gt.logit1, &gt.norm0, &gt.norm1};
            for (int j = 0; j < 6; ++j) {
                k.gates[j] = std::make_unique<DBuf<float>>(r, gv[j]->size());
                k.gates[j]->up(*gv[j]);
            }
            k.in->up(h_in[r]), k.in2->up(h_in2[r]);
            std::vector<float> own_st(h_st.begin() + (size_t) plan.row0(r) * m5::kStreams * W,
                                      h_st.begin() + (size_t) (plan.row0(r) + own) * m5::kStreams * W);
            k.streams->up(own_st);
            k.full->up(h_st);
        }
        auto run_rank = [&](int r) {
            CK(cudaSetDevice(r));
            Rank& k = rk[r];
            Rank& q = rk[1 - r];
            const bk::TpSync& sy = sync[r];
            auto exchange = [&](const float* in, const float* in2, DBuf<uint8_t>& pl, DBuf<uint8_t>& pl_q,
                                DBuf<float>& out, DBuf<float>& out_q) {
                const bk::TpSp op = bk::tp_sp_begin(plan, in, in2, sy, st[r]);
                for (int s = plan.own_lo(r); s < plan.own_hi(r); ++s) {
                    const int r0 = plan.r0[s], sn = plan.nr[s];
                    const uint8_t *qc = nullptr, *qs = nullptr;
                    bk::tp_sp_peer_partial(op, s, sy, st[r], qc, qs);
                    m5::PfStreamRead rd[1];
                    rd[0] = {{k.gates[2]->p, k.gates[4]->p, out.p + (size_t) r0 * W, nullptr, nullptr},
                             pl.p + poff[s]};
                    m5::stream_step_sp_pf(k.streams->p + (size_t) (r0 - plan.row0(r)) * m5::kStreams * W,
                                          in ? in + (size_t) r0 * W : nullptr, in2 ? in2 + (size_t) r0 * W : nullptr,
                                          qc, qs, in ? k.gates[0]->p : nullptr, in ? k.gates[1]->p : nullptr,
                                          kMaxForget, rd, 1, kEps, sn, W, st[r]);
                    const bk::TpSpCopy cp[2] = {{pl_q.p + poff[s], pl.p + poff[s], mx::act_bytes(sn, W)},
                                                {out_q.p + (size_t) r0 * W, out.p + (size_t) r0 * W, (size_t) sn * W * 4}};
                    bk::tp_sp_push(op, s, cp, 2, sy, st[r]);
                }
                bk::tp_sp_end(op, sy, st[r]);
            };
            exchange(k.in->p, k.in2->p, *k.plane, *q.plane, *k.out, *q.out);
            // The old two-rounding sliced FP8 all-reduce on replicated streams, interleaved on the same sync.
            bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(k.in->p, rows, W, sy, st[r], nullptr, k.in2->p);
            for (int s = 0; s < sl.slices; ++s) {
                int r0 = 0, sn = 0;
                bk::tp_sliced_fp8_rows(sl, s, r0, sn);
                const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                bk::tp_sliced_slice_fp8(sl, s, sy, st[r], lc, ls, hc, hs);
                m5::stream_step_fp8_halves_pf(k.full->p + (size_t) r0 * m5::kStreams * W, lc, ls, hc, hs,
                                              k.gates[0]->p, k.gates[1]->p, kMaxForget, nullptr, 0, kEps, sn, W, st[r]);
            }
            bk::tp_sliced_end_fp8(sl, sy, st[r]);
            exchange(nullptr, nullptr, *k.plane2, *q.plane2, *k.out2, *q.out2);
            for (int s = 0; s < plan.slices; ++s)
                mx::quantize_tokens(k.out->p + (size_t) plan.r0[s] * W, plan.nr[s], W, W, k.chk->p + poff[s], st[r]);
            CK(cudaStreamSynchronize(st[r]));
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        const auto p0 = rk[0].plane->down(), p1 = rk[1].plane->down(), c0 = rk[0].chk->down();
        const auto q0 = rk[0].plane2->down(), q1 = rk[1].plane2->down();
        const auto o0 = rk[0].out->down(), o1 = rk[1].out->down(), u0 = rk[0].out2->down(), u1 = rk[1].out2->down();
        const size_t d_plane = byte_diffs(p0.data(), p1.data(), p0.size()), d_chk = byte_diffs(p0.data(), c0.data(), p0.size());
        const size_t d_plane2 = byte_diffs(q0.data(), q1.data(), q0.size());
        const size_t d_out = byte_diffs(o0.data(), o1.data(), o0.size() * 4), d_out2 = byte_diffs(u0.data(), u1.data(), u0.size() * 4);
        // Residual accuracy vs FP64 (u = both ranks' full partials), SP (one rounding) vs the FP8 all-reduce (two).
        std::vector<float> sp_st(n * m5::kStreams);
        for (int r = 0; r < 2; ++r) {
            const auto v = rk[r].streams->down();
            std::copy(v.begin(), v.end(), sp_st.begin() + (size_t) plan.row0(r) * m5::kStreams * W);
        }
        const auto old_st = rk[0].full->down();
        double e_sp = 0.0, e_old = 0.0, max_rd = 0.0;
        std::vector<double> u(W), s_new((size_t) m5::kStreams * W), rd0(W), ref_v, sp_v, old_v;
        std::vector<int> samples;
        for (int row = 0; row < rows; row += std::max(1, rows / 64)) samples.push_back(row);
        samples.push_back(rows - 1);
        for (int row : samples) {
            for (int c = 0; c < W; ++c) {
                const size_t i = (size_t) row * W + c;
                u[c] = (double) h_in[0][i] + h_in2[0][i] + h_in[1][i] + h_in2[1][i];
            }
            ref_row(gt, kMaxForget, kEps, W, h_st.data() + (size_t) row * m5::kStreams * W, u.data(), s_new.data(),
                    rd0.data(), nullptr);
            for (size_t j = 0; j < s_new.size(); ++j) {
                const size_t at = (size_t) row * m5::kStreams * W + j;
                e_sp = std::max(e_sp, std::fabs(s_new[j] - sp_st[at]));
                e_old = std::max(e_old, std::fabs(s_new[j] - old_st[at]));
                ref_v.push_back(s_new[j]), sp_v.push_back(sp_st[at]), old_v.push_back(old_st[at]);
            }
            for (int c = 0; c < W; ++c) max_rd = std::max(max_rd, std::fabs(rd0[c] - o0[(size_t) row * W + c]));
        }
        const double cos_sp = cosine_sim(ref_v.data(), sp_v.data(), ref_v.size());
        const double cos_old = cosine_sim(ref_v.data(), old_v.data(), ref_v.size());
        expect(d_plane == 0 && d_chk == 0 && d_out == 0 && d_plane2 == 0 && d_out2 == 0,
               "tp_sp exchange R=%d n0=%d slices=%d gather bit-identical (plane/quantize/out/read-only: %zu/%zu/%zu/%zu/%zu)",
               rows, plan.n0, plan.slices, d_plane, d_chk, d_out, d_plane2, d_out2);
        expect(e_sp < e_old && cos_sp >= cos_old && cos_sp >= 0.99999 && max_rd < 0.05,
               "tp_sp residual R=%d one rounding beats two: max err %.3e vs %.3e, cos %.9f vs %.9f (read err %.2e)",
               rows, e_sp, e_old, cos_sp, cos_old, max_rd);
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamDestroy(st[r]));
    }
    bk::tp_sync_free(sync);
}

void test_sp_lat_planes() {
    using namespace sp_test;
    namespace mx = basalt::prefill::mxfp8;
    constexpr int LT = 1024, NR = 1500;
    const int r0s[] = {0, 256, 700, NR};
    Rng rng{0x5a5a5a5a12345678ull};
    std::vector<float> h_lat((size_t) NR * LT);
    for (float& v : h_lat) v = rng.uni(-6.f, 6.f) * (rng.next() % 7 == 0 ? 40.f : 1.f);
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    DBuf<float> d_lat(0, h_lat.size());
    d_lat.up(h_lat);
    const size_t bytes = mx::act_bytes(NR, LT);
    DBuf<uint8_t> whole(0, bytes), placed(0, bytes), scr(0, bytes);
    mx::quantize_tokens(d_lat.p, NR, LT, LT, whole.p, st);
    for (int s = 0; s + 1 < (int) (sizeof(r0s) / sizeof(r0s[0])); ++s) {
        const int r0 = r0s[s], sn = r0s[s + 1] - r0s[s];
        mx::quantize_tokens(d_lat.p + (size_t) r0 * LT, sn, LT, LT, scr.p, st);
        const size_t s_off = mxfp8_scale_off(NR, LT) + (size_t) r0 * (LT / 32);
        CK(cudaMemcpyAsync(placed.p + (size_t) r0 * LT, scr.p, (size_t) sn * LT, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(placed.p + s_off, scr.p + mxfp8_scale_off(sn, LT), (size_t) sn * (LT / 32),
                           cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    const auto a = whole.down(), b = placed.down();
    const size_t used = mxfp8_scale_off(NR, LT) + (size_t) NR * (LT / 32);
    expect(byte_diffs(a.data(), b.data(), used) == 0 && used <= bytes,
           "sp latent planes MXFP8: %d rows in 3 slices placed byte-equal to one quantize (%zu bytes)", NR, used);
    CK(cudaStreamDestroy(st));
}

void test_sp_multipass() {
    using namespace sp_test;
    namespace mx = basalt::prefill::mxfp8;
    test_sp_lat_planes();   // Test 10 (main lives in prefill_tp2_ops_test.cpp)
    int ndev = 0, can01 = 0, can10 = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP test_sp_multipass: fewer than 2 CUDA devices\n");
        return;
    }
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) {
        std::printf("SKIP test_sp_multipass: P2P not available between GPU 0 and GPU 1\n");
        return;
    }
    constexpr int W = 3072, kMaxRows = 4096;
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;
    bk::TpSync sync[2];
    std::string err;
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, (int64_t) kMaxRows * W, bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::printf("tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    cudaStream_t st[2] = {};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    }
    Rng rng{0x77a55e5d0c0ffee1ull};
    const Gates gt = make_gates(rng, W);
    const int cases[2][2] = {{kMaxRows, kMaxRows}, {kMaxRows, 1000}};
    for (const auto& cs : cases) {
        const int ra = cs[0], rb = cs[1];
        bk::TpSpPlan pa{}, pb{};
        const bool ok = bk::tp_sp_plan(sync[0], ra, W, 4096, pa) && bk::tp_sp_plan(sync[0], rb, W, 4096, pb);
        expect(ok, "tp_sp_plan multipass A=%d B=%d", ra, rb);
        if (!ok) continue;
        const bool same = ra == rb;
        auto plane_layout = [&](const bk::TpSpPlan& pl, std::vector<size_t>& off) {
            size_t b = 0;
            off.assign((size_t) pl.slices, 0);
            for (int s = 0; s < pl.slices; ++s) off[(size_t) s] = b, b += align256(mx::act_bytes(pl.nr[s], W));
            return b;
        };
        std::vector<size_t> poff;
        const size_t plane_bytes = plane_layout(pb, poff);
        const size_t na = (size_t) ra * W, nb = (size_t) rb * W;
        std::vector<float> h_a(na * m5::kStreams), h_b(nb * m5::kStreams), h_in[2], h_in2[2];
        for (float& v : h_a) v = rng.uni(-1.0f, 1.0f);
        for (float& v : h_b) v = rng.uni(-1.0f, 1.0f);
        for (int r = 0; r < 2; ++r) {
            h_in[r].resize(na), h_in2[r].resize(na);
            for (float& v : h_in[r]) v = rng.uni(-1.5f, 1.5f);
            for (float& v : h_in2[r]) v = rng.uni(-0.75f, 0.75f);
        }
        struct Rank {
            std::unique_ptr<DBuf<float>> a, b, a_ref, b_ref, in, in2, in_ref, in2_ref, out, out_ref, gates[6];
            std::unique_ptr<DBuf<uint8_t>> plane, plane_ref;
        } rk[2];
        auto own_rows = [](const std::vector<float>& full, const bk::TpSpPlan& pl, int r) {
            const size_t per = (size_t) m5::kStreams * W;
            return std::vector<float>(full.begin() + (size_t) pl.row0(r) * per,
                                      full.begin() + (size_t) (pl.row0(r) + pl.own_rows(r)) * per);
        };
        for (int r = 0; r < 2; ++r) {
            Rank& k = rk[r];
            const size_t sa = (size_t) pa.own_rows(r) * m5::kStreams * W, sb = (size_t) pb.own_rows(r) * m5::kStreams * W;
            k.a = std::make_unique<DBuf<float>>(r, sa), k.a_ref = std::make_unique<DBuf<float>>(r, sa);
            k.b = std::make_unique<DBuf<float>>(r, sb), k.b_ref = std::make_unique<DBuf<float>>(r, sb);
            k.in = std::make_unique<DBuf<float>>(r, na), k.in2 = std::make_unique<DBuf<float>>(r, na);
            k.in_ref = std::make_unique<DBuf<float>>(r, na), k.in2_ref = std::make_unique<DBuf<float>>(r, na);
            k.out = std::make_unique<DBuf<float>>(r, nb), k.out_ref = std::make_unique<DBuf<float>>(r, nb);
            k.plane = std::make_unique<DBuf<uint8_t>>(r, plane_bytes);
            k.plane_ref = std::make_unique<DBuf<uint8_t>>(r, plane_bytes);
            const std::vector<float>* gv[6] = {&gt.write, &gt.retain, &gt.logit0, &gt.logit1, &gt.norm0, &gt.norm1};
            for (int j = 0; j < 6; ++j) {
                k.gates[j] = std::make_unique<DBuf<float>>(r, gv[j]->size());
                k.gates[j]->up(*gv[j]);
            }
            k.a->up(own_rows(h_a, pa, r)), k.a_ref->up(own_rows(h_a, pa, r));
            k.b->up(own_rows(h_b, pb, r)), k.b_ref->up(own_rows(h_b, pb, r));
            k.in->up(h_in[r]), k.in2->up(h_in2[r]), k.in_ref->up(h_in[r]), k.in2_ref->up(h_in2[r]);
        }
        auto run_rank = [&](int r) {
            CK(cudaSetDevice(r));
            Rank& k = rk[r];
            Rank& q = rk[1 - r];
            const bk::TpSync& sy = sync[r];
            const size_t per = (size_t) m5::kStreams * W;
            // One exchange on plan `pl`: `in` steps `wr` (write only) and, with `rd_st`, each own slice reads `rd_st`
            // (same plan) into the plane and rows it gathers; `after` runs once every push is queued.
            auto exchange = [&](const bk::TpSpPlan& pl, const float* in, const float* in2, float* wr, float* rd_st,
                                DBuf<uint8_t>* plane, DBuf<uint8_t>* plane_q, DBuf<float>* out, DBuf<float>* out_q,
                                const std::function<void()>& after) {
                const bk::TpSp op = bk::tp_sp_begin(pl, in, in2, sy, st[r]);
                for (int s = pl.own_lo(r); s < pl.own_hi(r); ++s) {
                    const int r0 = pl.r0[s], sn = pl.nr[s];
                    const size_t so = (size_t) (r0 - pl.row0(r)) * per;
                    const uint8_t *qc = nullptr, *qs = nullptr;
                    bk::tp_sp_peer_partial(op, s, sy, st[r], qc, qs);
                    if (in)
                        m5::stream_step_sp_pf(wr + so, in + (size_t) r0 * W, in2 + (size_t) r0 * W, qc, qs,
                                              k.gates[0]->p, k.gates[1]->p, kMaxForget, nullptr, 0, kEps, sn, W, st[r]);
                    int n_cp = 0;
                    bk::TpSpCopy cp[2];
                    if (rd_st) {
                        m5::PfStreamRead rd[1];
                        rd[0] = {{k.gates[2]->p, k.gates[4]->p, out->p + (size_t) r0 * W, nullptr, nullptr},
                                 plane->p + poff[(size_t) s]};
                        m5::stream_step_sp_pf(rd_st + so, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                              kMaxForget, rd, 1, kEps, sn, W, st[r]);
                        cp[n_cp++] = {plane_q->p + poff[(size_t) s], plane->p + poff[(size_t) s], mx::act_bytes(sn, W)};
                        cp[n_cp++] = {out_q->p + (size_t) r0 * W, out->p + (size_t) r0 * W, (size_t) sn * W * 4};
                    }
                    bk::tp_sp_push(op, s, cp, n_cp, sy, st[r]);
                }
                if (after) after();
                bk::tp_sp_end(op, sy, st[r]);
            };
            // Overwrite this rank's own rows of `in` / `in2` once the pushes are queued (the after-push products).
            auto clobber = [&] {
                const size_t o = (size_t) pa.row0(r) * W * 4, b = (size_t) pa.own_rows(r) * W * 4;
                CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(k.in->p) + o, 0x7f, b, st[r]));
                CK(cudaMemsetAsync(reinterpret_cast<uint8_t*>(k.in2->p) + o, 0xff, b, st[r]));
            };
            if (same) {
                exchange(pa, k.in->p, k.in2->p, k.a->p, k.b->p, k.plane.get(), q.plane.get(), k.out.get(), q.out.get(),
                         clobber);
            } else {
                exchange(pa, k.in->p, k.in2->p, k.a->p, nullptr, nullptr, nullptr, nullptr, nullptr, clobber);
                exchange(pb, nullptr, nullptr, nullptr, k.b->p, k.plane.get(), q.plane.get(), k.out.get(), q.out.get(),
                         nullptr);
            }
            // Reference: the fused single-chunk form (write on A), then a gather-only exchange reading B.
            exchange(pa, k.in_ref->p, k.in2_ref->p, k.a_ref->p, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            exchange(pb, nullptr, nullptr, nullptr, k.b_ref->p, k.plane_ref.get(), q.plane_ref.get(), k.out_ref.get(),
                     q.out_ref.get(), nullptr);
            CK(cudaStreamSynchronize(st[r]));
        };
        std::thread t0(run_rank, 0), t1(run_rank, 1);
        t0.join();
        t1.join();
        size_t d_a = 0, d_b = 0, d_pl = 0, d_out = 0, d_x = 0;
        for (int r = 0; r < 2; ++r) {
            const auto a = rk[r].a->down(), a_ref = rk[r].a_ref->down(), b = rk[r].b->down(), b_ref = rk[r].b_ref->down();
            const auto pl = rk[r].plane->down(), pl_ref = rk[r].plane_ref->down();
            const auto o = rk[r].out->down(), o_ref = rk[r].out_ref->down();
            d_a += byte_diffs(a.data(), a_ref.data(), a.size() * 4);
            d_b += byte_diffs(b.data(), b_ref.data(), b.size() * 4);
            d_pl += byte_diffs(pl.data(), pl_ref.data(), pl.size());
            d_out += byte_diffs(o.data(), o_ref.data(), o.size() * 4);
        }
        const auto p0 = rk[0].plane->down(), p1 = rk[1].plane->down();
        const auto o0 = rk[0].out->down(), o1 = rk[1].out->down();
        d_x = byte_diffs(p0.data(), p1.data(), p0.size()) + byte_diffs(o0.data(), o1.data(), o0.size() * 4);
        // The write really happened: A moved off its initial own rows.
        const auto a0 = rk[0].a->down();
        const auto a0_init = own_rows(h_a, pa, 0);
        const size_t moved = byte_diffs(a0.data(), a0_init.data(), a0.size() * 4);
        expect(d_a == 0 && d_b == 0 && d_pl == 0 && d_out == 0 && d_x == 0 && moved > 0,
               "tp_sp multipass A=%d B=%d (%s): write-only + read of the other chunk bit-identical "
               "(A/B/plane/rows/ranks diffs %zu/%zu/%zu/%zu/%zu, A moved %zu B)",
               ra, rb, same ? "one exchange" : "write then gather", d_a, d_b, d_pl, d_out, d_x, moved);
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamDestroy(st[r]));
    }
    bk::tp_sync_free(sync);
}

void test_idx_prepare_pack_unpack() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));
    Rng rng{0x1d4ea57bull};
    constexpr int kR = 517, kH = 4, kLd = 144, kCap = 1024;
    const float eps = 1e-5f, hs = 1.0f / (std::sqrt((float) m5::kIdxDim) * std::sqrt((float) kH));
    std::vector<float> hq((size_t) kR * kH * m5::kIdxDim), hkw((size_t) kR * kLd), hkn(m5::kIdxDim), hkb(m5::kIdxDim);
    for (float& v : hq) v = rng.uni(-3.f, 3.f);
    for (float& v : hkw) v = rng.uni(-2.f, 2.f);
    for (float& v : hkn) v = rng.uni(0.5f, 1.5f);
    for (float& v : hkb) v = rng.uni(-0.2f, 0.2f);
    std::vector<int32_t> hpos(kR);
    for (int i = 0; i < kR; ++i) hpos[i] = (i * 7 + 13) % kCap;
    DBuf<float> dq(0, hq.size()), dkw(0, hkw.size()), dkn(0, hkn.size()), dkb(0, hkb.size());
    DBuf<float> dqf_r(0, hq.size()), dqf_g(0, hq.size()), dqw_r(0, (size_t) kR * kH), dqw_g(0, (size_t) kR * kH);
    DBuf<int32_t> dpos(0, kR);
    DBuf<uint8_t> dpk(0, (size_t) kR * (size_t) m5::kSpIdxPackBytes);
    dq.up(hq); dkw.up(hkw); dkn.up(hkn); dkb.up(hkb); dpos.up(hpos);
    for (int64_t cs : {(int64_t) 0, (int64_t) 192}) {
        const int64_t stride = cs ? cs : (int64_t) m5::kIdxRowBytes;
        DBuf<uint8_t> didx_r(0, (size_t) kCap * (size_t) stride), didx_g(0, (size_t) kCap * (size_t) stride);
        m5::SdsaCache sc_r{nullptr, didx_r.p, m5::KvFmt::Int8, cs}, sc_g{nullptr, didx_g.p, m5::KvFmt::Int8, cs};
        m5::idx_prepare(dq.p, dkw.p, kLd, dkn.p, dkb.p, eps, dpos.p, kR, kH, hs, sc_r, dqf_r.p, dqw_r.p, st);
        m5::idx_prepare_pack(dq.p, dkw.p, kLd, dkn.p, dkb.p, eps, kR, kH, hs, dpk.p, st);
        m5::idx_prepare_unpack(dpk.p, dpos.p, kR, kH, sc_g, dqf_g.p, dqw_g.p, st);
        CK(cudaStreamSynchronize(st));
        const auto ir = didx_r.down(), ig = didx_g.down();
        const auto qr = dqf_r.down(), qg = dqf_g.down();
        const auto wr = dqw_r.down(), wg = dqw_g.down();
        const size_t di = byte_diffs(ir.data(), ig.data(), ir.size());
        const size_t dq_d = byte_diffs(qr.data(), qg.data(), qr.size() * 4);
        const size_t dw_d = byte_diffs(wr.data(), wg.data(), wr.size() * 4);
        expect(di == 0 && dq_d == 0 && dw_d == 0,
               "idx_prepare_pack+unpack bit-exact vs idx_prepare (cs=%lld diffs=%zu/%zu/%zu)",
               (long long) cs, di, dq_d, dw_d);
    }
    CK(cudaStreamDestroy(st));
}

void test_sp_deferred_for(int R) {
    using namespace sp_test;
    namespace mx = basalt::prefill::mxfp8;
    constexpr int W = 3072;
    constexpr float kEps = 1e-5f, kMaxForget = 0.25f;
    bk::TpSync sync[2];
    std::string err;
    const int64_t sl_cap = m5::tp_sp_sync_elems(R, W);
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, sl_cap, bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::printf("tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    const int sl_rows = (int) std::min<int64_t>(R, std::max<int64_t>(2048, (((int64_t) R + 1) / 2 + 127) / 128 * 128 / 4));
    bk::TpSpPlan pl;
    const bool pl_ok = bk::tp_sp_plan(sync[0], R, W, sl_rows, pl);
    expect(pl_ok && pl.slices >= (R >= 8192 ? 4 : 2),
           "tp_sp_deferred R=%d: plan built (%d slices, sl_elems=%lld)", R, pl.slices, (long long) sl_cap);
    cudaStream_t st[2]{};
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
    }
    Rng rng{0xdefe77edull ^ (uint64_t) R};
    const Gates gt = make_gates(rng, W);
    const size_t full_elems = (size_t) R * W;
    std::vector<float> h_st((size_t) R * m5::kStreams * W), h_in[2];
    for (float& v : h_st) v = rng.uni(-1.f, 1.f);
    for (int r = 0; r < 2; ++r) {
        h_in[r].resize(full_elems);
        for (float& v : h_in[r]) v = rng.uni(-0.8f, 0.8f);
    }
    size_t pl_bytes = 0;
    std::vector<size_t> poff((size_t) pl.slices);
    for (int s = 0; s < pl.slices; ++s) {
        poff[(size_t) s] = pl_bytes;
        pl_bytes += (mx::act_bytes(pl.nr[s], W) + 255u) & ~(size_t) 255u;
    }
    struct Rank {
        std::unique_ptr<DBuf<float>> s_def, s_ref, in_def, in_ref, out_def[2], out_ref[2], g[6];
        std::unique_ptr<DBuf<uint8_t>> p_def[2], p_ref[2];
    } rk[2];
    const size_t per = (size_t) m5::kStreams * W;
    for (int r = 0; r < 2; ++r) {
        Rank& k = rk[r];
        const size_t own_s = (size_t) pl.own_rows(r) * per;
        k.s_def = std::make_unique<DBuf<float>>(r, own_s), k.s_ref = std::make_unique<DBuf<float>>(r, own_s);
        k.in_def = std::make_unique<DBuf<float>>(r, full_elems), k.in_ref = std::make_unique<DBuf<float>>(r, full_elems);
        for (int b = 0; b < 2; ++b) {
            k.out_def[b] = std::make_unique<DBuf<float>>(r, full_elems);
            k.out_ref[b] = std::make_unique<DBuf<float>>(r, full_elems);
            k.p_def[b] = std::make_unique<DBuf<uint8_t>>(r, pl_bytes);
            k.p_ref[b] = std::make_unique<DBuf<uint8_t>>(r, pl_bytes);
        }
        const std::vector<float>* gv[6] = {&gt.write, &gt.retain, &gt.logit0, &gt.logit1, &gt.norm0, &gt.norm1};
        for (int j = 0; j < 6; ++j) {
            k.g[j] = std::make_unique<DBuf<float>>(r, gv[j]->size());
            k.g[j]->up(*gv[j]);
        }
        std::vector<float> own(h_st.begin() + (size_t) pl.row0(r) * per,
                               h_st.begin() + (size_t) (pl.row0(r) + pl.own_rows(r)) * per);
        k.s_def->up(own), k.s_ref->up(own);
        k.in_def->up(h_in[r]), k.in_ref->up(h_in[r]);
    }
    auto run_rank = [&](int r) {
        CK(cudaSetDevice(r));
        Rank& k = rk[r];
        Rank& q = rk[1 - r];
        const bk::TpSync& sy = sync[r];
        const int peer = 1 - r;
        auto run_chain = [&](bool defer, DBuf<float>* sr, DBuf<float>* inb,
                             std::unique_ptr<DBuf<float>> (&outb)[2], std::unique_ptr<DBuf<float>> (&outq)[2],
                             std::unique_ptr<DBuf<uint8_t>> (&plb)[2], std::unique_ptr<DBuf<uint8_t>> (&plq)[2]) {
            int cur = 0;
            bk::TpSp prev{};
            bool has_prev = false;
            auto slice_of = [&](int r0) {
                for (int s = 0; s < pl.slices; ++s)
                    if (pl.r0[s] == r0) return s;
                return 0;
            };
            // 3 chained exchanges alternating [0]/[1]: E0->E1 tests direct deferred chain (tp_sp_wait_slice inside
            // E1's produce + tp_sp_finish_own(false)); E1->E2 tests buffer wrap back to [0] + final non-exchange flush.
            for (int step = 0; step < 3; ++step) {
                auto produce = [&](int r0, int sn) {
                    if (step == 0) return;
                    const int s = slice_of(r0);
                    if (has_prev && pl.owner(s) == peer) bk::tp_sp_wait_slice(prev, s, sy, st[r]);
                    CK(cudaMemcpyAsync(inb->p + (size_t) r0 * W, outb[cur]->p + (size_t) r0 * W, (size_t) sn * W * 4,
                                       cudaMemcpyDeviceToDevice, st[r]));
                };
                const bk::TpSp op = bk::tp_sp_begin(pl, inb->p, nullptr, sy, st[r], produce);
                if (has_prev) {
                    bk::tp_sp_finish_own(prev, sy, st[r], false);
                    has_prev = false;
                }
                for (int s = pl.own_lo(r); s < pl.own_hi(r); ++s) {
                    const int r0 = pl.r0[s], sn = pl.nr[s];
                    const size_t so = (size_t) (r0 - pl.row0(r)) * per;
                    const uint8_t *qc = nullptr, *qs = nullptr;
                    bk::tp_sp_peer_partial(op, s, sy, st[r], qc, qs);
                    m5::PfStreamRead rd[1];
                    rd[0] = {{k.g[2]->p, k.g[4]->p, outb[cur ^ 1]->p + (size_t) r0 * W, nullptr, nullptr},
                             plb[cur ^ 1]->p + poff[(size_t) s]};
                    m5::stream_step_sp_pf(sr->p + so, inb->p + (size_t) r0 * W, nullptr, qc, qs, k.g[0]->p, k.g[1]->p,
                                          kMaxForget, rd, 1, kEps, sn, W, st[r]);
                    bk::TpSpCopy cp[2] = {
                        {plq[cur ^ 1]->p + poff[(size_t) s], plb[cur ^ 1]->p + poff[(size_t) s], mx::act_bytes(sn, W)},
                        {outq[cur ^ 1]->p + (size_t) r0 * W, outb[cur ^ 1]->p + (size_t) r0 * W, (size_t) sn * W * 4},
                    };
                    bk::tp_sp_push(op, s, cp, 2, sy, st[r]);
                }
                if (defer) {
                    expect(bk::tp_sp_defer_end(op, sy), "tp_sp_defer_end R=%d step=%d", R, step);
                    prev = op;
                    has_prev = true;
                } else {
                    bk::tp_sp_end(op, sy, st[r]);
                }
                cur ^= 1;
            }
            if (has_prev) {
                for (int s = pl.own_lo(peer); s < pl.own_hi(peer); ++s) bk::tp_sp_wait_slice(prev, s, sy, st[r]);
                bk::tp_sp_finish_own(prev, sy, st[r], true);
            }
        };
        run_chain(true, k.s_def.get(), k.in_def.get(), k.out_def, q.out_def, k.p_def, q.p_def);
        run_chain(false, k.s_ref.get(), k.in_ref.get(), k.out_ref, q.out_ref, k.p_ref, q.p_ref);
        CK(cudaStreamSynchronize(st[r]));
    };
    std::thread t0(run_rank, 0), t1(run_rank, 1);
    t0.join();
    t1.join();
    size_t ds = 0, dp = 0, do_d = 0, dx = 0;
    for (int r = 0; r < 2; ++r) {
        const auto sd = rk[r].s_def->down(), sr = rk[r].s_ref->down();
        ds += byte_diffs(sd.data(), sr.data(), sd.size() * 4);
        for (int b = 0; b < 2; ++b) {
            const auto od = rk[r].out_def[b]->down(), orf = rk[r].out_ref[b]->down();
            const auto pd = rk[r].p_def[b]->down(), pr = rk[r].p_ref[b]->down();
            do_d += byte_diffs(od.data(), orf.data(), od.size() * 4);
            dp += byte_diffs(pd.data(), pr.data(), pd.size());
        }
    }
    const auto o0 = rk[0].out_def[1]->down(), o1 = rk[1].out_def[1]->down();
    const auto p0 = rk[0].p_def[1]->down(), p1 = rk[1].p_def[1]->down();
    dx = byte_diffs(o0.data(), o1.data(), o0.size() * 4) + byte_diffs(p0.data(), p1.data(), p0.size());
    expect(ds == 0 && dp == 0 && do_d == 0 && dx == 0,
           "tp_sp_defer_end R=%d 3-step chained bit-exact vs tp_sp_end (streams/planes/out/ranks diffs %zu/%zu/%zu/%zu)",
           R, ds, dp, do_d, dx);
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamDestroy(st[r]));
    }
    bk::tp_sync_free(sync);
}

void test_sp_deferred() {
    int ndev = 0, can01 = 0, can10 = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) return;
    CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (!can01 || !can10) return;
    constexpr int W = 3072;
    bk::TpSync sync[2];
    std::string err;
    if (!bk::tp_sync_alloc(sync, 0, 1, 0, m5::tp_sp_sync_elems(16384, W), bk::TpLink::P2P, err, /*sliced_f32=*/true)) {
        std::printf("tp_sync_alloc: %s\n", err.c_str());
        std::exit(1);
    }
    for (const int sz_r : {512, 576, 640, 768, 832, 1024, 16384}) {
        bk::TpSync sy = sync[0];
        sy.sl_elems = m5::tp_sp_sync_elems(sz_r, W);
        const int sl_rows = (int) std::min<int64_t>(sz_r, std::max<int64_t>(2048, (((int64_t) sz_r + 1) / 2 + 127) / 128 * 128 / 4));
        bk::TpSpPlan pl;
        expect(bk::tp_sp_plan(sy, sz_r, W, sl_rows, pl),
               "tp_sp_plan fits tp_sp_sync_elems at R=%d (sl_elems=%lld)", sz_r, (long long) sy.sl_elems);
    }
    bk::tp_sync_free(sync);
    test_sp_deferred_for(640);
    test_sp_deferred_for(12288);
}

void test_add_expert_counts() {
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    cudaEvent_t ready = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    // Explicit edge from default-stream DBuf init/up copies to the nonblocking test stream.
    auto sync_default = [&] {
        CK(cudaEventRecord(ready, nullptr));
        CK(cudaStreamWaitEvent(st, ready, 0));
    };
    constexpr int K = 10;
    Rng rng{0xc0a57ull};
    for (const int NE : {512, 300}) {
        const int R = 4096, P = R * K;
        std::vector<int32_t> ids((size_t) P), want((size_t) NE + 1, 0);
        for (int32_t& e : ids) {
            e = rng.next() % 3 == 0 ? -1 : (int32_t) std::min(rng.next() % (uint64_t) NE, rng.next() % (uint64_t) NE);
            if (e >= 0) ++want[(size_t) e];
        }
        DBuf<int32_t> d_ids(0, P), bounds(0, NE + 1), tok(0, P), dst(0, P);
        DBuf<uint8_t> scr(0, bk::moe_sort_scratch(P, NE));
        d_ids.up(ids);
        sync_default();
        for (const int step : {R, 1337, 1}) {
            const int rows = step == 1 ? 64 : R;
            std::vector<int32_t> ref = want;
            if (rows < R) {
                std::fill(ref.begin(), ref.begin() + NE, 0);
                for (int i = 0; i < rows * K; ++i)
                    if (ids[(size_t) i] >= 0) ++ref[(size_t) ids[(size_t) i]];
            }
            for (const int fill : {0x5a, 0xff}) {
                int32_t left;   // what every count holds before the clear
                std::memset(&left, fill, sizeof(left));
                for (const bool clear : {true, false}) {
                    DBuf<int32_t> counts(0, NE + 1);
                    sync_default();
                    CK(cudaMemsetAsync(counts.p, fill, counts.n * sizeof(int32_t), st));
                    if (clear) expect(m5::clear_expert_counts(counts.p, NE, st), "clear_expert_counts NE=%d", NE);
                    for (int r = 0; r < rows; r += step) {
                        bk::moe_sort(d_ids.p + (size_t) r * K, std::min(step, rows - r), K, NE, scr.p, bounds.p, tok.p,
                                     dst.p, nullptr, st);
                        m5::add_expert_counts(bounds.p, NE, counts.p, st);
                    }
                    CK(cudaStreamSynchronize(st));
                    std::vector<int32_t> exp = ref;
                    for (int e = 0; !clear && e < NE; ++e) exp[(size_t) e] += left;
                    exp[(size_t) NE] = left;   // past the layer's counts
                    expect(counts.down() == exp, "add_expert_counts NE=%d rows=%d in chunks of %d over 0x%02x bytes, %s", NE,
                           rows, step, fill, clear ? "cleared: equal to the CPU count" : "not cleared: off by them");
                }
            }
        }
        DBuf<int32_t> counts(0, NE);
        sync_default();
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < 200; ++i) m5::add_expert_counts(bounds.p, NE, counts.p, st);
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        std::printf("BENCH add_expert_counts (NE=%d): %.2f us\n", NE, ms / 200 * 1000.f);
    }
    CK(cudaEventDestroy(ready));
    CK(cudaStreamDestroy(st));
}
