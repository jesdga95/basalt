// ---- 6. conversions -------------------------------------------------------------------------------------------------

uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void test_conversions() {
    CK(cudaSetDevice(0));
    const int rows = 16, ldx = 768, cols = 384;
    Rng g{3};
    std::vector<float> x((size_t) rows * ldx);
    for (size_t i = 0; i < x.size(); ++i) {
        switch (i % 7) {
            case 0: x[i] = g.uni(-1e6f, 1e6f); break;
            case 1: x[i] = g.uni(-1e-38f, 1e-38f); break;   // subnormal
            case 2: {   // exact ties: the low 16 bits 0x8000
                uint32_t u = (uint32_t) (g.next() & 0x7f7f0000u) | 0x8000u;
                std::memcpy(&x[i], &u, 4);
                break;
            }
            case 3: x[i] = (i & 8) ? INFINITY : -INFINITY; break;
            case 4: x[i] = 3.3895e38f; break;   // rounds past the largest bf16
            default: x[i] = g.uni(-3.f, 3.f);
        }
    }
    DBuf<float> dx(0, x.size());
    DBuf<uint16_t> dy(0, (size_t) rows * cols);
    dx.up(x);
    m5::f32_to_bf16_strided(dx.p, ldx, dy.p, rows, cols, nullptr);
    CK(cudaDeviceSynchronize());
    const std::vector<uint16_t> y = dy.down();
    size_t bad = 0;
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) bad += y[(size_t) r * cols + c] != bf16_rne(x[(size_t) r * ldx + c]);
    expect(bad == 0, "f32_to_bf16_strided (rows 16, ldx 768, cols 384): %zu of %d differ from round-to-nearest-even", bad,
           rows * cols);

    std::vector<uint16_t> all(65536);
    for (int i = 0; i < 65536; ++i) all[i] = (uint16_t) i;
    DBuf<uint16_t> db(0, all.size());
    DBuf<float> df(0, all.size());
    db.up(all);
    m5::bf16_to_f32_bulk(db.p, df.p, (int64_t) all.size(), nullptr);
    CK(cudaDeviceSynchronize());
    const std::vector<float> f = df.down();
    size_t bad2 = 0;
    for (int i = 0; i < 65536; ++i) {
        uint32_t u;
        std::memcpy(&u, &f[i], 4);
        bad2 += u != ((uint32_t) i << 16);
    }
    expect(bad2 == 0, "bf16_to_f32_bulk (all 65536 bf16 bit patterns): %zu differ", bad2);
}

void test_rms_norm_bf16_halves_kshard() {
    constexpr int rows = 8, W = 768, half = W / 2;
    constexpr float eps = 1e-5f;
    Rng rng{0x123456789abcdef0ull};
    std::vector<uint16_t> lo((size_t) rows * half), hi((size_t) rows * half);
    std::vector<float> nm(W);
    for (uint16_t& x : lo) x = bf16_rne(rng.uni(-2.f, 2.f));
    for (uint16_t& x : hi) x = bf16_rne(rng.uni(-2.f, 2.f));
    for (float& x : nm) x = rng.uni(0.5f, 1.5f);
    DBuf<uint16_t> dlo(0, lo.size()), dhi(0, hi.size()), do0(0, lo.size()), do1(0, lo.size());
    DBuf<float> dnm(0, nm.size());
    dlo.up(lo); dhi.up(hi); dnm.up(nm);
    m5::rms_norm_bf16_halves_kshard(dlo.p, dhi.p, dnm.p, rows, W, 0, eps, do0.p, nullptr);
    m5::rms_norm_bf16_halves_kshard(dlo.p, dhi.p, dnm.p, rows, W, 1, eps, do1.p, nullptr);
    CK(cudaDeviceSynchronize());
    const auto y0 = do0.down(), y1 = do1.down();
    double max_d = 0.0;
    for (int r = 0; r < rows; ++r) {
        double ss = 0.0;
        auto uf = [](uint16_t u) { float f; uint32_t v = (uint32_t) u << 16; std::memcpy(&f, &v, 4); return f; };
        for (int c = 0; c < W; ++c) {
            const double x = uf(c < half ? lo[(size_t) r * half + c] : hi[(size_t) r * half + (c - half)]);
            ss += x * x;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int c = 0; c < W; ++c) {
            const double x = uf(c < half ? lo[(size_t) r * half + c] : hi[(size_t) r * half + (c - half)]);
            const double ref = x * inv * nm[(size_t) c];
            const double got = uf(c < half ? y0[(size_t) r * half + c] : y1[(size_t) r * half + (c - half)]);
            max_d = std::max(max_d, std::abs(ref - got));
        }
    }
    expect(max_d <= 0.025, "rms_norm_bf16_halves_kshard (rows 8, W 768): max diff vs FP64 %.3e", max_d);
}

void test_broadcast_i32(Ranks& rk) {
    DBuf<int32_t> d[2] = {{0, 1}, {1, 1}};
    for (int32_t val : {0, 1, 42, 131072, 262143}) {
        d[0].up({val}); d[1].up({-999});
        rk.run([&](int r, cudaStream_t st) { m5::tp_broadcast_i32(d[r].p, rk.sync[r], st); });
        expect(d[1].down()[0] == val && rk.healthy(), "tp_broadcast_i32 %s val=%d: got=%d", rk.name(), val, d[1].down()[0]);
    }
}

#include "tp_ops_test_wire.inc"
#include "tp_ops_test_d3.inc"

// ---- 7. the vocab-sharded draft screen: mx_screen_top1_partial + tp_draft_screen_reduce vs one card's mx_screen_top1 --
// A 33,280-row MXFP8 head (3072 wide), rows 0..16639 on rank 0 and the rest on rank 1, with rows planted near three
// activations: exact copies across the ranks (a tie the lower row wins, its token the higher), copies with blocks zeroed
// (a pick of probability well below 1), a rank all masked.  Both ranks get the one card's id and prob, the same bits.
constexpr int kDK = 3072, kDRows = 33280, kDHalf = kDRows / 2, kDRowB = kDK / 128 * 132;

struct Draft {
    std::vector<uint8_t> head;
    std::vector<int32_t> maps[3];                  // 1: masked rows, a non-monotone tie; 2: rank 0 masked; 3: row 100 masked
    std::vector<std::vector<uint8_t>> xq;          // the cases' q8_1 activations (codes of exponent <= 7: no NaN)
    std::vector<int> map_of, ref_id;               // the case's map (1..3, 0: none); one card's pick and probability
    std::vector<float> ref_prob;
};

Draft make_draft() {
    Draft d;
    Rng rng{0xd2af7ull};
    d.head.resize((size_t) kDRows * kDRowB);
    for (int r = 0; r < kDRows; ++r)
        for (int b = 0; b < kDK / 128; ++b) {
            uint8_t* blk = d.head.data() + (size_t) r * kDRowB + b * 132;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (118 + rng.below(4));
            for (int i = 0; i < 128; i += 8) { const uint64_t v = rng.next() & 0xbfbfbfbfbfbfbfbfull; std::memcpy(blk + 4 + i, &v, 8); }
        }
    auto row = [&](int r) { return d.head.data() + (size_t) r * kDRowB; };
    auto plant = [&](int src, int dst, int zero_blocks) {
        std::memcpy(row(dst), row(src), kDRowB);
        for (int b = 0; b < zero_blocks; ++b) std::memset(row(dst) + b * 132 + 4, 0, 128);
    };
    plant(100, kDHalf + 200, 0);                                       // G1: a tie across the ranks
    plant(kDHalf + 5000, kDHalf + 9000, 1); plant(kDHalf + 5000, 3000, 2);   // G2
    plant(kDHalf + 12000, kDHalf + 12001, 1); plant(kDHalf + 12000, 8000, 3);   // G3
    d.maps[0].resize(kDRows);
    for (int r = 0; r < kDRows; ++r) d.maps[0][r] = rng.below(16) == 0 ? -1 : r;
    for (int r : {100, kDHalf + 200, kDHalf + 5000, kDHalf + 9000, 3000, kDHalf + 12000, kDHalf + 12001, 8000})
        d.maps[0][r] = r;
    d.maps[0][100] = 30000, d.maps[0][kDHalf + 200] = 7;   // the tie's lower row has the higher token
    d.maps[1] = d.maps[2] = d.maps[0];
    std::fill(d.maps[1].begin(), d.maps[1].begin() + kDHalf, -1);
    d.maps[2][100] = -1;
    auto deq = [&](int r, int i) {
        const uint8_t *blk = row(r) + (i / 128) * 132, c = blk[4 + i % 128];
        const int e = (c >> 3) & 15, m = c & 7;
        const float v = e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
        return std::ldexp(c >> 7 ? -v : v, blk[(i % 128) / 32] - 127);
    };
    const int base[3] = {100, kDHalf + 5000, kDHalf + 12000};
    const int cases[6][2] = {{0, 1}, {0, 3}, {1, 1}, {1, 0}, {2, 2}, {2, 1}};   // {group, map}
    DBuf<float> dx(0, kDK);
    DBuf<uint8_t> dq(0, kDK / 32 * 36);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    for (const auto& c : cases) {
        double nn = 0;
        for (int i = 0; i < kDK; ++i) nn += (double) deq(base[c[0]], i) * deq(base[c[0]], i);
        std::vector<float> x(kDK);   // the planted row's logit near 30, the others near 0
        for (int i = 0; i < kDK; ++i) x[i] = (float) (rng.uni(-1.f, 1.f) / std::sqrt(nn) + 30.0 / nn * deq(base[c[0]], i));
        dx.up(x);
        bk::native_quantize_q8_1(dx.p, dq.p, kDK, 1, st);
        CK(cudaStreamSynchronize(st));
        d.xq.push_back(dq.down()), d.map_of.push_back(c[1]);
    }
    DBuf<uint8_t> dh(0, d.head.size()), ds(0, bk::mx_screen_bytes(kDK, kDRows)), dscr(0, bk::mx_screen_scratch_bytes(kDRows));
    DBuf<int32_t> dmap(0, kDRows), did(0, 1);
    DBuf<float> dp(0, 1);
    dh.up(d.head);
    bk::mx_screen_pack(dh.p, kDK, kDRows, ds.p, st);
    for (size_t c = 0; c < d.xq.size(); ++c) {
        dq.up(d.xq[c]);
        if (d.map_of[c]) dmap.up(d.maps[d.map_of[c] - 1]);
        bk::mx_screen_top1(ds.p, dh.p, dq.p, kDK, kDRows, d.map_of[c] ? dmap.p : nullptr, dscr.p, did.p, dp.p, nullptr, st);
        CK(cudaStreamSynchronize(st));
        d.ref_id.push_back(did.down()[0]), d.ref_prob.push_back(dp.down()[0]);
    }
    expect(d.ref_id[0] == 30000 && d.ref_id[1] == 7 && d.ref_prob[0] > 0.3f && d.ref_prob[0] < 0.7f,
           "mx_screen_top1 (one card, 33280 rows): the tie to the lower row (token %d), masked: %d, prob %.4f",
           d.ref_id[0], d.ref_id[1], d.ref_prob[0]);
    CK(cudaStreamDestroy(st));
    return d;
}

void test_draft_screen(Ranks& rk, const Draft& d) {
    const size_t sb = bk::mx_screen_bytes(kDK, kDHalf), scb = bk::mx_screen_scratch_bytes(kDHalf);
    DBuf<uint8_t> hd[2] = {{0, (size_t) kDHalf * kDRowB}, {1, (size_t) kDHalf * kDRowB}}, sc[2] = {{0, sb}, {1, sb}};
    DBuf<uint8_t> scr[2] = {{0, scb}, {1, scb}}, xq[2] = {{0, d.xq[0].size()}, {1, d.xq[0].size()}};
    DBuf<int32_t> map[2] = {{0, kDHalf}, {1, kDHalf}}, id[2] = {{0, 1}, {1, 1}};
    DBuf<float> pr[2] = {{0, 1}, {1, 1}};
    DBuf<bk::MxScreenPartial> pt[2] = {{0, 1}, {1, 1}};
    for (int r = 0; r < 2; ++r) {
        hd[r].up(std::vector<uint8_t>(d.head.begin() + (size_t) r * kDHalf * kDRowB, d.head.begin() + (size_t) (r + 1) * kDHalf * kDRowB));
        bk::mx_screen_pack(hd[r].p, kDK, kDHalf, sc[r].p, rk.st[r]);
        CK(cudaStreamSynchronize(rk.st[r]));
    }
    auto load = [&](size_t c) {
        for (int r = 0; r < 2; ++r) {
            xq[r].up(d.xq[c]);
            if (d.map_of[c]) map[r].up(std::vector<int32_t>(d.maps[d.map_of[c] - 1].begin() + r * kDHalf, d.maps[d.map_of[c] - 1].begin() + (r + 1) * kDHalf));
        }
    };
    auto op = [&](bool mapped) {
        return [&, mapped](int r, cudaStream_t st) {
            bk::mx_screen_top1_partial(sc[r].p, hd[r].p, xq[r].p, kDK, kDHalf, mapped ? map[r].p : nullptr, scr[r].p, pt[r].p, st);
            m5::tp_draft_screen_reduce(pt[r].p, id[r].p, pr[r].p, rk.sync[r], st);
        };
    };
    auto check = [&](size_t c, const char* mode) {
        const int32_t i0 = id[0].down()[0], i1 = id[1].down()[0];   // no map: a shard's row (no token offset)
        const int32_t want = d.map_of[c] || d.ref_id[c] < kDHalf ? d.ref_id[c] : d.ref_id[c] - kDHalf;
        const float p0 = pr[0].down()[0], p1 = pr[1].down()[0];
        expect(i0 == want && i1 == i0 && same_bits({p0}, {p1}) && std::fabs(p0 - d.ref_prob[c]) < 1e-5f && rk.healthy(),
               "draft screen %s case %zu (map %d) %s: id %d/%d (one card %d), prob %.6f/%.6f (one card %.6f)", rk.name(), c,
               d.map_of[c], mode, i0, i1, d.ref_id[c], p0, p1, d.ref_prob[c]);
    };
    for (size_t c = 0; c < d.xq.size(); ++c) load(c), rk.run(op(d.map_of[c] != 0)), check(c, "direct");
    load(0);
    Graphs gr(rk, op(true));
    for (size_t c : {0u, 1u, 2u, 4u, 5u, 0u}) load(c), gr.replay(), check(c, "graph replay");   // the mapped cases, past the ring's wrap

    // Batched weight-stationary draft screen + 1-epoch multi-col reduce across 4 columns (bit-exact vs single-col).
    const size_t b_cases[4] = {0u, 2u, 5u, 0u};
    constexpr int kBCols = 4, kPStride = 4;
    const size_t xq_b = d.xq[0].size();
    const size_t bscb = bk::mx_screen_scratch_bytes_batch(kDHalf, kBCols);
    DBuf<uint8_t> bxq[2] = {{0, kBCols * xq_b}, {1, kBCols * xq_b}}, bscr[2] = {{0, bscb}, {1, bscb}};
    DBuf<bk::MxScreenPartial> bpt[2] = {{0, kBCols}, {1, kBCols}};
    DBuf<int32_t> bid[2] = {{0, kBCols}, {1, kBCols}};
    DBuf<float> bpr[2] = {{0, kBCols * kPStride}, {1, kBCols * kPStride}};
    std::vector<uint8_t> cat_xq(kBCols * xq_b);
    for (int col = 0; col < kBCols; ++col)
        std::memcpy(cat_xq.data() + (size_t) col * xq_b, d.xq[b_cases[col]].data(), xq_b);
    for (int r = 0; r < 2; ++r) {
        bxq[r].up(cat_xq);
        map[r].up(std::vector<int32_t>(d.maps[0].begin() + r * kDHalf, d.maps[0].begin() + (r + 1) * kDHalf));
    }
    auto bop = [&](int r, cudaStream_t st) {
        bk::mx_screen_top1_partial_batch(sc[r].p, hd[r].p, bxq[r].p, kDK, kDHalf, kBCols, map[r].p, bscr[r].p, bpt[r].p, st);
        m5::tp_draft_screen_reduce(bpt[r].p, bid[r].p, bpr[r].p, rk.sync[r], st, kBCols, kPStride);
    };
    auto bcheck = [&](const char* mode) {
        const auto i0 = bid[0].down(), i1 = bid[1].down();
        const auto p0 = bpr[0].down(), p1 = bpr[1].down();
        for (int col = 0; col < kBCols; ++col) {
            const size_t c = b_cases[col];
            const float pr0 = p0[(size_t) col * kPStride], pr1 = p1[(size_t) col * kPStride];
            expect(i0[col] == d.ref_id[c] && i1[col] == i0[col] && same_bits({pr0}, {pr1}) &&
                       std::fabs(pr0 - d.ref_prob[c]) < 1e-5f && rk.healthy(),
                   "draft screen batch %s col %d (case %zu) %s: id %d/%d (want %d), prob %.6f/%.6f (want %.6f)",
                   rk.name(), col, c, mode, i0[col], i1[col], d.ref_id[c], pr0, pr1, d.ref_prob[c]);
        }
    };
    rk.run(bop);
    bcheck("direct");
    Graphs bgr(rk, bop);
    bgr.replay();
    bcheck("graph replay");
}
